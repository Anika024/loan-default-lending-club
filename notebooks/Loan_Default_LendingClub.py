# %% [markdown]
# # Loan Default Prediction using Machine Learning and Power BI
# **Course:** FIN 107 – Financial Big Data Analytics
#
# **Dataset:** Lending Club Loan Data (accepted loans 2007–2018) –
# https://www.kaggle.com/datasets/wordsforthewise/lending-club
#
# **Question:** before a loan is given, can we predict whether the borrower will fail to
# repay it ("Charged Off") or repay it fully?
#
# **Pipeline**
# 1. Setup & data loading (Google Drive, chunked reading)
# 2. Define the target (finished loans only)
# 3. Data quality check
# 4. Data cleaning & removing "future information" (leakage)
# 5. Feature engineering
# 6. Time-based split: train 2007–2014, test 2015
# 7. Models: Logistic Regression, XGBoost, CatBoost
# 8. Evaluation (ROC-AUC, PR-AUC, KS, precision, recall, F1) & money view
# 9. SHAP – explaining the model's decisions
# 10. Export for Power BI

# %% [markdown]
# ## 1. Setup & data loading
# **How to run:** open this notebook in Google Colab and click **Runtime → Run all**.
# Allow Google Drive access when asked.
#
# * The notebook looks for the Lending Club file (`accepted_2007_to_2018Q4.csv.gz`)
#   in `My Drive/Daffodil/FIN 107 Project/Dataset/`.
# * If it is not there, it **downloads the dataset from Kaggle automatically**.
# * Outputs (charts, metrics, Power BI files) go to `My Drive/Daffodil/FIN 107 Project/Outputs/`.

# %%
import os, sys, glob, time, json, warnings, subprocess
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    for pkg in ("catboost", "xgboost", "shap"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = "/content/drive/MyDrive/Daffodil/FIN 107 Project"
    DATA_DIR = f"{BASE_DIR}/Dataset"
    OUT_DIR = f"{BASE_DIR}/Outputs"
else:  # running locally
    DATA_DIR = os.environ.get("DATA_DIR", "../data")
    OUT_DIR = os.environ.get("OUT_DIR", "../outputs")

def find_data_file(folder):
    hits = sorted(glob.glob(f"{folder}/**/accepted_2007_to_2018*", recursive=True))
    hits = [h for h in hits if os.path.isfile(h)]
    return hits[0] if hits else None

DATA_FILE = find_data_file(DATA_DIR)
if DATA_FILE is None and IN_COLAB:
    print("Dataset not found in Google Drive -> downloading it from Kaggle (a few minutes)...")
    try:
        import kagglehub
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
        import kagglehub
    try:
        DATA_FILE = find_data_file(kagglehub.dataset_download("wordsforthewise/lending-club"))
    except Exception as e:
        raise SystemExit("Automatic download failed (" + str(e) + ").\n"
                         "Download accepted_2007_to_2018Q4.csv.gz from "
                         "https://www.kaggle.com/datasets/wordsforthewise/lending-club and upload it to "
                         "My Drive/Daffodil/FIN 107 Project/Dataset/, then run again.")
assert DATA_FILE, f"Lending Club file not found in {DATA_DIR}"

FIG_DIR, PBI_DIR = f"{OUT_DIR}/figures", f"{OUT_DIR}/powerbi"
for d in (OUT_DIR, FIG_DIR, PBI_DIR):
    os.makedirs(d, exist_ok=True)
print("Data file    :", os.path.basename(DATA_FILE))
print("Output folder:", OUT_DIR)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score,
                             f1_score, confusion_matrix, precision_recall_curve, roc_curve)
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import shap

RANDOM_STATE = 42
TEAL, ORANGE, DARK, GREY = "#138D90", "#F28C28", "#0B4F51", "#9AA5A6"
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png")

# %% [markdown]
# **Memory-efficient loading.** The file has 2.26 million loans × 151 columns (1.6 GB unzipped).
# We read only the 33 columns we need, in chunks of 250,000 rows, with compact data types
# (float32 numbers, category text). The result needs only ~215 MB of memory.

# %%
NUM_COLS = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
            "fico_range_high", "inq_last_6mths", "mths_since_last_delinq", "open_acc", "pub_rec", "revol_bal",
            "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
            "total_rec_prncp", "recoveries", "total_pymnt"]          # last 3: only for the money view, never features
CAT_COLS = ["term", "grade", "sub_grade", "emp_length", "home_ownership", "verification_status", "issue_d",
            "loan_status", "purpose", "addr_state", "earliest_cr_line", "application_type", "initial_list_status"]

t0 = time.time()
chunks = pd.read_csv(DATA_FILE, usecols=NUM_COLS + CAT_COLS, chunksize=250_000,
                     dtype={**{c: "float32" for c in NUM_COLS}, **{c: "category" for c in CAT_COLS}})
raw = pd.concat(list(chunks), ignore_index=True)
for c in CAT_COLS:
    raw[c] = raw[c].astype(str).replace("nan", np.nan).astype("category")
print(f"Loaded {raw.shape[0]:,} loans x {raw.shape[1]} columns in {time.time()-t0:.0f}s "
      f"| memory {raw.memory_usage(deep=True).sum()/1e6:,.0f} MB")

# %% [markdown]
# ## 2. Define the target
# A loan's outcome is only known once it has finished. We keep **Fully Paid** (target = 0) and
# **Charged Off / Default** (target = 1), including the older "does not meet the credit policy"
# versions of both. Loans that are still running (Current, Late, In Grace Period) are removed.

# %%
status_counts = raw["loan_status"].value_counts(dropna=False).rename("loans").to_frame()
status_counts["share_%"] = (status_counts["loans"] / len(raw) * 100).round(2)
status_counts.to_csv(f"{OUT_DIR}/loan_status_counts.csv")
status_counts

# %%
raw["issue_dt"] = pd.to_datetime(raw["issue_d"].astype(str), format="%b-%Y", errors="coerce")
raw["issue_year"] = raw["issue_dt"].dt.year
status = raw["loan_status"].astype(str)
finished = status.str.contains("Fully Paid|Charged Off") | status.eq("Default")
raw["target"] = status.str.contains("Charged Off|Default").astype("int8")

by_year = (raw[finished].groupby("issue_year")["target"].agg(loans="size", default_rate="mean")
           .join(raw.groupby("issue_year").size().rename("all_loans")))
by_year["finished_%"] = (by_year["loans"] / by_year["all_loans"] * 100).round(1)
by_year["default_rate"] = (by_year["default_rate"] * 100).round(2)
by_year

# %% [markdown]
# Loans issued in **2016–2018 are mostly still running** (see `finished_%`), so keeping only their
# finished loans would over-represent early defaults and distort the results. We therefore use
# **loans issued 2007–2015**, which have almost all finished.

# %%
df = raw[finished & raw["issue_year"].between(2007, 2015)].copy()
del raw
print(f"Loans used: {len(df):,} | defaults: {df.target.sum():,} ({df.target.mean()*100:.2f}%)")

# %% [markdown]
# ## 3. Data quality check

# %%
n = len(df)
dq = {
    "loans used (2007-2015, finished)": n,
    "default rate (%)": round(df.target.mean() * 100, 2),
    "duplicate rows": int(df.duplicated().sum()),
    "missing: mths_since_last_delinq (%)": round(df.mths_since_last_delinq.isna().mean() * 100, 1),
    "missing: emp_length (%)": round(df.emp_length.isna().mean() * 100, 1),
    "missing: mort_acc (%)": round(df.mort_acc.isna().mean() * 100, 1),
    "missing: revol_util (%)": round(df.revol_util.isna().mean() * 100, 2),
    "missing: dti (%)": round(df.dti.isna().mean() * 100, 3),
    "annual income = 0": int((df.annual_inc <= 0).sum()),
    "annual income > $1M": int((df.annual_inc > 1e6).sum()),
    "dti < 0 or > 100": int(((df.dti < 0) | (df.dti > 100)).sum()),
    "revol_util > 100%": int((df.revol_util > 100).sum()),
    "home_ownership NONE/OTHER/ANY": int(df.home_ownership.isin(["NONE", "OTHER", "ANY"]).sum()),
    "text-coded numbers": "term ('36 months'), emp_length ('10+ years'), dates ('Dec-2015')",
}
dq_df = pd.DataFrame(dq.items(), columns=["check", "result"])
dq_df.to_csv(f"{OUT_DIR}/data_quality.csv", index=False)
dq_df

# %% [markdown]
# **Data quality issues found**
# * **Unfinished loans** – about 40% of all loans were still running; removed (section 2).
# * **"Future information" (leakage)** – 151 columns include payments, recoveries and last-payment
#   dates that are only known *after* the loan is given. Using them would let the model "cheat".
#   We only load such columns for the money view and never use them as features.
# * **Missing values** – `mths_since_last_delinq` is ~50% empty (it is empty when the borrower was
#   *never* late, so empty is information); `emp_length` ~5%; `mort_acc` ~6%.
# * **Numbers stored as text** – `term`, `emp_length`, `issue_d`, `earliest_cr_line`.
# * **Extreme values** – incomes of $0 or above $1 M, debt-to-income above 100, credit-card
#   usage above 100%.
# * **Rare categories** – home ownership NONE / OTHER / ANY (a few hundred loans).

# %% [markdown]
# ## 4. Data cleaning

# %%
df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype("float32")[0]
emp_map = {"< 1 year": 0, "1 year": 1, "10+ years": 10, **{f"{i} years": i for i in range(2, 10)}}
df["emp_years"] = df["emp_length"].astype(str).map(emp_map).astype("float32")
df["grade_num"] = df["grade"].astype(str).map({g: i for i, g in enumerate("ABCDEFG", 1)}).astype("int8")
df["sub_grade_num"] = df["sub_grade"].astype(str).map(
    {f"{g}{k}": (i * 5 + k) for i, g in enumerate("ABCDEFG") for k in range(1, 6)}).astype("int8")
df["home_ownership"] = df["home_ownership"].astype(str).replace({"NONE": "OTHER", "ANY": "OTHER"}).astype("category")
df["earliest_cr_dt"] = pd.to_datetime(df["earliest_cr_line"].astype(str), format="%b-%Y", errors="coerce")

df["annual_inc"] = df["annual_inc"].clip(lower=1000, upper=df["annual_inc"].quantile(0.999))
df["dti"] = df["dti"].clip(lower=0, upper=100)
df["revol_util"] = df["revol_util"].clip(upper=150)
df["ever_delinquent"] = df["mths_since_last_delinq"].notna().astype("int8")
df["mths_since_last_delinq"] = df["mths_since_last_delinq"].fillna(-1)   # -1 = never late
df = df.sort_values("issue_dt").reset_index(drop=True)
print(df.shape)

# %% [markdown]
# ## 5. Exploratory analysis – who defaults?

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
g = df.groupby("grade", observed=True)["target"].mean() * 100
axes[0].bar(g.index.astype(str), g.values, color=TEAL)
axes[0].set_title("Default rate by Lending Club grade"); axes[0].set_ylabel("Default rate (%)")
for i, v in enumerate(g.values): axes[0].text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=9)
t = df.groupby("term_months")["target"].mean() * 100
axes[1].bar(["36 months", "60 months"], t.values, color=[TEAL, ORANGE])
axes[1].set_title("Default rate by loan term")
for i, v in enumerate(t.values): axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center")
y = df.groupby("issue_year")["target"].mean() * 100
axes[2].plot(y.index, y.values, marker="o", color=ORANGE, lw=2.5)
axes[2].set_title("Default rate by year the loan was issued"); axes[2].set_xlabel("Issue year")
save(fig, "01_grade_term_year"); plt.show()

# %%
purpose = (df.groupby("purpose", observed=True)["target"].agg(loans="size", default_rate="mean")
           .query("loans > 1000").sort_values("default_rate"))
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
axes[0].barh(purpose.index.astype(str).str.replace("_", " "), purpose.default_rate * 100, color=TEAL)
axes[0].set_title("Default rate by loan purpose"); axes[0].set_xlabel("Default rate (%)")
fico_bins = pd.cut((df.fico_range_low + df.fico_range_high) / 2, [600, 660, 680, 700, 720, 750, 850])
f = df.groupby(fico_bins, observed=True)["target"].mean() * 100
axes[1].bar(f.index.astype(str), f.values, color=ORANGE)
axes[1].set_title("Default rate by FICO credit score"); axes[1].set_xlabel("FICO score band")
save(fig, "02_purpose_fico"); plt.show()

# %% [markdown]
# ## 6. Feature engineering
# All features are known **on the day the loan is approved**.
#
# | Group | Features |
# |---|---|
# | Loan | `loan_amnt`, `term_months`, `int_rate`, `installment`, `grade_num`, `sub_grade_num`, `purpose`, `initial_list_status` |
# | Borrower | `log_income`, `emp_years`, `home_ownership`, `verification_status`, `addr_state`, `application_type` |
# | Credit history | `fico_avg`, `dti`, `delinq_2yrs`, `inq_last_6mths`, `mths_since_last_delinq`, `ever_delinquent`, `open_acc`, `pub_rec`, `log_revol_bal`, `revol_util`, `total_acc`, `mort_acc`, `pub_rec_bankruptcies` |
# | **New (engineered)** | `loan_to_income`, `payment_to_income` (yearly instalments ÷ income), `credit_history_years`, `open_acc_ratio`, `revol_to_income` |

# %%
df["fico_avg"] = ((df.fico_range_low + df.fico_range_high) / 2).astype("float32")
df["log_income"] = np.log1p(df.annual_inc).astype("float32")
df["log_revol_bal"] = np.log1p(df.revol_bal).astype("float32")
df["loan_to_income"] = (df.loan_amnt / df.annual_inc).astype("float32")
df["payment_to_income"] = (df.installment * 12 / df.annual_inc).astype("float32")
df["credit_history_years"] = ((df.issue_dt - df.earliest_cr_dt).dt.days / 365.25).astype("float32")
df["open_acc_ratio"] = (df.open_acc / df.total_acc.replace(0, np.nan)).astype("float32")
df["revol_to_income"] = (df.revol_bal / df.annual_inc).astype("float32")

NUM_FEATURES = ["loan_amnt", "term_months", "int_rate", "installment", "grade_num", "sub_grade_num",
                "log_income", "emp_years", "fico_avg", "dti", "delinq_2yrs", "inq_last_6mths",
                "mths_since_last_delinq", "ever_delinquent", "open_acc", "pub_rec", "log_revol_bal",
                "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
                "loan_to_income", "payment_to_income", "credit_history_years", "open_acc_ratio", "revol_to_income"]
CAT_FEATURES = ["purpose", "home_ownership", "verification_status", "addr_state", "application_type",
                "initial_list_status"]
FEATURES = NUM_FEATURES + CAT_FEATURES
for c in CAT_FEATURES:
    df[c] = df[c].astype(str).astype("category")
print(len(FEATURES), "features")

cmp = df.groupby("target")[["int_rate", "fico_avg", "dti", "loan_to_income", "payment_to_income",
                            "credit_history_years", "inq_last_6mths"]].median().T
cmp.columns = ["Fully paid (median)", "Defaulted (median)"]
cmp.round(3)

# %% [markdown]
# ## 7. Time-based split
# * **Train:** loans issued 2007 – Jun 2014 (fit the models)
# * **Validation:** Jul – Dec 2014 (early stopping and choosing the decision threshold)
# * **Test:** loans issued in **2015**, never seen during training
#
# This copies real life: a lender learns from past loans and is judged on future ones.

# %%
is_test = (df.issue_year == 2015).values
is_val = ((df.issue_dt >= "2014-07-01") & (df.issue_year == 2014)).values
is_tr = ~is_test & ~is_val
for nm, m in [("train", is_tr), ("validation", is_val), ("test", is_test)]:
    print(f"{nm:<11}{m.sum():>9,} loans | default rate {df.loc[m, 'target'].mean()*100:.2f}%")

X = df[FEATURES].copy()
X["open_acc_ratio"] = X["open_acc_ratio"].fillna(-1)
y = df["target"].values
X_tr, y_tr, X_val, y_val, X_te, y_te = X[is_tr], y[is_tr], X[is_val], y[is_val], X[is_test], y[is_test]

# %% [markdown]
# ## 8. Models
# 1. **Logistic Regression** – the classic credit-scoring model; simple and explainable
#    (missing values filled with the median, numbers scaled, categories one-hot encoded).
# 2. **XGBoost** – gradient-boosted decision trees, very strong on tabular data; reads the
#    category columns natively.
# 3. **CatBoost** – gradient boosting designed for **category data** (purpose, state, home
#    ownership…), with built-in protection against over-fitting.
#
# Class imbalance (~18% defaults) is handled with class weights.

# %%
results, probs, models, train_time = {}, {}, {}, {}
neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()

X_tr_lr = X_tr.copy(); X_val_lr = X_val.copy(); X_te_lr = X_te.copy()
medians = X_tr[NUM_FEATURES].median()
for d_ in (X_tr_lr, X_val_lr, X_te_lr):
    d_[NUM_FEATURES] = d_[NUM_FEATURES].fillna(medians)
lr = Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), NUM_FEATURES),
                                           ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])),
               ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))])
t0 = time.time(); lr.fit(X_tr_lr, y_tr); train_time["Logistic Regression"] = time.time() - t0
models["Logistic Regression"] = lr
print(f"Logistic Regression trained in {train_time['Logistic Regression']:.0f}s")

# %%
xgbm = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=6, min_child_weight=20,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                         max_cat_to_onehot=1, scale_pos_weight=neg_pos, eval_metric="auc",
                         early_stopping_rounds=60, random_state=RANDOM_STATE, n_jobs=-1)
t0 = time.time(); xgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
train_time["XGBoost"] = time.time() - t0; models["XGBoost"] = xgbm
print(f"XGBoost trained in {train_time['XGBoost']:.0f}s, best iteration {xgbm.best_iteration}")

# %%
to_cb = lambda d_: d_.assign(**{c: d_[c].astype(str) for c in CAT_FEATURES})
cbm = CatBoostClassifier(iterations=1500, learning_rate=0.08, depth=6, l2_leaf_reg=5,
                         auto_class_weights="Balanced", eval_metric="AUC", od_type="Iter", od_wait=60,
                         random_seed=RANDOM_STATE, thread_count=-1, verbose=0)
t0 = time.time()
cbm.fit(Pool(to_cb(X_tr), y_tr, cat_features=CAT_FEATURES), eval_set=Pool(to_cb(X_val), y_val, cat_features=CAT_FEATURES),
        use_best_model=True)
train_time["CatBoost"] = time.time() - t0; models["CatBoost"] = cbm
print(f"CatBoost trained in {train_time['CatBoost']:.0f}s, best iteration {cbm.get_best_iteration()}")

# %% [markdown]
# ## 9. Evaluation
# * **ROC-AUC** and **PR-AUC** – overall ranking quality (higher is better).
# * **KS statistic** – the standard credit-scoring measure: the biggest gap between the score
#   distributions of good and bad borrowers (above 0.30 is considered good in banking).
# * **Precision / Recall / F1** at a decision threshold chosen to maximise F1 on the
#   validation period, then fixed for the 2015 test loans.

# %%
def predict(name, Xv):
    if name == "Logistic Regression":
        Xv = Xv.copy(); Xv[NUM_FEATURES] = Xv[NUM_FEATURES].fillna(medians)
        return models[name].predict_proba(Xv)[:, 1]
    if name == "CatBoost":
        return models[name].predict_proba(Pool(to_cb(Xv), cat_features=CAT_FEATURES))[:, 1]
    return models[name].predict_proba(Xv)[:, 1]

def best_threshold(y_true, p):
    prec, rec, thr = precision_recall_curve(y_true, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.nanargmax(f1[:-1])])

def ks_stat(y_true, p):
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))

test_df = df.loc[is_test].reset_index(drop=True)
net_loss = (test_df.loan_amnt - test_df.total_rec_prncp - test_df.recoveries).clip(lower=0).astype("float64").values
rows, thresholds, val_probs = [], {}, {}
for name in models:
    val_probs[name] = predict(name, X_val)
    thr = best_threshold(y_val, val_probs[name]); thresholds[name] = thr
    p = predict(name, X_te); probs[name] = p
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    rows.append({"Model": name, "Threshold": round(thr, 3), "ROC-AUC": roc_auc_score(y_te, p),
                 "PR-AUC": average_precision_score(y_te, p), "KS": ks_stat(y_te, p),
                 "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
                 "F1": f1_score(y_te, pred), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "Loss avoided ($)": net_loss[(y_te == 1) & (pred == 1)].sum(),
                 "Train time (s)": round(train_time[name], 1)})
metrics = pd.DataFrame(rows).set_index("Model")
metrics["Loss avoided (%)"] = metrics["Loss avoided ($)"] / net_loss[y_te == 1].sum() * 100
metrics.to_csv(f"{OUT_DIR}/model_metrics.csv")
metrics.round(4)

# %%
colors = {"Logistic Regression": GREY, "XGBoost": TEAL, "CatBoost": ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    axes[0].plot(fpr, tpr, color=colors[name], lw=2, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p)
    axes[1].plot(rc, pr, color=colors[name], lw=2, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set_title("ROC curve – 2015 test loans")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].legend(loc="lower right")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=.8); axes[1].set_title("Precision–Recall curve – 2015 test loans")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(loc="upper right")
save(fig, "03_roc_pr_curves"); plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for a, name in zip(axes, models):
    r = metrics.loc[name]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
    sns.heatmap(cm, annot=np.array([[f"{v:,}" for v in row] for row in cm]), fmt="",
                cmap=sns.light_palette(TEAL, as_cmap=True), cbar=False, ax=a,
                xticklabels=["Pred. repaid", "Pred. default"], yticklabels=["Actual repaid", "Actual default"])
    a.set_title(f"{name}\nthreshold={r.Threshold:.2f}  F1={r.F1:.3f}")
save(fig, "04_confusion_matrices"); plt.show()

# %% [markdown]
# ### Business view: approving loans by risk score (best model)
# If the lender **rejects** the riskiest loans (highest predicted default probability), how many
# defaults and how much money are avoided, and how many good customers are turned away?

# %%
best = metrics["ROC-AUC"].idxmax()
p_best = probs[best]
order = np.argsort(-p_best)
trade = []
for reject_pct in [5, 10, 15, 20, 25, 30, 40, 50]:
    k = int(len(order) * reject_pct / 100)
    rej = np.zeros(len(order), bool); rej[order[:k]] = True
    trade.append({"reject_pct": reject_pct, "loans_rejected": int(k),
                  "defaults_avoided": int((rej & (y_te == 1)).sum()),
                  "defaults_avoided_pct": (rej & (y_te == 1)).sum() / y_te.sum() * 100,
                  "good_loans_lost": int((rej & (y_te == 0)).sum()),
                  "loss_avoided_usd": float(net_loss[rej & (y_te == 1)].sum()),
                  "loss_avoided_pct": net_loss[rej & (y_te == 1)].sum() / net_loss[y_te == 1].sum() * 100,
                  "default_rate_after_pct": y_te[~rej].mean() * 100})
trade = pd.DataFrame(trade)
trade.to_csv(f"{OUT_DIR}/rejection_tradeoff.csv", index=False)
print("Best model by ROC-AUC:", best, "| default rate with no model:", round(y_te.mean() * 100, 2), "%")
trade.round(2)

# %% [markdown]
# ## 10. SHAP – why does the model call a loan risky?
# SHAP values show how much each feature pushes a loan's predicted risk **up** (towards default)
# or **down** (towards repayment). We explain 5,000 random 2015 loans with the best model.

# %%
sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_te), 5000, replace=False)
X_s = X_te.iloc[sample_idx]
if best == "CatBoost":
    sv = cbm.get_feature_importance(Pool(to_cb(X_s), cat_features=CAT_FEATURES), type="ShapValues")[:, :-1]
elif best == "XGBoost":
    sv = xgbm.get_booster().predict(xgb.DMatrix(X_s, enable_categorical=True), pred_contribs=True)[:, :-1]
else:  # Logistic Regression is not a tree model: explain the strongest tree model instead
    sv = xgbm.get_booster().predict(xgb.DMatrix(X_s, enable_categorical=True), pred_contribs=True)[:, :-1]
X_plot = X_s.assign(**{c: X_s[c].cat.codes for c in CAT_FEATURES})
shap_imp = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False))
shap_imp["share_pct"] = shap_imp.mean_abs_shap / shap_imp.mean_abs_shap.sum() * 100
shap_imp.to_csv(f"{OUT_DIR}/shap_importance.csv", index=False)

plt.figure()
shap.summary_plot(sv, X_plot, max_display=12, show=False, plot_size=(9, 6))
plt.title(f"SHAP summary – {best} (2015 test loans)")
plt.gcf().savefig(f"{FIG_DIR}/05_shap_summary.png", bbox_inches="tight"); plt.show()
shap_imp.head(12).round(3)

# %% [markdown]
# **How to read the SHAP chart:** each dot is one loan. Dots to the **right** mean that feature
# pushed the loan towards **default**; red dots are high feature values, blue dots low values.
# For example, a high interest rate / sub-grade (red, right side) raises risk, a high FICO score
# (red, left side) lowers it.

# %% [markdown]
# ## 11. Export for Power BI

# %%
inc_band = pd.cut(df.annual_inc, [0, 30e3, 50e3, 75e3, 100e3, 150e3, np.inf],
                  labels=["<$30K", "$30-50K", "$50-75K", "$75-100K", "$100-150K", ">$150K"])
fico_band = pd.cut(df.fico_avg, [0, 660, 680, 700, 720, 750, 900],
                   labels=["<660", "660-679", "680-699", "700-719", "720-749", "750+"], right=False)
dti_band = pd.cut(df.dti, [-1, 10, 20, 30, 101], labels=["0-10", "10-20", "20-30", "30+"])
pbi = pd.DataFrame({
    "loan_id": np.arange(1, len(df) + 1),
    "issue_date": df.issue_dt.dt.strftime("%Y-%m-%d"),
    "issue_year": df.issue_year.astype(int),
    "loan_amount": df.loan_amnt.round(0),
    "term": df.term_months.astype(int).astype(str) + " months",
    "interest_rate": df.int_rate.round(2),
    "grade": df.grade.astype(str),
    "purpose": df.purpose.astype(str).str.replace("_", " "),
    "state": df.addr_state.astype(str),
    "home_ownership": df.home_ownership.astype(str),
    "income_band": inc_band.astype(str),
    "fico_band": fico_band.astype(str),
    "dti_band": dti_band.astype(str),
    "is_default": df.target.astype(int),
    "net_loss": (df.loan_amnt - df.total_rec_prncp - df.recoveries).clip(lower=0).round(0) * df.target,
    "dataset": np.where(is_test, "Test 2015", "Train 2007-2014"),
})
pbi["income_order"] = pbi.income_band.map({b: i for i, b in enumerate(["<$30K", "$30-50K", "$50-75K", "$75-100K", "$100-150K", ">$150K"])})
pbi["fico_order"] = pbi.fico_band.map({b: i for i, b in enumerate(["<660", "660-679", "680-699", "700-719", "720-749", "750+"])})
# The models were trained with class weights, which pushes their scores upwards, so a raw score
# is a *ranking*, not a true probability. Isotonic calibration (fitted on the validation period)
# turns the score into a real probability of default for the dashboard.
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression(out_of_bounds="clip").fit(val_probs[best], y_val)
p_cal = iso.predict(p_best)
print(f"Average raw score {p_best.mean():.3f} -> calibrated probability {p_cal.mean():.3f} "
      f"(actual 2015 default rate {y_te.mean():.3f})")
pbi["default_prob"] = np.nan
pbi.loc[is_test, "default_prob"] = np.round(p_cal, 4)
thr_best = thresholds[best]          # exact threshold (the metrics table shows it rounded)
pbi["prediction_result"] = ""
pt = np.zeros(len(pbi), bool); pt[np.where(is_test)[0]] = p_best >= thr_best
yv = pbi.is_default.values == 1
pbi.loc[is_test & yv & pt, "prediction_result"] = "Default caught"
pbi.loc[is_test & yv & ~pt, "prediction_result"] = "Default missed"
pbi.loc[is_test & ~yv & pt, "prediction_result"] = "Good loan flagged"
pbi.loc[is_test & ~yv & ~pt, "prediction_result"] = "Good loan approved"
pbi.to_csv(f"{PBI_DIR}/loans_powerbi.csv", index=False)

metrics.reset_index().rename(columns={"ROC-AUC": "ROC_AUC", "PR-AUC": "PR_AUC", "Loss avoided ($)": "Loss_Avoided_USD",
                                      "Train time (s)": "Train_Time_s", "Loss avoided (%)": "Loss_Avoided_Pct"}
                             ).round(4).to_csv(f"{PBI_DIR}/model_metrics.csv", index=False)
shap_imp.round(4).to_csv(f"{PBI_DIR}/shap_importance.csv", index=False)
trade.round(3).to_csv(f"{PBI_DIR}/rejection_tradeoff.csv", index=False)
print(f"Power BI export: {len(pbi):,} loans -> {PBI_DIR}")
pbi.head()

# %% [markdown]
# ## 12. Key numbers for the report

# %%
summary = {
    "raw_loans": 2260701, "loans_used": int(len(df)), "defaults": int(df.target.sum()),
    "default_rate_pct": round(df.target.mean() * 100, 2),
    "total_lent": round(float(df.loan_amnt.astype("float64").sum()), 0),
    "total_net_loss": round(float(pbi.net_loss.sum()), 0),
    "train_loans": int(is_tr.sum()), "val_loans": int(is_val.sum()), "test_loans": int(is_test.sum()),
    "test_default_rate_pct": round(float(y_te.mean() * 100), 2),
    "test_net_loss": round(float(net_loss[y_te == 1].sum()), 0),
    "best_model": best,
}
with open(f"{OUT_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
summary
