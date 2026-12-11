# Loan Default Prediction using Machine Learning and Power BI

**Course:** FIN 107 – Financial Big Data Analytics · Daffodil International University
**Author:** Aklima Akter Anika

This project predicts whether a Lending Club borrower will **fail to repay a loan** ("Charged Off") or repay it in full. It uses **2.26 million real loans**, compares three machine learning models, explains the decisions with SHAP, and shows the results in a 2-page Power BI dashboard.

**Dataset:** [Lending Club Loan Data (wordsforthewise) – Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club). It has 2,260,701 loans and 151 columns. We used the 829,355 finished loans issued 2007–2015, of which 18.46% defaulted.

![Methodology funnel](docs/methodology_funnel.png)

## Results (test set: 375,546 loans issued in 2015)

| Model | ROC-AUC | KS | PR-AUC | Recall | Precision | F1 | Defaults caught |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.726 | 0.328 | 0.399 | 0.536 | 0.376 | 0.442 | 40,629 |
| XGBoost | 0.731 | 0.337 | 0.408 | 0.569 | 0.371 | 0.449 | 43,159 |
| **CatBoost** | **0.732** | **0.339** | **0.409** | **0.560** | **0.374** | **0.449** | **42,480** |

**Business view:** if the lender rejected the riskiest **20%** of applications by CatBoost score, it would avoid **42% of defaults** and **53% of the money lost**. The default rate of approved loans would drop from 20.2% to 14.6%.

## Key insights
- **Grade:** 6% of grade A loans defaulted, against 46% of grade G loans.
- **Term:** 60-month loans defaulted 31.9% of the time, against 13.9% for 36-month loans.
- **FICO score:** 7.6% default at 750+, against 23.3% at 660–679.
- **Income:** 21.8% default below $30K, against 13.2% above $150K.
- **Purpose:** small-business loans are the riskiest (27.3%) and weddings the safest (12.4%).
- **SHAP:** sub-grade, term, interest rate, income and FICO drive the model most.

## Power BI dashboard
![Loan Portfolio & Risk](docs/dashboard/page1_portfolio_risk.png)
![Model & Business Impact](docs/dashboard/page2_model_impact.png)

The `.pbix` file is attached to the [release](https://github.com/Anika024/loan-default-lending-club/releases).

## System architecture
| Layer | Tool | Role |
|---|---|---|
| Data source | Kaggle | Lending Club file (2.26M loans) |
| Storage | Google Drive | Dataset, notebook and outputs |
| Processing & ML | Python on Google Colab | Chunked loading, cleaning, features, 3 models, SHAP |
| Hand-over | CSV files | Loan-level results and model tables |
| Visualisation | Power BI Desktop | 2-page dashboard (.pbix) |
| Sharing | GitHub | Code, README, outputs, dashboard release |

## Repository structure
```
├── notebooks/
│   ├── Loan_Default_LendingClub.ipynb   # full pipeline with outputs (run in Google Colab)
│   └── Loan_Default_LendingClub.py      # same notebook as a plain script
├── data/README.md                       # how to get the dataset (not committed, 393 MB)
├── outputs/                             # figures, data quality, metrics, SHAP, trade-off tables
├── powerbi/README.md                    # link to the .pbix in the release
├── docs/                                # report PDF, methodology funnel, dashboard screenshots
├── requirements.txt
└── README.md
```

## How to run (Google Colab)
1. Upload `accepted_2007_to_2018Q4.csv.gz` to `My Drive/Daffodil/FIN 107 Project/Dataset/`. If it's missing, the notebook downloads it from Kaggle by itself.
2. Open `notebooks/Loan_Default_LendingClub.ipynb` in Colab and choose **Runtime → Run all**. Allow Drive access when asked.
3. Results are saved to `My Drive/Daffodil/FIN 107 Project/Outputs/`. The full run takes about 8–10 minutes.

## Methodology summary
1. **Chunked loading:** 33 of 151 columns are read with compact types, so 2.26M loans fit in about 215 MB of memory.
2. **Target:** only finished loans are kept. Fully Paid = 0, and Charged Off / Default = 1, including the "does not meet credit policy" versions. Loans issued 2016–2018 are excluded because most were still running.
3. **Leakage removal:** post-issuance columns (payments, recoveries) are never used as features. They are used only for the money-loss calculation.
4. **Features (32):** loan, borrower and credit-history fields, plus engineered ratios: loan-to-income, payment-to-income, credit-history years, open-account ratio and revolving balance ÷ income.
5. **Time split:** train 2007 – Jun 2014, validation Jul–Dec 2014, test 2015.
6. **Models:** Logistic Regression, XGBoost and CatBoost, all with class weights and early stopping on validation. The threshold is chosen for maximum F1 on validation.
7. **Explainability:** SHAP values on 5,000 test loans. The dashboard probabilities are isotonic-calibrated on validation.

## Tech stack
Python 3 · pandas · NumPy · scikit-learn · XGBoost · CatBoost · SHAP · Matplotlib/Seaborn · Google Colab + Drive · Power BI Desktop · GitHub
