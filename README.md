# Home Loan Default Prediction and Customer Risk Segmentation

Predicting which home loan applicants are likely to default, finding the factors behind default, and splitting
customers into Low, Medium and High risk segments to support loan eligibility decisions.

**Project:** PRCP-1006 Home Loan Default (DataMites capstone) | **Domain:** Banking | **Data:** Home Credit

## Problem

A bank loses money when borrowers fail to repay. Using application data and customer credit history, the goal is to:

1. Prepare a complete data analysis report (Task 1).
2. Build a predictive model that identifies the factors and customer segments linked to default (Task 2).
3. Compare several models and recommend one for production.
4. Document the data challenges faced and the techniques used.

The dataset has no "eligible" label, only `TARGET` (1 = defaulter, 0 = repaid). Eligibility is therefore treated
as the likelihood of repayment: customers with low predicted default risk are eligible.

## Data

About 307,500 loan applications, of which only 8.07% are defaulters.

| File | Use |
|---|---|
| application_train.csv | Main table (applicant details and target) |
| bureau.csv | Past loans from other lenders, aggregated per customer |
| previous_application.csv | Earlier Home Credit applications, aggregated |
| installments_payments.csv | Instalment payment history, aggregated in chunks (13.6M rows) |
| credit_card_balance.csv | Monthly credit card balances, aggregated |
| POS_CASH_balance.csv | Monthly POS and cash loan status, aggregated in chunks (10M rows) |
| bureau_balance.csv | Not used (about 27M rows, see the challenges report in the notebook) |

The data files are not included in this repository because of their size. Place them in a folder named
`Dataset/` next to the notebook (the dataset is provided with the DataMites capstone project PRCP-1006).

## Approach

1. Data understanding and cleaning (missing values, invalid values, outliers)
2. Exploratory data analysis with default-rate analysis by customer group
3. Aggregating the five history files to one row per customer and merging them
4. Encoding and a stratified 80/20 train-test split
5. Training four models with class weights: Logistic Regression, Random Forest, LightGBM, XGBoost
6. Feature importance, risk segments and threshold analysis

Because only about 8% of customers default, accuracy is misleading (predicting "no default" for everyone gives
about 92%). Models are judged by ROC-AUC, Recall, Precision and F1.

## Results

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| LightGBM | 0.7797 | 0.1894 | 0.6657 | 0.2949 |
| XGBoost | 0.7797 | 0.1871 | 0.6794 | 0.2935 |
| Logistic Regression | 0.7659 | 0.1715 | 0.6947 | 0.2751 |
| Random Forest | 0.7619 | 0.1964 | 0.6000 | 0.2960 |

**Recommended model: LightGBM.** It matches XGBoost on ROC-AUC, trains faster, and provides feature importance
to explain decisions. At the default 0.5 threshold it catches about two thirds of defaulters.

**Customer risk segments** (test set, ranked by predicted risk)

| Segment | Share of customers | Default rate | Share of all defaulters |
|---|---|---|---|
| Low risk | 40% | 2.1% | 10.2% |
| Medium risk | 40% | 6.9% | 34.2% |
| High risk | 20% | 22.5% | 55.6% |

## Key findings

- Default falls steadily with age, from 11.5% (age 20-30) to 4.9% (age 60-70).
- The three external credit scores (EXT_SOURCE_1, 2, 3) are the strongest factors, holding over a third of the
  model's total importance.
- 9 of the top 20 factors come from the history files (late instalment ratio, refused applications, credit card
  utilization, bureau debt ratio), so the model relies on the merged history.
- No single raw column separates defaulters from non-defaulters. The model works by combining many signals.

## Repository contents

| File | Description |
|---|---|
| Home_Loan_Default_Prediction.ipynb | Full analysis, models and reports (Task 1, Task 2, Model Comparison Report, Report on Challenges Faced) |
| model_results.csv | Model comparison table |
| feature_importance_top20.csv | Top 20 LightGBM feature importance |
| risk_segments.csv | Risk segment summary |
| requirements.txt | Python packages |

## How to run

```bash
pip install -r requirements.txt
# put the CSV files in a folder named Dataset/
jupyter notebook Home_Loan_Default_Prediction.ipynb
```

Then choose Kernel, Restart Kernel and Run All Cells. The two largest files are read in chunks, but the notebook
still needs several GB of free RAM and takes several minutes to run (Random Forest alone takes about 4 minutes).

## Limitations

- No hyperparameter tuning or cross-validation; scores come from a single train-test split.
- Imputation and outlier capping were computed before the split, which can cause a small data leakage.
- The model uses gender as a feature, which would need a legal and fairness review in real lending.
- Precision is low (about 0.19), so the model should support a human decision rather than replace it.

## Author
Pajjuri Sai Teja 
LinkedIn link:- https://www.linkedin.com/in/saiteja-pajjuri?utm_source=share_via&utm_content=profile&utm_medium=member_ios
