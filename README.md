# Customer Churn and Lifetime Value (LTV) Prediction

**Online retail dataset | Python, scikit-learn, XGBoost, Optuna, Streamlit**

---

## 1. Summary

This project predicts two things about every customer of a UK online retailer, using only what is known about them *before* a cutoff date:

1. **Churn:** will the customer make no purchase at all in the next 90 days?
2. **LTV:** how much will they spend in the next 90 days?

The data is split by **time**, not at random, so the models never see the future they are asked to predict. Churn is predicted with a ROC-AUC of about **0.73** on 674 held-out customers (a simple logistic baseline scores 0.71). LTV is the harder problem: the model predicts a typical customer's spend with a median error of about **160**, compared with **865** for guessing the average, but it underestimates the very biggest customers. The final models are served in a Streamlit app where anyone can change a customer's profile and see the predictions update.

---

## 2. Objective

A retailer wants to know which customers are likely to stop buying and how much each customer is likely to be worth soon, so that attention and offers can go where they matter most. Both questions are asked from the same customer table, so one set of features supports both models.

---

## 3. Data

| Item | Value |
|---|---|
| Source | Online Retail dataset (transactions of a UK-based online retailer) |
| Period | 1 December 2010 to 9 December 2011 |
| Raw rows | 541,909 transactions |
| Rows without a customer ID | 135,080 (dropped, since they cannot be tied to a customer) |
| Rows kept | 406,829 |
| Unique customers in the raw file | 4,372 |
| Customers in the modeling table | about 3,370 (one row per customer) |
| Columns | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |

Rows with a negative quantity are **cancellations**. They are counted separately as a feature and removed before any spend is calculated.

Dataset link: https://www.kaggle.com/datasets/ulrikthygepedersen/online-retail-dataset
---

## 4. Method

### 4.1 Time-based split

The cutoff date is **10 September 2011**, 90 days before the last transaction.

- **Past** (before the cutoff, 236,379 purchase rows): used only to build features.
- **Future** (from the cutoff on, 161,545 purchase rows): used only to build the answers.

This mirrors real use: predict the next quarter from what is known today. A random split would let the model learn from customers' future behaviour and would give flattering but meaningless scores.

### 4.2 Targets

- `Future_LTV`: total spend in the 90 days after the cutoff (0 if the customer did not buy).
- `Churn`: 1 if `Future_LTV` is 0, otherwise 0. About 43% of customers churned.

### 4.3 Features (all built from the past only)

| Feature | Meaning |
|---|---|
| Recency | Days from the last purchase to the cutoff |
| Frequency | Number of separate orders |
| Monetary | Total money spent |
| CancelledOrders | Number of cancelled orders before the cutoff |
| mean_gap | Average days between purchase days |
| std_gap | Spread of the days between purchase days (regular vs. irregular buyer) |
| one_time_ordered | 1 if the customer only ever bought on one day |
| Recency / mean_gap | How overdue the customer is compared with their own rhythm |

### 4.4 Modeling

- **Split:** 80% train, 20% test (674 test customers), stratified on churn, `random_state=42`. The same customers are in the test set for both tasks.
- **Pipelines:** every model sits in a pipeline with a `RobustScaler`, which copes better with a few very large customers than a standard scaler.
- **Tuning:** Optuna, 15 trials per model, with a fixed seed so the run is repeatable. Scored by 3-fold cross-validation **on the training set only** (ROC-AUC for churn, R² on the log target for LTV).
- **Champion selection:** the best model of each task is chosen by its cross-validation score, **not** by the test score. The test set is used once, for reporting.
- **Churn models:** Logistic Regression, Random Forest, calibrated linear SVM, XGBoost.
- **LTV models:** Ridge (on log-transformed features), Random Forest, SVR, XGBoost. They are trained on `log(1 + spend)` with the training spend capped at its 99th percentile so a handful of giant customers do not dominate. Predictions are converted back to money and cannot go above the training cap.

---

## 5. Results (test set, 674 customers)

### 5.1 Churn classification

| Model | Accuracy | Precision | Recall | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|
| Baseline: plain Logistic Regression | 0.66 | n/a | n/a | 0.7137 | n/a |
| Logistic Regression (tuned) | 0.6706 | 0.5904 | 0.7655 | 0.7201 | 0.7406 |
| Random Forest | 0.6513 | 0.5703 | 0.7690 | 0.7207 | 0.7448 |
| SVM (calibrated linear) | 0.6736 | 0.6115 | 0.6621 | 0.7198 | 0.7403 |
| **XGBoost (chosen)** | **0.6766** | **0.6324** | 0.5931 | **0.7265** | **0.7449** |

**Reading this honestly.** All four models land between 0.720 and 0.727, only about 0.01 above the plain baseline, and with 674 test customers a difference that small is within noise. The tuned settings are also very simple (shallow trees, strong regularisation), which suggests the data holds a limited amount of churn signal beyond how recently, how often and how much a customer bought. Models also trade precision against recall: Random Forest catches more churners (recall 0.77) but raises more false alarms than XGBoost (precision 0.57 vs. 0.63).

### 5.2 LTV regression

| Model | MAE | Median error | Spearman | R² (real money) | R² (log scale) | CV R² (log) |
|---|---|---|---|---|---|---|
| Baseline: always guess the average | 1,027.8 | 865.0 | n/a | n/a | -0.951 | n/a |
| Ridge | 639.9 | 156.5 | 0.508 | 0.192 | 0.231 | 0.2580 |
| **Random Forest (chosen)** | 657.2 | 159.1 | 0.500 | 0.050 | 0.211 | **0.2657** |
| SVR | 659.3 | 163.7 | 0.505 | 0.015 | 0.149 | 0.1868 |
| XGBoost | 646.3 | 141.2 | 0.493 | 0.076 | 0.217 | 0.2623 |

- Every model cuts the **typical (median) error** from about 865 to about 140 to 165 and ranks customers in a sensible order (Spearman about 0.5).
- **R² on real money is low and unstable.** In every model, **5 customers cause 94% to 96% of the squared error**. One test customer spent roughly 100,000 in the window, far above anything the models can predict (predictions are capped at the 99th-percentile level seen in training). A single customer like that decides R², so it is reported but should not be read as the main result.
- A plain Ridge model fitted straight to raw spend scored R² 0.84 and MAE 627. It does this by fitting the few giant customers, while the log-based models are built for typical customers. The two are good at different things, which is why several metrics are shown.
- The chosen model is Random Forest, picked by cross-validation. The four models are close enough that the choice is not a strong claim.

---

## 6. Validation notes: what went wrong and how it was fixed

These are included because they show how the numbers should be trusted.

1. **Data leakage in a feature.** An early version counted each customer's cancelled orders over the *whole* dataset, including cancellations after the cutoff. That leaked the future into the features and inflated one LTV score to R² 0.53. The feature is now counted from the past only, per unique invoice, and the LTV score fell to its honest level.
2. **A feature that was always zero.** In an even earlier version, cancelled rows were removed before the cancellation count was calculated, so the feature was 0 for every customer. A conclusion drawn from it ("cancellations add 0.05 R²") was only noise and was withdrawn.
3. **Unstable R².** Between two runs of the same notebook, Random Forest's R² moved from 0.26 to 0.49 with no real change, because one very large customer in the test set dominates it. This is why median error, Spearman and log-scale R² are reported next to it.
4. **Model choice without peeking.** The champion models are chosen by cross-validation on the training set, and tuning is seeded so results repeat.

---

## 7. Limitations

- **One retailer, about 13 months, about 3,370 customers.** Results may not carry over to other businesses or periods.
- **Seasonality.** The last 90 days of the data include the Christmas peak, so the "future" window is busier than normal.
- **Churn definition.** "No purchase in 90 days" is noisy for shops where customers buy only occasionally.
- **Small test set.** With 674 test customers, the uncertainty on ROC-AUC is roughly plus or minus 0.04, so the models cannot be reliably ranked against each other.
- **Big customers are underestimated.** The LTV model is best for typical customers.
- **Class weighting.** The logistic, forest and SVM churn models use balanced class weights, which shifts their raw probabilities. The ranking is unaffected, but those probabilities should not be read as exact chances.

---

## 8. The Streamlit app

The app loads the two exported models and lets a user set a customer's profile (recency, orders, spend, cancellations, rhythm between orders) and see:

- the **churn probability**, with a "likely to churn" rule whose threshold the user can change,
- the **expected spend over the next 90 days**,
- a **what-if chart** that moves one input at a time and shows how both predictions react,
- a warning when the inputs are far outside what the models saw in training.

It also has tabs that explain the features and show the model results and limits above.

### Files

| File | Purpose |
|---|---|
| `app.py` | the Streamlit app |
| `best_clf_pipeline.joblib` | churn model (exported by the notebook) |
| `best_reg_pipeline.joblib` | LTV model (exported by the notebook) |
| `app_config.json` | LTV cap and normal input ranges (saved by an extra notebook cell) |
| `requirements.txt` | exact library versions (saved by the same cell) |

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Put it online for free (Streamlit Community Cloud)

1. Run the extra cell from `add_to_notebook_end.py` at the end of the notebook. It creates `app_config.json` and `requirements.txt`.
2. Create a **public** GitHub repository and upload the five files from the table above.
3. Go to share.streamlit.io, sign in with GitHub, choose **New app**, pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose a Python version as close as possible to the one in `app_config.json`, then deploy.
5. Copy the app link into the top of this report and your resume.

Free apps go to sleep when nobody uses them and wake up when someone opens the link, so the first load can take a few seconds. If the app fails with a message about an unsupported or mismatched model file, re-export the models in an environment that uses the same library versions as `requirements.txt`.

---

## 9. Next steps

- **Bootstrap confidence intervals** for ROC-AUC and the LTV metrics, so differences between models can be stated with confidence ranges.
- **Compare the raw-spend Ridge baseline on median error and Spearman** as well, to measure what the log-based models actually add.
- **Handle big customers separately** (for example a two-stage model: probability of buying times spend if they buy).
- **Richer features:** average order value, tenure, product variety, recent versus earlier spend.
- **Business layer:** turn churn risk and expected spend into a "who should get an offer" decision under stated cost, save-rate and margin assumptions.
- **Probability calibration** so the churn percentages can be read as true chances.