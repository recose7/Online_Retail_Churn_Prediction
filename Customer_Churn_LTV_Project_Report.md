# Customer Churn & Lifetime Value (LTV) Prediction
### Project Report — Online Retail Dataset

---

## 1. Objective

Given a UK-based online retail transaction log, build two predictive models on the same customer base:

1. **Churn Classification** — will a customer stop purchasing in the next period?
2. **LTV Regression** — how much revenue will a customer generate in the next period?

Both models are built off the same RFM (Recency, Frequency, Monetary) feature set derived purely from a customer's *past* behavior, and evaluated against their *actual future* behavior — a proper time-based holdout rather than a random split, which avoids leaking future information into the features.

---

## 2. Data & Cleaning

- **Raw data**: transaction-level online retail records (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
- **Missing `CustomerID`**: rows with no `CustomerID` cannot be attributed to a customer for RFM purposes, so they were dropped (`dropna(subset=['CustomerID'])`).
- **Cancellations**: rows with negative `Quantity` represent returns/cancellations. Before removing them, a `cancelled_orders` count was captured per customer (later used as the `CancelledOrders` feature), then negative-quantity rows were excluded from revenue calculations.
- **Derived fields**:
  - `Totalsales = Quantity * UnitPrice`
  - `InvoiceDate` parsed to a date (time component dropped)
- After cleaning, the customer-level ML dataset (`ml_df`) had **400,000+ transaction rows** feeding into the aggregation step.

---

## 3. Time-Based Train/Future Split

Instead of a random split, the transaction history was split on a **cutoff date = last transaction date − 90 days**:

- **`df_past`** (before cutoff) → used to compute RFM features
- **`df_future`** (on/after cutoff) → used to compute the actual outcome (future spend)

This mirrors how the model would be used in production: predict a customer's next-quarter behavior using only what's known about them today.

---

## 4. Feature Engineering (RFM)

Computed per customer from `df_past`:

| Feature | Definition |
|---|---|
| **Recency** | Days between cutoff date and the customer's last purchase |
| **Frequency** | Number of unique invoices (orders) |
| **Monetary** | Total historical spend |
| **CancelledOrders** | Count of past cancelled/returned orders |

**Targets**, computed from `df_future`:

- **`Future_LTV`** — total spend in the 90-day future window (0 if no purchases)
- **`Churn`** — binary label, `1` if `Future_LTV == 0`, else `0`

---

## 5. Modeling Approach — Version 1

**Split**: 80/20 stratified train/test split on the churn label (`random_state=42`), with the same row indices reused for the LTV target so both tasks share an identical train/test partition.

**Pipelines**: every model wrapped in `RobustScaler → model` (robust scaling chosen because RFM features are heavily right-skewed with outliers — a few extremely high-spending customers).

**Hyperparameter tuning**: Optuna, 15 trials per model, 3-fold cross-validation, optimizing ROC-AUC (classification) / R² (regression) on the training set only.

### 5.1 Classification Results (Churn)

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.6513 | 0.5669 | 0.8034 | 0.7162 |
| Random Forest | 0.6484 | 0.5668 | 0.7759 | **0.7184** |
| SVM | 0.6439 | 0.5933 | 0.5483 | 0.7154 |
| XGBoost | 0.5979 | 0.5193 | **0.8828** | 0.7165 |

All four models land in a tight ROC-AUC band (~0.715–0.718) — the ceiling here is likely the feature set (only 4 RFM signals), not the choice of algorithm. Random Forest edges out on ROC-AUC; XGBoost catches the most churners (highest recall) at the cost of more false positives; SVM is the most conservative (highest precision, lowest recall).

### 5.2 Regression Results (Future LTV)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Ridge | 76,211.35 | 1,773,005 | **-174,440.91** |
| Random Forest | 648.63 | 4,013.02 | 0.1063 |
| SVR | 668.85 | 4,192.28 | 0.0247 |
| XGBoost | **626.38** | **3,706.91** | **0.2375** |

**Key finding**: Ridge catastrophically failed. Training was done on `log1p(Future_LTV)` to reduce the influence of high-spending outliers, with predictions inverted via `expm1()`. Ridge's unbounded linear extrapolation occasionally produced large log-space predictions that exploded after `expm1()`, wrecking its error metrics. This confirmed the RFM → LTV relationship is non-linear, which linear models can't capture — tree-based models (Random Forest, XGBoost) handled it far better. **XGBoost was the strongest regressor overall.**

---

## 6. Modeling Approach — Version 2 (Refinement)

Based on the v1 results, two changes were made:

1. **Dropped `CancelledOrders`** from the feature set — feature importance showed it contributing minimally to either target relative to Recency/Frequency/Monetary.
2. **Dropped the weakest-performing model families**:
   - Classification: removed SVM (kernel `SVC` doesn't scale to 400k+ rows anyway; its calibrated linear replacement offered no accuracy edge over the other three).
   - Regression: removed **Ridge** (catastrophic failure above) and **SVR** (weakest R² among the working models).

Remaining models: **Logistic Regression, Random Forest, XGBoost** (classification) and **Random Forest, XGBoost** (regression), re-tuned with the same Optuna setup on the 3-feature dataset.

### 6.1 Classification Results (v2)

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.6439 | 0.5595 | 0.8103 | **0.7159** |
| Random Forest | **0.6602** | 0.5784 | 0.7759 | 0.7156 |
| XGBoost | 0.6187 | 0.5361 | **0.8448** | 0.7149 |

### 6.2 Regression Results (v2)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 646.97 | 3,996.08 | 0.1139 |
| XGBoost | **636.81** | **3,834.34** | **0.1841** |

### 6.3 v1 vs. v2 Comparison

**Classification barely moved.** ROC-AUC across all three surviving models sits in a 0.7149–0.7159 band — essentially unchanged from v1's 0.7154–0.7184. Dropping `CancelledOrders` and SVM cost nothing here: `CancelledOrders` carried negligible churn signal, confirming the v1 feature-importance read. Logistic Regression and Random Forest are now separated by only 0.0003 ROC-AUC — practically a tie — so the automatic "best by ROC-AUC" pick (Logistic Regression) is not meaningfully better than Random Forest; either is a defensible choice, and Random Forest wins on accuracy (0.6602 vs 0.6439) if that's the tiebreaker you prefer.

**Regression took a real hit.** XGBoost's R² dropped from **0.2375 (v1) to 0.1841 (v2)** — a meaningful decline. This means `CancelledOrders` was carrying more useful signal for predicting *future spend* than it was for predicting *churn*, which wasn't obvious from the v1 feature-importance chart alone (importance charts can understate a sparse feature's value for a numeric target vs. a binary one). Random Forest's R² actually improved slightly (0.1063 → 0.1139), but XGBoost remains the stronger regressor either way.

**Trade-off worth flagging explicitly**: the v2 simplification (fewer features, fewer models) was justified for classification but came at a real cost for regression. If LTV prediction accuracy matters more than model simplicity for your use case, it's worth re-adding `CancelledOrders` back into the regression feature set specifically (keep it dropped for classification), rather than using one feature set for both tasks. That's a quick change — `X_v2` could differ per task — but wasn't done here to keep both pipelines aligned on the same three inputs the Streamlit app now collects.

---

## 7. Final Model Selection

The v2 notebook selects a champion automatically:

```python
best_clf_name_v2 = max(results_v2, key=lambda k: results_v2[k]["ROC-AUC"])
best_reg_name_v2 = max(results_reg_v2, key=lambda k: results_reg_v2[k]["R-Squared"])
```

**Result: Logistic Regression** (ROC-AUC 0.7159, essentially tied with Random Forest's 0.7156) is selected for churn, and **XGBoost** (R² 0.1841) is selected for LTV — both are what got exported to `best_churn_pipeline.joblib` and `best_ltv_pipeline.joblib`, and are what the Streamlit app is currently running against.

Both champion pipelines are exported via `joblib`:

- `best_churn_pipeline.joblib` — expects `['Recency', 'Frequency', 'Monetary']` as input, outputs churn probability/class.
- `best_ltv_pipeline.joblib` — wrapped in a `LogTargetRegressor` class so `.predict()` returns real currency values directly (the `expm1` inversion happens internally, so downstream code — e.g. a Streamlit app — doesn't need to know the model was trained on a log target).

---

## 8. Limitations & Next Steps

- **Feature set is thin.** All models cluster around the same performance ceiling — more features (average order value, purchase interval variance, product/category diversity, seasonality) are likely to move the needle more than further hyperparameter tuning.
- **R² for LTV regression is modest (0.18–0.24 depending on feature set).** This is a genuinely hard prediction problem (future spend is inherently noisy), but the model still substantially beats a naive average-spend baseline.
- **`CancelledOrders` removal helped simplify the pipeline but cost ~0.05 R² on the regression task.** As noted in §6.3, this is worth revisiting if LTV accuracy is prioritized over a unified 3-feature schema.
- **Only 15 Optuna trials per model.** Reasonable for iteration speed on 400k+ rows; more trials (50–100) could be explored if compute time allows.
- **Next step**: build a Streamlit app that loads `best_churn_pipeline.joblib` and `best_ltv_pipeline.joblib`, accepts Recency/Frequency/Monetary inputs (or a CSV of customers), and surfaces churn risk + predicted LTV per customer.
