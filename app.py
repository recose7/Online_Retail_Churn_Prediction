"""
Customer Churn and LTV Predictor (Streamlit app)

Loads the two models exported from the notebook:
    best_clf_pipeline.joblib   -> chance the customer will NOT buy in the next 90 days (churn)
    best_reg_pipeline.joblib   -> expected spend in the next 90 days (LTV), predicted on a log scale
Optional: app_config.json (saved by the extra notebook cell) with the LTV cap and training ranges.

Run locally:  streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn and LTV Predictor", page_icon="🛒", layout="wide")

# The 8 columns the models were trained on, in the same order as the notebook
FEATURES = ["Recency", "Frequency", "Monetary", "CancelledOrders",
            "mean_gap", "std_gap", "one_time_ordered", "Recency/mean_gap"]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    clf = joblib.load("best_clf_pipeline.joblib")
    reg = joblib.load("best_reg_pipeline.joblib")
    return clf, reg


@st.cache_data
def load_config():
    if os.path.exists("app_config.json"):
        with open("app_config.json") as f:
            return json.load(f)
    return {}


if not (os.path.exists("best_clf_pipeline.joblib") and os.path.exists("best_reg_pipeline.joblib")):
    st.error("Model files not found. Put best_clf_pipeline.joblib and best_reg_pipeline.joblib "
             "(exported by the notebook) in the same folder as app.py.")
    st.stop()

clf_model, reg_model = load_models()
config = load_config()
LOG_CAP = config.get("log_cap")          # highest value the LTV model saw in training (log scale), may be None
P99 = config.get("feature_p99", {})      # 99% of training customers are below these values


# ---------------------------------------------------------------- helper functions
def make_features(recency, frequency, monetary, cancelled, mean_gap, std_gap):
    """Build the 8 model columns. Each input can be one number or an array (used by the what-if chart)."""
    n = max(np.size(v) for v in [recency, frequency, monetary, cancelled, mean_gap, std_gap])
    df = pd.DataFrame({
        "Recency": np.broadcast_to(recency, n),
        "Frequency": np.broadcast_to(frequency, n),
        "Monetary": np.broadcast_to(monetary, n),
        "CancelledOrders": np.broadcast_to(cancelled, n),
        "mean_gap": np.broadcast_to(mean_gap, n),
        "std_gap": np.broadcast_to(std_gap, n),
    }).astype(float)

    # same two derived columns as the notebook
    df["one_time_ordered"] = np.where(df["mean_gap"] == 0, 1, 0)
    safe_gap = np.where(df["mean_gap"] > 0, df["mean_gap"], 1)
    df["Recency/mean_gap"] = np.where(df["mean_gap"] > 0, df["Recency"] / safe_gap, 0)
    return df[FEATURES]


def predict(df):
    """Return churn probability and expected 90-day spend for every row of df."""
    churn_prob = clf_model.predict_proba(df)[:, 1]

    log_spend = reg_model.predict(df)              # the LTV model works on a log scale
    upper = LOG_CAP if LOG_CAP is not None else None
    log_spend = np.clip(log_spend, 0, upper)       # never below 0 (and never above the training cap)
    spend = np.expm1(log_spend)                    # back to real money
    return churn_prob, spend


# ---------------------------------------------------------------- example customers (presets)
PRESETS = {
    "Custom (set your own)": None,
    "Loyal regular": dict(rec=20, freq=12, mon=3500, canc=1, gap=25, sd=12),
    "Fading customer": dict(rec=150, freq=6, mon=1200, canc=0, gap=30, sd=15),
    "One-time buyer": dict(rec=120, freq=1, mon=250, canc=0, gap=0, sd=0),
    "Big spender": dict(rec=30, freq=20, mon=9000, canc=2, gap=15, sd=8),
}

# starting values for the widgets
for key, value in dict(rec=60, freq=5, mon=1000, canc=0, gap=30, sd=10, preset="Custom (set your own)").items():
    st.session_state.setdefault(key, value)


def apply_preset():
    values = PRESETS[st.session_state["preset"]]
    if values:
        for key, value in values.items():
            st.session_state[key] = value


# ---------------------------------------------------------------- sidebar: the parameters you can tweak
st.sidebar.header("Customer profile")
st.sidebar.selectbox("Start from an example", list(PRESETS.keys()), key="preset", on_change=apply_preset)

recency = st.sidebar.slider("Recency: days since last purchase", 0, 290, key="rec",
                            help="Measured at the cutoff date. Longer gap = usually more likely to churn.")
frequency = st.sidebar.slider("Frequency: number of orders so far", 1, 50, key="freq")
monetary = st.sidebar.number_input("Monetary: total spent so far (currency units)", min_value=0, max_value=300000,
                                   step=50, key="mon")
cancelled = st.sidebar.slider("Cancelled orders so far", 0, 20, key="canc")

if frequency == 1:
    # a customer with one order has no gaps between orders
    mean_gap, std_gap = 0.0, 0.0
    st.sidebar.info("Only one order, so the gap between orders is 0.")
else:
    mean_gap = st.sidebar.slider("Average days between orders", 0, 180, key="gap",
                                 help="0 means all orders were on the same day.")
    std_gap = st.sidebar.slider("Spread of days between orders", 0, 120, key="sd",
                                help="Small = very regular buyer. Large = irregular buyer.")

st.sidebar.header("Decision rule")
threshold = st.sidebar.slider("Call a customer 'likely to churn' above", 0.10, 0.90, 0.50, 0.05,
                              help="Lower = catch more churners but raise more false alarms.")

# ---------------------------------------------------------------- main page
st.title("🛒 Customer Churn and Lifetime Value Predictor")
st.caption("Predicts what a retail customer will do in the next 90 days, from their past behaviour.")

tab_predict, tab_how, tab_perf = st.tabs(["Prediction", "How it works", "Model performance"])

# ---------------- tab 1: prediction
with tab_predict:
    row = make_features(recency, frequency, monetary, cancelled, mean_gap, std_gap)
    churn_prob, spend = predict(row)
    churn_prob, spend = float(churn_prob[0]), float(spend[0])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Churn risk")
        st.metric("Chance of no purchase in the next 90 days", f"{churn_prob:.0%}")
        st.progress(min(max(churn_prob, 0.0), 1.0))
        if churn_prob >= threshold:
            st.error(f"Likely to churn (above your {threshold:.0%} rule)")
        else:
            st.success(f"Likely to stay (below your {threshold:.0%} rule)")
        base_rate = config.get("train_churn_rate", 0.43)
        st.caption(f"For reference, about {base_rate:.0%} of customers in the data churned.")

    with col2:
        st.subheader("Expected spend (LTV)")
        st.metric("Expected spend in the next 90 days", f"{spend:,.0f}")
        st.caption("Currency units of the original data (British pounds). On the test set the typical error was "
                   "about 160, and very large customers are underestimated.")

    # warn when the inputs are far outside what the model has seen
    outside = []
    for name, value in [("Monetary", monetary), ("Frequency", frequency), ("Recency", recency),
                        ("CancelledOrders", cancelled)]:
        if name in P99 and value > P99[name]:
            outside.append(f"{name} = {value:,.0f} (99% of training customers are below {P99[name]:,.0f})")
    if outside:
        st.warning("These inputs are higher than almost all training customers, so treat the result with extra "
                   "caution: " + "; ".join(outside))

    # ---------- what-if chart
    st.divider()
    st.subheader("What if one thing changes?")
    st.write("Keep the customer above and move just one input to see how the predictions react.")
    sweep_options = {
        "Recency (days since last purchase)": ("Recency", np.arange(0, 291, 5)),
        "Frequency (orders)": ("Frequency", np.arange(1, 41)),
        "Monetary (total spent)": ("Monetary", np.arange(0, 10001, 200)),
        "Cancelled orders": ("CancelledOrders", np.arange(0, 11)),
    }
    if frequency > 1:
        sweep_options["Average days between orders"] = ("mean_gap", np.arange(0, 181, 5))
    choice = st.selectbox("Change this input", list(sweep_options.keys()))
    column, values = sweep_options[choice]

    inputs = dict(Recency=recency, Frequency=frequency, Monetary=monetary,
                  CancelledOrders=cancelled, mean_gap=mean_gap, std_gap=std_gap)
    inputs[column] = values
    sweep_df = make_features(inputs["Recency"], inputs["Frequency"], inputs["Monetary"],
                             inputs["CancelledOrders"], inputs["mean_gap"], inputs["std_gap"])
    sweep_churn, sweep_spend = predict(sweep_df)

    c1, c2 = st.columns(2)
    c1.write("Churn probability")
    c1.line_chart(pd.DataFrame({"Churn probability": sweep_churn}, index=values))
    c2.write("Expected spend, next 90 days")
    c2.line_chart(pd.DataFrame({"Expected spend": sweep_spend}, index=values))

# ---------------- tab 2: how it works
with tab_how:
    st.markdown("""
### The idea
Using a retailer's purchase history up to a **cutoff date**, the models predict two things about the **next 90 days**:

1. **Churn**: will the customer make *no purchase at all*? (yes/no probability)
2. **LTV**: how much will they spend? (an amount)

Both models were trained on one UK online retailer's data (December 2010 to December 2011). The cutoff was 10 September 2011,
so features come only from before it and the answers only from after it. This avoids "peeking at the future".

### What each input means
| Input | Meaning |
|---|---|
| Recency | Days between the customer's last purchase and the cutoff date |
| Frequency | Number of separate orders (invoices) |
| Monetary | Total money spent |
| Cancelled orders | Orders the customer cancelled or returned |
| Average days between orders | How often they come back |
| Spread of days between orders | How regular that rhythm is (small = regular) |

Two more columns are worked out automatically: whether the customer only ever bought on one day, and
*Recency divided by average gap* (how overdue they are compared with their own rhythm).

### Models used
- **Churn:** the best of four tuned models, picked by cross-validation (the final pick was XGBoost).
- **LTV:** the best of four tuned models, picked by cross-validation (the final pick was Random Forest), trained on
  the log of spend, with the very largest spenders capped so a few giant customers do not dominate.
    """)

# ---------------- tab 3: model performance
with tab_perf:
    st.markdown("### Churn classification (674 held-out customers)")
    st.dataframe(pd.DataFrame({
        "Model": ["Logistic Regression (simple baseline)", "Logistic Regression (tuned)", "Random Forest", "SVM", "XGBoost (chosen)"],
        "ROC-AUC": [0.7137, 0.7201, 0.7207, 0.7198, 0.7265],
    }), hide_index=True)
    st.write("ROC-AUC of 0.5 means guessing and 1.0 means perfect. All models score about 0.72, only slightly above the "
             "simple baseline, and with 674 test customers the differences between them are within noise.")

    st.markdown("### LTV regression (same 674 customers)")
    st.dataframe(pd.DataFrame({
        "Model": ["Always guess the average (baseline)", "Random Forest (chosen)"],
        "Average error (MAE)": [1028, 657],
        "Typical error (median)": [865, 159],
        "Ranking quality (Spearman)": ["n/a", "0.50"],
    }), hide_index=True)
    st.write("The model beats the baseline most clearly on **typical** customers. A few very large customers account for about "
             "95% of the squared error, so plain R-squared is low (about 0.05) and should not be read as the whole story.")

    st.markdown("### Limits to keep in mind")
    st.markdown("""
- One retailer, about 13 months, about 3,370 customers: results may not carry over to other businesses.
- 'Churn' here means *no purchase in 90 days*, which is noisy for shops where people buy occasionally.
- The last 90 days of the data include the Christmas peak, so the future window is unusually busy.
- This is a portfolio demo, not a tool for real business decisions.
    """)