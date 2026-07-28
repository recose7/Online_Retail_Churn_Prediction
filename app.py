import streamlit as st
import numpy as np
import pandas as pd
import joblib


# ---------------------------------------------------------------------------
# Must match the class used when the regression pipeline was exported in the
# notebook (joblib needs this exact class name/definition available to
# unpickle the model, since it was defined in __main__ there too).
# ---------------------------------------------------------------------------
class LogTargetRegressor:
    """
    Wraps a pipeline trained on log1p(Future_LTV) so .predict() returns
    real currency values directly (expm1 applied internally).
    """
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, X):
        pred_log = self.pipeline.predict(X)
        pred = np.expm1(pred_log)
        return np.clip(pred, 0, None)


st.set_page_config(page_title="Customer Churn & LTV Predictor", page_icon="📊", layout="centered")


@st.cache_resource
def load_models():
    churn_model = joblib.load("best_churn_pipeline.joblib")
    ltv_model = joblib.load("best_ltv_pipeline.joblib")
    return churn_model, ltv_model


st.title("📊 Customer Churn & Lifetime Value Predictor")
st.caption("Move the sliders to describe a customer's past purchase behavior. "
           "Predictions update live as you adjust them.")

try:
    churn_model, ltv_model = load_models()
except FileNotFoundError:
    st.error(
        "Couldn't find `best_churn_pipeline.joblib` and/or `best_ltv_pipeline.joblib`. "
        "Place both files in the same folder as this app before running."
    )
    st.stop()

st.divider()

# ---------------------------------------------------------------------------
# Manual input via sliders (matches the 3 features the v2 models were
# trained on: Recency, Frequency, Monetary -- CancelledOrders was dropped)
# ---------------------------------------------------------------------------
st.subheader("Customer Profile")

recency = st.slider(
    "Recency — days since last purchase",
    min_value=0, max_value=365, value=30, step=1,
    help="Lower = purchased more recently"
)

frequency = st.slider(
    "Frequency — number of past orders",
    min_value=1, max_value=100, value=5, step=1,
    help="Total number of unique orders placed historically"
)

monetary = st.slider(
    "Monetary — total historical spend",
    min_value=0, max_value=50000, value=1000, step=50,
    help="Total amount spent across all past orders"
)

input_df = pd.DataFrame({
    "Recency": [recency],
    "Frequency": [frequency],
    "Monetary": [monetary],
})

st.divider()

# ---------------------------------------------------------------------------
# Predictions -- churn risk and predicted LTV shown side by side
# ---------------------------------------------------------------------------
churn_proba = churn_model.predict_proba(input_df)[0, 1]
predicted_ltv = ltv_model.predict(input_df)[0]

if churn_proba >= 0.66:
    risk_label, risk_color = "High Risk", "🔴"
elif churn_proba >= 0.33:
    risk_label, risk_color = "Medium Risk", "🟠"
else:
    risk_label, risk_color = "Low Risk", "🟢"

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Churn Risk",
        value=f"{churn_proba * 100:.1f}%",
        delta=f"{risk_color} {risk_label}",
        delta_color="off",
    )
    st.progress(min(max(churn_proba, 0.0), 1.0))

with col2:
    st.metric(
        label="Predicted Future LTV (next 90 days)",
        value=f"₹{predicted_ltv:,.2f}",
    )

st.divider()
with st.expander("Raw model input"):
    st.dataframe(input_df, use_container_width=True)