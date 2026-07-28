# Customer Churn & Lifetime Value (LTV) Predictor

Predicts **churn risk** and **90-day future spend (LTV)** for online retail customers, using RFM (Recency, Frequency, Monetary) features derived from transaction history. Includes a full model-comparison notebook (Optuna-tuned Logistic Regression / Random Forest / XGBoost / SVM / SVR / Ridge) and a Streamlit app for interactive predictions.

## 🔗 Live Demo / Screenshot

![Customer input sliders](/input.png)
![Churn & LTV prediction output](/output.png)

## 📁 Repository Structure

```
.
├── app.py                                        # Streamlit app
├── requirements.txt                               # Pinned dependencies
├── best_churn_pipeline.joblib                     # Exported churn classifier
├── best_ltv_pipeline.joblib                       # Exported LTV regressor (log-target wrapped)
├── Online_retail_dataset_project_v2_final.ipynb    # Full modeling notebook
├── Customer_Churn_LTV_Project_Report.md            # Project report (methodology + results)
├── output.png
├── input.png
└── README.md
```

## 🧠 What This Project Does

1. **Cleans** raw online retail transaction data and removes rows with missing customer IDs.
2. **Splits by time** (not randomly) — features come from a customer's past behavior, labels come from what actually happened in the following 90 days. This avoids leaking future information into the model.
3. **Engineers RFM features**: `Recency`, `Frequency`, `Monetary` (plus `CancelledOrders`, tested and later dropped — see report).
4. **Trains and tunes** multiple models per task using [Optuna](https://optuna.org/) for hyperparameter search:
   - **Classification** (will the customer churn?): Logistic Regression, Random Forest, XGBoost
   - **Regression** (how much will they spend next?): Random Forest, XGBoost — trained on `log1p(LTV)` to handle right-skewed spend, with predictions inverted back to real currency
5. **Compares all models** with ROC curves, confusion matrices, actual-vs-predicted plots, residual plots, and feature importance charts.
6. **Exports the champion** of each task via `joblib`, and serves both through a Streamlit app.

Full methodology, results tables, and design decisions (including why Ridge/SVM/SVR were dropped) are in [`Customer_Churn_LTV_Project_Report.md`](./Customer_Churn_LTV_Project_Report.md).

## 📊 Results Summary

| Task | Best Model | Key Metric |
|---|---|---|
| Churn Classification | Logistic Regression | ROC-AUC ≈ 0.716 |
| LTV Regression | XGBoost | R² ≈ 0.18 |

See the report for the full metric tables and a discussion of the accuracy/simplicity trade-off from dropping `CancelledOrders`.

## 🚀 Running the App Locally

**1. Clone the repo**
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

**2. Create and activate a virtual environment** (Python 3.11 recommended — some dependencies don't yet ship wheels for the very latest Python versions)
```bash
py -3.11 -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`. Move the Recency / Frequency / Monetary sliders to see live churn risk and predicted LTV for a hypothetical customer.

## 📦 Dataset

This project uses the [Online Retail Dataset on Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/online-retail-dataset) — transaction-level UK online retail data (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).

The raw CSV isn't included in this repo (see `.gitignore`) — download it from the link above and update the file path at the top of the notebook before running it.

## 🔬 Reproducing the Analysis

Open [`Online_retail_dataset_project_v2_final.ipynb`](./Online_retail_dataset_project_v2_final.ipynb) in Jupyter or Colab. You'll need the raw online retail transaction dataset (not included in this repo — see `.gitignore`); update the file path at the top of the notebook to point to your copy.

## 🛠️ Tech Stack

- **Modeling**: scikit-learn, XGBoost, Optuna
- **App**: Streamlit
- **Data**: pandas, numpy
- **Viz**: matplotlib, seaborn

## 📌 Known Limitations

- RFM feature set is minimal — regression R² has headroom to improve with richer features (order value trends, purchase cadence variance, product diversity).
- Dropping `CancelledOrders` simplified the pipeline but cost some regression accuracy (see report §6.3) — worth revisiting per-task feature sets.
