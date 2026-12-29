# Customer Churn Analysis & Prediction Dashboard

An interactive Streamlit dashboard for analyzing customer attrition, identifying high-risk segments, predicting individual customer churn probability, and presenting data-backed retention recommendations using the standard IBM Telco Customer Churn dataset.

## Project Objective

Businesses lose significant recurring revenue when customers cancel their subscriptions. This project answers five practical questions:

1. Why are customers leaving?
2. Which customers are likely to churn?
3. What factors most strongly influence churn?
4. Which customer segments experience the highest attrition?
5. What concrete actions can a business take to improve retention?

## Dataset

- **Source:** IBM Telco Customer Churn sample dataset  
  `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Local path:** `data/Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 21 columns (0 duplicate rows)
- **Target variable:** `Churn` (`Yes` = 1,869 customers / 26.5%, `No` = 5,174 customers / 73.5%)

### Data Cleaning & Preprocessing Decisions

Implemented in `src/data_processing.py`:

- Stripped leading and trailing whitespace across all text columns.
- Checked for exact duplicates and duplicate `customerID` values (none found).
- Converted `TotalCharges` from text to numeric. Found **11 blank values**, all belonging to brand-new customers with `tenure = 0` who had not completed a billing cycle; these were imputed with `0.0`.
- Enforced numeric types on `tenure` (int), `SeniorCitizen` (int), `MonthlyCharges` (float), and `TotalCharges` (float).
- Created readable analysis bands: `TenureGroup` (`0-12 mo`, `13-24 mo`, `25-48 mo`, `49-72 mo`) and `MonthlyChargeBand` (`Under $35`, `$35-$65`, `$65-$90`, `Over $90`).
- During model preparation, collapsed redundant service labels (`No internet service` and `No phone service`) into `No` to keep one-hot encoding compact and avoid duplicate signal.

## Key Findings (Full Dataset)

- **Contract type:** Month-to-month customers churn at **42.7%** (1,655 of 3,875), compared to **2.8%** for two-year contracts (48 of 1,695).
- **Tenure:** Customers in their first 12 months churn at **47.4%**, versus **9.5%** for customers with 49–72 months of tenure. Average tenure is **18.0 months** for churned customers vs **37.6 months** for retained customers.
- **Payment method:** Electronic check users churn at **45.3%**, which is 30.0 percentage points higher than automatic credit card users (**15.2%**).
- **Internet service:** Fiber optic customers churn at **41.9%**, compared to **7.4%** for customers without internet service.
- **Monthly charges:** Churned customers pay **$74.44/month** on average, which is **$13.18 higher** than retained customers (**$61.27/month**).
- **Age group:** Senior citizens (16.2% of the base) churn at **41.7%**, compared to **23.6%** for non-seniors.

## Machine Learning Workflow & Results

Implemented in `train_model.py` and `src/model_utils.py`:

- **Split:** Stratified 80% train (5,634 rows) / 20% hold-out test (1,409 rows), `random_state=42`.
- **Preprocessing:** Numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) standardized; categorical features one-hot encoded inside the training pipeline to avoid data leakage.
- **Models compared (at threshold = 0.50):**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(selected)* | 0.7374 | 0.5033 | **0.8182** | 0.6232 | 0.8418 |
| Random Forest | 0.7495 | 0.5187 | 0.7807 | 0.6233 | 0.8480 |
| Gradient Boosting | 0.7921 | 0.6800 | 0.4091 | 0.5109 | 0.8380 |

- **Model selection rationale:** In customer retention, missing a churning customer (false negative) usually costs far more than reaching out to a loyal customer (false positive). Logistic Regression (class-weighted) was selected for its strong balance of **ROC-AUC (0.8418)**, **Recall (81.8%)**, and interpretability.
- **Persistence:** Saved with `joblib` to `models/churn_model.joblib`, with evaluation metrics, ROC curve points, confusion matrices, and threshold analysis stored in `models/model_metrics.json`.

> **Environment note:** `train_model.py` uses `scikit-learn` as its primary backend. On Windows environments where Application Control blocks newly installed `scikit-learn` binary extensions on Python 3.15, it falls back cleanly to equivalent `numpy`/`scipy` estimators in `src/fallback_ml.py`. The active backend used to generate artifacts is recorded in `models/model_metrics.json`.

## Project Structure

```text
customer-churn-analysis-dashboard/
├── app.py                        # Streamlit dashboard application
├── train_model.py                # Model training, evaluation & comparison script
├── requirements.txt              # Python dependencies
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml               # Clean navy & light grey Streamlit theme
├── data/
│   └── Telco-Customer-Churn.csv  # IBM Telco Customer Churn dataset
├── models/
│   ├── churn_model.joblib        # Saved trained model pipeline
│   └── model_metrics.json        # Test metrics, ROC curves & feature importance
├── src/
│   ├── __init__.py
│   ├── data_processing.py        # Loading, cleaning, feature prep & filters
│   ├── insights.py               # Dynamic KPIs, insights & recommendations
│   ├── charts.py                 # Matplotlib/Seaborn & Plotly charts
│   ├── model_utils.py            # Pipeline builder, loading & prediction explanations
│   └── fallback_ml.py            # NumPy/SciPy fallback when sklearn DLLs are blocked
└── screenshots/                  # Dashboard & chart preview images
```

## Dashboard Sections

1. **Overview:** Total customers, churn rate, churned/retained counts, average monthly charge, churn distribution chart, interactive contract × tenure breakdown, and data preprocessing summary.
2. **Customer Analysis:** Churn rate by contract type, payment method, internet service, and senior citizen status, plus tenure and monthly charge distributions (with interactive Plotly histogram).
3. **Churn Insights:** Dynamically calculated patterns from the active sidebar filter selection and a customizable segment breakdown table.
4. **Prediction:** Model comparison table, confusion matrix, interactive ROC curves, threshold tradeoff table, top features, and an interactive form to score an individual customer with probability, risk tier, and historical segment comparisons.
5. **Business Recommendations:** Prioritized retention recommendations separating data-backed observations from suggested business actions.

Sidebar filters (`Contract Type`, `Internet Service`, `Payment Method`, and `Tenure Range`) dynamically update all relevant charts, metrics, insights, and recommendations.

## How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/customer-churn-analysis-dashboard.git
   cd customer-churn-analysis-dashboard
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Train the model (optional — pre-trained artifacts are included)**
   ```bash
   python train_model.py
   ```

4. **Launch the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```

The dashboard will open in your browser at `http://localhost:8501`.

## Screenshots

![Dashboard Overview](screenshots/dashboard_overview.png)

| Churn Distribution | Churn by Contract Type |
| :---: | :---: |
| ![Churn Distribution](screenshots/overview_churn_distribution.png) | ![Contract Type](screenshots/analysis_contract_type.png) |

| Churn by Payment Method | Confusion Matrix |
| :---: | :---: |
| ![Payment Method](screenshots/analysis_payment_method.png) | ![Confusion Matrix](screenshots/model_confusion_matrix.png) |

## Limitations

- **Snapshot data:** The Telco dataset reflects a single historical snapshot without timestamps, seasonality, customer support ticket text, or outage logs.
- **No customer lifetime value (CLV) weighting:** Model evaluation prioritizes recall and ROC-AUC rather than dollar-weighted churn cost.
- **Correlation vs causation:** Feature explanations compare customer attributes against historical segment churn rates; they indicate association rather than proven causal impact.
- **Class imbalance tradeoff:** Using balanced class weights improves churn recall (81.8%) at the cost of lower precision (50.3%). Teams should tune the prediction threshold in the dashboard based on retention campaign capacity and budget.
