"""Data loading, cleaning, preprocessing, and filtering utilities."""

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"

# Features used by the machine learning models (raw customer attributes)
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Columns where "No internet service" / "No phone service" can be collapsed to "No"
_SERVICE_REDUNDANT_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]

CHARGE_BINS = [0, 35, 65, 90, 150]
CHARGE_LABELS = ["Under $35", "$35-$65", "$65-$90", "Over $90"]


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please download Telco-Customer-Churn.csv "
            "into the data/ folder (see README.md for instructions)."
        )
    return pd.read_csv(path)


def clean_telco_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean the Telco Customer Churn dataset and add helper columns for analysis.

    Preprocessing steps:
    1. Strip leading/trailing whitespace from string columns.
    2. Remove exact duplicate rows and duplicate customerID records if present.
    3. Convert TotalCharges to numeric. Blank entries occur when tenure == 0
       (new customers who have not completed their first billing cycle), so
       those are set to 0.0; any other missing values use the column median.
    4. Enforce numeric types on tenure, MonthlyCharges, TotalCharges, SeniorCitizen.
    5. Create binary target (ChurnFlag) and readable bands for tenure and charges.
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Standardize whitespace in object columns
    object_cols = df.select_dtypes(include="object").columns
    for col in object_cols:
        df[col] = df[col].astype(str).str.strip()

    # 2. Remove duplicates
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates()

    id_dups = 0
    if "customerID" in df.columns:
        id_dups = int(df.duplicated(subset=["customerID"]).sum())
        df = df.drop_duplicates(subset=["customerID"], keep="first")

    # 3. Convert TotalCharges to numeric and impute missing values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total_charges = int(df["TotalCharges"].isna().sum())

    tenure_numeric = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["tenure"] = tenure_numeric

    zero_tenure_missing = int((df["TotalCharges"].isna() & (df["tenure"] == 0)).sum())
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0

    remaining_missing = int(df["TotalCharges"].isna().sum())
    if remaining_missing > 0:
        median_charge = float(df["TotalCharges"].median())
        df["TotalCharges"] = df["TotalCharges"].fillna(median_charge)

    # 4. Enforce data types
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").astype(int)
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    # 5. Derived columns for readable reporting (not fed directly to the model)
    df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior Citizen"})
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
    )
    df["MonthlyChargeBand"] = pd.cut(
        df["MonthlyCharges"],
        bins=CHARGE_BINS,
        labels=CHARGE_LABELS,
        include_lowest=True,
    )

    summary = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "exact_duplicates_removed": exact_dups,
        "customer_id_duplicates_removed": id_dups,
        "missing_total_charges_found": missing_total_charges,
        "filled_zero_for_new_customers": zero_tenure_missing,
        "filled_median_other": remaining_missing,
        "churn_rate_pct": round(float(df["ChurnFlag"].mean() * 100), 2),
    }

    return df, summary


def prepare_features_for_model(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the feature matrix X and target vector y for modeling.

    Normalizes redundant service labels ('No internet service' -> 'No',
    'No phone service' -> 'No') so one-hot encoding stays compact and interpretable.
    """
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    # Keep SeniorCitizen as categorical string ('No'/'Yes') for clean one-hot encoding
    X["SeniorCitizen"] = X["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna("No")

    for col in _SERVICE_REDUNDANT_COLS:
        X[col] = X[col].replace({"No internet service": "No"})

    X["MultipleLines"] = X["MultipleLines"].replace({"No phone service": "No"})

    y = df["ChurnFlag"].astype(int).copy()
    return X, y


def apply_sidebar_filters(
    df: pd.DataFrame,
    contracts: list[str],
    internet_services: list[str],
    payment_methods: list[str],
    tenure_range: tuple[int, int],
) -> pd.DataFrame:
    """Filter the dataframe according to sidebar selections."""
    mask = (
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet_services)
        & df["PaymentMethod"].isin(payment_methods)
        & df["tenure"].between(tenure_range[0], tenure_range[1])
    )
    return df.loc[mask].copy()
