"""Customer Churn Analysis & Prediction Dashboard (Streamlit)."""

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.data_processing import (
    apply_sidebar_filters,
    clean_telco_data,
    load_raw_data,
)
from src.insights import (
    build_recommendations,
    compute_dynamic_insights,
    compute_kpis,
)
from src.charts import (
    plot_churn_distribution,
    plot_churn_rate_bar,
    plot_confusion_matrix,
    plot_contract_tenure_summary,
    plot_monthly_charges_distribution,
    plot_monthly_charges_interactive,
    plot_roc_curves,
    plot_tenure_distribution,
)
from src.model_utils import load_model_artifacts, predict_customer

# -----------------------------------------------------------------------------
# Page setup & minimal business CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Analysis & Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        h1 {
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            color: #1B365D !important;
            margin-bottom: 0.2rem !important;
        }
        h2 {
            font-size: 1.2rem !important;
            font-weight: 600 !important;
            color: #1B365D !important;
            margin-top: 0.8rem !important;
        }
        h3 {
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            color: #243447 !important;
        }
        .subtitle {
            color: #52606D;
            font-size: 0.94rem;
            margin-bottom: 1rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1B365D;
            border-radius: 6px;
            padding: 0.78rem 0.75rem;
            margin-bottom: 0.6rem;
            height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .kpi-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: #627D98;
            font-weight: 700;
            margin-bottom: 0.25rem;
            line-height: 1.2;
        }
        .kpi-value {
            font-size: 1.24rem;
            font-weight: 700;
            color: #1F2D3D;
            line-height: 1.2;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 0.69rem;
            color: #7B8794;
            margin-top: 0.2rem;
            line-height: 1.2;
        }
        .insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #4A779D;
            border-radius: 4px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.75rem;
        }
        .insight-cat {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #4A779D;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .insight-head {
            font-size: 0.98rem;
            font-weight: 600;
            color: #1F2D3D;
            margin-bottom: 0.2rem;
        }
        .insight-detail {
            font-size: 0.88rem;
            color: #52606D;
            margin: 0;
        }
        .rec-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 3px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-right: 0.5rem;
        }
        .badge-high { background: #F5E6E6; color: #8A2C2C; }
        .badge-medium { background: #EBF1F6; color: #1B365D; }
        .badge-low { background: #EEF2F5; color: #52606D; }
        .pred-box {
            background: #FFFFFF;
            border: 1px solid #D9E2EC;
            border-radius: 6px;
            padding: 1.1rem 1.25rem;
            margin-top: 0.5rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #D9E2EC;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.9rem;
            font-weight: 600;
            color: #52606D;
            padding: 0.45rem 0.95rem;
        }
        .stTabs [aria-selected="true"] {
            color: #1B365D !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Cached data & model loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_clean_dataset() -> tuple[pd.DataFrame, dict]:
    raw_df = load_raw_data()
    return clean_telco_data(raw_df)


@st.cache_resource(show_spinner=False)
def get_model_and_metrics():
    return load_model_artifacts()


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(filtered_df: pd.DataFrame, cleaning_summary: dict) -> None:
    kpis = compute_kpis(filtered_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}")
    with c2:
        render_kpi_card("Churn Rate", f"{kpis['churn_rate_pct']:.1f}%")
    with c3:
        render_kpi_card("Churned", f"{kpis['churned_customers']:,}")
    with c4:
        render_kpi_card("Retained", f"{kpis['retained_customers']:,}")
    with c5:
        render_kpi_card(
            "Avg Monthly Charge",
            f"${kpis['avg_monthly_charges']:.2f}",
            f"Tenure avg: {kpis['avg_tenure']:.1f}m",
        )

    st.markdown("")
    left, right = st.columns([1.0, 1.35])
    with left:
        fig = plot_churn_distribution(filtered_df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with right:
        fig_plotly = plot_contract_tenure_summary(filtered_df)
        st.plotly_chart(fig_plotly, width="stretch")

    with st.expander("Dataset & Preprocessing Summary"):
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Raw Rows Loaded", f"{cleaning_summary['initial_rows']:,}")
        sc2.metric("Rows After Cleaning", f"{cleaning_summary['final_rows']:,}")
        sc3.metric("Duplicates Removed", f"{cleaning_summary['exact_duplicates_removed'] + cleaning_summary['customer_id_duplicates_removed']}")
        sc4.metric("Missing TotalCharges Fixed", f"{cleaning_summary['missing_total_charges_found']}")
        st.caption(
            "Blank values in TotalCharges belonged exclusively to new customers with tenure = 0 "
            "and were imputed with 0.0. Redundant service labels ('No internet service' / "
            "'No phone service') are collapsed to 'No' during model encoding."
        )


def render_customer_analysis(filtered_df: pd.DataFrame) -> None:
    st.markdown("### Churn Rate by Key Customer Segments")

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig = plot_churn_rate_bar(filtered_df, "Contract", "Churn Rate by Contract Type")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with r1c2:
        fig = plot_churn_rate_bar(
            filtered_df, "PaymentMethod", "Churn Rate by Payment Method", horizontal=True
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig = plot_churn_rate_bar(filtered_df, "InternetService", "Churn Rate by Internet Service")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with r2c2:
        fig = plot_churn_rate_bar(
            filtered_df, "SeniorCitizenLabel", "Senior Citizen vs Non-Senior Churn Rate"
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown("### Tenure & Monthly Charges")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fig = plot_tenure_distribution(filtered_df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with r3c2:
        fig = plot_monthly_charges_distribution(filtered_df)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    fig_hist = plot_monthly_charges_interactive(filtered_df)
    st.plotly_chart(fig_hist, width="stretch")


def render_churn_insights(filtered_df: pd.DataFrame) -> None:
    st.markdown("### Key Patterns Calculated from the Active Selection")
    st.caption(
        "All observations below are computed directly from the currently filtered dataset. "
        "Adjust the sidebar filters to inspect specific customer segments."
    )

    insights = compute_dynamic_insights(filtered_df)
    if not insights:
        st.info("Not enough data in the current filter selection to generate insights.")
        return

    col1, col2 = st.columns(2)
    for idx, item in enumerate(insights):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-cat">{item['category']}</div>
                    <div class="insight-head">{item['headline']}</div>
                    <p class="insight-detail">{item['detail']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Segment Breakdown Table")
    dim = st.selectbox(
        "Group churn summary by:",
        options=["Contract", "InternetService", "PaymentMethod", "TenureGroup", "MonthlyChargeBand", "SeniorCitizenLabel"],
        index=0,
    )
    summary_tbl = (
        filtered_df.groupby(dim, observed=False)["ChurnFlag"]
        .agg(Customers="count", Churned="sum", Churn_Rate="mean")
        .reset_index()
    )
    summary_tbl["Retained"] = summary_tbl["Customers"] - summary_tbl["Churned"]
    summary_tbl["Churn Rate (%)"] = (summary_tbl["Churn_Rate"] * 100).round(1)
    summary_tbl = summary_tbl.drop(columns=["Churn_Rate"])
    summary_tbl = summary_tbl[summary_tbl["Customers"] > 0].sort_values("Churn Rate (%)", ascending=False)
    st.dataframe(summary_tbl, hide_index=True, width="stretch")


def render_prediction_tab(full_df: pd.DataFrame) -> None:
    try:
        pipeline, metrics = get_model_and_metrics()
    except FileNotFoundError as err:
        st.error(str(err))
        st.code("python train_model.py", language="bash")
        return

    st.markdown("### Model Performance Comparison (Hold-out Test Set)")
    st.caption(
        f"Evaluated on a stratified 20% test split ({metrics['test_size']:,} customers). "
        f"Selected model: **{metrics['best_model']}**. {metrics['selection_rationale']}"
    )

    if metrics.get("backend") and metrics["backend"] != "scikit-learn":
        st.info(
            f"Model artifacts were trained using the `{metrics['backend']}` backend "
            "because scikit-learn binary extensions were blocked by Windows Application Control "
            "in this environment. Run `python train_model.py` in an environment where scikit-learn "
            "loads normally to use the scikit-learn backend directly."
        )

    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name,
                "Accuracy": f"{m['accuracy']:.3f}",
                "Precision": f"{m['precision']:.3f}",
                "Recall": f"{m['recall']:.3f}",
                "F1-Score": f"{m['f1_score']:.3f}",
                "ROC-AUC": f"{m['roc_auc']:.3f}",
                "Selected": "Yes" if name == metrics["best_model"] else "",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    ev_left, ev_right = st.columns([1.0, 1.35])
    with ev_left:
        best_cm = metrics["models"][metrics["best_model"]]["confusion_matrix"]
        fig_cm = plot_confusion_matrix(best_cm, title=f"Confusion Matrix — {metrics['best_model']}")
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)
        tn, fp = best_cm[0]
        fn, tp = best_cm[1]
        st.caption(
            f"Missed churners (False Negatives): **{fn}** | Correctly flagged churners (True Positives): **{tp}**. "
            "In churn retention, lowering false negatives is critical because missing an at-risk customer "
            "carries higher revenue loss than offering a retention incentive to a loyal customer."
        )
    with ev_right:
        fig_roc = plot_roc_curves(metrics["roc_curves"])
        st.plotly_chart(fig_roc, width="stretch")

    with st.expander("Decision Threshold Tradeoff & Top Model Features"):
        t_col, f_col = st.columns(2)
        with t_col:
            st.markdown("**Threshold vs Precision / Recall**")
            thr_df = pd.DataFrame(metrics["threshold_analysis"])
            st.dataframe(thr_df, hide_index=True, width="stretch")
        with f_col:
            st.markdown(f"**Top Influential Features ({metrics['best_model']})**")
            feat_df = pd.DataFrame(metrics["top_features"])
            st.dataframe(feat_df, hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown("### Predict Churn for an Individual Customer")
    st.caption(
        "Enter customer details below to estimate churn probability using the saved model "
        f"(`models/churn_model.joblib`)."
    )

    with st.form("prediction_form"):
        f1, f2, f3 = st.columns(3)

        with f1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=8)
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=15.0, max_value=130.0, value=78.5, step=0.5
            )
            default_total = round(tenure * monthly_charges, 2)
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(default_total), step=10.0
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with f2:
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

        with f3:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            gender = st.selectbox("Gender", ["Female", "Male"])

        threshold = st.slider(
            "Classification threshold (lower = higher recall)",
            min_value=0.30,
            max_value=0.70,
            value=0.50,
            step=0.05,
        )
        submitted = st.form_submit_button("Predict Customer Churn", type="primary")

    if submitted:
        customer_payload = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        result = predict_customer(pipeline, customer_payload, full_df, threshold=threshold)
        prob_pct = result["probability"] * 100

        with st.container(border=True):
            res1, res2, res3 = st.columns(3)
            with res1:
                render_kpi_card("Churn Probability", f"{prob_pct:.1f}%", f"Threshold: {threshold:.2f}")
            with res2:
                render_kpi_card("Predicted Class", result["predicted_label"])
            with res3:
                render_kpi_card("Risk Tier", result["risk_level"])

            st.progress(min(max(result["probability"], 0.0), 1.0))

            st.markdown("**Explanation (Compared with Historical Customer Segments):**")
            for exp in result["explanations"]:
                tag = (
                    "Higher risk"
                    if exp["direction"] == "increases risk"
                    else ("Lower risk" if exp["direction"] == "lowers risk" else "Near average")
                )
                st.markdown(f"- **{exp['factor']}** ({tag}): {exp['note']}")


def render_recommendations(filtered_df: pd.DataFrame) -> None:
    st.markdown("### Retention Recommendations")
    st.caption(
        "Each recommendation separates the **data-backed observation** (calculated from the "
        "active dataset selection) from the **suggested business action**."
    )

    recs = build_recommendations(filtered_df)
    if not recs:
        st.info("No rows match the current filter selection.")
        return

    for rec in recs:
        priority = rec["priority"].lower()
        badge_cls = f"badge badge-{priority}"
        st.markdown(
            f"""
            <div class="rec-card">
                <div style="margin-bottom: 0.45rem;">
                    <span class="{badge_cls}">{rec['priority']} Priority</span>
                    <strong style="color:#1B365D; font-size:0.98rem;">{rec['area']}</strong>
                </div>
                <p style="margin:0.25rem 0; font-size:0.9rem; color:#1F2D3D;">
                    <strong>Observation (from data):</strong> {rec['observation']}
                </p>
                <p style="margin:0.25rem 0 0 0; font-size:0.9rem; color:#52606D;">
                    <strong>Suggested action:</strong> {rec['action']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Main application
# -----------------------------------------------------------------------------
def main() -> None:
    try:
        full_df, cleaning_summary = get_clean_dataset()
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    # Sidebar filters
    st.sidebar.markdown("## Filters")
    st.sidebar.caption("Selections update Overview, Analysis, Insights, and Recommendations.")

    all_contracts = sorted(full_df["Contract"].unique().tolist())
    all_internet = sorted(full_df["InternetService"].unique().tolist())
    all_payments = sorted(full_df["PaymentMethod"].unique().tolist())
    min_tenure, max_tenure = int(full_df["tenure"].min()), int(full_df["tenure"].max())

    selected_contracts = st.sidebar.multiselect(
        "Contract Type", options=all_contracts, default=all_contracts
    )
    selected_internet = st.sidebar.multiselect(
        "Internet Service", options=all_internet, default=all_internet
    )
    selected_payments = st.sidebar.multiselect(
        "Payment Method", options=all_payments, default=all_payments
    )
    selected_tenure = st.sidebar.slider(
        "Tenure Range (months)",
        min_value=min_tenure,
        max_value=max_tenure,
        value=(min_tenure, max_tenure),
    )

    filtered_df = apply_sidebar_filters(
        full_df,
        contracts=selected_contracts,
        internet_services=selected_internet,
        payment_methods=selected_payments,
        tenure_range=selected_tenure,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Showing:** {len(filtered_df):,} of {len(full_df):,} customers"
    )
    st.sidebar.caption("Source: IBM Telco Customer Churn Dataset")

    # Header
    st.title("Customer Churn Analysis & Prediction")
    st.markdown(
        '<div class="subtitle">'
        "Portfolio analysis of customer attrition patterns, churn drivers, and predictive retention modeling "
        "(Telco Customer Churn dataset)."
        "</div>",
        unsafe_allow_html=True,
    )

    if len(filtered_df) == 0:
        st.warning(
            "No customers match the selected filters. Adjust one or more sidebar filters to view results."
        )
        return

    tab_overview, tab_analysis, tab_insights, tab_prediction, tab_recs = st.tabs(
        [
            "Overview",
            "Customer Analysis",
            "Churn Insights",
            "Prediction",
            "Business Recommendations",
        ]
    )

    with tab_overview:
        render_overview(filtered_df, cleaning_summary)
    with tab_analysis:
        render_customer_analysis(filtered_df)
    with tab_insights:
        render_churn_insights(filtered_df)
    with tab_prediction:
        render_prediction_tab(full_df)
    with tab_recs:
        render_recommendations(filtered_df)


if __name__ == "__main__":
    main()
