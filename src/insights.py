"""Dynamic KPIs, churn insights, and business recommendations calculated from the data."""

import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    """Compute summary KPIs for the currently filtered dataset."""
    total = int(len(df))
    if total == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "retained_customers": 0,
            "churn_rate_pct": 0.0,
            "avg_monthly_charges": 0.0,
            "avg_tenure": 0.0,
        }

    churned = int(df["ChurnFlag"].sum())
    retained = total - churned
    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": retained,
        "churn_rate_pct": round(churned / total * 100, 1),
        "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "avg_tenure": round(float(df["tenure"].mean()), 1),
    }


def _segment_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return customer count, churned count, and churn rate (%) grouped by col."""
    grouped = (
        df.groupby(col, observed=False)["ChurnFlag"]
        .agg(customers="count", churned="sum", churn_rate="mean")
        .reset_index()
    )
    grouped["churn_rate_pct"] = grouped["churn_rate"] * 100
    grouped = grouped[grouped["customers"] > 0].sort_values("churn_rate_pct", ascending=False)
    return grouped


def compute_dynamic_insights(df: pd.DataFrame) -> list[dict]:
    """Generate key data-backed churn insights directly from the active dataframe."""
    if len(df) == 0:
        return []

    overall_rate = float(df["ChurnFlag"].mean() * 100)
    insights: list[dict] = []

    # 1. Contract type
    contract_stats = _segment_stats(df, "Contract")
    if len(contract_stats) >= 2:
        top = contract_stats.iloc[0]
        bottom = contract_stats.iloc[-1]
        insights.append(
            {
                "category": "Contract Structure",
                "headline": f"{top['Contract']} contracts show the highest churn at {top['churn_rate_pct']:.1f}%",
                "detail": (
                    f"{int(top['churned']):,} of {int(top['customers']):,} {top['Contract'].lower()} customers "
                    f"churned, compared to {bottom['churn_rate_pct']:.1f}% for {bottom['Contract'].lower()} "
                    f"customers ({int(bottom['churned']):,} of {int(bottom['customers']):,})."
                ),
            }
        )
    elif len(contract_stats) == 1:
        top = contract_stats.iloc[0]
        insights.append(
            {
                "category": "Contract Structure",
                "headline": f"Filtered selection ({top['Contract']}): {top['churn_rate_pct']:.1f}% churn rate",
                "detail": (
                    f"{int(top['churned']):,} of {int(top['customers']):,} customers in this contract type churned."
                ),
            }
        )

    # 2. Tenure pattern
    tenure_stats = _segment_stats(df, "TenureGroup")
    if len(tenure_stats) >= 2:
        top_t = tenure_stats.iloc[0]
        bot_t = tenure_stats.iloc[-1]
        insights.append(
            {
                "category": "Customer Tenure",
                "headline": f"Highest churn occurs in the {top_t['TenureGroup']} tenure band ({top_t['churn_rate_pct']:.1f}%)",
                "detail": (
                    f"Average tenure of churned customers is "
                    f"{df.loc[df['ChurnFlag'] == 1, 'tenure'].mean():.1f} months versus "
                    f"{df.loc[df['ChurnFlag'] == 0, 'tenure'].mean():.1f} months for retained customers. "
                    f"The {bot_t['TenureGroup']} group churns at {bot_t['churn_rate_pct']:.1f}%."
                ),
            }
        )

    # 3. Payment method
    pay_stats = _segment_stats(df, "PaymentMethod")
    if len(pay_stats) >= 2:
        top_p = pay_stats.iloc[0]
        bot_p = pay_stats.iloc[-1]
        insights.append(
            {
                "category": "Payment Method",
                "headline": f"{top_p['PaymentMethod']} has the highest churn rate ({top_p['churn_rate_pct']:.1f}%)",
                "detail": (
                    f"That is {top_p['churn_rate_pct'] - bot_p['churn_rate_pct']:.1f} percentage points higher "
                    f"than {bot_p['PaymentMethod']} ({bot_p['churn_rate_pct']:.1f}%)."
                ),
            }
        )

    # 4. Internet service
    net_stats = _segment_stats(df, "InternetService")
    if len(net_stats) >= 2:
        top_n = net_stats.iloc[0]
        bot_n = net_stats.iloc[-1]
        insights.append(
            {
                "category": "Internet Service",
                "headline": f"{top_n['InternetService']} customers churn at {top_n['churn_rate_pct']:.1f}%",
                "detail": (
                    f"Compared to {bot_n['churn_rate_pct']:.1f}% for {bot_n['InternetService']} customers "
                    f"({int(top_n['customers']):,} vs {int(bot_n['customers']):,} customers in segment)."
                ),
            }
        )

    # 5. Monthly charges
    if df["ChurnFlag"].nunique() == 2:
        churned_avg = float(df.loc[df["ChurnFlag"] == 1, "MonthlyCharges"].mean())
        retained_avg = float(df.loc[df["ChurnFlag"] == 0, "MonthlyCharges"].mean())
        diff = churned_avg - retained_avg
        direction = "higher" if diff >= 0 else "lower"
        insights.append(
            {
                "category": "Monthly Billing",
                "headline": f"Churned customers pay ${abs(diff):.2f} {direction} per month on average",
                "detail": (
                    f"Mean monthly charges are ${churned_avg:.2f} for churned customers vs "
                    f"${retained_avg:.2f} for retained customers (overall churn rate: {overall_rate:.1f}%)."
                ),
            }
        )

    # 6. Senior citizen comparison
    senior_stats = _segment_stats(df, "SeniorCitizenLabel")
    if len(senior_stats) == 2:
        s_row = senior_stats[senior_stats["SeniorCitizenLabel"] == "Senior Citizen"].iloc[0]
        n_row = senior_stats[senior_stats["SeniorCitizenLabel"] == "Non-Senior"].iloc[0]
        insights.append(
            {
                "category": "Customer Age Group",
                "headline": f"Senior citizens churn at {s_row['churn_rate_pct']:.1f}% vs {n_row['churn_rate_pct']:.1f}% for non-seniors",
                "detail": (
                    f"Senior citizens make up {s_row['customers'] / len(df) * 100:.1f}% of the selected base "
                    f"({int(s_row['customers']):,} customers), with {int(s_row['churned']):,} churned accounts."
                ),
            }
        )

    return insights


def build_recommendations(df: pd.DataFrame) -> list[dict]:
    """
    Create practical retention recommendations that clearly separate
    data-backed observations from suggested business actions.
    """
    if len(df) == 0:
        return []

    recs: list[dict] = []

    # 1. Month-to-month contracts
    mtm = df[df["Contract"] == "Month-to-month"]
    two_yr = df[df["Contract"] == "Two year"]
    if len(mtm) > 0:
        mtm_rate = mtm["ChurnFlag"].mean() * 100
        comparison = (
            f" versus {two_yr['ChurnFlag'].mean() * 100:.1f}% on two-year contracts"
            if len(two_yr) > 0
            else ""
        )
        recs.append(
            {
                "priority": "High",
                "area": "Contract Retention",
                "observation": (
                    f"Month-to-month customers represent {len(mtm)/len(df)*100:.1f}% of the customer base "
                    f"and churn at {mtm_rate:.1f}%{comparison} ({int(mtm['ChurnFlag'].sum()):,} churned)."
                ),
                "action": (
                    "Offer targeted annual-plan incentives (e.g., modest monthly discount or waived "
                    "add-on fee for 3 months) to month-to-month customers with high predicted risk "
                    "before their next billing cycle."
                ),
            }
        )

    # 2. Early-tenure onboarding
    early = df[df["tenure"] <= 12]
    late = df[df["tenure"] > 48]
    if len(early) > 0:
        early_rate = early["ChurnFlag"].mean() * 100
        comparison = (
            f", compared with {late['ChurnFlag'].mean() * 100:.1f}% for customers over 48 months"
            if len(late) > 0
            else ""
        )
        recs.append(
            {
                "priority": "High",
                "area": "New Customer Onboarding",
                "observation": (
                    f"Customers in their first 12 months churn at {early_rate:.1f}%{comparison} "
                    f"({int(early['ChurnFlag'].sum()):,} of {len(early):,} accounts)."
                ),
                "action": (
                    "Introduce structured check-ins during months 1, 3, and 6—verify service quality, "
                    "resolve setup issues quickly, and highlight included support benefits."
                ),
            }
        )

    # 3. Payment experience
    echeck = df[df["PaymentMethod"] == "Electronic check"]
    if len(echeck) > 0:
        ec_rate = echeck["ChurnFlag"].mean() * 100
        auto_df = df[df["PaymentMethod"].str.contains("automatic", case=False, na=False)]
        comparison = (
            f", compared with {auto_df['ChurnFlag'].mean() * 100:.1f}% for automatic payment methods"
            if len(auto_df) > 0
            else ""
        )
        recs.append(
            {
                "priority": "Medium",
                "area": "Billing & Payment Experience",
                "observation": (
                    f"Electronic check users have a {ec_rate:.1f}% churn rate{comparison} "
                    f"({int(echeck['ChurnFlag'].sum()):,} of {len(echeck):,} accounts)."
                ),
                "action": (
                    "Review friction in the electronic check billing flow and encourage migration "
                    "to automatic bank transfer or credit card payments with a simple one-time prompt "
                    "or small billing credit."
                ),
            }
        )

    # 4. Fiber optic pricing & support
    fiber = df[df["InternetService"] == "Fiber optic"]
    if len(fiber) > 0:
        fb_rate = fiber["ChurnFlag"].mean() * 100
        fb_charge = fiber["MonthlyCharges"].mean()
        recs.append(
            {
                "priority": "Medium",
                "area": "Service Value & Pricing",
                "observation": (
                    f"Fiber optic customers pay an average of ${fb_charge:.2f}/month and churn at "
                    f"{fb_rate:.1f}% ({int(fiber['ChurnFlag'].sum()):,} of {len(fiber):,} accounts)."
                ),
                "action": (
                    "Audit fiber optic service reliability and pricing competitiveness. Consider "
                    "bundling Tech Support or Online Security into mid/high-tier fiber plans to "
                    "improve perceived value."
                ),
            }
        )

    # 5. Long-term customer loyalty
    if len(late) > 0:
        recs.append(
            {
                "priority": "Low",
                "area": "Loyalty Protection",
                "observation": (
                    f"Long-tenure customers (49+ months) make up {len(late)/len(df)*100:.1f}% of the base "
                    f"and retain at {(1 - late['ChurnFlag'].mean())*100:.1f}%."
                ),
                "action": (
                    "Protect high-value long-term accounts from surprise price increases, offer "
                    "annual plan reviews, and track any sudden drop in satisfaction or support escalations."
                ),
            }
        )

    return recs
