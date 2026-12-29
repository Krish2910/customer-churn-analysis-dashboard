"""Reusable chart builders using a clean navy and muted blue palette."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Restrained business palette
NAVY = "#1B365D"
MUTED_BLUE = "#4A779D"
SLATE_BLUE = "#7FA1BE"
RETAINED_GREY = "#C5D0DA"
CHURN_RED_MUTED = "#B04A4A"
TEXT_DARK = "#1F2D3D"
GRID_COLOR = "#E6EBF0"
BG_WHITE = "#FFFFFF"

sns.set_theme(style="white", rc={"axes.edgecolor": GRID_COLOR, "font.family": "sans-serif"})


def _style_ax(ax, xlabel="", ylabel="", title=""):
    ax.set_facecolor(BG_WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_DARK, labelsize=9)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_DARK, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_DARK, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT_DARK, labelpad=6)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def plot_churn_distribution(df: pd.DataFrame):
    """Bar chart showing retained vs churned customer counts and shares."""
    fig, ax = plt.subplots(figsize=(5.5, 4.0), facecolor=BG_WHITE)
    counts = df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    labels = ["Retained", "Churned"]
    values = [int(counts["No"]), int(counts["Yes"])]
    colors = [MUTED_BLUE, NAVY]

    bars = ax.bar(labels, values, color=colors, width=0.52)
    _style_ax(ax, ylabel="Number of Customers", title="Overall Churn Distribution")

    total = max(sum(values), 1)
    for bar, val in zip(bars, values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.02,
            f"{val:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=TEXT_DARK,
        )
    ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 10)
    fig.tight_layout()
    return fig


def plot_contract_tenure_summary(df: pd.DataFrame):
    """Interactive Plotly grouped bar chart of churn rate by Contract & TenureGroup."""
    grouped = (
        df.groupby(["Contract", "TenureGroup"], observed=False)["ChurnFlag"]
        .agg(count="count", rate="mean")
        .reset_index()
    )
    grouped = grouped[grouped["count"] > 0]
    grouped["churn_rate_pct"] = (grouped["rate"] * 100).round(1)

    fig = px.bar(
        grouped,
        x="Contract",
        y="churn_rate_pct",
        color="TenureGroup",
        barmode="group",
        color_discrete_sequence=[NAVY, MUTED_BLUE, SLATE_BLUE, RETAINED_GREY],
        labels={
            "churn_rate_pct": "Churn Rate (%)",
            "Contract": "Contract Type",
            "TenureGroup": "Tenure Band",
            "count": "Customers",
        },
        hover_data={"count": True, "churn_rate_pct": ":.1f"},
        title="Churn Rate (%) by Contract Type and Tenure",
    )
    fig.update_layout(
        plot_bgcolor=BG_WHITE,
        paper_bgcolor=BG_WHITE,
        font=dict(color=TEXT_DARK, size=12),
        title=dict(font=dict(size=14, color=TEXT_DARK), x=0.0, y=0.95),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title=dict(text="Tenure Band")),
        margin=dict(l=20, r=20, t=48, b=72),
        yaxis=dict(gridcolor=GRID_COLOR, zeroline=False),
        xaxis=dict(showgrid=False),
        height=355,
    )
    return fig


def plot_churn_rate_bar(df: pd.DataFrame, group_col: str, title: str, horizontal: bool = False):
    """Clean Seaborn/Matplotlib bar chart of churn rate (%) for any categorical column."""
    stats = (
        df.groupby(group_col, observed=False)["ChurnFlag"]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
    )
    stats = stats[stats["customers"] > 0].copy()
    stats["churn_rate_pct"] = stats["churn_rate"] * 100

    # Preserve categorical order if ordered; otherwise sort descending
    if not isinstance(df[group_col].dtype, pd.CategoricalDtype):
        stats = stats.sort_values("churn_rate_pct", ascending=horizontal)

    fig, ax = plt.subplots(figsize=(5.8, 3.6), facecolor=BG_WHITE)

    if horizontal:
        y_vals = stats[group_col].astype(str)
        bars = ax.barh(y_vals, stats["churn_rate_pct"], color=MUTED_BLUE, height=0.55)
        _style_ax(ax, xlabel="Churn Rate (%)", title=title)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        max_x = max(stats["churn_rate_pct"].max(), 5)
        ax.set_xlim(0, max_x * 1.24)
        for bar, rate, cnt in zip(bars, stats["churn_rate_pct"], stats["customers"]):
            ax.text(
                bar.get_width() + max_x * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{rate:.1f}% (n={cnt:,})",
                va="center",
                ha="left",
                fontsize=8.5,
                color=TEXT_DARK,
            )
    else:
        x_vals = stats[group_col].astype(str)
        bars = ax.bar(x_vals, stats["churn_rate_pct"], color=NAVY, width=0.52)
        _style_ax(ax, ylabel="Churn Rate (%)", title=title)
        max_y = max(stats["churn_rate_pct"].max(), 5)
        ax.set_ylim(0, max_y * 1.22)
        for bar, rate, cnt in zip(bars, stats["churn_rate_pct"], stats["customers"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_y * 0.025,
                f"{rate:.1f}%\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_DARK,
            )

    fig.tight_layout()
    return fig


def plot_tenure_distribution(df: pd.DataFrame):
    """Histogram/KDE comparing tenure distribution for retained vs churned customers."""
    fig, ax = plt.subplots(figsize=(5.8, 3.6), facecolor=BG_WHITE)
    retained = df.loc[df["ChurnFlag"] == 0, "tenure"]
    churned = df.loc[df["ChurnFlag"] == 1, "tenure"]

    bins = np.linspace(0, 72, 19)
    if len(retained) > 0:
        ax.hist(retained, bins=bins, color=RETAINED_GREY, edgecolor=BG_WHITE, label="Retained", alpha=0.9)
    if len(churned) > 0:
        ax.hist(churned, bins=bins, color=NAVY, edgecolor=BG_WHITE, label="Churned", alpha=0.85)

    _style_ax(ax, xlabel="Tenure (months)", ylabel="Customers", title="Customer Tenure Distribution")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_monthly_charges_distribution(df: pd.DataFrame):
    """Box plot + interactive Plotly option for monthly charges by churn status."""
    fig, ax = plt.subplots(figsize=(5.8, 3.6), facecolor=BG_WHITE)
    plot_df = df.copy()
    plot_df["Status"] = plot_df["ChurnFlag"].map({0: "Retained", 1: "Churned"})

    sns.boxplot(
        data=plot_df,
        x="Status",
        y="MonthlyCharges",
        order=["Retained", "Churned"],
        palette={"Retained": SLATE_BLUE, "Churned": NAVY},
        width=0.45,
        ax=ax,
        hue="Status",
        legend=False,
    )
    _style_ax(ax, xlabel="", ylabel="Monthly Charges ($)", title="Monthly Charges by Churn Status")
    fig.tight_layout()
    return fig


def plot_monthly_charges_interactive(df: pd.DataFrame):
    """Interactive Plotly histogram of Monthly Charges colored by Churn status."""
    plot_df = df.copy()
    plot_df["Status"] = plot_df["ChurnFlag"].map({0: "Retained", 1: "Churned"})

    fig = px.histogram(
        plot_df,
        x="MonthlyCharges",
        color="Status",
        nbins=30,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={"Retained": SLATE_BLUE, "Churned": NAVY},
        labels={"MonthlyCharges": "Monthly Charges ($)", "count": "Customers"},
        title="Monthly Charges Distribution (Interactive)",
    )
    fig.update_layout(
        plot_bgcolor=BG_WHITE,
        paper_bgcolor=BG_WHITE,
        font=dict(color=TEXT_DARK, size=12),
        title=dict(font=dict(size=14, color=TEXT_DARK), x=0.0, y=0.95),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title=dict(text="Status")),
        margin=dict(l=20, r=20, t=48, b=72),
        yaxis=dict(title="Customers", gridcolor=GRID_COLOR, zeroline=False),
        xaxis=dict(showgrid=False),
        height=350,
    )
    return fig


def plot_confusion_matrix(cm: list[list[int]], title: str = "Confusion Matrix"):
    """Clean Seaborn heatmap for a 2x2 confusion matrix."""
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.5), facecolor=BG_WHITE)
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(NAVY, as_cmap=True),
        cbar=False,
        xticklabels=["Predicted Stay", "Predicted Churn"],
        yticklabels=["Actual Stay", "Actual Churn"],
        annot_kws={"size": 12, "weight": "bold"},
        linewidths=1,
        linecolor=BG_WHITE,
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_DARK, pad=10)
    ax.tick_params(colors=TEXT_DARK, labelsize=9)
    fig.tight_layout()
    return fig


def plot_roc_curves(roc_data: dict):
    """Interactive Plotly ROC curve comparing all trained models."""
    palette = [NAVY, MUTED_BLUE, "#6B9080"]
    fig = go.Figure()

    for idx, (model_name, info) in enumerate(roc_data.items()):
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=info["fpr"],
                y=info["tpr"],
                mode="lines",
                name=f"{model_name} (AUC = {info['auc']:.3f})",
                line=dict(color=color, width=2.4),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#9AA5B1", width=1.4, dash="dash"),
        )
    )

    fig.update_layout(
        title=dict(text="ROC Curves — Model Comparison", font=dict(size=14, color=TEXT_DARK), x=0.0),
        xaxis=dict(title="False Positive Rate", gridcolor=GRID_COLOR, zeroline=False, range=[0, 1]),
        yaxis=dict(title="True Positive Rate (Recall)", gridcolor=GRID_COLOR, zeroline=False, range=[0, 1.02]),
        plot_bgcolor=BG_WHITE,
        paper_bgcolor=BG_WHITE,
        font=dict(color=TEXT_DARK, size=12),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=50, b=70),
        height=380,
    )
    return fig
