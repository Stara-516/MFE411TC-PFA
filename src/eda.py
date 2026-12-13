"""Exploratory data analysis (EDA).

Reproduces the first steps of the reference PFA report: class balance
inspection and a Pearson correlation heat map of all process variables.
Only aggregated statistics and plots are exported, never raw records.
"""

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend: save figures without a display.

import matplotlib.pyplot as plt
import seaborn as sns

from . import config


def plot_target_distribution(y, output_dir=config.OUTPUT_DIR):
    """Bar chart of good (0) vs defective (1) products."""
    counts = y.value_counts().sort_index()
    defect_rate = y.mean()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Good (Y=0)", "Defect (Y=1)"], counts.values,
           color=["#2b6cb0", "#c53030"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title(f"Class distribution (defect rate = {defect_rate:.1%})")
    ax.set_ylabel("Number of products")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_target_distribution.png", dpi=150)
    plt.close(fig)

    print(f"Defect rate: {defect_rate:.2%} "
          f"({counts.get(1, 0)} defects / {len(y)} products)")


def plot_correlation_heatmap(df, output_dir=config.OUTPUT_DIR):
    """Pearson correlation heat map of Y and all process variables."""
    corr = df.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                xticklabels=True, yticklabels=True, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Correlation heat map of process variables and Y")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Save the correlations with Y as an aggregated table for the report.
    corr_with_y = (corr[config.TARGET].drop(config.TARGET)
                   .sort_values(key=abs, ascending=False)
                   .rename("pearson_corr_with_Y"))
    corr_with_y.to_csv(output_dir / "eda_correlation_with_Y.csv")
    print("Top 5 absolute Pearson correlations with Y:")
    print(corr_with_y.head(5).round(3).to_string())


def save_data_summary(df, output_dir=config.OUTPUT_DIR):
    """Aggregated descriptive statistics (no individual records)."""
    df.describe().T.round(4).to_csv(output_dir / "eda_data_summary.csv")
