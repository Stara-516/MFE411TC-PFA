"""Model interpretation with SHAP and grinding-disc lifetime analysis.

Reproduces the core of the reference PFA report:
1. Rank process variables by mean absolute SHAP value (global impact
   on defect predictions).
2. Analyse how the defect rate changes along the most important
   variable (grinding disc usage counter) to derive a data-driven
   replacement threshold recommendation.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config


def compute_shap_importance(model, X, output_dir=config.OUTPUT_DIR):
    """Global feature ranking from mean absolute SHAP values.

    Uses TreeExplainer, which is exact and fast for tree ensembles
    (Random Forest / XGBoost). Returns the sorted importance table
    and the raw SHAP values for plotting.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary tree classifiers some versions return a list
    # [class 0, class 1]; keep the defect-class explanation.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    importance = (pd.Series(np.abs(shap_values).mean(axis=0),
                            index=X.columns, name="mean_abs_shap")
                  .sort_values(ascending=False))
    importance.to_csv(output_dir / "shap_feature_importance.csv")

    print("\nTop 5 factors by mean |SHAP| value:")
    print(importance.head(5).round(4).to_string())

    # Bar summary plot (TOP_N_FEATURES) for the report.
    shap.summary_plot(shap_values, X, plot_type="bar",
                      max_display=config.TOP_N_FEATURES, show=False)
    plt.title("Global feature importance (mean |SHAP|)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_bar.png", dpi=150,
                bbox_inches="tight")
    plt.close("all")

    # Beeswarm plot shows both the magnitude and direction of effects.
    shap.summary_plot(shap_values, X,
                      max_display=config.TOP_N_FEATURES, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_beeswarm.png", dpi=150,
                bbox_inches="tight")
    plt.close("all")

    return importance


def analyse_usage_threshold(df, top_feature, output_dir=config.OUTPUT_DIR):
    """Defect rate per usage bin for the most important variable.

    The usage counter is split into quantile bins. For each bin we
    compute the defect rate and the number of products. A replacement
    threshold is suggested at the first bin whose defect rate exceeds
    1.5x the overall defect rate (with enough samples to be reliable),
    mirroring the 'replace disc after N uses' action in the PFA report.
    """
    overall_rate = df[config.TARGET].mean()

    binned = pd.qcut(df[top_feature], q=config.N_THRESHOLD_BINS,
                     duplicates="drop")
    table = (df.groupby(binned, observed=True)[config.TARGET]
             .agg(["mean", "count"])
             .rename(columns={"mean": "defect_rate", "count": "n_products"}))
    table["bin_midpoint"] = [interval.mid for interval in table.index]
    table["bin_lower_bound"] = [interval.left for interval in table.index]
    table.to_csv(output_dir / "usage_threshold_analysis.csv")

    # Suggested threshold: first reliable bin above 1.5x overall rate.
    risky = table[(table["defect_rate"] >= 1.5 * overall_rate)
                  & (table["n_products"] >= 30)]
    suggested = float(risky["bin_lower_bound"].iloc[0]) if len(risky) else None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(table["bin_midpoint"], table["defect_rate"], marker="o",
            color="#2b6cb0", label="Defect rate per usage bin")
    ax.axhline(overall_rate, color="grey", linestyle="--",
               label=f"Overall defect rate ({overall_rate:.1%})")
    if suggested is not None:
        ax.axvline(suggested, color="#c53030", linestyle="--",
                   label=f"Suggested replacement threshold ({suggested:,.0f})")
    ax.set_xlabel(top_feature)
    ax.set_ylabel("Defect rate")
    ax.set_title("Defect rate vs. grinding disc usage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "usage_threshold_analysis.png", dpi=150)
    plt.close(fig)

    if suggested is not None:
        print(f"\nSuggested replacement threshold for '{top_feature}': "
              f"{suggested:,.0f} uses (defect rate exceeds "
              f"{1.5 * overall_rate:.1%} beyond this point)")
    else:
        print("\nNo bin exceeded 1.5x the overall defect rate; "
              "no clear replacement threshold detected.")

    return table, suggested
