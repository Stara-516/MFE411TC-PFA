"""End-to-end entry point for the PFA defect factor analysis.

Run this file to reproduce the complete workflow:
    python main.py

Steps: data loading -> EDA -> baseline & model comparison (with one
isolated class-imbalance improvement) -> SHAP factor ranking ->
grinding disc usage threshold analysis -> robustness checks
(5-fold cross-validation and multi-seed SHAP stability).

All figures and aggregated tables are written to the outputs/ folder.
"""

from src import config, data, eda, interpret, modeling, robustness


def main():
    # Make sure the output folder exists before any figure is saved.
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Load and check the data")
    print("=" * 60)
    df = data.load_data()
    X, y = data.split_features_target(df)
    X_train, X_test, y_train, y_test = data.make_train_test_split(X, y)

    print("\n" + "=" * 60)
    print("STEP 2: Exploratory data analysis")
    print("=" * 60)
    eda.plot_target_distribution(y)
    eda.plot_correlation_heatmap(df)
    eda.save_data_summary(df)

    print("\n" + "=" * 60)
    print("STEP 3: Baseline, reproduced models and improvement")
    print("=" * 60)
    models = modeling.build_models(y_train)
    metrics, fitted, probabilities = modeling.train_and_evaluate(
        models, X_train, X_test, y_train, y_test)
    modeling.plot_roc_curves(probabilities, y_test)

    # Interpret the improved model: best balance between reproduction
    # of the reference report and defect detection capability.
    improved_name = "XGBoost (balanced)"
    improved_model = fitted[improved_name]
    modeling.plot_confusion_matrix(improved_model, X_test, y_test,
                                   improved_name)

    print("\n" + "=" * 60)
    print("STEP 4: SHAP factor ranking (as in the PFA report)")
    print("=" * 60)
    importance = interpret.compute_shap_importance(improved_model, X_test)

    print("\n" + "=" * 60)
    print("STEP 5: Grinding disc usage threshold analysis")
    print("=" * 60)
    top_feature = importance.index[0]
    print(f"Most influential factor: {top_feature}")
    interpret.analyse_usage_threshold(df, top_feature)

    print("\n" + "=" * 60)
    print("STEP 6: Robustness checks")
    print("=" * 60)
    # 5-fold cross-validation guards against a lucky train/test split.
    cv_table = robustness.cross_validate_models(models, X, y)
    robustness.plot_cv_results(cv_table)

    # Multi-seed refitting checks whether the SHAP ranking is stable.
    robustness.shap_rank_stability(X, y, n_seeds=3, top_k=5)

    print("\n" + "=" * 60)
    print("DONE. All figures and tables are in the outputs/ folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
