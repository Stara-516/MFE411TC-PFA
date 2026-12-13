"""Model training and evaluation.

Route B of the coursework: reproduce the reference PFA report
(Random Forest / XGBoost classifiers) and then apply one isolated,
justified improvement: explicit handling of the class imbalance
(~27% defects), which the reference report does not address.

A simple logistic regression acts as the reference baseline that any
more complex pipeline must beat to justify its complexity.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config


def build_models(y_train):
    """Create the baseline, the reproduced models and the improved model.

    The improvement is isolated in 'XGBoost (balanced)': identical
    hyper-parameters as the reproduced XGBoost model, except
    scale_pos_weight = negatives / positives, the standard XGBoost
    mechanism for imbalanced binary classification.
    """
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    models = {
        # Simple reference baseline required by the coursework brief.
        "Baseline: Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000,
                               random_state=config.RANDOM_STATE),
        ),
        # Reproduction of the reference report: Random Forest.
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1,
        ),
        # Reproduction of the reference report: XGBoost.
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            random_state=config.RANDOM_STATE, eval_metric="logloss",
        ),
        # Improvement: same XGBoost setup + class imbalance handling.
        "XGBoost (balanced)": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=config.RANDOM_STATE, eval_metric="logloss",
        ),
    }
    return models


def evaluate_model(model, X_test, y_test):
    """Compute threshold-based and probability-based metrics.

    MAE is reported alongside standard classification metrics because
    the reference PFA report uses MAE on predicted probabilities.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
        "MAE": mean_absolute_error(y_test, y_prob),
    }


def train_and_evaluate(models, X_train, X_test, y_train, y_test,
                       output_dir=config.OUTPUT_DIR):
    """Fit every model, evaluate on the held-out test set, save results.

    Returns (metrics DataFrame, dict of fitted models, dict of predicted
    probabilities) for downstream interpretation.
    """
    rows = {}
    probabilities = {}

    for name, model in models.items():
        print(f"Training: {name} ...")
        model.fit(X_train, y_train)
        rows[name] = evaluate_model(model, X_test, y_test)
        probabilities[name] = model.predict_proba(X_test)[:, 1]

    metrics = pd.DataFrame(rows).T.round(4)
    metrics.to_csv(output_dir / "model_metrics.csv")
    print("\nTest-set performance:")
    print(metrics.to_string())

    return metrics, models, probabilities


def plot_roc_curves(probabilities, y_test, output_dir=config.OUTPUT_DIR):
    """One ROC curve per model on a single figure for fair comparison."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "model_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(model, X_test, y_test, model_name,
                          output_dir=config.OUTPUT_DIR):
    """Confusion matrix of the improved model on the test set."""
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Good", "Defect"])
    ax.set_yticks([0, 1], labels=["Good", "Defect"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_dir / "model_confusion_matrix.png", dpi=150)
    plt.close(fig)
