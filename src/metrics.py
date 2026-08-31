# ============================================================
# metrics.py
# Classification metrics for the trained CharCNN
# ============================================================

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def classification_metrics(probs, labels, threshold=0.5):
    """
    Compute standard binary classification metrics.

    Parameters
    ----------
    probs : array-like
        Model probabilities for the positive class.

    labels : array-like
        Ground-truth binary labels (0/1).

    threshold : float, default=0.5
        Decision threshold used to convert probabilities to predictions.

    Returns
    -------
    dict
        Accuracy, Precision, Recall, F1, and ROC-AUC.
    """

    probs = np.asarray(probs).reshape(-1)
    labels = np.asarray(labels).reshape(-1)

    preds = (probs >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(
            labels,
            preds,
            zero_division=0
        ),
        "recall": recall_score(
            labels,
            preds,
            zero_division=0
        ),
        "f1": f1_score(
            labels,
            preds,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            labels,
            probs
        ),
    }


def print_classification_metrics(name, metrics):
    """
    Print classification metrics in a readable format.
    """

    print("=" * 60)
    print(name)
    print("=" * 60)

    print(f"{'Accuracy':20s}: {metrics['accuracy']:.4f}")
    print(f"{'Precision':20s}: {metrics['precision']:.4f}")
    print(f"{'Recall':20s}: {metrics['recall']:.4f}")
    print(f"{'F1':20s}: {metrics['f1']:.4f}")
    print(f"{'ROC-AUC':20s}: {metrics['roc_auc']:.4f}")