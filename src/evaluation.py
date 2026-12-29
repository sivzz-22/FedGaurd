"""Reusable multi-class evaluation metrics and reporting utilities for FedGuard."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    loss: float | None = None,
) -> dict[str, Any]:
    """Compute overall metrics, per-class P/R/F1, confusion matrix, and text report."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    if len(y_t) != len(y_p):
        raise ValueError(f"y_true ({len(y_t)}) and y_pred ({len(y_p)}) length mismatch.")
    if len(y_t) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    acc = float(accuracy_score(y_t, y_p))
    prec_macro = float(precision_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_t, y_p, labels=labels, zero_division=0
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for k, name in enumerate(class_names):
        per_class[name] = {
            "class_id": k,
            "precision": round(float(p_cls[k]), 6),
            "recall": round(float(r_cls[k]), 6),
            "f1": round(float(f1_cls[k]), 6),
            "support": int(sup_cls[k]),
        }

    cm = confusion_matrix(y_t, y_p, labels=labels)
    report_text = classification_report(
        y_t, y_p, labels=labels, target_names=class_names, digits=4, zero_division=0
    )

    result: dict[str, Any] = {
        "num_samples": int(len(y_t)),
        "accuracy": round(acc, 6),
        "precision_macro": round(prec_macro, 6),
        "recall_macro": round(rec_macro, 6),
        "macro_f1": round(f1_macro, 6),
        "precision_weighted": round(prec_weighted, 6),
        "recall_weighted": round(rec_weighted, 6),
        "weighted_f1": round(f1_weighted, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
    }
    if loss is not None:
        result["loss"] = round(float(loss), 6)
    return result
