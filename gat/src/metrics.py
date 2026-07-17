"""Metrics used for binary and multiclass experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bins[i], bins[i + 1]
        in_bin = (y_prob > lower) & (y_prob <= upper)
        if np.any(in_bin):
            accuracy_in_bin = np.mean(y_true[in_bin] == (y_prob[in_bin] >= 0.5))
            confidence_in_bin = np.mean(y_prob[in_bin])
            prop_in_bin = np.mean(in_bin)
            ece += prop_in_bin * abs(accuracy_in_bin - confidence_in_bin)

    return float(ece)


def expected_calibration_error_multiclass(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = predictions == y_true
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bins[i], bins[i + 1]
        in_bin = (confidences > lower) & (confidences <= upper)
        if np.any(in_bin):
            accuracy_in_bin = np.mean(accuracies[in_bin])
            confidence_in_bin = np.mean(confidences[in_bin])
            prop_in_bin = np.mean(in_bin)
            ece += prop_in_bin * abs(accuracy_in_bin - confidence_in_bin)

    return float(ece)


def calculate_binary_metrics(y_true, y_pred, y_prob=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Macro-F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "False Negative Rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
        "False Positive Rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
    }

    if y_prob is not None:
        metrics.update({
            "AUROC": roc_auc_score(y_true, y_prob),
            "AUPRC": average_precision_score(y_true, y_prob),
            "Expected Calibration Error": expected_calibration_error(y_true, y_prob),
        })
    else:
        metrics.update({"AUROC": None, "AUPRC": None, "Expected Calibration Error": None})

    return metrics


def calculate_multiclass_metrics(y_true, y_pred, y_prob=None, labels=None) -> dict:
    if labels is None:
        labels = np.unique(y_true)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fnr_by_class = {}
    fpr_by_class = {}

    for i, label in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        fnr_by_class[f"FNR_{label}"] = fn / (fn + tp) if (fn + tp) > 0 else 0
        fpr_by_class[f"FPR_{label}"] = fp / (fp + tn) if (fp + tn) > 0 else 0

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro-F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "False Negative Rate": np.mean(list(fnr_by_class.values())),
        "False Positive Rate": np.mean(list(fpr_by_class.values())),
        **fnr_by_class,
        **fpr_by_class,
    }

    if y_prob is not None:
        y_true_bin = label_binarize(y_true, classes=labels)
        metrics.update({
            "AUROC": roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr"),
            "AUPRC": average_precision_score(y_true_bin, y_prob, average="macro"),
            "Expected Calibration Error": expected_calibration_error_multiclass(y_true, y_prob),
        })
    else:
        metrics.update({"AUROC": None, "AUPRC": None, "Expected Calibration Error": None})

    return metrics
