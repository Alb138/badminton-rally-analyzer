"""Shot-classification metrics. Macro-F1 weighs every shot type equally, however rare."""
import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(n, n) counts; rows are the true class, columns the predicted class."""
    m = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(m, (np.asarray(y_true, np.int64), np.asarray(y_pred, np.int64)), 1)
    return m


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> list[float]:
    """F1 per class; NaN for a class that is neither present nor predicted."""
    m = confusion(y_true, y_pred, n_classes)
    tp = np.diag(m).astype(float)
    denom = m.sum(axis=0) + m.sum(axis=1)  # predicted + true = 2tp + fp + fn
    return [float(2 * tp[k] / denom[k]) if denom[k] else float("nan") for k in range(n_classes)]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(np.nanmean(per_class_f1(y_true, y_pred, n_classes)))
