"""Evaluation metrics required by the project.

FAR (False Acceptance Ratio) = class-0 samples predicted as 1 / number of class-0 samples
FRR (False Rejection Ratio)  = class-1 samples predicted as 0 / number of class-1 samples

Threshold-based metrics (P4)
----------------------------
The network outputs a score ``p(class 1)`` for every clip. ``argmax`` is the same
as a fixed threshold of 0.5, which ignores that FAR and FRR should be close to
each other. Lowering the threshold accepts more people (FAR up, FRR down),
raising it rejects more (FAR down, FRR up).

* EER (Equal Error Rate): the point of the ROC curve where FAR = FRR. A single
  number that does not depend on a threshold, so models can be compared fairly.
* Threshold choice: the EER threshold is computed on the VALIDATION set and then
  applied unchanged to the test set (choosing it on test would leak information).
"""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    neg, pos = y_true == 0, y_true == 1
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "FAR": float((y_pred[neg] == 1).mean()) if neg.any() else float("nan"),
        "FRR": float((y_pred[pos] == 0).mean()) if pos.any() else float("nan"),
        "accuracy": float((y_true == y_pred).mean()),
    }


def far_frr_curve(y_true, scores):
    """FAR and FRR for every candidate threshold (from sklearn's ROC curve).

    Returns ``(thresholds, far, frr)``; a clip is accepted if ``score >= threshold``.
    """
    fpr, tpr, thr = roc_curve(np.asarray(y_true), np.asarray(scores))
    return thr, fpr, 1.0 - tpr


def compute_eer(y_true, scores) -> tuple[float, float]:
    """Equal Error Rate and the threshold where it is reached: ``(eer, threshold)``."""
    thr, far, frr = far_frr_curve(y_true, scores)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(min(thr[i], 1.0))  # thr[0] is +inf in sklearn


def metrics_at_threshold(y_true, scores, threshold: float = 0.5) -> dict:
    """compute_metrics with ``pred = score >= threshold``, plus EER and ROC AUC."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    out = compute_metrics(y_true, (scores >= threshold).astype(int))
    both = len(np.unique(y_true)) == 2
    out["EER"] = compute_eer(y_true, scores)[0] if both else float("nan")
    out["AUC"] = float(roc_auc_score(y_true, scores)) if both else float("nan")
    return out
