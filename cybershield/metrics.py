"""Small numpy-only metric helpers (no sklearn dependency in the core package)."""
from __future__ import annotations

import numpy as np

from .traffic import CLASSES


def confusion_matrix(y, p, n: int = len(CLASSES)) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(p)), 1)
    return cm


def classification_report(y, p, names=CLASSES) -> dict:
    n = len(names)
    cm = confusion_matrix(y, p, n)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    present = cm.sum(1) > 0
    attack = np.asarray(y) != 0
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1[present].mean()),
        "per_class": {names[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                 "f1": float(f1[i]), "support": int(cm[i].sum())} for i in range(n)},
        # binary view an operator cares about: is it an attack at all?
        "detection_rate": float(((np.asarray(p) != 0) & attack).sum() / max(attack.sum(), 1)),
        "false_alarm_rate": float(((np.asarray(p) != 0) & ~attack).sum() / max((~attack).sum(), 1)),
        "confusion": cm.tolist(),
    }


def mean_reward(y, p, R: np.ndarray) -> float:
    return float(R[np.asarray(y), np.asarray(p)].mean())


def mean_ci(x) -> tuple[float, float]:
    """Mean and 95% normal-approx half-width."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def reliability(prob_attack: np.ndarray, is_attack: np.ndarray, bins: int = 10):
    """Reliability table for P(attack): (bin_mid, mean_pred, observed_freq, count) and ECE."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob_attack, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        mp, of = float(prob_attack[m].mean()), float(is_attack[m].mean())
        rows.append(((edges[b] + edges[b + 1]) / 2, mp, of, int(m.sum())))
        ece += m.mean() * abs(mp - of)
    return rows, float(ece)
