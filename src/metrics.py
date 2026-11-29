"""Metrics. The leaderboard uses Lin's concordance correlation coefficient (CCC),
one per target."""
from __future__ import annotations

import numpy as np


def ccc(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    denom = y.var() + p.var() + (y.mean() - p.mean()) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def pearson(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() == 0 or p.std() == 0:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def rmse(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def report(y, p) -> dict[str, float]:
    return {"ccc": ccc(y, p), "pearson": pearson(y, p), "rmse": rmse(y, p)}
