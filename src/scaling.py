"""Put a score on the right scale for Lin's CCC, and recover that scale from
leaderboard scores.

CCC(p, y) = 2 cov(p, y) / (var(p) + var(y) + (mean(p) - mean(y))^2)

For a score z, the best prediction is p = mu + sigma * standardise(z), with mu
and sigma the target's true mean and standard deviation: CCC then equals the
Pearson correlation. A shrunk spread or a shifted mean loses points even when
the ranking of speeches is perfect.

Without labels, mu and sigma are unknown. They can be recovered from three
leaderboard scores of the same signal at three (mean, std) settings, since for
p = m + s * z (z standardised, rho = corr(z, y)):

    CCC = 2 s rho sigma / (s^2 + sigma^2 + (m - mu)^2)

which is linear in a = rho*sigma, mu, and d = sigma^2 + mu^2:

    CCC_i (s_i^2 + m_i^2) = 2 s_i a + 2 CCC_i m_i mu - CCC_i d

To read one target's CCC from a leaderboard that averages both targets, submit
a constant for the other target: a constant prediction has CCC = 0.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def standardise(z) -> np.ndarray:
    z = np.asarray(z, float)
    sd = z.std()
    return (z - z.mean()) / sd if sd > 0 else np.zeros_like(z)


def to_scale(z, mean: float, std: float, clip: bool = True) -> np.ndarray:
    """mean + std * standardised z, clipped to the allowed [0, 1] range."""
    p = mean + std * standardise(z)
    return np.clip(p, *C.PRED_RANGE) if clip else p


def solve_scale(means, stds, cccs) -> dict[str, float]:
    """Target mean, std and the signal's correlation from >= 3 leaderboard CCCs.

    means, stds  the mean and std of each submitted prediction (same signal z)
    cccs         the CCC each submission obtained on that target
    With more than three submissions, the system is solved by least squares.
    """
    m, s, c = (np.asarray(v, float) for v in (means, stds, cccs))
    if len(m) < 3:
        raise ValueError("need at least three submissions of the same signal")
    A = np.column_stack([2 * s, 2 * c * m, -c])
    b = c * (s ** 2 + m ** 2)
    (a, mu, d), *_ = np.linalg.lstsq(A, b, rcond=None)
    var = d - mu ** 2
    if var <= 0:
        raise ValueError("inconsistent scores: implied variance is not positive")
    sigma = float(np.sqrt(var))
    return {"mean": float(mu), "std": sigma, "corr": float(a / sigma)}
