"""평균과 신뢰구간 (scipy 없이 계산).

t-분포 양측 95% 임계값 t_{0.975, df} 표를 사용한다. df > 30 은 보간 후 1.96 으로 수렴.
"""
from __future__ import annotations

import math

import numpy as np

# t_{0.975, df}, df = 1..30
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
_T975_LARGE = {40: 2.021, 60: 2.000, 120: 1.980}


def t_crit_95(df: int) -> float:
    if df < 1:
        return math.nan
    if df <= 30:
        return _T975[df - 1]
    for k in sorted(_T975_LARGE):
        if df <= k:
            return _T975_LARGE[k]
    return 1.960


def mean_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """(평균, 95% 신뢰구간 반폭). 표본이 1개면 반폭은 nan."""
    if conf != 0.95:
        raise NotImplementedError("95% 만 지원")
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, math.nan
    half = t_crit_95(n - 1) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, half
