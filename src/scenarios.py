"""
Етап 6 гібридного методу: сценарії врожайності з конформних інтервалів (підрозділ 3.3).
Трійка (L, ŷ, U) розглядається як квантилі рівнів α/2, 0,5 і 1 − α/2; між ними квантильна функція
лінійна (3.5). Сценарії – центри K рівних частин інтервалу (0, 1) з імовірністю 1/K (3.6)–(3.7).
Рівень u_ω спільний для всіх полів і культур: сценарій описує «тип року» в цілому.
"""
import numpy as np


def quantile_fn(u, L, y_hat, U, alpha=0.1):
    """Кусково-лінійна квантильна функція Q(u), формула (3.5)."""
    u = np.asarray(u, dtype=float)
    span = 0.5 - alpha / 2
    lo = y_hat - (y_hat - L) * (0.5 - u) / span
    hi = y_hat + (U - y_hat) * (u - 0.5) / span
    return np.where(u < 0.5, lo, hi)


def scenario_levels(K=20):
    """Рівні u_ω = (ω − 0,5)/K та ймовірності p_ω = 1/K, формула (3.6)."""
    u = (np.arange(1, K + 1) - 0.5) / K
    return u, np.full(K, 1.0 / K)


def make_scenarios(intervals, K=20, alpha=0.1):
    """intervals: {(поле, культура): (L, ŷ, U)} → ({(поле, культура): масив y_ω}, p_ω, u_ω), формула (3.7)."""
    u, p = scenario_levels(K)
    y = {key: np.maximum(0.0, quantile_fn(u, *lyu, alpha=alpha)) for key, lyu in intervals.items()}
    return y, p, u
