"""Pontuação de corrida e incerteza da média para as decisões de estratégia.

O objetivo declarado no README é maximizar pontos, não minimizar posição
média. As duas coisas não são equivalentes: a diferença entre 10º e 11º vale
um ponto, enquanto a diferença entre 2º e 3º vale três. O MPC passa a comparar
pontos esperados e a exigir que a vantagem sobre "continuar" seja positiva com
95% de confiança antes de parar.
"""

from __future__ import annotations

import numpy as np

# 1º ao 10º; posições fora dos pontos valem zero.
F1_POINTS = np.array([0, 25, 18, 15, 12, 10, 8, 6, 4, 2, 1], dtype=float)


def points_from_positions(
    positions: np.ndarray,
    retired: np.ndarray | None = None,
) -> np.ndarray:
    """Converte posições finais em pontos, com zero para abandonos."""
    positions = np.asarray(positions, dtype=int)
    clipped = np.clip(positions, 0, len(F1_POINTS) - 1)
    points = np.where(
        (positions >= 1) & (positions <= 10), F1_POINTS[clipped], 0.0
    )
    if retired is not None:
        points = np.where(np.asarray(retired, dtype=bool), 0.0, points)
    return points


def expected_points(
    positions: np.ndarray,
    retired: np.ndarray | None = None,
) -> float:
    return float(points_from_positions(positions, retired).mean())


def cvar_10(values: np.ndarray) -> float:
    """CVaR 10% (média dos 10% piores resultados)."""
    arr = np.sort(np.asarray(values, dtype=float))
    if len(arr) == 0:
        return float("nan")
    k = max(1, int(np.ceil(0.10 * len(arr))))
    return float(arr[:k].mean())


def p_podium(
    positions: np.ndarray,
    retired: np.ndarray | None = None,
) -> float:
    """Probabilidade de terminar no pódio (top 3 sem abandono)."""
    pos = np.asarray(positions, dtype=int)
    podium = pos <= 3
    if retired is not None:
        podium = podium & ~np.asarray(retired, dtype=bool)
    return float(np.mean(podium))


def holm_bonferroni(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Ajuste de p-valores pelo método sequencial de Holm-Bonferroni."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def bootstrap_mean_ci(
    values: np.ndarray,
    reps: int = 2_000,
    seed: int = 1,
) -> tuple[float, float, float]:
    """Média e IC 95% da média por bootstrap (não o IC da dispersão)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(reps)
    for repetition in range(reps):
        means[repetition] = values[rng.integers(0, n, n)].mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_two_sided_pvalue(
    values: np.ndarray,
    reps: int = 2_000,
    seed: int = 1,
) -> float:
    """p-valor bilateral H0: média = 0, via bootstrap da média."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(reps)
    for repetition in range(reps):
        means[repetition] = values[rng.integers(0, n, n)].mean()
    # Fração dos bootstrap com sinal oposto ao observado (ou zero).
    observed = float(values.mean())
    if observed >= 0:
        tail = float(np.mean(means <= 0.0))
    else:
        tail = float(np.mean(means >= 0.0))
    return float(min(1.0, 2.0 * tail))


def infer_with_min_effect(
    diff: np.ndarray,
    *,
    min_effect: float,
    pvalue: float,
    p_holm: float,
    alpha: float = 0.05,
) -> dict:
    """Decisão com efeito mínimo a priori e correção de Holm.

    Uma diferença só é "significativa" se |média| >= min_effect e p_holm < alpha.
    """
    mean = float(np.asarray(diff, dtype=float).mean())
    return {
        "diff_mean": mean,
        "abs_diff": abs(mean),
        "min_effect": float(min_effect),
        "pvalue": float(pvalue),
        "p_holm": float(p_holm),
        "meets_min_effect": abs(mean) >= float(min_effect),
        "significant": bool(abs(mean) >= float(min_effect) and p_holm < alpha),
    }
