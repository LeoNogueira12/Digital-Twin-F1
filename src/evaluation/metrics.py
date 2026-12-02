"""Métricas de avaliação: erro pontual, pinball loss, intervalos e bootstrap.

Referência: README, seção "Avaliação". A regra do projeto é nunca reportar um
número único para uma grandeza aleatória, então toda métrica comparativa sai
com intervalo de confiança por bootstrap.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def final_positions_from_laps(raw) -> dict[str, int]:
    """Classificação final real, incluindo abandonos.

    A posição da última volta só existe para quem terminou; excluir os
    abandonados faz a média simulada parecer pior que a real (os rollouts com
    DNF recebem a pior posição). Abandonados são classificados atrás dos
    terminantes, na ordem de quem completou mais voltas — a mesma convenção do
    motor (`retired_lap` maior fica à frente).
    """
    total = int(raw["laps_total"].iloc[0])
    finishers: dict[str, int] = {}
    retired: list[tuple[int, int, str]] = []
    for driver, group in raw.groupby("driver"):
        group = group.sort_values("lap_number")
        last_lap = int(group["lap_number"].iloc[-1])
        last_position = group["position"].dropna()
        marker = int(last_position.iloc[-1]) if len(last_position) else total
        if last_lap >= total:
            finishers[str(driver)] = marker
        else:
            retired.append((last_lap, marker, str(driver)))
    positions = dict(finishers)
    next_position = len(finishers) + 1
    for _, _, driver in sorted(retired, key=lambda item: (-item[0], item[1])):
        positions[driver] = next_position
        next_position += 1
    return positions


def finished_drivers(raw) -> set[str]:
    """Pilotos que completaram a distância (para separar viés de abandono)."""
    total = int(raw["laps_total"].iloc[0])
    return {
        str(driver)
        for driver, group in raw.groupby("driver")
        if int(group["lap_number"].max()) >= total
    }


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.sqrt(np.mean(residual**2)))


def pinball_loss(
    y_true: np.ndarray,
    quantile_predictions: np.ndarray,
    quantiles: tuple[float, ...] | list[float],
) -> float:
    """Pinball (quantile) loss médio — scoring rule própria para quantis.

    Para cada quantil q: `max(q*(y-p), (q-1)*(y-p))`. Quanto menor, melhor;
    penaliza tanto subestimar quanto superestimar, com peso assimétrico.
    """
    y = np.asarray(y_true, dtype=float)
    predictions = np.asarray(quantile_predictions, dtype=float)
    if predictions.shape[1] != len(quantiles):
        raise ValueError("quantile_predictions deve ter uma coluna por quantil")

    losses = []
    for index, q in enumerate(quantiles):
        error = y - predictions[:, index]
        losses.append(np.mean(np.maximum(q * error, (q - 1) * error)))
    return float(np.mean(losses))


def gaussian_quantiles(
    point: np.ndarray,
    sigma: np.ndarray,
    quantiles: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Quantis de uma normal por linha: contrapartida probabilística do baseline."""
    point = np.asarray(point, dtype=float)[:, None]
    sigma = np.asarray(sigma, dtype=float)[:, None]
    z = norm.ppf(np.asarray(quantiles, dtype=float))[None, :]
    return point + sigma * z


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[float, float]:
    """Cobertura empírica e largura média de um intervalo central."""
    y = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    coverage = float(np.mean((y >= lower) & (y <= upper)))
    width = float(np.mean(upper - lower))
    return coverage, width


def rank_probability_score(
    positions: np.ndarray,
    real: int,
    n_positions: int,
) -> float:
    """RPS de uma distribuição empírica de posições inteiras (menor é melhor).

    É a versão categórica ordenada do Brier: compara a CDF simulada com a CDF
    degenerada na posição real e soma o erro quadrático em todas as posições.
    """
    positions = np.asarray(positions, dtype=int)
    counts = np.bincount(positions, minlength=n_positions + 1)[1 : n_positions + 1]
    simulated_cdf = np.cumsum(counts) / max(1, len(positions))
    observed_cdf = (np.arange(1, n_positions + 1) >= real).astype(float)
    return float(np.sum((simulated_cdf[:-1] - observed_cdf[:-1]) ** 2))


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: np.ndarray,
    metric,
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    """IC 95% da diferença `metric(a) - metric(b)`, reamostrando clusters.

    `clusters` identifica o grupo que não pode ser quebrado (aqui,
    circuito + piloto). Reamostrar voltas individuais ignoraria a correlação
    dentro do piloto e produziria um intervalo artificialmente estreito.
    """
    y = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)

    unique = np.unique(clusters)
    indices = {cluster: np.flatnonzero(clusters == cluster) for cluster in unique}
    observed = metric(y, pred_a) - metric(y, pred_b)

    rng = np.random.default_rng(seed)
    differences = np.empty(reps, dtype=float)
    for repetition in range(reps):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        sample = np.concatenate([indices[cluster] for cluster in chosen])
        differences[repetition] = (
            metric(y[sample], pred_a[sample]) - metric(y[sample], pred_b[sample])
        )

    lower, upper = np.percentile(differences, [2.5, 97.5])
    return float(observed), float(lower), float(upper)
