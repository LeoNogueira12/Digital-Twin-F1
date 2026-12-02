"""Avaliação compartilhada do motor: pontuação de rollouts e posições reais.

Os scripts 10, 14 e 15 usavam laços quase idênticos para converter a saída do
Monte Carlo em RPS, log-score e cobertura. Esta função é a fonte única.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import final_positions_from_laps, rank_probability_score


def real_final_positions(
    laps: pd.DataFrame,
    season: int,
    event: str,
) -> dict[str, int]:
    raw = laps[(laps["season"] == season) & (laps["event"] == event)]
    return final_positions_from_laps(raw)


def score_rollouts(
    output,
    real_positions: dict[str, int],
    n_positions: int,
    *,
    teams: dict[str, str] | None = None,
    real_finished_set: set[str] | None = None,
    include_top10: bool = False,
    include_rank_percentile: bool = True,
) -> pd.DataFrame:
    """Uma linha por piloto presente em `real_positions` e nos rollouts."""
    rows = []
    for index, driver in enumerate(output.drivers):
        if driver not in real_positions:
            continue
        positions = output.final_position[:, index]
        retired = output.retired_lap[:, index] >= 0
        finished = ~retired
        positions_finished = positions[finished] if finished.any() else positions
        real = int(real_positions[driver])
        count = int(np.sum(positions == real))
        probability = (count + 0.5) / (len(positions) + 0.5 * n_positions)
        low, high = np.percentile(positions_finished, [2.5, 97.5])
        row = {
            "driver": driver,
            "real_position": real,
            "sim_mean_position": float(positions.mean()),
            "sim_mean_finished": float(positions_finished.mean()),
            "sim_median_position": float(np.median(positions)),
            "interval_low": float(low),
            "interval_high": float(high),
            "rps": rank_probability_score(positions, real, n_positions),
            "log_score": float(-np.log(probability)),
            "covered_95": bool(low <= real <= high),
            "p_dnf": float(np.mean(retired)),
        }
        if include_rank_percentile:
            row["rank_percentile"] = float(np.mean(positions <= real))
        if include_top10:
            row["p_top10"] = float(np.mean(positions <= 10))
            row["observed_top10"] = bool(real <= 10)
        if teams is not None:
            row["team"] = teams.get(driver, "?")
        if real_finished_set is not None:
            row["real_finished"] = driver in real_finished_set
        rows.append(row)
    return pd.DataFrame(rows)
