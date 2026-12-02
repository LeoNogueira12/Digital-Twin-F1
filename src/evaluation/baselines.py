"""Previsões do baseline polinomial aplicadas a uma temporada nova.

O ajuste do Nível 1a é por (temporada, corrida, composto). Para comparar com o
XGBoost na validação (2024), o polinômio é reajustado por (corrida, composto)
no treino e aplicado ao ano seguinte. O desvio-padrão residual do próprio
ajuste (`fit.rmse`) vira o sigma da previsão gaussiana, que é a contrapartida
probabilística do baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.degradation import DegradationFit


def predict_baseline(
    laps: pd.DataFrame,
    fits: dict[tuple, DegradationFit],
) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (ponto, sigma) por volta; falha se algum grupo não tiver ajuste."""
    point = np.full(len(laps), np.nan)
    sigma = np.full(len(laps), np.nan)

    for (event, compound), fit in fits.items():
        mask = (
            (laps["event"].astype(str) == str(event)).to_numpy()
            & (laps["compound"].astype(str) == str(compound)).to_numpy()
        )
        if not mask.any():
            continue
        rows = laps.loc[mask]
        offsets = (
            rows["driver"]
            .astype(str)
            .map(lambda driver: fit.driver_offsets.get(driver, 0.0))
            .to_numpy(dtype=float)
        )
        point[mask] = fit.predict(rows["tyre_life"]) + offsets
        sigma[mask] = fit.rmse

    missing = np.isnan(point)
    if missing.any():
        groups = (
            laps.loc[missing, ["event", "compound"]]
            .drop_duplicates()
            .to_dict("records")
        )
        raise ValueError(f"baseline sem ajuste para os grupos: {groups}")
    return point, sigma
