"""Artefatos de calibração do motor, carregados de `outputs/`.

Concentra o que o motor vem buscar fora do estado e dos modelos ajustados:

- `engine_noise.csv` (choque comum, AR(1), φ e incerteza de nível);
- distribuição empírica da volta de abandono (Jolpica 2023).

A recalibração de quantis foi removida: ela piorava o RPS/log score em 2025 e
reduzia a cobertura em 2026, e o calibrador era ajustado em resíduos de um
modelo treinado só em 2023. `EngineArtifacts.calibrator` fica sempre `None`.

Se os arquivos não existirem, o motor cai no comportamento original (ruído
independente, falha uniforme) em vez de quebrar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.data.jolpica import race_results
from src.data.preprocess import add_gap_ahead, prepare_laps_with_degradation
from src.models.calibration import QuantileCalibrator
from src.models.failures import empirical_failure_lap_fractions
from src.simulation.noise import NoiseModel, load_noise_model


@dataclass(frozen=True)
class TrafficModel:
    """Parâmetros calibrados de ar sujo e resistência de ultrapassagem."""

    threshold_s: float = 1.5
    dirty_air_penalty_s: float = 0.05
    overtake_margin_s: float = 0.40
    drs_discount_s: float = 0.20
    compound_discount_s: float = 0.15
    min_follow_gap_s: float = 0.35
    n_dirty: int = 0
    n_clear: int = 0
    circuit_margins: dict[str, float] = field(default_factory=dict)

    def margin_for_circuit(self, circuit: str) -> float:
        return float(self.circuit_margins.get(str(circuit), self.overtake_margin_s))


def fit_traffic_model(
    laps: pd.DataFrame,
    train_seasons: tuple[int, ...] = (2023,),
    threshold_s: float = 1.5,
    overtake_margin_s: float = 0.40,
    drs_discount_s: float = 0.20,
    compound_discount_s: float = 0.15,
    min_follow_gap_s: float = 0.35,
) -> TrafficModel:
    """Calibra a penalidade de ar sujo (`0 < gap_ahead_s < threshold_s`) no treino."""
    with_gaps = add_gap_ahead(laps)
    prepared, _ = prepare_laps_with_degradation(with_gaps)
    train = prepared[
        prepared["season"].isin(train_seasons)
        & prepared["pace_residual_s"].notna()
        & ~prepared["is_level_lap"]
        & prepared["gap_ahead_s"].notna()
        & (prepared["gap_ahead_s"] > 0)
    ]
    dirty = train[train["gap_ahead_s"] < threshold_s]
    clear = train[train["gap_ahead_s"] >= threshold_s]
    if len(dirty) >= 10 and len(clear) >= 10:
        penalty = max(
            0.0,
            float(dirty["pace_residual_s"].mean() - clear["pace_residual_s"].mean()),
        )
    else:
        penalty = 0.05
    return TrafficModel(
        threshold_s=float(threshold_s),
        dirty_air_penalty_s=round(penalty, 6),
        overtake_margin_s=float(overtake_margin_s),
        drs_discount_s=float(drs_discount_s),
        compound_discount_s=float(compound_discount_s),
        min_follow_gap_s=float(min_follow_gap_s),
        n_dirty=int(len(dirty)),
        n_clear=int(len(clear)),
    )


def save_traffic_model(model: TrafficModel, path: Path) -> None:
    rows = [
        {
            "scope": "__global__",
            "threshold_s": model.threshold_s,
            "dirty_air_penalty_s": model.dirty_air_penalty_s,
            "overtake_margin_s": model.overtake_margin_s,
            "drs_discount_s": model.drs_discount_s,
            "compound_discount_s": model.compound_discount_s,
            "min_follow_gap_s": model.min_follow_gap_s,
            "n_dirty": model.n_dirty,
            "n_clear": model.n_clear,
        }
    ]
    for circuit, margin in sorted(model.circuit_margins.items()):
        rows.append(
            {
                "scope": circuit,
                "threshold_s": model.threshold_s,
                "dirty_air_penalty_s": model.dirty_air_penalty_s,
                "overtake_margin_s": margin,
                "drs_discount_s": model.drs_discount_s,
                "compound_discount_s": model.compound_discount_s,
                "min_follow_gap_s": model.min_follow_gap_s,
                "n_dirty": model.n_dirty,
                "n_clear": model.n_clear,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def load_traffic_model(path: Path) -> TrafficModel | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    global_row = frame[frame["scope"] == "__global__"]
    row = global_row.iloc[0] if not global_row.empty else frame.iloc[0]
    margins = {
        str(r["scope"]): float(r["overtake_margin_s"])
        for _, r in frame.iterrows()
        if str(r["scope"]) != "__global__"
    }
    return TrafficModel(
        threshold_s=float(row["threshold_s"]),
        dirty_air_penalty_s=float(row["dirty_air_penalty_s"]),
        overtake_margin_s=float(row["overtake_margin_s"]),
        drs_discount_s=float(row["drs_discount_s"]),
        compound_discount_s=float(row["compound_discount_s"]),
        min_follow_gap_s=float(row["min_follow_gap_s"]),
        n_dirty=int(row["n_dirty"]),
        n_clear=int(row["n_clear"]),
        circuit_margins=margins,
    )


@dataclass(frozen=True)
class EngineArtifacts:
    calibrator: QuantileCalibrator | None
    noise: NoiseModel | None
    failure_lap_fractions: np.ndarray | None
    traffic: TrafficModel | None = None

    @property
    def calibrated(self) -> bool:
        return self.calibrator is not None and self.noise is not None


def load_engine_artifacts(
    train_season: int = 2023,
    output_dir: Path = OUTPUT_DIR,
) -> EngineArtifacts:
    """Carrega calibração, ruído, falha e tráfego; tolera arquivos ausentes."""
    # Recalibração removida: o artefato não é mais aplicado (ver docstring).
    calibrator = None
    noise = load_noise_model(output_dir / "engine_noise.csv")
    traffic = load_traffic_model(output_dir / "engine_traffic.csv")
    try:
        results = race_results(train_season)
        fractions = empirical_failure_lap_fractions(results)
    except Exception:  # sem cache e sem rede: mantém a falha uniforme
        fractions = None
    return EngineArtifacts(
        calibrator=calibrator,
        noise=noise,
        failure_lap_fractions=(
            fractions if fractions is not None and len(fractions) else None
        ),
        traffic=traffic,
    )
