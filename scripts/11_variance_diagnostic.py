"""Diagnóstico da variância do motor: sd do tempo acumulado × horizonte.

Roda VER sem pit e sem falha a partir de Sakhir 2024 volta 20. Se o ruído de
cada volta fosse independente, o sd cresceria com sqrt(n); o passeio aleatório
do ritmo fazia crescer muito mais. Este script registra a curva corrigida.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.preprocess import prepare_laps_with_degradation
from src.models.failures import BetaBinomialFailureModel
from src.config import FUEL_EFFECT_S_PER_LAP
from src.models.lap_time import MODEL_TARGET, PACE_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.state import build_state

HORIZONS = (4, 8, 16, 28, 37)
ROLLOUTS = 2_000
SEED = 123


def load_model() -> tuple[QuantileLapTimeModel, dict]:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared, curves = prepare_laps_with_degradation(laps)
    train = prepared[
        (prepared["split"] == "train") & prepared[MODEL_TARGET].notna() & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv")
    best = grid.iloc[0]
    model = QuantileLapTimeModel(
        params={
            "max_depth": int(best["max_depth"]),
            "learning_rate": float(best["learning_rate"]),
            "n_estimators": int(best["n_estimators"]),
        },
        target=MODEL_TARGET,
    ).fit(train)
    return model, curves


def main() -> None:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    model, curves = load_model()
    state = deepcopy(build_state(laps, 2024, "Sakhir Grand Prix", 20, curves=curves))
    for driver in state.drivers:
        driver.pit_plan = {}
    artifacts = load_engine_artifacts()
    pit_fits, _ = fit_loss_by_circuit(
        extract_pit_losses(laps[laps["season"] == 2023])
    )
    no_failure = BetaBinomialFailureModel(0.0, 1.0, 0.0, 1.0, {}, {})
    target = state.drivers[0]

    rows = []
    for horizon in HORIZONS:
        source = make_source(
            ROLLOUTS, len(state.drivers), state.laps_total, state.lap, SEED,
            noise=artifacts.noise,
            level_laps=level_laps_from_state(state),
        )
        output = simulate_race(
            state,
            model,
            pit_fits,
            no_failure,
            ReplayPolicy(),
            n_rollouts=ROLLOUTS,
            source=source,
            stop_lap=state.lap + horizon,
            deg_curves=curves,
            calibrator=artifacts.calibrator,
        )
        index = output.drivers.index(target.driver)
        delta = (
            output.cumulative_time_s[:, index] - target.cum_time_s
        )
        raw_mean = float(delta.mean() / horizon)
        # Ritmo em base "tanque cheio": soma de volta o combustível queimado.
        mean_lap = state.lap + (horizon + 1) / 2
        corrected_mean = raw_mean + FUEL_EFFECT_S_PER_LAP * (mean_lap - 1)
        rows.append(
            {
                "horizon_laps": horizon,
                "mean_s": float(delta.mean()),
                "mean_lap_s": raw_mean,
                "mean_lap_corrected_s": corrected_mean,
                "mean_tyre_age": float(target.tyre_life + horizon / 2),
                "sd_s": float(delta.std()),
                "sd_over_sqrt_h": float(delta.std() / np.sqrt(horizon)),
            }
        )
        print(
            f"horizonte {horizon:2d}: ritmo {raw_mean:.3f} s (corrigido "
            f"{corrected_mean:.3f} s, idade ~{target.tyre_life + horizon / 2:.0f}); "
            f"sd {delta.std():.3f} s ({delta.std() / np.sqrt(horizon):.3f} s/√volta)"
        )

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "level3_variance.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slope = float(table["sd_s"].iloc[-1] / np.sqrt(HORIZONS[-1]))
    grid = np.linspace(0, max(HORIZONS), 100)
    figure, axis = plt.subplots(figsize=(5.2, 3.6))
    axis.plot(table["horizon_laps"], table["sd_s"], "o-", label="simulado")
    axis.plot(grid, slope * np.sqrt(grid), "--", label="√n (ruído independente)")
    axis.set_xlabel("voltas simuladas")
    axis.set_ylabel("sd do tempo acumulado (s)")
    axis.set_title("Correção do passeio aleatório — VER sem pit/falha")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "level3_variance.png", dpi=150)
    plt.close(figure)
    print("Arquivos: outputs/level3_variance.csv, level3_variance.png")


if __name__ == "__main__":
    main()
