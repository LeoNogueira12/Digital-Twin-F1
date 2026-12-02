"""Análise de sensibilidade do Nível 4 (L1 ±0,02 s/volta no combustível; P1 ±3 s no pit)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import FUEL_EFFECT_S_PER_LAP, OUTPUT_DIR, PROCESSED_DIR
from src.data.jolpica import race_results
from src.data.preprocess import prepare_laps_with_degradation
from src.models.failures import fit_failure_model
from src.models.lap_time import MODEL_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.scoring import expected_points
from src.simulation.state import build_state
from src.simulation.strategies import Strategy, apply_strategy, fixed_strategies
from src.simulation.support import fit_tyre_support

ROLLOUTS = 400
SEED = 31


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--targets", default="ZHO,VER")
    args = parser.parse_args()
    targets = [t.strip().upper() for t in args.targets.split(",") if t.strip()]

    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared, curves = prepare_laps_with_degradation(laps)
    train = prepared[
        (prepared["split"] == "train") & prepared[MODEL_TARGET].notna() & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv").iloc[0]
    lap_model = QuantileLapTimeModel(
        params={
            "max_depth": int(grid["max_depth"]),
            "learning_rate": float(grid["learning_rate"]),
            "n_estimators": int(grid["n_estimators"]),
        },
        target=MODEL_TARGET,
    ).fit(train)
    pit_fits, _ = fit_loss_by_circuit(extract_pit_losses(laps[laps["season"] == 2023]))
    failure_model = fit_failure_model(race_results(2023))
    artifacts = load_engine_artifacts()
    support = fit_tyre_support(laps, 2023, "Sakhir")

    state = build_state(laps, 2024, "Sakhir Grand Prix", 20, curves=curves)
    source = make_source(
        args.rollouts,
        len(state.drivers),
        state.laps_total,
        state.lap,
        SEED,
        noise=artifacts.noise,
        level_laps=level_laps_from_state(state),
    )

    regimes = [
        ("baseline", FUEL_EFFECT_S_PER_LAP, 0.0),
        ("fuel_minus_0.02", FUEL_EFFECT_S_PER_LAP - 0.02, 0.0),
        ("fuel_plus_0.02", FUEL_EFFECT_S_PER_LAP + 0.02, 0.0),
        ("pit_minus_3s", FUEL_EFFECT_S_PER_LAP, -3.0),
        ("pit_plus_3s", FUEL_EFFECT_S_PER_LAP, 3.0),
    ]

    rows = []
    for target in targets:
        candidates = [
            s
            for s in fixed_strategies(state, target, (30, 35, 40), ("HARD", "SOFT"), support=support)
            if s.in_support and s.name != "observado"
        ]
        baseline_best = None
        for regime_name, fuel_rate, pit_shift in regimes:
            res_list = []
            for strat in candidates:
                sim_state = apply_strategy(state, strat)
                out = simulate_race(
                    sim_state,
                    lap_model,
                    pit_fits,
                    failure_model,
                    ReplayPolicy(),
                    n_rollouts=args.rollouts,
                    seed=SEED,
                    source=source,
                    noise=artifacts.noise,
                    failure_lap_fractions=artifacts.failure_lap_fractions,
                    deg_curves=curves,
                    fuel_s_per_lap=fuel_rate,
                    pit_shift_s=pit_shift,
                )
                idx = out.drivers.index(target)
                pos = out.final_position[:, idx]
                res_list.append(
                    {
                        "strategy": strat.name,
                        "mean_pos": float(np.mean(pos)),
                        "exp_pts": float(np.mean(expected_points(pos))),
                    }
                )
            df_r = pd.DataFrame(res_list).sort_values("mean_pos")
            best = df_r.iloc[0]
            if regime_name == "baseline":
                baseline_best = str(best["strategy"])
            hard35 = df_r[df_r["strategy"] == "parar_35_hard"]["mean_pos"]
            soft35 = df_r[df_r["strategy"] == "parar_35_soft"]["mean_pos"]
            gap_hs = float(soft35.iloc[0] - hard35.iloc[0]) if (len(hard35) and len(soft35)) else float("nan")
            rows.append(
                {
                    "target": target,
                    "regime": regime_name,
                    "fuel_s_per_lap": round(fuel_rate, 4),
                    "pit_shift_s": pit_shift,
                    "best_strategy": str(best["strategy"]),
                    "best_mean_pos": round(float(best["mean_pos"]), 3),
                    "best_exp_pts": round(float(best["exp_pts"]), 3),
                    "soft35_minus_hard35_pos": round(gap_hs, 3),
                    "same_best_as_baseline": bool(str(best["strategy"]) == baseline_best),
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_DIR / "level4_sensitivity.csv", index=False)
    print(out_df.to_string(index=False))
    print("\nArquivo: outputs/level4_sensitivity.csv")


if __name__ == "__main__":
    main()
