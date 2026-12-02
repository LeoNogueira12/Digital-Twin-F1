"""E5 — backtest causal: Δ simulado vs Δ realizado em pares reais."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.jolpica import race_results
from src.data.preprocess import prepare_laps_with_degradation
from src.evaluation.causal_backtest import (
    evaluate_pair,
    find_similar_state_pairs,
    find_teammate_pairs,
    summarize_backtest,
)
from src.models.failures import fit_failure_model
from src.models.lap_time import MODEL_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts

ROLLOUTS = 400
SEED = 21


def load_models():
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
    return laps, lap_model, pit_fits, failure_model, curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--seasons", default="2024", help="temporadas separadas por vírgula")
    args = parser.parse_args()
    seasons = tuple(int(s.strip()) for s in args.seasons.split(",") if s.strip())

    laps, lap_model, pit_fits, failure_model, curves = load_models()
    artifacts = load_engine_artifacts()
    pairs = find_teammate_pairs(laps, seasons=seasons) + find_similar_state_pairs(
        laps, seasons=seasons
    )
    print(f"{len(pairs)} pares em {seasons} (teammate + similar_state).")
    rows = []
    for index, pair in enumerate(pairs):
        print(
            f"  [{index + 1}/{len(pairs)}] {pair.kind} "
            f"{pair.season} {pair.circuit}: {pair.driver_a} vs {pair.driver_b}",
            flush=True,
        )
        rows.append(
            evaluate_pair(
                pair,
                laps,
                lap_model,
                pit_fits,
                failure_model,
                curves,
                artifacts,
                rollouts=args.rollouts,
                seed=SEED + index,
            )
        )
    detail = pd.DataFrame(rows)
    summary = summarize_backtest(detail)
    detail.to_csv(OUTPUT_DIR / "causal_backtest_pairs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "causal_backtest_summary.csv", index=False)
    print("\nResumo (Δ_sim vs Δ_real):")
    print(summary.to_string(index=False))
    print(
        "\nArquivos: outputs/causal_backtest_pairs.csv, "
        "outputs/causal_backtest_summary.csv"
    )


if __name__ == "__main__":
    main()
