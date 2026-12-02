"""Nível 3 — motor de Monte Carlo sem Safety Car.

Estado inicial: Sakhir 2024, volta 20 (todos os 20 pilotos ativos). Política
fixa: replay da estratégia observada. O motor roda 100, 1.000 e 10.000
rollouts, registra o custo e compara a distribuição simulada com o resultado
real:

- cobertura do intervalo de 95% de posição final;
- probabilidade simulada do vencedor real;
- tempo restante de corrida do vencedor real;
- teste de que a distribuição não é degenerada.

O teste de 2025 não é usado; 2024 é validação.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.jolpica import race_results
from src.data.preprocess import prepare_laps_with_degradation
from src.models.failures import fit_failure_model
from src.models.lap_time import MODEL_TARGET, PACE_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.state import build_state
from src.config import JOLPICA_CIRCUITS

SEASON, EVENT, CUT_LAP = 2024, "Sakhir Grand Prix", 20
ROLLOUT_COUNTS = (100, 1_000, 10_000)
SEED = 0
MAIN_ROLLOUTS = 10_000


def load_models():
    """Treina/recupera os três modelos usados pelo motor."""
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared, curves = prepare_laps_with_degradation(laps)
    train = prepared[
        (prepared["split"] == "train") & prepared[MODEL_TARGET].notna() & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv")
    best = grid.iloc[0]
    params = {
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "n_estimators": int(best["n_estimators"]),
    }
    lap_model = QuantileLapTimeModel(params=params, target=MODEL_TARGET).fit(train)

    loss_train = extract_pit_losses(laps[laps["season"] == 2023])
    pit_fits, _ = fit_loss_by_circuit(loss_train)
    failure_model = fit_failure_model(race_results(2023))
    return laps, lap_model, pit_fits, failure_model, curves


def real_outcome(laps: pd.DataFrame) -> pd.DataFrame:
    raw = laps[(laps["season"] == SEASON) & (laps["event"] == EVENT)].copy()
    total = int(raw["laps_total"].iloc[0])
    rows = []
    for driver, group in raw.groupby("driver"):
        group = group.sort_values("lap_number")
        last = group.iloc[-1]
        remaining = group.loc[group["lap_number"] > CUT_LAP, "lap_time_s"].sum()
        rows.append(
            {
                "driver": driver,
                "real_position": int(last["position"]),
                "laps_completed": int(last["lap_number"]),
                "finished": int(last["lap_number"]) == total,
                "real_remaining_time_s": float(remaining),
            }
        )
    return pd.DataFrame(rows)


def summary_table(output, real: pd.DataFrame, state) -> pd.DataFrame:
    final = output.final_position
    retired = output.retired_lap >= 0
    rows = []
    for index, driver in enumerate(output.drivers):
        positions = final[:, index]
        finished = output.retired_lap[:, index] < 0
        # Posição é comparada condicionada a terminar; abandonos entram em
        # p_dnf e, se misturados, alargariam o intervalo artificialmente.
        positions_finished = positions[finished] if finished.any() else positions
        low, high = np.percentile(positions_finished, [2.5, 97.5])
        real_row = real[real["driver"] == driver].iloc[0]
        actual_position = int(real_row["real_position"])
        simulated_remaining = output.cumulative_time_s[:, index] - state.drivers[index].cum_time_s
        remaining_finished = simulated_remaining[finished]
        rows.append(
            {
                "driver": driver,
                "start_position": state.drivers[index].position,
                "real_position": actual_position,
                "sim_mean_position": round(float(positions_finished.mean()), 2),
                "sim_median_position": float(np.median(positions_finished)),
                "position_q05": float(np.percentile(positions_finished, 5)),
                "position_q95": float(np.percentile(positions_finished, 95)),
                "p_podium": round(float(np.mean(positions <= 3)), 4),
                "p_points": round(float(np.mean(positions <= 10)), 4),
                "p_dnf": round(float(np.mean(retired[:, index])), 4),
                "real_position_percentile": round(float(np.mean(positions_finished <= actual_position)), 4),
                "covered_95": bool(low <= actual_position <= high),
                "n_finished": int(finished.sum()),
                "sim_mean_remaining_s": round(float(remaining_finished.mean()), 2)
                if len(remaining_finished) else float("nan"),
                "sim_sd_remaining_s": round(float(remaining_finished.std()), 2)
                if len(remaining_finished) else float("nan"),
                "real_remaining_time_s": round(float(real_row["real_remaining_time_s"]), 2)
                if real_row["finished"]
                else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("real_position", ignore_index=True)


def plot_positions(summary: pd.DataFrame, output, real: pd.DataFrame,
                   state, winner: str, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axis = axes[0]
    order = summary.sort_values("real_position")
    y = np.arange(len(order))
    axis.hlines(y, order["position_q05"], order["position_q95"],
                color="#9bb7d4", linewidth=3)
    axis.scatter(order["sim_mean_position"], y, color="#4c72b0",
                 label="média simulada (IC 95%)", zorder=3, s=24)
    axis.scatter(order["real_position"], y, color="#c44e52",
                 marker="x", label="posição real", zorder=4, s=40)
    axis.set_yticks(y)
    axis.set_yticklabels(order["driver"], fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("posição final")
    axis.set_title("Posição final — simulado vs. real (Sakhir 2024)")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)

    axis = axes[1]
    index = output.drivers.index(winner)
    # Remove o gap inicial e condiciona a quem terminou: abandonos truncam a
    # distribuição e não são comparáveis ao tempo completo real.
    finished = output.retired_lap[:, index] < 0
    remaining = (
        output.cumulative_time_s[finished, index] - state.drivers[index].cum_time_s
    )
    real_remaining = float(real.loc[real["driver"] == winner, "real_remaining_time_s"].iloc[0])
    axis.hist(remaining, bins=60, density=True, color="#4c72b0", alpha=0.6)
    axis.axvline(real_remaining, color="#c44e52", linewidth=2,
                 label=f"real: {real_remaining:.1f} s")
    axis.set_xlabel("tempo restante de corrida (s)")
    axis.set_ylabel("densidade")
    axis.set_title(f"Tempo restante do vencedor ({winner})")
    axis.legend(fontsize=9)
    axis.grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    laps, lap_model, pit_fits, failure_model, curves = load_models()
    artifacts = load_engine_artifacts()
    print(
        "Motor: quantis crus (recalibração removida), "
        f"ruído {'correlacionado' if artifacts.noise else 'independente'}, "
        f"volta de falha {'empírica' if artifacts.failure_lap_fractions is not None else 'uniforme'}."
    )
    state = build_state(laps, SEASON, EVENT, CUT_LAP, curves=curves)
    real = real_outcome(laps)
    print(f"Estado: {EVENT} {SEASON}, volta {CUT_LAP}/{state.laps_total}, "
          f"{len(state.drivers)} pilotos, pista seca")
    print("Plano restante (piloto: {volta: composto}):")
    for driver in state.drivers:
        print(f"  {driver.driver:3s} {driver.pit_plan}")

    policy = ReplayPolicy()
    outputs = {}
    timing = []
    for count in ROLLOUT_COUNTS:
        print(f"\nRodando {count} rollouts...")
        output = simulate_race(
            state, lap_model, pit_fits, failure_model, policy,
            n_rollouts=count, seed=SEED,
            calibrator=artifacts.calibrator,
            noise=artifacts.noise,
            failure_lap_fractions=artifacts.failure_lap_fractions,
            deg_curves=curves,
            traffic=artifacts.traffic,
        )
        outputs[count] = output
        timing.append(
            {
                "n_rollouts": count,
                "runtime_s": round(output.runtime_s, 3),
                "rollouts_per_second": round(count / output.runtime_s, 1),
            }
        )
        print(f"  {output.runtime_s:.2f} s "
              f"({count / output.runtime_s:.1f} rollouts/s)")

    timing_table = pd.DataFrame(timing)
    print("\nCusto computacional:")
    print(timing_table.to_string(index=False))

    main_output = outputs[MAIN_ROLLOUTS]
    summary = summary_table(main_output, real, state)
    print("\nResumo (10.000 rollouts):")
    print(summary.to_string(index=False))

    winner = str(summary.iloc[0]["driver"])
    winner_probability = float(np.mean(main_output.final_position[:, main_output.drivers.index(winner)] == 1))
    coverage = float(summary["covered_95"].mean())
    distinct = int(np.unique(main_output.final_position).size)
    print(f"\nPlausibilidade: vencedor real = {winner}; "
          f"P(vencer) = {winner_probability:.3f}; "
          f"cobertura do IC 95% = {coverage:.0%}; "
          f"posições distintas = {distinct}/20")

    timing_table.to_csv(OUTPUT_DIR / "level3_timing.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "level3_summary.csv", index=False)
    pd.DataFrame(main_output.final_position, columns=main_output.drivers).to_parquet(
        OUTPUT_DIR / "level3_final_positions.parquet", index=False
    )
    plot_positions(summary, main_output, real, state, winner,
                   OUTPUT_DIR / "level3_positions.png")
    print("\nArquivos gerados em outputs/: level3_timing.csv, level3_summary.csv, "
          "level3_final_positions.parquet, level3_positions.png")


if __name__ == "__main__":
    main()
