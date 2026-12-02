"""Validação multi-corrida do motor (2024), com score próprio.

O Nível 3 original validava uma corrida e um corte, olhando cobertura de 95%.
Cobertura alta pode ser só intervalo largo. Aqui usamos as três corridas de
2024 e três voltas de corte por corrida, e avaliamos:

- RPS (rank probability score) da distribuição de posição;
- log score da posição real, com suavização de Laplace;
- cobertura de 95% condicionada a terminar;
- histograma de ranks (percentil da posição real), que deve ser uniforme.

O teste de 2025 continua intocado.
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
from src.evaluation.engine_eval import real_final_positions as _real_final_positions
from src.evaluation.engine_eval import score_rollouts
from src.models.failures import empirical_failure_lap_fractions, fit_failure_model
from src.models.lap_time import MODEL_TARGET, PACE_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.noise import load_noise_model
from src.simulation.policy import AgePolicy, ReplayPolicy, fit_age_policy
from src.simulation.state import build_state

SEASON = 2024
CIRCUITS = ("Sakhir", "Catalunya", "Silverstone")
CUT_FRACTIONS = (0.25, 0.45, 0.65)
ROLLOUTS = 500
SEED = 31


def load_models():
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
    pit_fits, _ = fit_loss_by_circuit(
        extract_pit_losses(laps[laps["season"] == 2023])
    )
    failure_model = fit_failure_model(race_results(2023))
    return laps, model, pit_fits, failure_model, curves


def real_final_positions(laps: pd.DataFrame, event: str) -> dict[str, int]:
    return _real_final_positions(laps, SEASON, event)


def score_state(
    output,
    state,
    real_positions: dict[str, int],
    n_positions: int,
) -> pd.DataFrame:
    del state  # mantido na assinatura por compatibilidade com o laço abaixo
    return score_rollouts(
        output,
        real_positions,
        n_positions,
        include_top10=True,
        include_rank_percentile=True,
    )


def grid_positions(race: pd.DataFrame) -> dict[str, float]:
    """Posição de largada (volta 1) por piloto."""
    first = race[race["lap_number"] == 1].dropna(subset=["position"])
    return first.set_index("driver")["position"].astype(float).to_dict()


def calibration_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Confiabilidade por grupo: previsto vs. observado para P(top 10).

    O agregado esconde o erro por faixa de pelotão. Aqui agrupamos por faixa de
    posição de largada e por equipe e reportamos a probabilidade média prevista
    de top 10, a frequência observada, o Brier e a cobertura do IC 95%.
    """
    frame = table.copy()
    frame["grid_bucket"] = pd.cut(
        frame["grid_position"],
        bins=[0, 5, 10, 15, 20],
        labels=["1-5", "6-10", "11-15", "16-20"],
    )
    rows = []
    for kind, column in (("largada", "grid_bucket"), ("equipe", "team")):
        for group, data in frame.groupby(column, observed=True):
            if len(data) < 5:
                continue
            predicted = data["p_top10"].to_numpy(dtype=float)
            observed = data["observed_top10"].to_numpy(dtype=bool)
            rows.append(
                {
                    "group_type": kind,
                    "group": str(group),
                    "n": int(len(data)),
                    "mean_predicted_top10": float(predicted.mean()),
                    "observed_top10": float(observed.mean()),
                    "brier_top10": float(np.mean((predicted - observed) ** 2)),
                    "coverage_95": float(data["covered_95"].mean()),
                    "mean_rank_percentile": float(data["rank_percentile"].mean()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original",
        action="store_true",
        help="desligar ruído/erro de nível/falha empírica (motor original)",
    )
    args = parser.parse_args()
    suffix = "" if not args.original else "_original"

    laps, model, pit_fits, failure_model, curves = load_models()
    noise = None if args.original else load_noise_model(OUTPUT_DIR / "engine_noise.csv")
    failure_fractions = (
        None
        if args.original
        else empirical_failure_lap_fractions(race_results(2023))
    )
    print(
        f"Motor {'original' if args.original else 'corrigido'}"
        f" — {ROLLOUTS} rollouts por estado.",
        flush=True,
    )
    policies = {"replay": ReplayPolicy()}
    detail = []
    for circuit in CIRCUITS:
        race = laps[(laps["season"] == SEASON) & (laps["circuit"] == circuit)]
        if race.empty:
            continue
        if race["compound"].isin(["INTERMEDIATE", "WET"]).any():
            print(f"  {circuit:12s} ignorado (D3: corrida mista INTERMEDIATE/WET)", flush=True)
            continue
        event = str(race["event"].iloc[0])
        total = int(race["laps_total"].iloc[0])
        real = real_final_positions(laps, event)
        grid = grid_positions(race)
        local_policies = dict(policies)
        local_policies["idade"] = fit_age_policy(laps, (2023,), circuit)
        print(
            f"  π_b {circuit}: "
            + ", ".join(
                f"{k}={v:.0f}" for k, v in local_policies["idade"].summary().items()
            ),
            flush=True,
        )
        for fraction in CUT_FRACTIONS:
            cut = max(2, min(total - 2, int(round(fraction * total))))
            state = build_state(laps, SEASON, event, cut, curves=curves)
            for name, policy in local_policies.items():
                source = make_source(
                    ROLLOUTS, len(state.drivers), state.laps_total, state.lap,
                    SEED + cut, noise=noise,
                    level_laps=level_laps_from_state(state),
                )
                output = simulate_race(
                    state,
                    model,
                    pit_fits,
                    failure_model,
                    policy,
                    n_rollouts=ROLLOUTS,
                    source=source,
                    failure_lap_fractions=failure_fractions,
                    deg_curves=curves,
                )
                scored = score_state(output, state, real, len(state.drivers))
                scored["team"] = scored["driver"].map(
                    {driver.driver: driver.team for driver in state.drivers}
                )
                scored["grid_position"] = scored["driver"].map(grid)
                scored.insert(0, "policy", name)
                scored.insert(0, "cut_lap", cut)
                scored.insert(0, "event", event)
                scored.insert(0, "circuit", circuit)
                detail.append(scored)
                print(
                    f"{circuit:12s} corte {cut:2d}/{total} {name:6s}: "
                    f"RPS {scored['rps'].mean():.3f}, "
                    f"log {scored['log_score'].mean():.3f}, "
                    f"cobertura {scored['covered_95'].mean():.0%}",
                    flush=True,
                )

    table = pd.concat(detail, ignore_index=True)
    summary = (
        table.groupby(["policy", "circuit", "event", "cut_lap"])
        .agg(
            rps=("rps", "mean"),
            log_score=("log_score", "mean"),
            coverage_95=("covered_95", "mean"),
            p_dnf=("p_dnf", "mean"),
        )
        .reset_index()
    )
    print("\nResumo multi-corrida:")
    print(summary.to_string(index=False))
    for name, group in table.groupby("policy"):
        print(
            f"\n{name}: RPS {group['rps'].mean():.3f}, "
            f"log score {group['log_score'].mean():.3f}, "
            f"cobertura {group['covered_95'].mean():.0%}, "
            f"viés médio (sim − real) "
            f"{(group['sim_mean_position'] - group['real_position']).mean():+.2f}."
        )

    hist_rows = []
    bins = np.linspace(0, 1, 11)
    for (policy_name, circuit), group in table.groupby(["policy", "circuit"]):
        counts, _ = np.histogram(group["rank_percentile"], bins=bins)
        for index, count in enumerate(counts):
            hist_rows.append(
                {
                    "policy": policy_name,
                    "circuit": circuit,
                    "bin_low": round(float(bins[index]), 2),
                    "bin_high": round(float(bins[index + 1]), 2),
                    "count": int(count),
                }
            )
    histogram = pd.DataFrame(hist_rows)
    groups = pd.concat(
        [
            data.assign(policy=policy)
            for policy, data in table.groupby("policy")
            for data in [calibration_groups(data)]
            if len(data)
        ],
        ignore_index=True,
    )
    groups.to_csv(OUTPUT_DIR / "calibration_by_group.csv", index=False)
    print("\nCalibração por grupo (P(top 10)):")
    print(groups.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table.to_csv(
        OUTPUT_DIR / f"level3_validation_multi_detail{suffix}.csv", index=False
    )
    summary.to_csv(OUTPUT_DIR / f"level3_validation_multi{suffix}.csv", index=False)
    histogram.to_csv(OUTPUT_DIR / f"level3_rank_histogram{suffix}.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"replay": "#4c72b0", "idade": "#c44e52"}
    for policy_name, group in summary.groupby("policy"):
        axes[0].bar(
            group["circuit"] + "\n" + group["cut_lap"].astype(str),
            group["rps"],
            color=colors.get(policy_name, "#888888"),
            alpha=0.7 if policy_name == "replay" else 0.45,
            label=policy_name,
        )
    axes[0].set_ylabel("RPS (menor é melhor)")
    axes[0].set_title("Score por corrida e corte")
    axes[0].tick_params(axis="x", labelsize=7)
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)

    centers = (bins[:-1] + bins[1:]) / 2
    for (policy_name, circuit), group in histogram.groupby(["policy", "circuit"]):
        axes[1].plot(
            centers, group["count"], marker="o", markersize=3,
            linestyle="--" if policy_name == "idade" else "-",
            label=f"{circuit}/{policy_name}",
        )
    axes[1].axhline(
        len(table) / 10 / (len(CIRCUITS) * 2), color="gray", linestyle="--",
        linewidth=1,
    )
    axes[1].set_xlabel("percentil da posição real")
    axes[1].set_ylabel("contagem")
    axes[1].set_title("Histograma de ranks")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"level3_validation_multi{suffix}.png", dpi=150
    )
    plt.close(figure)

    # Diagrama de confiabilidade por grupo: se o simulador for calibrado,
    # os pontos ficam na diagonal previsto = observado; a cobertura deve
    # ficar perto de 95% em todas as faixas, não só na média.
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    markers = {"largada": "o", "equipe": "^"}
    for policy_name, data in groups.groupby("policy"):
        for kind, subset in data.groupby("group_type"):
            axes[0].scatter(
                subset["mean_predicted_top10"],
                subset["observed_top10"],
                marker=markers.get(kind, "o"),
                alpha=0.75,
                label=f"{policy_name}/{kind}",
                color=colors.get(policy_name, "#888888"),
            )
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    axes[0].set_xlabel("P(top 10) média prevista")
    axes[0].set_ylabel("frequência observada de top 10")
    axes[0].set_title("Confiabilidade por largada/equipe")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=6)

    labels = groups["group_type"].str[:3] + ":" + groups["group"].astype(str)
    axes[1].bar(
        labels + "/" + groups["policy"].str[:2],
        groups["coverage_95"],
        color=[colors.get(p, "#888888") for p in groups["policy"]],
        alpha=0.7,
    )
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("cobertura do IC 95%")
    axes[1].set_title("Cobertura por grupo (nominal 95%)")
    axes[1].tick_params(axis="x", labelsize=5, rotation=70)
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "calibration_by_group.png", dpi=150)
    plt.close(figure)

    print(
        f"\nArquivos: outputs/level3_validation_multi{suffix}.csv, "
        f"level3_validation_multi_detail{suffix}.csv, "
        f"level3_rank_histogram{suffix}.csv, "
        f"level3_validation_multi{suffix}.png"
    )


if __name__ == "__main__":
    main()
