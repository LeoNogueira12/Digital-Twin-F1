"""Protocolo final: 2025 (reutilizado) e 2026 (teste limpo).

Histórico: a primeira execução (v3) consumiu 2025 com o motor ainda sem
degradação. Depois da correção, 2025 não é mais um teste limpo — qualquer
reavaliação nele é **reutilizada** e deve ser reportada como tal. 2026, que não
guiou nenhuma decisão, é o teste limpo. O script registra as duas execuções no
`final_protocol.json`, com versão do pipeline e status.

O modelo é reajustado em 2023+2024 (mais suporte de idade de pneu) e aplicado
congelado a 2025/2026. Mede, por corrida e corte:

- RPS e log score da distribuição de posição final;
- cobertura do intervalo de 95% condicionada a terminar;
- histograma de percentis da posição real (deve ser uniforme).

Três motores são avaliados sobre o mesmo teste, pré-registrados antes da
execução: o **original** (ruído independente, falha uniforme), o **corrigido**
(choque comum/AR(1) estimado fora da amostra, incerteza de nível sorteada e
hazard de falha empírico) e o **corrigido_sc** (o mesmo, com SC/VSC amostrado
do modelo 4b). A recalibração de quantis foi removida — ela piorava 2025 e
reduzia a cobertura em 2026. Dois tipos de rival são avaliados lado a lado:
**replay** (estratégia observada, que usa o futuro dos rivais e serve aos
contrafactuais) e **idade** (π_b, limiar de idade do pneu ajustado no treino,
que é a validação honesta como previsor).

O protocolo roda uma vez: o arquivo `outputs/final_protocol.json` registra a
execução e uma nova execução exige `--force` explícito.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.jolpica import race_results
from src.data.preprocess import (
    add_car_level,
    add_degradation_curve,
    prepare_laps,
    prepare_laps_with_degradation,
)
from src.models.degradation import fit_stint_curves
from src.evaluation.engine_eval import real_final_positions, score_rollouts
from src.evaluation.metrics import finished_drivers
from src.models.calibration import empirical_coverage
from src.models.failures import empirical_failure_lap_fractions, fit_failure_model
from src.models.safety_car import fit_safety_car_model, load_global_hazard
from src.models.lap_time import MODEL_TARGET, PACE_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.noise import load_noise_model, stint_ids
from src.simulation.policy import ReplayPolicy, fit_age_policy
from src.simulation.state import build_state

CIRCUITS = ("Sakhir", "Catalunya", "Silverstone")
CUT_FRACTIONS = (0.3, 0.5, 0.7)
ROLLOUTS = 500
SEED = 2025
SEASONS = {2025: "reutilizado", 2026: "avaliado_2x"}


def load_models(train_through: int = 2024):
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared = prepare_laps(laps)
    train_rows = prepared[
        (prepared["season"] <= train_through) & ~prepared["is_level_lap"]
    ]
    curves = fit_stint_curves(train_rows)
    prepared = add_degradation_curve(add_car_level(prepared, curves=curves), curves)
    train = prepared[
        (prepared["season"] <= train_through)
        & prepared[MODEL_TARGET].notna()
        & ~prepared["is_level_lap"]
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
        extract_pit_losses(laps[laps["season"] <= train_through])
    )
    failure_model = fit_failure_model(race_results(2023))
    return laps, prepared, model, pit_fits, failure_model, curves


def score_state(
    output,
    real_positions: dict[str, int],
    n_positions: int,
    real_finished_set: set[str] | None = None,
) -> pd.DataFrame:
    return score_rollouts(
        output,
        real_positions,
        n_positions,
        real_finished_set=real_finished_set or set(real_positions),
        include_rank_percentile=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--train-through", type=int, default=2024)
    parser.add_argument("--pipeline-version", default="v4")
    parser.add_argument(
        "--status", default="pos_correcao_degradacao",
        help="rótulo do estágio (ex.: pre_correcao_degradacao)",
    )
    args = parser.parse_args()

    registry = OUTPUT_DIR / "final_protocol.json"
    if registry.exists() and not args.force:
        raise SystemExit(
            f"{registry} já registra uma execução do protocolo final. O teste de "
            "2025 deve ser usado uma única vez; use --force somente se houver "
            "motivo documentado."
        )

    laps, prepared_refit, model, pit_fits, failure_model, curves = load_models(
        args.train_through
    )
    noise = load_noise_model(OUTPUT_DIR / "engine_noise.csv")
    failure_fractions = empirical_failure_lap_fractions(race_results(2023))
    sc_model = fit_safety_car_model(laps, global_hazard=load_global_hazard())
    variants = {
        "original": {"noise": None, "failure_lap_fractions": None, "sc": False},
        "corrigido": {
            "noise": noise,
            "failure_lap_fractions": failure_fractions,
            "sc": False,
        },
        "corrigido_sc": {
            "noise": noise,
            "failure_lap_fractions": failure_fractions,
            "sc": True,
        },
    }
    detail = []
    for season, role in SEASONS.items():
        for circuit in CIRCUITS:
            race = laps[(laps["season"] == season) & (laps["circuit"] == circuit)]
            if race.empty:
                print(f"[skip] {season} {circuit}: sem dados", flush=True)
                continue
            event = str(race["event"].iloc[0])
            total = int(race["laps_total"].iloc[0])
            raw_race = laps[(laps["season"] == season) & (laps["event"] == event)]
            real = real_final_positions(laps, season, event)
            finishers = finished_drivers(raw_race)
            age_policy = fit_age_policy(laps, (2023, 2024), circuit)
            policies = {"replay": ReplayPolicy(), "idade": age_policy}
            for fraction in CUT_FRACTIONS:
                cut = max(2, min(total - 2, int(round(fraction * total))))
                state = build_state(laps, season, event, cut, curves=curves)
                sc_plan = sc_model.sample_plan(
                    args.rollouts, state.laps_total, state.lap, circuit,
                    SEED + 100 + cut,
                )
                for name, settings in variants.items():
                    for policy_name, policy in policies.items():
                        source = make_source(
                            args.rollouts, len(state.drivers), state.laps_total,
                            state.lap, SEED + cut, noise=settings["noise"],
                            level_laps=level_laps_from_state(state),
                        )
                        output = simulate_race(
                            state, model, pit_fits, failure_model, policy,
                            n_rollouts=args.rollouts, source=source,
                            sc_plan=sc_plan if settings["sc"] else None,
                            failure_lap_fractions=settings["failure_lap_fractions"],
                            deg_curves=curves,
                        )
                        scored = score_state(
                            output, real, len(state.drivers), finishers
                        )
                        scored.insert(0, "policy", policy_name)
                        scored.insert(0, "variant", name)
                        scored.insert(0, "cut_lap", cut)
                        scored.insert(0, "event", event)
                        scored.insert(0, "circuit", circuit)
                        scored.insert(0, "season", season)
                        scored.insert(0, "role", role)
                        detail.append(scored)
                print(
                    f"{role:12s} {season} {circuit:12s} corte {cut:2d}/{total}",
                    flush=True,
                )

    # Cobertura dos quantis de tempo de volta fora da amostra. A recalibração
    # foi removida; a tabela documenta a cobertura dos quantis crus e a largura.
    prepared = prepared_refit
    quantiles = model.quantiles
    coverage_rows = []
    for season, role in SEASONS.items():
        subset = prepared[
            (prepared["season"] == season) & prepared[MODEL_TARGET].notna()
        ].copy()
        if subset.empty:
            continue
        # O motor fixa o nível persistente do stint; a cobertura relevante é a
        # do erro dentro do stint.
        subset["stint"] = stint_ids(subset)
        raw = model.predict(subset)
        raw_frame = pd.DataFrame(
            raw,
            index=subset.index,
            columns=[f"q{int(round(q * 100)):02d}" for q in model.quantiles],
        )
        # Demeana só o erro (o motor fixa o nível persistente do stint).
        index_median = model.quantiles.index(0.50)
        error = subset[MODEL_TARGET] - raw_frame.iloc[:, index_median]
        error = error - error.groupby(
            [subset["event"], subset["driver"], subset["stint"]]
        ).transform("mean")
        y = (
            raw_frame.iloc[:, index_median] + error
        ).to_numpy(dtype=float)
        coverage = empirical_coverage(y, raw, quantiles)
        row = {"role": role, "season": season, "variant": "quantis_crus",
               "n_laps": len(subset)}
        for quantile in (0.10, 0.50, 0.90):
            row[f"coverage_q{int(round(quantile * 100)):02d}"] = coverage[quantile]
        index_low = quantiles.index(0.10)
        index_high = quantiles.index(0.90)
        row["width_80_s"] = float(
            (raw[:, index_high] - raw[:, index_low]).mean()
        )
        coverage_rows.append(row)
    coverage_table = pd.DataFrame(coverage_rows)
    print("\nCobertura dos quantis de tempo de volta (fora da amostra):")
    print(coverage_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    coverage_table.to_csv(
        OUTPUT_DIR / "final_protocol_laptime_coverage.csv", index=False
    )

    table = pd.concat(detail, ignore_index=True)
    # Com todos os pilotos classificados (inclusive abandonados), a média das
    # posições é (K+1)/2 por construção: o viés útil é o erro absoluto e o viés
    # por grupo de posição, não a média global.
    table["bias"] = table["sim_mean_position"] - table["real_position"]
    table["abs_bias"] = table["bias"].abs()
    # Média condicional a o ROLLOUT terminar (não a o piloto real ter
    # terminado): separa o viés de posição do efeito de atribuir a pior
    # posição aos ~5% de rollouts com abandono.
    table["bias_finished"] = (
        table["sim_mean_finished"] - table["real_position"]
    )
    table["bias_dnf_effect"] = (
        table["sim_mean_position"] - table["sim_mean_finished"]
    )
    table["bias_median"] = (
        table["sim_median_position"] - table["real_position"]
    )
    table["position_group"] = pd.cut(
        table["real_position"], [0, 5, 15, 100],
        labels=["frente", "meio", "fundo"],
    )
    summary = (
        table.groupby(["role", "season", "variant", "policy"])
        .agg(
            rps=("rps", "mean"),
            log_score=("log_score", "mean"),
            coverage_95=("covered_95", "mean"),
            p_dnf=("p_dnf", "mean"),
            mae_position=("abs_bias", "mean"),
            bias_finished=("bias_finished", "mean"),
            bias_dnf_effect=("bias_dnf_effect", "mean"),
            bias_median=("bias_median", "mean"),
            n_states=("driver", "size"),
        )
        .reset_index()
    )
    print("\nResumo do protocolo final:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    table.to_csv(OUTPUT_DIR / "final_protocol_detail.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "final_protocol_summary.csv", index=False)

    order = ["original", "corrigido", "corrigido_sc"]
    pivot = summary.pivot_table(
        index=["role", "season", "policy"], columns="variant", values="rps"
    ).reindex(columns=order)
    print("\nRPS médio por papel, política e variante:")
    print(pivot.round(4).to_string())

    # Viés de 2026: a média inclui rollouts com DNF (pior posição); a média
    # condicional a terminar e a mediana separam abandono de erro de nível.
    print("\nViés de posição (simulado − real), 2026:")
    bias = (
        table[table["season"] == 2026]
        .groupby(["circuit", "variant", "policy"], observed=True)
        .agg(
            mae_position=("abs_bias", "mean"),
            bias_finished=("bias_finished", "mean"),
            bias_dnf_effect=("bias_dnf_effect", "mean"),
            bias_median=("bias_median", "mean"),
            p_dnf=("p_dnf", "mean"),
        )
        .reset_index()
    )
    print(bias.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    by_group = (
        table[(table["season"] == 2026) & (table["policy"] == "replay")]
        .groupby(["variant", "position_group"], observed=True)
        .agg(bias=("bias", "mean"), mae=("abs_bias", "mean"), n=("driver", "size"))
        .reset_index()
    )
    print("\n2026 por grupo de posição real (política replay):")
    print(by_group.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    bias.to_csv(OUTPUT_DIR / "final_protocol_bias.csv", index=False)
    by_group.to_csv(OUTPUT_DIR / "final_protocol_bias_groups.csv", index=False)

    bins = np.linspace(0, 1, 11)
    histogram_rows = []
    for (role, variant, policy_name), group in table.groupby(
        ["role", "variant", "policy"]
    ):
        counts, _ = np.histogram(group["rank_percentile"], bins=bins)
        for index, count in enumerate(counts):
            histogram_rows.append(
                {
                    "role": role,
                    "variant": variant,
                    "policy": policy_name,
                    "bin_low": round(float(bins[index]), 2),
                    "bin_high": round(float(bins[index + 1]), 2),
                    "count": int(count),
                }
            )
    histogram = pd.DataFrame(histogram_rows)
    histogram.to_csv(OUTPUT_DIR / "final_protocol_rank_histogram.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = [
        f"{row.season}\n{row.policy}\n{row.variant}" for row in summary.itertuples()
    ]
    axes[0].bar(labels, summary["rps"], color="#4c72b0")
    axes[0].set_ylabel("RPS (menor é melhor)")
    axes[0].set_title("Protocolo final — RPS")
    axes[0].tick_params(axis="x", labelsize=5)
    axes[0].grid(axis="y", alpha=0.2)

    centers = (bins[:-1] + bins[1:]) / 2
    for (role, variant, policy_name), group in histogram.groupby(
        ["role", "variant", "policy"]
    ):
        axes[1].plot(
            centers, group["count"], marker="o",
            label=f"{role[:3]}/{variant}/{policy_name}",
            linewidth=1.1, markersize=3,
        )
    axes[1].axhline(
        len(table) / 10 / summary["variant"].nunique() / 2,
        color="gray", linestyle="--", linewidth=1,
    )
    axes[1].set_xlabel("percentil da posição real")
    axes[1].set_ylabel("contagem")
    axes[1].set_title("Histograma de ranks (uniforme = calibrado)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "final_protocol.png", dpi=150)
    plt.close(figure)

    entry = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": args.pipeline_version,
        "status": args.status,
        "train_through": args.train_through,
        "rollouts_per_state": args.rollouts,
        "seasons": {str(k): v for k, v in SEASONS.items()},
        "variants": order,
        "policies": ["replay", "idade"],
        "calibration": "removida (sem ganho em 2025, cobertura pior em 2026)",
        "note": (
            "2025 reutilizado (consumido na v3); 2026 avaliado duas vezes "
            "(v3 e v4), sem ajuste direto. Nenhum dos dois é teste limpo a "
            "partir daqui. Ver final_protocol_summary.csv"
        ),
    }
    history = []
    if registry.exists():
        previous = json.loads(registry.read_text(encoding="utf-8"))
        history = previous if isinstance(previous, list) else [previous]
        for old in history:
            old.setdefault("pipeline_version", "v3")
            old.setdefault("status", "pre_correcao_degradacao")
            old.setdefault(
                "note",
                "2025 consumido com o motor sem degradação; resultado histórico",
            )
    history.append(entry)
    registry.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        "\nArquivos: outputs/final_protocol_summary.csv, "
        "final_protocol_detail.csv, final_protocol_rank_histogram.csv, "
        "final_protocol.png, final_protocol.json"
    )


if __name__ == "__main__":
    main()
