"""Validação cruzada por corrida (leave-one-race-out) e ablação de identidade.

O teste de 2025 já foi consumido antes da correção da degradação, então ele não
serve mais como teste limpo. Para decisões de modelo, este script usa
**leave-one-race-out** em 2023–2025: cada corrida é prevista por um modelo
treinado nas outras oito (curva de degradação refeita só no treino do fold).

Duas variantes, pré-registradas:

- `completo`: features normais (piloto e equipe entram);
- `sem_identidade`: remove `driver` e `team`, mantendo o nível do carro na
  própria corrida (`car_level_s`). Mede se a hierarquia persistente entre
  temporadas ajuda ou apenas transporta o ranking de 2023 para frente.

Calibração, ruído e distribuição de falha ficam congelados (ajustados em 2024);
os folds que incluem 2024 são, portanto, ligeiramente otimistas. A comparação
entre as duas variantes usa os mesmos folds e os mesmos números aleatórios.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR, canonical_team
from src.data.preprocess import add_car_level, add_degradation_curve, prepare_laps
from src.data.jolpica import race_results
from src.evaluation.engine_eval import real_final_positions as real_positions
from src.evaluation.engine_eval import score_rollouts
from src.models.degradation import fit_stint_curves
from src.models.failures import empirical_failure_lap_fractions, fit_failure_model
from src.models.lap_time import FEATURES, MODEL_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.noise import fit_noise_model
from src.simulation.policy import ReplayPolicy, fit_age_policy
from src.simulation.state import build_state

SEASONS = (2023, 2024, 2025)
CUT_FRACTIONS = (0.3, 0.5, 0.7)
ROLLOUTS = 300
SEED = 77
IDENTITY = ("driver", "team")
ABLATED_FEATURES = tuple(feature for feature in FEATURES if feature not in IDENTITY)
VARIANTS = {"completo": FEATURES, "sem_identidade": ABLATED_FEATURES}


def base_params() -> dict:
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv")
    best = grid.iloc[0]
    return {
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "n_estimators": int(best["n_estimators"]),
    }


def score(
    output, real: dict[str, int], n_positions: int, teams: dict[str, str] | None = None
) -> pd.DataFrame:
    return score_rollouts(
        output,
        real,
        n_positions,
        teams=teams,
        include_rank_percentile=False,
    )


def main() -> None:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared = prepare_laps(laps)
    prepared = prepared[prepared["season"].isin(SEASONS)].copy()
    races = (
        prepared[["season", "event", "circuit"]]
        .drop_duplicates()
        .sort_values(["season", "event"])
        .reset_index(drop=True)
    )
    print(f"Folds: {len(races)} corridas em {SEASONS}. " f"{ROLLOUTS} rollouts/corte.")

    artifacts = load_engine_artifacts()
    crossfit_path = OUTPUT_DIR / "noise_crossfit.parquet"
    crossfit_df = pd.read_parquet(crossfit_path) if crossfit_path.exists() else None
    failure_model = fit_failure_model(race_results(2023))
    failure_fractions = empirical_failure_lap_fractions(race_results(2023))
    params = base_params()
    detail = []

    for fold in races.itertuples():
        raw_race = laps[(laps["season"] == fold.season) & (laps["event"] == fold.event)]
        if raw_race["compound"].isin(["INTERMEDIATE", "WET"]).any():
            print(
                f"fold {int(fold.season)} {fold.circuit:12s} ignorado (D3: corrida mista INTERMEDIATE/WET)",
                flush=True,
            )
            continue
        held = prepared[
            (prepared["season"] == fold.season) & (prepared["event"] == fold.event)
        ]
        train_mask = ~(
            (prepared["season"] == fold.season)
            & (prepared["event"] == fold.event)
        )
        laps_train = laps[
            ~((laps["season"] == fold.season) & (laps["event"] == fold.event))
        ]
        train = prepared[train_mask & ~prepared["is_level_lap"]]
        curves = fit_stint_curves(train)
        pit_fits, _ = fit_loss_by_circuit(
            extract_pit_losses(laps_train[laps_train["season"].isin(SEASONS)], deg_curves=curves)
        )
        fold_noise = artifacts.noise
        if crossfit_df is not None:
            cf_train = crossfit_df[
                ~((crossfit_df["season"] == fold.season) & (crossfit_df["event"] == fold.event))
            ]
            if len(cf_train) >= 10:
                from dataclasses import replace as dc_replace
                fitted_fold_noise = fit_noise_model(cf_train)
                base_lvl_sd = artifacts.noise.level_sd_s if artifacts.noise is not None else 0.0
                fold_noise = dc_replace(fitted_fold_noise, level_sd_s=base_lvl_sd)
        curved = add_degradation_curve(add_car_level(prepared, curves=curves), curves)
        train = curved[
            train_mask & curved[MODEL_TARGET].notna() & ~curved["is_level_lap"]
        ]

        total = int(held["laps_total"].iloc[0])
        real = real_positions(laps, int(fold.season), str(fold.event))
        policies = {
            "replay": ReplayPolicy(),
            "idade": fit_age_policy(laps_train, SEASONS, str(fold.circuit)),
        }
        for name, features in VARIANTS.items():
            model = QuantileLapTimeModel(
                params=params, target=MODEL_TARGET, features=features
            ).fit(train)
            for fraction in CUT_FRACTIONS:
                cut = max(2, min(total - 2, int(round(fraction * total))))
                state = build_state(
                    laps, int(fold.season), str(fold.event), cut, curves=curves
                )
                for policy_name, policy in policies.items():
                    source = make_source(
                        ROLLOUTS, len(state.drivers), state.laps_total, state.lap,
                        SEED + cut, noise=fold_noise,
                        level_laps=level_laps_from_state(state),
                    )
                    output = simulate_race(
                        state, model, pit_fits, failure_model, policy,
                        n_rollouts=ROLLOUTS, source=source,
                        failure_lap_fractions=failure_fractions,
                        deg_curves=curves,
                        traffic=artifacts.traffic,
                    )
                    scored = score(
                        output,
                        real,
                        len(state.drivers),
                        {driver.driver: driver.team for driver in state.drivers},
                    )
                    cut_pos_map = {driver.driver: int(driver.position) for driver in state.drivers}
                    scored["cut_position"] = scored["driver"].map(cut_pos_map)
                    scored["canonical_team"] = scored["team"].map(canonical_team)
                    scored.insert(0, "policy", policy_name)
                    scored.insert(0, "variant", name)
                    scored.insert(0, "cut_lap", cut)
                    scored.insert(0, "event", fold.event)
                    scored.insert(0, "circuit", fold.circuit)
                    scored.insert(0, "season", int(fold.season))
                    detail.append(scored)
        print(
            f"fold {int(fold.season)} {fold.circuit:12s} concluído", flush=True
        )

    table = pd.concat(detail, ignore_index=True)
    table["bias_mean"] = table["sim_mean_position"] - table["real_position"]

    # Recalibração conformal aninhada (V4): para cada corrida avaliada, ajusta
    # a margem apenas nas demais corridas do mesmo (variante, política).
    from src.models.calibration import apply_conformal_margin, fit_conformal_position_margin

    table["conformal_margin"] = 0.0
    table["covered_95_conformal"] = table["covered_95"]
    for (variant, policy), grp in table.groupby(["variant", "policy"]):
        for (race_season, race_event), test_idx in grp.groupby(["season", "event"]).groups.items():
            cal_mask = (
                (table["variant"] == variant)
                & (table["policy"] == policy)
                & ~((table["season"] == race_season) & (table["event"] == race_event))
            )
            cal = table.loc[cal_mask]
            margin = fit_conformal_position_margin(
                cal["interval_low"].to_numpy(),
                cal["interval_high"].to_numpy(),
                cal["real_position"].to_numpy(),
                alpha=0.05,
            )
            lo, hi = apply_conformal_margin(
                table.loc[test_idx, "interval_low"].to_numpy(),
                table.loc[test_idx, "interval_high"].to_numpy(),
                margin,
            )
            real = table.loc[test_idx, "real_position"].to_numpy(dtype=float)
            table.loc[test_idx, "conformal_margin"] = margin
            table.loc[test_idx, "covered_95_conformal"] = (lo <= real) & (real <= hi)

    summary = (
        table.groupby(["variant", "policy", "season"])
        .agg(
            rps=("rps", "mean"),
            log_score=("log_score", "mean"),
            coverage_95=("covered_95", "mean"),
            coverage_95_conformal=("covered_95_conformal", "mean"),
            p_dnf=("p_dnf", "mean"),
            n_states=("driver", "size"),
        )
        .reset_index()
    )
    overall = (
        table.groupby(["variant", "policy"])
        .agg(
            rps=("rps", "mean"),
            log_score=("log_score", "mean"),
            coverage_95=("covered_95", "mean"),
            coverage_95_conformal=("covered_95_conformal", "mean"),
        )
        .reset_index()
    )
    print("\nLeave-one-race-out por temporada:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nAgregado:")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Subgrupos definidos ANTES do resultado (posição no corte e equipe canônica)
    # para evitar regressão à média de agrupar pela posição final real (V2/V6).
    table["cut_bucket"] = pd.cut(
        table["cut_position"],
        bins=[0, 3, 10, 15, 20],
        labels=["1-3", "4-10", "11-15", "16-20"],
    )
    parts = []
    for group_type, column in (("posicao_corte", "cut_bucket"), ("equipe", "canonical_team")):
        part = (
            table.groupby(["variant", "policy", column], observed=True)
            .agg(
                n=("driver", "size"),
                bias_mean=("bias_mean", "mean"),
                coverage_95=("covered_95", "mean"),
                rps=("rps", "mean"),
            )
            .reset_index()
            .rename(columns={column: "group"})
        )
        part.insert(0, "group_type", group_type)
        parts.append(part)
    bias_groups = pd.concat(parts, ignore_index=True)
    print("\nViés por subgrupo pré-resultado (sim − real):")
    print(bias_groups.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    bias_groups.to_csv(OUTPUT_DIR / "crossval_racewise_bias_groups.csv", index=False)

    team_diag = (
        table.groupby(["variant", "policy", "season", "canonical_team"], observed=True)
        .agg(
            n=("driver", "size"),
            bias_mean=("bias_mean", "mean"),
            coverage_95=("covered_95", "mean"),
            rps=("rps", "mean"),
            p_dnf=("p_dnf", "mean"),
            sim_mean_pos=("sim_mean_position", "mean"),
            real_mean_pos=("real_position", "mean"),
        )
        .reset_index()
    )
    team_diag.to_csv(OUTPUT_DIR / "crossval_racewise_team_diag.csv", index=False)

    table.to_csv(OUTPUT_DIR / "crossval_racewise_detail.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "crossval_racewise.csv", index=False)
    overall.to_csv(OUTPUT_DIR / "crossval_racewise_summary.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    seasons = sorted(summary["season"].unique())
    width = 0.35
    for offset, variant in enumerate(VARIANTS):
        values = [
            summary[(summary["variant"] == variant) & (summary["season"] == s)][
                "rps"
            ].mean()
            for s in seasons
        ]
        axes[0].bar(
            np.arange(len(seasons)) + (offset - 0.5) * width,
            values,
            width,
            label=variant,
        )
    axes[0].set_xticks(np.arange(len(seasons)), [str(s) for s in seasons])
    axes[0].set_ylabel("RPS (menor é melhor)")
    axes[0].set_title("Leave-one-race-out por temporada")
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)

    bins = np.linspace(0, 1, 11)
    centers = (bins[:-1] + bins[1:]) / 2
    for variant, group in table.groupby("variant"):
        counts, _ = np.histogram(group["rps"], bins=bins)
        axes[1].plot(centers, counts, marker="o", label=variant)
    axes[1].set_xlabel("RPS")
    axes[1].set_ylabel("contagem")
    axes[1].set_title("Distribuição do RPS por piloto/estado")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "crossval_racewise.png", dpi=150)
    plt.close(figure)
    print(
        "\nArquivos: outputs/crossval_racewise.csv, "
        "crossval_racewise_detail.csv, crossval_racewise_summary.csv, "
        "crossval_racewise.png"
    )


if __name__ == "__main__":
    main()
