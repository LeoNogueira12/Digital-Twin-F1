"""Nível 1b — XGBoost probabilístico comparado ao baseline polinomial.

Protocolo (README, decisões 1 e 5):
- treino: 2023; validação: 2024; teste (2025) **não é tocado** aqui;
- alvo: ritmo acima do nível fixo do carro na corrida (`pace_above_level_s`),
  porque o nível absoluto muda entre temporadas e nem o baseline nem o XGBoost
  podem conhecê-lo antecipadamente. O tempo absoluto é reconstruído somando o
  nível `car_level_s`, que é informação legítima de `S_t`. O alvo anterior
  (mediana móvel) cancelava a degradação e foi substituído;
- baseline: polinômio por (corrida, composto) + offsets de piloto, ajustado no
  treino e aplicado a 2024;
- XGBoost: regressão quantílica, hiperparâmetros escolhidos na validação pelo
  pinball loss médio (scoring rule própria para previsão probabilística);
- métricas: MAE/RMSE do ponto, pinball loss, cobertura e largura do intervalo
  de 80%, com IC 95% por bootstrap de clusters (circuito + piloto).

Saídas em `outputs/`: métricas, grade de hiperparâmetros, métricas por
circuito, diferenças com IC, previsões e gráfico de calibração.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import (
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    OUTPUT_DIR,
    PROCESSED_DIR,
    XGB_PARAM_GRID,
    XGB_QUANTILES,
)
from src.data.preprocess import add_causal_car_level, prepare_laps_with_degradation
from src.evaluation.baselines import predict_baseline
from src.evaluation.metrics import (
    gaussian_quantiles,
    interval_metrics,
    mae,
    paired_cluster_bootstrap,
    pinball_loss,
    rmse,
)
from src.models.calibration import fit_cqr_calibration, fit_quantile_calibration
from src.models.degradation import fit_baseline_by
from src.models.lap_time import (
    CATEGORICAL_FEATURES,
    FEATURES_CAUSAL,
    FEATURES_NO_IDENTITY,
    MODEL_TARGET,
    NUMERIC_FEATURES,
    PACE_TARGET,
    QuantileLapTimeModel,
    build_features,
)

INPUT = PROCESSED_DIR / "laps.parquet"
QUANTILES = XGB_QUANTILES


def pinball_metric(y: np.ndarray, predictions: np.ndarray) -> float:
    return pinball_loss(y, predictions, QUANTILES)


def grid_search(
    train: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Avalia a grade na validação, selecionando pelo pinball loss médio."""
    y = valid["lap_time_corrected_s"].to_numpy(dtype=float)
    anchor = (
        valid["car_level_s"] + valid["deg_curve_s"]
    ).to_numpy(dtype=float)
    rows = []
    for values in itertools.product(*XGB_PARAM_GRID.values()):
        params = dict(zip(XGB_PARAM_GRID, values))
        model = QuantileLapTimeModel(params=params, target=MODEL_TARGET).fit(train)
        absolute = anchor[:, None] + model.predict(valid)
        score = pinball_metric(y, absolute)
        rows.append({**params, "pinball_s": round(score, 4)})
        print(f"  {params} -> pinball={score:.4f}")

    table = pd.DataFrame(rows).sort_values("pinball_s", ignore_index=True)
    best = {
        "max_depth": int(table.loc[0, "max_depth"]),
        "learning_rate": float(table.loc[0, "learning_rate"]),
        "n_estimators": int(table.loc[0, "n_estimators"]),
    }
    return best, table


def plot_calibration(
    y: np.ndarray,
    xgb_quantiles: np.ndarray,
    baseline_quantiles: np.ndarray,
    path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))

    axis = axes[0]
    for label, predictions, color in (
        ("XGBoost", xgb_quantiles, "#c44e52"),
        ("Polinômio", baseline_quantiles, "#4c72b0"),
    ):
        empirical = [float(np.mean(y <= predictions[:, j])) for j in range(len(QUANTILES))]
        axis.plot(QUANTILES, empirical, "o-", color=color, label=label)
    axis.plot([0, 1], [0, 1], "k--", linewidth=1, label="calibração perfeita")
    axis.set_xlabel("quantil nominal")
    axis.set_ylabel("fração de voltas abaixo do quantil")
    axis.set_title("Calibração dos quantis — validação 2024")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)

    axis = axes[1]
    bins = np.linspace(-3, 3, 81)
    axis.hist(y - xgb_quantiles[:, QUANTILES.index(0.5)], bins=bins,
              density=True, alpha=0.55, color="#c44e52", label="XGBoost")
    axis.hist(y - baseline_quantiles[:, QUANTILES.index(0.5)], bins=bins,
              density=True, alpha=0.55, color="#4c72b0", label="Polinômio")
    axis.set_xlabel("resíduo do ponto (s)")
    axis.set_ylabel("densidade")
    axis.set_title("Resíduos pontuais")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    laps, curves = prepare_laps_with_degradation(pd.read_parquet(INPUT))
    print(f"Curvas de degradação ajustadas: {len(curves)}")
    train = laps[laps["split"] == "train"]
    valid = laps[laps["split"] == "valid"]

    # O baseline não sabe prever um par (corrida, composto) sem ajuste no treino.
    # Além disso, as voltas que definem o nível do carro têm alvo 0 por
    # construção e saem dos dois conjuntos: não são previsão de ritmo, são a base.
    train = train[train[MODEL_TARGET].notna() & ~train["is_level_lap"]].copy()
    print("\nAjustando baseline polinomial por (corrida, composto)...")
    baseline_fits = fit_baseline_by(
        train, ("event", "compound"), target_column=MODEL_TARGET
    )
    seen_pairs = set(baseline_fits.keys())
    valid_pairs = pd.Series(
        list(zip(valid["event"].astype(str), valid["compound"].astype(str))),
        index=valid.index,
    )
    comparable = (
        valid_pairs.isin(seen_pairs)
        & valid[MODEL_TARGET].notna()
        & ~valid["is_level_lap"]
    )
    excluded = int((~comparable).sum())
    valid = valid.loc[comparable].copy()
    print(f"Treino usável: {len(train)} voltas | validação usável: {len(valid)} "
          f"(excluídas {excluded} voltas sem nível, de base ou de grupo ausente no treino)")

    baseline_delta, baseline_sigma = predict_baseline(valid, baseline_fits)
    anchor = (valid["car_level_s"] + valid["deg_curve_s"]).to_numpy(dtype=float)
    baseline_point = anchor + baseline_delta
    baseline_quantiles = gaussian_quantiles(baseline_point, baseline_sigma, QUANTILES)
    print(f"  grupos ajustados: {sorted(baseline_fits)}")

    print("\nGrade do XGBoost (seleção pelo pinball loss na validação):")
    best_params, grid_table = grid_search(train, valid)
    print(f"  escolhidos: {best_params}")

    model = QuantileLapTimeModel(params=best_params, target=MODEL_TARGET).fit(train)
    xgb_quantiles = anchor[:, None] + model.predict(valid)
    xgb_median = xgb_quantiles[:, QUANTILES.index(0.5)]

    # Baselines que faltavam: âncora + delta marginal (ingênuo) e Random
    # Forest com quantis residuais. O objetivo não é vencer o XGBoost, mas
    # mostrar quanto do ganho vem de features e quanto é só o nível da âncora.
    train_delta = train[MODEL_TARGET].to_numpy(dtype=float)
    naive_offsets = np.quantile(train_delta, QUANTILES)
    naive_quantiles = anchor[:, None] + naive_offsets
    naive_point = anchor + float(np.median(train_delta))

    train_features, levels = build_features(train)
    valid_features, _ = build_features(valid, levels)

    def rf_matrix(frame: pd.DataFrame) -> pd.DataFrame:
        matrix = frame[list(NUMERIC_FEATURES)].copy()
        for column in CATEGORICAL_FEATURES:
            codes = pd.Categorical(
                frame[column].astype("string"), categories=levels[column]
            ).codes
            matrix[column + "_code"] = codes
        return matrix.astype(float)

    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        max_features=0.7,
        random_state=0,
        n_jobs=4,
    )
    rf.fit(rf_matrix(train_features), train_delta)
    rf_train_pred = rf.predict(rf_matrix(train_features))
    rf_residuals = train_delta - rf_train_pred
    rf_offsets = np.quantile(rf_residuals, QUANTILES)
    rf_delta = rf.predict(rf_matrix(valid_features))
    rf_quantiles = anchor[:, None] + rf_delta[:, None] + rf_offsets
    rf_point = anchor + rf_delta + float(np.median(rf_residuals))

    y = valid["lap_time_corrected_s"].to_numpy(dtype=float)
    low, high = QUANTILES.index(0.10), QUANTILES.index(0.90)
    xgb_cov, xgb_width = interval_metrics(y, xgb_quantiles[:, low], xgb_quantiles[:, high])
    base_cov, base_width = interval_metrics(
        y, baseline_quantiles[:, low], baseline_quantiles[:, high]
    )

    metrics_table = pd.DataFrame(
        [
            {
                "model": "xgboost_quantile",
                "mae_s": round(mae(y, xgb_median), 4),
                "rmse_s": round(rmse(y, xgb_median), 4),
                "pinball_s": round(pinball_metric(y, xgb_quantiles), 4),
                "coverage_80": round(xgb_cov, 4),
                "width_80_s": round(xgb_width, 4),
            },
            {
                "model": "polinomio_baseline",
                "mae_s": round(mae(y, baseline_point), 4),
                "rmse_s": round(rmse(y, baseline_point), 4),
                "pinball_s": round(pinball_metric(y, baseline_quantiles), 4),
                "coverage_80": round(base_cov, 4),
                "width_80_s": round(base_width, 4),
            },
            {
                "model": "naive_ancora",
                "mae_s": round(mae(y, naive_point), 4),
                "rmse_s": round(rmse(y, naive_point), 4),
                "pinball_s": round(pinball_metric(y, naive_quantiles), 4),
                "coverage_80": round(
                    interval_metrics(
                        y,
                        naive_quantiles[:, low],
                        naive_quantiles[:, high],
                    )[0],
                    4,
                ),
                "width_80_s": round(
                    interval_metrics(
                        y,
                        naive_quantiles[:, low],
                        naive_quantiles[:, high],
                    )[1],
                    4,
                ),
            },
            {
                "model": "random_forest",
                "mae_s": round(mae(y, rf_point), 4),
                "rmse_s": round(rmse(y, rf_point), 4),
                "pinball_s": round(pinball_metric(y, rf_quantiles), 4),
                "coverage_80": round(
                    interval_metrics(
                        y,
                        rf_quantiles[:, low],
                        rf_quantiles[:, high],
                    )[0],
                    4,
                ),
                "width_80_s": round(
                    interval_metrics(
                        y,
                        rf_quantiles[:, low],
                        rf_quantiles[:, high],
                    )[1],
                    4,
                ),
            },
        ]
    )
    print("\nMétricas na validação (2024, tempo absoluto):")
    print(metrics_table.to_string(index=False))

    clusters = (valid["circuit"].astype(str) + "|" + valid["driver"].astype(str)).to_numpy()
    comparisons = []
    for baseline_name, baseline_point_pred, baseline_quantile_pred in (
        ("polinomio", baseline_point, baseline_quantiles),
        ("naive", naive_point, naive_quantiles),
        ("random_forest", rf_point, rf_quantiles),
    ):
        for metric_name, metric, pred_a, pred_b in (
            ("mae", mae, xgb_median, baseline_point_pred),
            ("rmse", rmse, xgb_median, baseline_point_pred),
            ("pinball", pinball_metric, xgb_quantiles, baseline_quantile_pred),
        ):
            diff, lower, upper = paired_cluster_bootstrap(
                y, pred_a, pred_b, clusters, metric,
                reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED,
            )
            comparisons.append(
                {
                    "baseline": baseline_name,
                    "metric": metric_name,
                    "diff_xgb_minus_baseline": round(diff, 4),
                    "ci95_low": round(lower, 4),
                    "ci95_high": round(upper, 4),
                    "significant": bool(lower > 0 or upper < 0),
                }
            )
    comparison_table = pd.DataFrame(comparisons)
    print("\nDiferença XGBoost − baseline (IC 95%, bootstrap por circuito+piloto):")
    print(comparison_table.to_string(index=False))

    by_circuit = (
        pd.DataFrame(
            {
                "circuit": valid["circuit"].astype(str),
                "abs_xgb": np.abs(y - xgb_median),
                "abs_base": np.abs(y - baseline_point),
            }
        )
        .groupby("circuit")
        .agg(n_laps=("abs_xgb", "size"),
             mae_xgb_s=("abs_xgb", "mean"),
             mae_baseline_s=("abs_base", "mean"))
        .reset_index()
    )
    by_circuit[["mae_xgb_s", "mae_baseline_s"]] = by_circuit[
        ["mae_xgb_s", "mae_baseline_s"]
    ].round(4)

    grid_table.round(4).to_csv(OUTPUT_DIR / "level1b_grid.csv", index=False)
    metrics_table.to_csv(OUTPUT_DIR / "level1b_metrics.csv", index=False)
    comparison_table.to_csv(OUTPUT_DIR / "level1b_bootstrap.csv", index=False)
    by_circuit.to_csv(OUTPUT_DIR / "level1b_metrics_by_circuit.csv", index=False)
    plot_calibration(y, xgb_quantiles, baseline_quantiles,
                     OUTPUT_DIR / "level1b_calibration.png")

    predictions = valid[[
        "season", "event", "circuit", "driver", "lap_number",
        "compound", "tyre_life", "position", "car_level_s", "deg_curve_s",
    ]].copy()
    predictions["lap_time_corrected_s"] = y
    predictions["pace_above_level_s"] = valid[PACE_TARGET].to_numpy(dtype=float)
    predictions["pace_residual_s"] = valid[MODEL_TARGET].to_numpy(dtype=float)
    predictions["delta_true_s"] = predictions["pace_residual_s"]
    predictions["baseline_point_s"] = baseline_point
    predictions["baseline_sigma_s"] = baseline_sigma
    for index, quantile in enumerate(QUANTILES):
        label = f"xgb_q{int(round(quantile * 100)):02d}"
        predictions[label] = xgb_quantiles[:, index]
    predictions.to_parquet(OUTPUT_DIR / "level1b_predictions.parquet", index=False)

    print("\nMétricas de MAE por circuito:")
    print(by_circuit.to_string(index=False))

    # L6/L7: Avaliação causal (nível apenas até a volta anterior, sem oráculo) + ablação.
    seen_compounds = set(train["compound"].dropna().astype(str))
    causal_valid = add_causal_car_level(laps[laps["split"] == "valid"].copy(), curves)
    seen_mask = causal_valid["compound"].astype(str).isin(seen_compounds)
    causal_eval = causal_valid[
        seen_mask & causal_valid["car_level_s"].notna() & causal_valid["deg_curve_s"].notna()
    ].copy()
    y_causal = causal_eval["lap_time_corrected_s"].to_numpy(dtype=float)
    anchor_causal = (causal_eval["car_level_s"] + causal_eval["deg_curve_s"]).to_numpy(dtype=float)

    q10_idx = QUANTILES.index(0.10)
    median_idx = QUANTILES.index(0.50)
    q90_idx = QUANTILES.index(0.90)
    ablation_rows = []
    for label, feats in (
        ("completo", NUMERIC_FEATURES + CATEGORICAL_FEATURES),
        ("sem_identidade", FEATURES_NO_IDENTITY),
        ("causal_sem_pos_id", FEATURES_CAUSAL),
    ):
        m_abl = QuantileLapTimeModel(
            params=best_params, target=MODEL_TARGET, features=tuple(feats)
        ).fit(train)
        q_abl = anchor_causal[:, None] + m_abl.predict(causal_eval)
        cov, width = interval_metrics(y_causal, q_abl[:, q10_idx], q_abl[:, q90_idx])
        ablation_rows.append(
            {
                "variant": label,
                "mae_s": round(mae(y_causal, q_abl[:, median_idx]), 4),
                "rmse_s": round(rmse(y_causal, q_abl[:, median_idx]), 4),
                "pinball_s": round(pinball_metric(y_causal, q_abl), 4),
                "coverage_80": round(cov, 4),
                "width_80_s": round(width, 4),
            }
        )
        if label == "completo":
            # Split intercalado (::2 calibra, 1::2 avalia) evita desvio de
            # distribuição entre os primeiros e últimos circuitos na tabela.
            cal_mask = np.arange(len(causal_eval)) % 2 == 0
            eval_mask = ~cal_mask
            cqr = fit_cqr_calibration(
                y_causal[cal_mask],
                q_abl[cal_mask, q10_idx],
                q_abl[cal_mask, q90_idx],
                alpha=0.20,
            )
            q_cal = q_abl[eval_mask].copy()
            q_cal[:, q10_idx], q_cal[:, q90_idx] = cqr.transform(
                q_cal[:, q10_idx], q_cal[:, q90_idx]
            )
            cov_c, width_c = interval_metrics(y_causal[eval_mask], q_cal[:, q10_idx], q_cal[:, q90_idx])
            ablation_rows.append(
                {
                    "variant": "completo_conformal_holdout",
                    "mae_s": round(mae(y_causal[eval_mask], q_cal[:, median_idx]), 4),
                    "rmse_s": round(rmse(y_causal[eval_mask], q_cal[:, median_idx]), 4),
                    "pinball_s": round(pinball_metric(y_causal[eval_mask], q_cal), 4),
                    "coverage_80": round(cov_c, 4),
                    "width_80_s": round(width_c, 4),
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUTPUT_DIR / "level1b_causal_ablation.csv", index=False)
    print("\nAvaliação causal (nível sem futuro) e ablação de features:")
    print(ablation_df.to_string(index=False))
    print("\nArquivos gerados em outputs/: level1b_metrics.csv, "
          "level1b_bootstrap.csv, level1b_metrics_by_circuit.csv, "
          "level1b_grid.csv, level1b_calibration.png, level1b_predictions.parquet, "
          "level1b_causal_ablation.csv")


if __name__ == "__main__":
    main()
