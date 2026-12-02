"""Nível 2 — duração de pit stop e probabilidade de abandono.

Fonte: Jolpica/Ergast (ver `src/data/jolpica.py`), porque o OpenF1 não tem
`pit` em 2023 e bloqueou consultas históricas em novembro de 2026.

Pit stop:
- treino 2023, validação 2024, apenas os 3 circuitos do escopo;
- log-normal deslocada por circuito (a log-logística do artigo foi testada e
  rejeitada; ver `src/models/pitstop.py`), com fallback agregado (ajustado no
  treino) para circuitos com menos de `PIT_MIN_SAMPLES` paradas;
- avaliação: KS entre a distribuição ajustada e as paradas de 2024, além de
  média/percentil 90 observados vs. simulados e histogramas.

Falhas:
- treino 2023 em todas as etapas (a taxa de falha é da equipe, não do
  circuito, e 3 etapas dariam poucas largadas por equipe);
- validação 2024 restrita aos 3 circuitos do escopo, como o resto do projeto;
- Beta-Binomial bayesiano por equipe, prior informativo agregado;
- avaliação: Brier e log loss contra a taxa constante do treino, checagem
  preditiva por equipe e gráfico de calibração.

Saídas em `outputs/pitstop_*.csv/png` e `outputs/failure_*.csv/png`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import (
    FAILURE_PRIOR_STRENGTH,
    JOLPICA_CIRCUITS,
    OUTPUT_DIR,
    PIT_MIN_SAMPLES,
    PROCESSED_DIR,
)
from src.data.jolpica import pit_stops, race_results
from src.models.failures import fit_failure_model, summary_table as failure_summary
from src.models.pitloss import (
    extract_pit_losses,
    fit_loss_by_circuit,
    summary_table as loss_summary,
)
from src.models.pitstop import fit_by_circuit, summary_table as pit_summary

SEED = 0
DISPLAY = {"bahrain": "Sakhir", "catalunya": "Catalunya", "silverstone": "Silverstone"}


def pitstop_section() -> None:
    train = pit_stops(2023, JOLPICA_CIRCUITS)
    valid = pit_stops(2024, JOLPICA_CIRCUITS)
    print(f"Pit stops: treino 2023 = {len(train)} | validação 2024 = {len(valid)}")
    print(train.groupby("circuit_id").size().to_string())

    fits, fallback = fit_by_circuit(train, min_samples=PIT_MIN_SAMPLES)
    fit_table = pit_summary(fits, fallback)
    print("\nAjustes (treino 2023):")
    print(fit_table.to_string(index=False))

    rows = []
    for circuit, fit in sorted(fits.items()):
        observed = valid.loc[valid["circuit_id"] == circuit, "duration_s"].to_numpy()
        observed = observed[np.isfinite(observed)]
        if len(observed) == 0:
            continue
        statistic, pvalue = fit.ks_test(observed)
        rng = np.random.default_rng(SEED)
        simulated = fit.sample(rng, size=20_000)
        rows.append(
            {
                "circuit": circuit,
                "n_valid": len(observed),
                "observed_mean_s": round(float(np.mean(observed)), 3),
                "simulated_mean_s": round(float(np.mean(simulated)), 3),
                "observed_p90_s": round(float(np.quantile(observed, 0.90)), 3),
                "simulated_p90_s": round(float(np.quantile(simulated, 0.90)), 3),
                "ks_stat": round(statistic, 4),
                "ks_pvalue": round(pvalue, 4),
            }
        )
    validation = pd.DataFrame(rows)
    print("\nValidação 2024 (distribuição ajustada em 2023):")
    print(validation.to_string(index=False))

    fit_table.to_csv(OUTPUT_DIR / "pitstop_fit.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "pitstop_validation.csv", index=False)
    plot_pitstops(fits, train, valid)

    # Perda em pista: entrada + saída menos duas voltas limpas. É esta perda,
    # não o tempo total na pit lane, que o motor deve somar.
    all_laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    loss_train = extract_pit_losses(all_laps[all_laps["season"] == 2023])
    loss_valid = extract_pit_losses(all_laps[all_laps["season"] == 2024])
    loss_fits, loss_fallback = fit_loss_by_circuit(loss_train)
    loss_table = loss_summary(loss_fits, loss_fallback)
    print("\nPerda de pit em pista (verde, entrada+saída - 2 voltas limpas):")
    print(loss_table.to_string(index=False))

    loss_rows = []
    for circuit, fit in sorted(loss_fits.items()):
        observed = loss_valid.loc[
            loss_valid["circuit"] == circuit, "loss_s"
        ].to_numpy(dtype=float)
        observed = observed[np.isfinite(observed)]
        if len(observed) == 0:
            continue
        statistic, pvalue = fit.ks_test(observed)
        loss_rows.append(
            {
                "circuit": circuit,
                "n_valid": len(observed),
                "observed_mean_loss_s": round(float(np.mean(observed)), 3),
                "simulated_mean_loss_s": round(fit.mean(), 3),
                "ks_stat": round(statistic, 4),
                "ks_pvalue": round(pvalue, 4),
            }
        )
    loss_validation = pd.DataFrame(loss_rows)
    print("\nValidação da perda em 2024 (ajuste em 2023):")
    print(loss_validation.to_string(index=False))
    loss_table.to_csv(OUTPUT_DIR / "pitloss_fit.csv", index=False)
    loss_validation.to_csv(OUTPUT_DIR / "pitloss_validation.csv", index=False)


def plot_pitstops(fits, train: pd.DataFrame, valid: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    circuits = sorted(fits)
    figure, axes = plt.subplots(1, len(circuits), figsize=(4.2 * len(circuits), 3.4))
    if len(circuits) == 1:
        axes = [axes]

    for axis, circuit in zip(axes, circuits):
        fit = fits[circuit]
        train_values = train.loc[train["circuit_id"] == circuit, "duration_s"].to_numpy()
        valid_values = valid.loc[valid["circuit_id"] == circuit, "duration_s"].to_numpy()
        train_values = train_values[np.isfinite(train_values)]
        valid_values = valid_values[np.isfinite(valid_values)]
        rng = np.random.default_rng(SEED)
        simulated = fit.sample(rng, size=20_000)

        upper = float(np.quantile(np.concatenate([train_values, valid_values]), 0.99))
        lower = float(np.quantile(np.concatenate([train_values, valid_values]), 0.01))
        bins = np.linspace(max(0, lower - 2), upper + 2, 50)

        axis.hist(simulated, bins=bins, density=True, alpha=0.35,
                  color="#c44e52", label="simulado (20 mil)")
        axis.hist(valid_values, bins=bins, density=True, alpha=0.55,
                  color="#4c72b0", label="real 2024")
        statistic, pvalue = fit.ks_test(valid_values)
        axis.set_title(
            f"{DISPLAY.get(circuit, circuit)} — n={fit.n}\nKS p={pvalue:.2f}",
            fontsize=9,
        )
        axis.set_xlabel("tempo na pit lane (s)")
        axis.set_ylabel("densidade")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "pitstop_histograms.png", dpi=150)
    plt.close(figure)


def log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    p = np.clip(probabilities, 1e-9, 1 - 1e-9)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def failure_section() -> None:
    train = race_results(2023)
    valid_all = race_results(2024)
    valid = valid_all[valid_all["circuit_id"].isin(JOLPICA_CIRCUITS)]
    print(f"\nFalhas: largadas de treino 2023 = {int(train['started'].sum())} "
          f"(todas as etapas) | validação 2024 = {int(valid['started'].sum())} "
          f"(3 circuitos)")

    model = fit_failure_model(train, prior_strength=FAILURE_PRIOR_STRENGTH)
    posteriors = failure_summary(model, train)
    print("\nPosteriores por equipe (treino 2023):")
    print(posteriors.to_string(index=False))

    valid_started = valid[valid["started"]].copy()
    valid_started["p_failure"] = valid_started["constructor_id"].astype(str).map(
        model.probability
    )
    y = valid_started["failed"].astype(float).to_numpy()
    p = valid_started["p_failure"].to_numpy(dtype=float)

    metrics = pd.DataFrame(
        [
            {
                "model": "beta_binomial_equipe",
                "n_entries": len(y),
                "observed_failures": int(y.sum()),
                "observed_rate": round(float(y.mean()), 4),
                "brier": round(float(np.mean((p - y) ** 2)), 4),
                "log_loss": round(log_loss(y, p), 4),
            },
            {
                "model": "constante_treino",
                "n_entries": len(y),
                "observed_failures": int(y.sum()),
                "observed_rate": round(float(y.mean()), 4),
                "brier": round(float(np.mean((model.prior_rate - y) ** 2)), 4),
                "log_loss": round(log_loss(y, np.full_like(y, model.prior_rate)), 4),
            },
        ]
    )
    print("\nValidação 2024 (probabilidade de abandono por largada):")
    print(metrics.to_string(index=False))

    rng = np.random.default_rng(SEED)
    predictive_rows = []
    for team, group in valid_started.groupby("constructor_id"):
        team = str(team)
        observed = int(group["failed"].sum())
        starts = int(len(group))
        simulated = model.sample_failures(team, starts, rng, reps=20_000)
        low, high = np.percentile(simulated, [2.5, 97.5])
        predictive_rows.append(
            {
                "team": team,
                "starts_valid": starts,
                "observed_failures": observed,
                "predicted_mean_count": round(float(simulated.mean()), 3),
                "pi95_low": int(low),
                "pi95_high": int(high),
                "p_predictive": round(
                    model.predictive_pvalue(team, observed, starts, rng), 4
                ),
            }
        )
    predictive = pd.DataFrame(predictive_rows).sort_values("team", ignore_index=True)
    print("\nChecagem preditiva por equipe (2024):")
    print(predictive.to_string(index=False))

    posteriors.to_csv(OUTPUT_DIR / "failure_posteriors.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "failure_validation.csv", index=False)
    predictive.to_csv(OUTPUT_DIR / "failure_predictive.csv", index=False)
    plot_failures(model, valid_started, predictive)


def plot_failures(model, valid_started: pd.DataFrame, predictive: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axis = axes[0]
    teams = sorted(valid_started["constructor_id"].astype(str).unique())
    observed_rate = (
        valid_started.groupby(valid_started["constructor_id"].astype(str))["failed"]
        .mean()
        .reindex(teams)
    )
    predicted = np.array([model.probability(team) for team in teams])
    intervals = np.array([model.credible_interval(team) for team in teams])
    axis.errorbar(predicted, observed_rate.to_numpy(),
                  yerr=None, xerr=[predicted - intervals[:, 0],
                                   intervals[:, 1] - predicted],
                  fmt="o", color="#4c72b0", ecolor="#9bb7d4", capsize=3)
    limit = max(predicted.max(), float(observed_rate.max())) * 1.15 + 0.01
    axis.plot([0, limit], [0, limit], "k--", linewidth=1, label="calibração perfeita")
    axis.set_xlabel("probabilidade posterior (treino 2023)")
    axis.set_ylabel("taxa observada em 2024")
    axis.set_title("Falhas por equipe — posterior vs. observado")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)

    axis = axes[1]
    order = predictive.sort_values("predicted_mean_count")
    positions = np.arange(len(order))
    axis.errorbar(
        positions,
        order["predicted_mean_count"],
        yerr=[
            order["predicted_mean_count"] - order["pi95_low"],
            order["pi95_high"] - order["predicted_mean_count"],
        ],
        fmt="o", color="#4c72b0", ecolor="#9bb7d4", capsize=3,
        label="previsto (IC 95%)",
    )
    axis.scatter(positions, order["observed_failures"], color="#c44e52",
                 zorder=3, label="observado 2024")
    axis.set_xticks(positions)
    axis.set_xticklabels(order["team"], rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("nº de abandonos nas etapas do escopo")
    axis.set_title("Checagem preditiva — 2024")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "failure_calibration.png", dpi=150)
    plt.close(figure)


def main() -> None:
    pitstop_section()
    failure_section()
    print("\nArquivos gerados em outputs/: pitstop_fit.csv, pitstop_validation.csv, "
          "pitstop_histograms.png, pitloss_fit.csv, pitloss_validation.csv, "
          "failure_posteriors.csv, failure_validation.csv, failure_predictive.csv, "
          "failure_calibration.png")


if __name__ == "__main__":
    main()
