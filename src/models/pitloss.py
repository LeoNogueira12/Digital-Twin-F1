"""Perda de pit em pista, medida nas voltas de entrada e saída.

A duração do Jolpica é o tempo total **na pit lane**, não a perda relativa a
continuar na pista: o carro ainda percorre a via de boxes e a volta de saída.
Aqui medimos a perda como

    (tempo da volta de entrada - ritmo limpo local)
  + (tempo da volta de saída   - ritmo limpo local),

usando apenas pits em bandeira verde. O ritmo limpo local é a mediana das
voltas verdes, sem pit, até 4 voltas antes e 5 depois do pit. Isso é a perda
em pista que o motor deve somar; a duração da pit lane continua sendo o alvo
do Nível 2, mas não é usada como perda no simulador.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FUEL_EFFECT_S_PER_LAP, PIT_MIN_SAMPLES
from src.models.degradation import StintCurve, curve_values
from src.models.pitstop import PitStopDistribution, fit_distribution


def extract_pit_losses(
    laps: pd.DataFrame,
    deg_curves: dict[tuple[str, str], StintCurve] | None = None,
    fuel_s_per_lap: float = FUEL_EFFECT_S_PER_LAP,
) -> pd.DataFrame:
    """Extrai uma linha por pit verde com a perda em pista medida.

    Quando `deg_curves` é informado, corrige as voltas limpas pelo efeito do
    combustível e pela curva física do pneu antes de calcular o baseline local,
    evitando que a troca de pneu velho para novo contamine a perda medida.
    """
    rows = []
    for (season, event, circuit), race in laps.groupby(
        ["season", "event", "circuit"]
    ):
        for driver, history in race.groupby("driver"):
            history = history.sort_values("lap_number")
            pit_in = history["pit_in"].fillna(False).astype(bool)
            for _, pit in history[pit_in].iterrows():
                if str(pit.get("track_status")) != "1":
                    continue
                lap = int(pit["lap_number"])
                out = history[history["lap_number"] == lap + 1]
                if out.empty or str(out.iloc[0]["track_status"]) != "1":
                    continue
                if not bool(out.iloc[0].get("pit_out", False)):
                    # O carro não saiu na volta seguinte: evento inconsistente.
                    continue

                clean = history[
                    (history["track_status"] == "1")
                    & ~history["pit_in"].fillna(False).astype(bool)
                    & ~history["pit_out"].fillna(False).astype(bool)
                ].copy()
                window = clean[
                    ((clean["lap_number"] < lap) & (clean["lap_number"] >= lap - 4))
                    | ((clean["lap_number"] > lap + 1) & (clean["lap_number"] <= lap + 5))
                ]
                if window.empty:
                    continue
                if deg_curves:
                    base_vals = (
                        window["lap_time_s"].to_numpy(dtype=float)
                        + fuel_s_per_lap * (window["lap_number"].to_numpy(dtype=float) - 1.0)
                    )
                    for i, row_w in enumerate(window.itertuples()):
                        if pd.notna(row_w.compound) and pd.notna(row_w.tyre_life):
                            base_vals[i] -= float(
                                curve_values(
                                    deg_curves, str(circuit), str(row_w.compound), [float(row_w.tyre_life)], strict=False
                                )[0]
                            )
                    baseline_base = float(np.nanmedian(base_vals))
                    if not np.isfinite(baseline_base):
                        continue
                    in_curve = float(
                        curve_values(
                            deg_curves, str(circuit), str(pit.get("compound")), [float(pit.get("tyre_life", 1.0))], strict=False
                        )[0]
                    ) if pd.notna(pit.get("compound")) and pd.notna(pit.get("tyre_life")) else 0.0
                    out_comp = out.iloc[0].get("compound")
                    out_curve = float(
                        curve_values(
                            deg_curves, str(circuit), str(out_comp), [1.0], strict=False
                        )[0]
                    ) if pd.notna(out_comp) else 0.0
                    expected_in = baseline_base - fuel_s_per_lap * (lap - 1.0) + in_curve
                    expected_out = baseline_base - fuel_s_per_lap * lap + out_curve
                    loss = float(pit["lap_time_s"] - expected_in + out.iloc[0]["lap_time_s"] - expected_out)
                    baseline = baseline_base
                else:
                    baseline = float(window["lap_time_s"].median())
                    if not np.isfinite(baseline):
                        continue
                    loss = float(pit["lap_time_s"] + out.iloc[0]["lap_time_s"] - 2 * baseline)
                if not np.isfinite(loss):
                    continue
                rows.append(
                    {
                        "season": int(season),
                        "event": event,
                        "circuit": circuit,
                        "driver": driver,
                        "team": pit.get("team"),
                        "pit_lap": lap,
                        "compound": pit.get("compound"),
                        "loss_s": loss,
                        "baseline_s": float(baseline),
                    }
                )
    return pd.DataFrame(rows)


def pit_race_effect_sd(losses: pd.DataFrame) -> float:
    """Desvio padrão entre corridas da perda média de pit (efeito aleatório de corrida)."""
    if losses.empty or "event" not in losses.columns:
        return 0.0
    race_means = losses.groupby(["season", "event"])["loss_s"].mean()
    if len(race_means) < 2:
        return 0.0
    return float(race_means.std(ddof=1))


def pit_team_offsets(
    losses: pd.DataFrame,
    prior_strength: float = 15.0,
) -> dict[str, float]:
    """Deslocamento de perda de pit por equipe com encolhimento bayesiano."""
    if losses.empty or "team" not in losses.columns or losses["team"].isna().all():
        return {}
    work = losses.dropna(subset=["team", "loss_s"]).copy()
    if work.empty:
        return {}
    circuit_means = work.groupby("circuit")["loss_s"].transform("mean")
    work["residual"] = work["loss_s"] - circuit_means
    offsets: dict[str, float] = {}
    for team, group in work.groupby("team"):
        n = len(group)
        offsets[str(team)] = float(group["residual"].sum() / (n + prior_strength))
    return offsets


def fit_loss_by_circuit(
    losses: pd.DataFrame,
    min_samples: int = PIT_MIN_SAMPLES,
) -> tuple[dict[str, PitStopDistribution], PitStopDistribution]:
    """Ajusta a perda por circuito, com fallback agregado do treino."""
    values = losses["loss_s"].to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 5:
        raise ValueError("poucas perdas de pit para ajustar")
    fallback = fit_distribution(values, label="agregado")
    fits: dict[str, PitStopDistribution] = {}
    for circuit, group in losses.groupby("circuit"):
        values = group["loss_s"].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if len(values) < min_samples:
            fits[str(circuit)] = fallback
        else:
            fits[str(circuit)] = fit_distribution(values, label=str(circuit))
    return fits, fallback


def summary_table(
    fits: dict[str, PitStopDistribution],
    fallback: PitStopDistribution,
) -> pd.DataFrame:
    rows = []
    for circuit, fit in sorted(fits.items()):
        rows.append(
            {
                "circuit": circuit,
                "n_pits": fit.n,
                "shape": round(fit.shape, 4),
                "loc": round(fit.loc, 4),
                "scale": round(fit.scale, 4),
                "mean_loss_s": round(fit.mean(), 3),
                "p90_loss_s": round(fit.quantile(0.90), 3),
                "used_fallback": fit is fallback,
            }
        )
    return pd.DataFrame(rows)
