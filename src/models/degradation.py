"""Baseline de degradação do pneu: polinômio por composto (README, Nível 1a).

Modelo: `lap_time_corrected_s ~ c1*t + c2*t^2 + ... + offset_piloto`,
em que `t` é a idade do pneu em voltas. Os offsets por piloto existem porque
ritmo-base varia entre carros; sem eles, o polinômio misturaria degradação com
diferença de carro. É o análogo do polinômio quadrático de Heilmeier et al.
(2020) e serve de baseline contra o qual o XGBoost será medido (Nível 1b).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import POLY_DEGREE, STINT_CURVE_DEGREE

GROUP_COLUMNS = ("season", "event", "compound")


@dataclass(frozen=True)
class FuelEstimate:
    """Efeito estimado do combustível + evolução de pista (s/volta)."""

    circuit: str
    fuel_s_per_lap: float
    se: float
    ci95_low: float
    ci95_high: float
    n_laps: int


@dataclass(frozen=True)
class StintCurve:
    """Curva de degradação identificada **dentro** do stint.

    Estimada com efeitos fixos de (corrida, piloto, stint): o nível de cada
    stint é absorvido pelas dummies e só a variação com a idade do pneu entra
    na curva. É a função `f(idade, composto, circuito)` que o motor soma ao
    nível do carro; sem ela o XGBoost subestima a degradação, porque divide o
    efeito entre `tyre_life` e `lap_number`.
    """

    circuit: str
    compound: str
    coefficients: np.ndarray  # potências 1..grau de tyre_life
    n_laps: int
    rmse: float
    max_life: float = float("nan")  # maior idade observada no ajuste
    is_pooled: bool = False

    def predict(self, tyre_life) -> np.ndarray:
        """Curva dentro do suporte; linear além dele.

        O polinômio de grau 2 achatava a inclinação justamente onde o motor
        extrapola (idade > máximo observado no treino): em Sakhir HARD, a
        inclinação caía de 0,087 s/volta (dentro do stint) para 0,064 em 28
        voltas e 0,046 em 40. Fora do suporte, a curva é estendida em linha
        reta com a inclinação no limite observado, sem deixar a curvatura
        inverter o sinal da degradação.
        """
        t = np.asarray(tyre_life, dtype=float)
        curve = np.zeros_like(t)
        for power, coefficient in enumerate(self.coefficients, start=1):
            curve = curve + coefficient * t**power
        if np.isfinite(self.max_life):
            beyond = t > self.max_life
            if beyond.any():
                base = self._polynomial(np.array([self.max_life]))[0]
                slope = max(self.slope(self.max_life), 0.0)
                curve[beyond] = base + slope * (t[beyond] - self.max_life)
        return curve

    def _polynomial(self, tyre_life) -> np.ndarray:
        t = np.asarray(tyre_life, dtype=float)
        curve = np.zeros_like(t)
        for power, coefficient in enumerate(self.coefficients, start=1):
            curve = curve + coefficient * t**power
        return curve

    def slope(self, tyre_life: float) -> float:
        """Derivada em s/volta na idade informada."""
        return sum(
            power * coefficient * tyre_life ** (power - 1)
            for power, coefficient in enumerate(self.coefficients, start=1)
        )


@dataclass
class DegradationFit:
    """Ajuste polinomial de um grupo (temporada, corrida, composto)."""

    key: tuple
    degree: int
    poly_coefficients: np.ndarray  # potências 1..grau de tyre_life
    intercept: float
    driver_offsets: dict[str, float] = field(default_factory=dict)
    n_laps: int = 0
    rmse: float = float("nan")
    r2: float = float("nan")

    def predict(self, tyre_life, driver: str | None = None) -> np.ndarray:
        t = np.asarray(tyre_life, dtype=float)
        curve = np.full_like(t, self.intercept)
        for power, coefficient in enumerate(self.poly_coefficients, start=1):
            curve = curve + coefficient * t**power
        if driver is not None:
            curve = curve + self.driver_offsets.get(driver, 0.0)
        return curve

    def degradation_rate(self, tyre_life: float) -> float:
        """Derivada em s/volta: perda de ritmo marginal na idade informada."""
        return sum(
            power * coefficient * tyre_life ** (power - 1)
            for power, coefficient in enumerate(self.poly_coefficients, start=1)
        )


def _design_matrix(tyre_life: np.ndarray, drivers: pd.Series, degree: int) -> np.ndarray:
    """Colunas: intercepto, t..t^degree e dummies de piloto (primeiro como base)."""
    polynomial = np.column_stack([tyre_life**power for power in range(1, degree + 1)])
    dummies = pd.get_dummies(drivers, drop_first=True).to_numpy(dtype=float)
    return np.column_stack([np.ones_like(tyre_life), polynomial, dummies])


def fit_group(
    group: pd.DataFrame,
    degree: int = POLY_DEGREE,
    key: tuple | None = None,
    target_column: str = "lap_time_corrected_s",
) -> DegradationFit:
    """Ajusta o polinômio por mínimos quadrados, com offsets por piloto.

    `key` permite ajustar um grupo cujas colunas de identificação não são
    (temporada, corrida, composto) — usado para o baseline que generaliza entre
    temporadas na comparação com o XGBoost (Nível 1b). `target_column` permite
    ajustar no delta em relação ao ritmo recente, o alvo usado no Nível 1b.
    """
    data = group.dropna(subset=[target_column, "tyre_life"])
    drivers = data["driver"].astype(str)
    driver_levels = pd.get_dummies(drivers, drop_first=True).columns.tolist()

    y = data[target_column].to_numpy(dtype=float)
    t = data["tyre_life"].to_numpy(dtype=float)
    X = _design_matrix(t, drivers, degree)

    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    prediction = X @ coefficients

    residual_sum = float(np.sum((y - prediction) ** 2))
    total_sum = float(np.sum((y - y.mean()) ** 2))

    resolved_key = (
        tuple(data[column].iloc[0] for column in GROUP_COLUMNS) if key is None else key
    )
    return DegradationFit(
        key=resolved_key,
        degree=degree,
        poly_coefficients=coefficients[1 : degree + 1],
        intercept=float(coefficients[0]),
        driver_offsets=dict(zip(driver_levels, coefficients[degree + 1 :])),
        n_laps=len(data),
        rmse=float(np.sqrt(residual_sum / len(data))),
        r2=1.0 - residual_sum / total_sum if total_sum > 0 else float("nan"),
    )


def _fit_fuel_subset(data: pd.DataFrame, label: str, min_laps: int) -> FuelEstimate | None:
    """Regressão com efeitos fixos de (temporada, evento, piloto) e offset por composto."""
    sub = data.dropna(subset=["lap_time_s", "lap_number", "tyre_life", "compound"]).copy()
    if sub.empty:
        return None
    cc = sub["circuit"].astype(str) + "|" + sub["compound"].astype(str)
    valid_cc = [name for name, cnt in cc.value_counts().items() if cnt >= min_laps]
    if not valid_cc:
        return None
    sub = sub[cc.isin(valid_cc)].copy()
    sub["lap_m1"] = sub["lap_number"].astype(float) - 1.0

    de = (
        sub["season"].astype(str)
        + "|"
        + sub["event"].astype(str)
        + "|"
        + sub["driver"].astype(str)
    )
    y = (sub["lap_time_s"] - sub.groupby(de)["lap_time_s"].transform("mean")).to_numpy(dtype=float)
    lap_c = -(sub["lap_m1"] - sub.groupby(de)["lap_m1"].transform("mean")).to_numpy(dtype=float)
    cols: list[np.ndarray] = [lap_c]

    cc_sub = sub["circuit"].astype(str) + "|" + sub["compound"].astype(str)
    for circuit_name, c_group in sub.groupby("circuit"):
        c_comps = sorted(c_group["compound"].astype(str).unique())
        for comp in c_comps[1:]:
            ind = ((sub["circuit"].astype(str) == str(circuit_name)) & (sub["compound"].astype(str) == comp)).astype(float)
            cols.append((ind - ind.groupby(de).transform("mean")).to_numpy(dtype=float))

    for name in sorted(valid_cc):
        v = (cc_sub == name).astype(float) * sub["tyre_life"].astype(float)
        cols.append((v - v.groupby(de).transform("mean")).to_numpy(dtype=float))

    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(len(y) - de.nunique() - X.shape[1], 1)
    s2 = float(np.sum(resid**2)) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    est = float(coef[0])
    return FuelEstimate(
        circuit=label,
        fuel_s_per_lap=est,
        se=se,
        ci95_low=est - 1.96 * se,
        ci95_high=est + 1.96 * se,
        n_laps=int(len(sub)),
    )


def estimate_fuel_effect(
    laps: pd.DataFrame,
    min_laps: int = 40,
    by_circuit: bool = True,
) -> dict[str, FuelEstimate]:
    """Estima o efeito do combustível + evolução de pista junto com a degradação.

    Usa efeitos fixos de (temporada, corrida, piloto) e offsets de composto:
    stints que começam em voltas diferentes identificam `fuel_s_per_lap` sem
    colinearidade perfeita com `tyre_life`.
    """
    estimates: dict[str, FuelEstimate] = {}
    global_est = _fit_fuel_subset(laps, "__global__", min_laps=min_laps)
    if global_est is not None:
        estimates["__global__"] = global_est
    if by_circuit:
        for circuit, group in laps.groupby("circuit"):
            est = _fit_fuel_subset(group, str(circuit), min_laps=min_laps)
            if est is not None:
                estimates[str(circuit)] = est
    return estimates


def fit_stint_curves(
    laps: pd.DataFrame,
    degree: int = STINT_CURVE_DEGREE,
    min_laps: int = 40,
    target_column: str = "lap_time_corrected_s",
    pool_missing: bool = True,
) -> dict[tuple[str, str], StintCurve]:
    """Ajusta `f(idade, composto, circuito)` com efeitos fixos de stint.

    `laps` deve ser só o treino. Cada combinação (circuito, composto) tem uma
    curva; stints com poucas voltas contribuem pouco para identificar o nível e
    podem ser ruidosos, mas não são descartados (o efeito fixo os absorve).
    Quando `pool_missing=True`, combinações com menos de `min_laps` voltas
    recebem uma curva por pooling hierárquico (média do composto entre
    circuitos + deslocamento do circuito), evitando degradação nula silenciosa.
    """
    curves: dict[tuple[str, str], StintCurve] = {}
    data = laps.dropna(subset=[target_column, "tyre_life"])
    for (circuit, compound), group in data.groupby(["circuit", "compound"]):
        if len(group) < min_laps:
            continue
        stint = (
            group["event"].astype(str)
            + "|"
            + group["driver"].astype(str)
            + "|"
            + group["stint"].astype(str)
        )
        dummies = pd.get_dummies(stint, drop_first=True).to_numpy(dtype=float)
        tyre_life = group["tyre_life"].to_numpy(dtype=float)
        polynomial = np.column_stack(
            [tyre_life**power for power in range(1, degree + 1)]
        )
        design = np.column_stack(
            [np.ones(len(group)), dummies, polynomial]
        )
        y = group[target_column].to_numpy(dtype=float)
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coefficients
        slope_coeffs = coefficients[-degree:].copy()
        if degree == 1 and slope_coeffs[0] < 0.0:
            # Degradação física não-negativa: inclinações negativas refletem
            # evolução de pista confundida com queima fixa de combustível.
            slope_coeffs[0] = 0.0
        curves[(str(circuit), str(compound))] = StintCurve(
            circuit=str(circuit),
            compound=str(compound),
            coefficients=slope_coeffs,
            n_laps=int(len(group)),
            rmse=float(np.sqrt(np.mean(residual**2))),
            max_life=float(tyre_life.max()),
            is_pooled=False,
        )

    if pool_missing and curves:
        circuits = sorted({str(c) for c in data["circuit"].unique()})
        compounds = sorted({comp for (_, comp) in curves})
        global_slopes = [float(c.coefficients[0]) for c in curves.values()]
        global_mean = float(np.mean(global_slopes))
        for circuit in circuits:
            circuit_curves = [c for (cir, _), c in curves.items() if cir == circuit]
            if not circuit_curves:
                continue
            circuit_offset = float(np.mean([float(c.coefficients[0]) for c in circuit_curves])) - global_mean
            for compound in compounds:
                if (circuit, compound) in curves:
                    continue
                comp_curves = [c for (_, comp), c in curves.items() if comp == compound]
                if not comp_curves:
                    continue
                comp_mean = float(np.mean([float(c.coefficients[0]) for c in comp_curves]))
                pooled_slope = max(comp_mean + circuit_offset, 0.0)
                coeffs = np.zeros(degree, dtype=float)
                coeffs[0] = pooled_slope
                obs_sub = data[(data["circuit"].astype(str) == circuit) & (data["compound"].astype(str) == compound)]
                max_life = (
                    float(obs_sub["tyre_life"].max())
                    if not obs_sub.empty
                    else float(np.median([c.max_life for c in comp_curves]))
                )
                curves[(circuit, compound)] = StintCurve(
                    circuit=circuit,
                    compound=compound,
                    coefficients=coeffs,
                    n_laps=int(len(obs_sub)),
                    rmse=float(np.mean([c.rmse for c in comp_curves])),
                    max_life=max_life,
                    is_pooled=True,
                )
    return curves


def curve_values(
    curves: dict[tuple[str, str], StintCurve] | None,
    circuit: str,
    compound: str,
    tyre_life,
    strict: bool = True,
) -> np.ndarray:
    """Avalia a curva; falha explicitamente se ausente quando `strict=True`."""
    t = np.asarray(tyre_life, dtype=float)
    key = (str(circuit), str(compound))
    if not curves or key not in curves:
        if strict:
            raise KeyError(f"Curva de degradação ausente para {key!r}")
        return np.zeros_like(t)
    return curves[key].predict(t)


def curve_table(curves: dict[tuple[str, str], StintCurve]) -> pd.DataFrame:
    rows = []
    for (circuit, compound), curve in sorted(curves.items()):
        rows.append(
            {
                "circuit": circuit,
                "compound": compound,
                "n_laps": curve.n_laps,
                "slope_at_5_s_per_lap": round(curve.slope(5), 4),
                "slope_at_15_s_per_lap": round(curve.slope(15), 4),
                "max_life": round(curve.max_life, 1),
                "rmse_s": round(curve.rmse, 4),
            }
        )
    return pd.DataFrame(rows)


def fit_degradation(
    laps: pd.DataFrame,
    degree: int = POLY_DEGREE,
    min_laps: int = 20,
) -> dict[tuple, DegradationFit]:
    """Ajusta um polinômio por (temporada, corrida, composto).

    Grupos com menos de `min_laps` voltas são descartados: o fallback agregado
    só entra no Nível 2, e ajustar com poucas voltas produziria coeficientes
    instáveis.
    """
    fits: dict[tuple, DegradationFit] = {}
    for key, group in laps.groupby(list(GROUP_COLUMNS)):
        if len(group) < min_laps:
            continue
        fits[key] = fit_group(group, degree=degree)
    return fits


def fit_baseline_by(
    laps: pd.DataFrame,
    group_columns: tuple[str, ...] = ("event", "compound"),
    degree: int = POLY_DEGREE,
    min_laps: int = 20,
    target_column: str = "lap_time_corrected_s",
) -> dict[tuple, DegradationFit]:
    """Ajusta o baseline polinomial por grupos que não incluem a temporada.

    Necessário para avaliar o baseline em 2024: o ajuste de `fit_degradation`
    é por (temporada, corrida, composto) e não existiria para uma temporada
    nova. Aqui o polinômio é ajustado por (corrida, composto) no treino e
    aplicado ao ano seguinte, que é a comparação honesta contra o XGBoost.
    """
    fits: dict[tuple, DegradationFit] = {}
    for key, group in laps.groupby(list(group_columns)):
        if len(group) < min_laps:
            continue
        key_tuple = key if isinstance(key, tuple) else (key,)
        fits[key_tuple] = fit_group(
            group, degree=degree, key=key_tuple, target_column=target_column
        )
    return fits


def plot_degradation_grid(
    laps: pd.DataFrame,
    fits: dict[tuple, DegradationFit],
    path,
) -> None:
    """Grade evento x composto: dados reais e curva ajustada.

    O eixo y é centrado pela mediana de cada piloto no evento, para que carros
    com ritmo-base diferente não escondam a forma da degradação. Pelo mesmo
    motivo a curva é desenhada sem o intercepto (só o termo polinomial).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centered = laps.copy()
    centered["y_centered"] = centered["lap_time_corrected_s"] - centered.groupby(
        ["event", "driver"])["lap_time_corrected_s"].transform("median")

    events = sorted({key[1] for key in fits})
    order = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
    compounds = [c for c in order if any(key[2] == c for key in fits)]

    figure, axes = plt.subplots(
        len(events), len(compounds),
        figsize=(3.6 * len(compounds), 3.0 * len(events)),
        squeeze=False,
    )
    for row, event in enumerate(events):
        for column, compound in enumerate(compounds):
            axis = axes[row][column]
            keys = [key for key in fits if key[1] == event and key[2] == compound]
            if not keys:
                axis.set_axis_off()
                continue
            fit = fits[keys[0]]
            data = centered[(centered["event"] == event) & (centered["compound"] == compound)]

            axis.scatter(data["tyre_life"], data["y_centered"], s=6, alpha=0.25, color="#4c72b0")
            grid = np.linspace(data["tyre_life"].min(), data["tyre_life"].max(), 100)
            curve = sum(
                coefficient * grid**power
                for power, coefficient in enumerate(fit.poly_coefficients, start=1)
            )
            axis.plot(grid, curve, color="#c44e52", linewidth=2)

            axis.set_title(
                f"{event} {fit.key[0]} — {compound}\n"
                f"n={fit.n_laps}, RMSE={fit.rmse:.2f}s, R²={fit.r2:.2f}",
                fontsize=8,
            )
            axis.set_xlabel("idade do pneu (voltas)", fontsize=7)
            axis.set_ylabel("tempo corrigido − mediana do piloto (s)", fontsize=7)
            axis.tick_params(labelsize=7)
            axis.grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def summary_table(fits: dict[tuple, DegradationFit]) -> pd.DataFrame:
    """Tabela comparável de todos os ajustes, para inspeção e relatório."""
    rows = []
    for fit in fits.values():
        rows.append(
            {
                "season": fit.key[0],
                "event": fit.key[1],
                "compound": fit.key[2],
                "n_laps": fit.n_laps,
                "rmse_s": round(fit.rmse, 3),
                "r2": round(fit.r2, 4),
                "degradation_at_10_laps_s_per_lap": round(fit.degradation_rate(10), 4),
            }
        )
    return pd.DataFrame(rows).sort_values(["season", "event", "compound"], ignore_index=True)
