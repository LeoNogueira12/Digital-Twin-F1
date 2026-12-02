"""Duração de pit stop: log-normal deslocada por circuito (README, Nível 2).

O artigo sugere a log-logística como ponto de partida. Com os dados do Jolpica
(duração total na pit lane), a log-logística com suporte em zero foi rejeitada
já no próprio treino: ela prevê paradas de ~19 s, abaixo do mínimo físico da
pit lane, e não acompanha a concentração central. A **log-normal deslocada**
(location livre) ajustou melhor os três circuitos (KS in-sample p = 0,30;
0,93; 0,81 contra 0,002; 0,29; 0,10 da log-logística) e tem média finita, o
que importa para o simulador. A location representa o piso de tempo da pit
lane; a cauda à direita cobre paradas problemáticas.

O fallback agregado é ajustado apenas no treino, nunca na validação.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PIT_MIN_SAMPLES


@dataclass
class PitStopDistribution:
    """Log-normal deslocada ajustada, com utilidades de amostragem."""

    label: str
    shape: float  # sigma do logaritmo
    loc: float    # piso de tempo da pit lane
    scale: float
    n: int

    def _dist(self) -> stats.lognorm_gen:
        return stats.lognorm(self.shape, loc=self.loc, scale=self.scale)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return self._dist().rvs(size=size, random_state=rng)

    def pdf(self, values: np.ndarray) -> np.ndarray:
        return self._dist().pdf(values)

    def cdf(self, values: np.ndarray) -> np.ndarray:
        return self._dist().cdf(values)

    def mean(self) -> float:
        return float(self._dist().mean())

    def quantile(self, q: float) -> float:
        return float(self._dist().ppf(q))

    def ppf(self, q):
        """Quantil vetorizado, usado para amostrar com números aleatórios comuns."""
        return self._dist().ppf(q)

    def ks_test(self, values: np.ndarray) -> tuple[float, float]:
        """KS entre os dados informados e a distribuição ajustada."""
        clean = np.asarray(values, dtype=float)
        clean = clean[np.isfinite(clean)]
        result = stats.kstest(clean, lambda x: self.cdf(x))
        return float(result.statistic), float(result.pvalue)


def fit_distribution(durations, label: str = "agregado") -> PitStopDistribution:
    """Ajusta a log-normal deslocada por máxima verossimilhança."""
    values = np.asarray(durations, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 5:
        raise ValueError(f"poucas paradas para ajustar '{label}': {len(values)}")

    shape, loc, scale = stats.lognorm.fit(values)
    return PitStopDistribution(
        label=label,
        shape=float(shape),
        loc=float(loc),
        scale=float(scale),
        n=len(values),
    )


def fit_by_circuit(
    stops: pd.DataFrame,
    min_samples: int = PIT_MIN_SAMPLES,
) -> tuple[dict[str, PitStopDistribution], PitStopDistribution]:
    """Ajusta um modelo por circuito e devolve também o fallback agregado.

    Circuitos com menos de `min_samples` paradas recebem o fallback agregado.
    """
    fallback = fit_distribution(stops["duration_s"], label="agregado")
    fits: dict[str, PitStopDistribution] = {}
    for circuit, group in stops.groupby("circuit_id"):
        if len(group) < min_samples:
            fits[str(circuit)] = fallback
            continue
        fits[str(circuit)] = fit_distribution(group["duration_s"], label=str(circuit))
    return fits, fallback


def summary_table(
    fits: dict[str, PitStopDistribution],
    fallback: PitStopDistribution,
) -> pd.DataFrame:
    """Tabela comparável dos ajustes para inspeção e relatório."""
    rows = []
    for circuit, fit in sorted(fits.items()):
        rows.append(
            {
                "circuit": circuit,
                "n_stops": fit.n,
                "shape": round(fit.shape, 4),
                "loc": round(fit.loc, 4),
                "scale": round(fit.scale, 4),
                "mean_s": round(fit.mean(), 3),
                "p90_s": round(fit.quantile(0.90), 3),
                "used_fallback": fit is fallback,
            }
        )
    return pd.DataFrame(rows)
