"""Abandono por falha/acidente: Beta-Binomial bayesiano (README, Nível 2).

Modelo: para cada equipe, o número de abandonos em `n` largadas é
Beta-Binomial(n, p), com `p ~ Beta(alpha, beta)`. O prior é informativo e
empírico: média igual à taxa agregada de abandono no treino e força
`FAILURE_PRIOR_STRENGTH` (em largadas equivalentes). Assim, uma equipe com
pouco histórico fica próxima da média da categoria em vez de receber uma
estimativa instável — é o fallback agregado pedido no README.

A unidade é a equipe (não o piloto): pilotos trocam de equipe e o carro é o
principal determinante de falha mecânica. O modelo devolve a probabilidade de
abandono por largada, com intervalo de credibilidade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from src.config import FAILURE_PRIOR_STRENGTH


@dataclass
class BetaBinomialFailureModel:
    """Posteriores Beta por equipe, com fallback para o prior agregado."""

    prior_rate: float
    prior_strength: float
    alpha0: float
    beta0: float
    posteriors: dict[str, tuple[float, float]] = field(default_factory=dict)
    entries: dict[str, int] = field(default_factory=dict)

    def params(self, team: str) -> tuple[float, float]:
        return self.posteriors.get(team, (self.alpha0, self.beta0))

    def probability(self, team: str) -> float:
        alpha, beta = self.params(team)
        return float(alpha / (alpha + beta))

    def credible_interval(
        self, team: str, level: float = 0.95
    ) -> tuple[float, float]:
        alpha, beta = self.params(team)
        tail = (1 - level) / 2
        return (
            float(stats.beta.ppf(tail, alpha, beta)),
            float(stats.beta.ppf(1 - tail, alpha, beta)),
        )

    def sample_failures(
        self,
        team: str,
        races: int,
        rng: np.random.Generator,
        reps: int = 1,
    ) -> np.ndarray:
        """Amostra o nº de abandonos em `races` largadas (Beta-Binomial)."""
        alpha, beta = self.params(team)
        probabilities = rng.beta(alpha, beta, size=reps)
        return rng.binomial(races, probabilities)

    def predictive_pvalue(
        self,
        team: str,
        observed: int,
        races: int,
        rng: np.random.Generator,
        reps: int = 4000,
    ) -> float:
        """Probabilidade de um resultado tão extremo quanto o observado."""
        simulated = self.sample_failures(team, races, rng, reps=reps)
        lower = float(np.mean(simulated <= observed))
        upper = float(np.mean(simulated >= observed))
        return min(1.0, 2 * min(lower, upper))


COLLISION_STATUSES = frozenset(
    {"Accident", "Collision", "Collision damage", "Spun off", "Damage"}
)


def classify_failure_kind(status: str) -> str:
    """Separa abandono por colisão/acidente de falha mecânica/técnica."""
    return "collision" if str(status).strip() in COLLISION_STATUSES else "mechanical"


def prior_sensitivity(
    results: pd.DataFrame,
    strengths: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0),
    team_column: str = "constructor_id",
) -> pd.DataFrame:
    """Sensibilidade das probabilidades posteriores à força do prior."""
    rows = []
    for strength in strengths:
        model = fit_failure_model(results, prior_strength=strength, team_column=team_column)
        for team in sorted(model.posteriors):
            low, high = model.credible_interval(team)
            rows.append(
                {
                    "prior_strength": float(strength),
                    "team": team,
                    "posterior_mean": round(model.probability(team), 4),
                    "ci95_low": round(low, 4),
                    "ci95_high": round(high, 4),
                }
            )
    return pd.DataFrame(rows)


def empirical_failure_lap_fractions(results: pd.DataFrame) -> np.ndarray:
    """Fração da distância da corrida em que cada abandono ocorreu.

    O modelo Beta-Binomial dá a probabilidade de abandonar, mas não diz *quando*.
    O motor amostrava a volta de forma uniforme no restante, o que espalha as
    falhas igualmente. No histórico elas se concentram no início (toques na
    largada) e no fim (desgaste). Usamos `laps` (voltas completadas) sobre a
    distância da corrida, ambos do Jolpica, para amostrar a volta do abandono.

    Só abandonos em pista (`failed`) entram; quem não largou fica de fora.
    """
    data = results[results["started"]].dropna(subset=["laps"]).copy()
    if data.empty:
        return np.array([], dtype=float)
    distance = data.groupby(["season", "round"])["laps"].transform("max")
    fractions = (data.loc[data["failed"], "laps"] / distance[data["failed"]])
    return fractions.clip(1e-3, 1.0).to_numpy(dtype=float)


def fit_failure_model(
    results: pd.DataFrame,
    prior_strength: float = FAILURE_PRIOR_STRENGTH,
    team_column: str = "constructor_id",
) -> BetaBinomialFailureModel:
    """Ajusta os posteriores por equipe usando apenas largadas do treino."""
    data = results[results["started"]].dropna(subset=[team_column, "failed"])
    if data.empty:
        raise ValueError("sem largadas para ajustar o modelo de falhas")

    rate = float(data["failed"].mean())
    rate = min(max(rate, 1e-3), 1 - 1e-3)
    alpha0 = rate * prior_strength
    beta0 = (1 - rate) * prior_strength

    model = BetaBinomialFailureModel(
        prior_rate=rate,
        prior_strength=prior_strength,
        alpha0=alpha0,
        beta0=beta0,
    )
    for team, group in data.groupby(team_column):
        failures = int(group["failed"].sum())
        starts = int(len(group))
        model.posteriors[str(team)] = (alpha0 + failures, beta0 + starts - failures)
        model.entries[str(team)] = starts
    return model


def summary_table(
    model: BetaBinomialFailureModel,
    results: pd.DataFrame,
    team_column: str = "constructor_id",
) -> pd.DataFrame:
    """Posterior por equipe, com taxa observada no conjunto informado."""
    data = results[results["started"]].dropna(subset=[team_column, "failed"])
    rows = []
    for team in sorted(model.posteriors):
        group = data[data[team_column].astype(str) == team]
        low, high = model.credible_interval(team)
        rows.append(
            {
                "team": team,
                "starts": model.entries[team],
                "failures": int(group["failed"].sum()),
                "observed_rate": round(float(group["failed"].mean()), 4)
                if len(group)
                else float("nan"),
                "posterior_mean": round(model.probability(team), 4),
                "ci95_low": round(low, 4),
                "ci95_high": round(high, 4),
            }
        )
    fallback = {
        "team": "__agregado__",
        "starts": 0,
        "failures": 0,
        "observed_rate": round(float(data["failed"].mean()), 4),
        "posterior_mean": round(model.prior_rate, 4),
        "ci95_low": round(float(stats.beta.ppf(0.025, model.alpha0, model.beta0)), 4),
        "ci95_high": round(float(stats.beta.ppf(0.975, model.alpha0, model.beta0)), 4),
    }
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([fallback])], ignore_index=True)
