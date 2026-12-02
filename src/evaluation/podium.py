"""Baselines de pódio com Brier score (README, item de avaliação pendente).

O motor produz P(pódio) por piloto. Para saber se ela agrega informação, é
preciso compará-la com baselines simples, medidos fora da temporada de ajuste:

- **persistência**: P(pódio) é a frequência histórica de pódio condicionada à
  posição atual (com suavização Beta). É o baseline "nada muda";
- **classificador**: regressão logística sobre o que está em `S_t` (posição,
  gap ao líder, idade do composto, compostos, stint e voltas restantes).

Ambos são ajustados em 2023 e avaliados em 2024. O Brier é a métrica principal,
porque é próprio para probabilidade: penaliza confiança errada, ao contrário da
acurácia de um limiar arbitrário.

A tabela de avaliação é montada em voltas de corte fixas por corrida. Pilotos
que já abandonaram no corte saem da tabela: não há estado para eles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PODIUM_POSITIONS = 3


def build_podium_table(
    laps: pd.DataFrame,
    season: int,
    cut_fractions: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> pd.DataFrame:
    """Uma linha por (corrida, volta de corte, piloto ativo), com rótulo real."""
    rows: list[dict] = []
    frame = laps[laps["season"] == season]
    for (event, circuit), race in frame.groupby(["event", "circuit"]):
        total = int(race["laps_total"].iloc[0])
        final: dict[str, int] = {}
        for driver, group in race.groupby("driver"):
            valid = group.sort_values("lap_number")["position"].dropna()
            if len(valid):
                final[str(driver)] = int(valid.iloc[-1])
        for fraction in cut_fractions:
            cut = max(2, min(total - 1, int(round(fraction * total))))
            at_cut = race[race["lap_number"] == cut].set_index("driver")
            if at_cut.empty:
                continue
            cumulative = (
                race[race["lap_number"] <= cut]
                .groupby("driver")["lap_time_s"]
                .sum()
                .dropna()
            )
            if cumulative.empty:
                continue
            leader = float(cumulative.min())
            for driver, row in at_cut.iterrows():
                driver = str(driver)
                if driver not in final or driver not in cumulative.index:
                    continue
                rows.append(
                    {
                        "season": season,
                        "event": event,
                        "circuit": circuit,
                        "cut_lap": cut,
                        "laps_total": total,
                        "driver": driver,
                        "team": str(row["team"]) if "team" in row.index else "?",
                        "position": int(row["position"]),
                        "gap_to_leader_s": float(cumulative[driver] - leader),
                        "tyre_life": float(row["tyre_life"]),
                        "compound": str(row["compound"]),
                        "stint": float(row["stint"]),
                        "laps_remaining_fraction": float(
                            (total - cut) / total
                        ),
                        "podium": int(final[driver] <= PODIUM_POSITIONS),
                        "win": int(final[driver] == 1),
                        "points": int(final[driver] <= 10),
                    }
                )
    return pd.DataFrame(rows)


@dataclass
class PodiumPersistence:
    """Frequência histórica de pódio por posição atual, suavizada."""

    prior_strength: float = 10.0
    probabilities: dict[int, float] = field(default_factory=dict)
    max_position: int = 20
    fallback: float = 0.15

    def fit(self, table: pd.DataFrame) -> "PodiumPersistence":
        self.fallback = float(table["podium"].mean())
        for position, group in table.groupby("position"):
            self.probabilities[int(position)] = float(
                (group["podium"].sum() + self.prior_strength * self.fallback)
                / (len(group) + self.prior_strength)
            )
        return self

    def predict_proba(self, table: pd.DataFrame) -> np.ndarray:
        return np.array(
            [
                self.probabilities.get(
                    min(int(position), self.max_position), self.fallback
                )
                for position in table["position"]
            ],
            dtype=float,
        )


def classifier_features(table: pd.DataFrame) -> pd.DataFrame:
    """Features disponíveis em S_t, sem identificador de piloto/equipe."""
    features = pd.DataFrame(
        {
            "position": table["position"].astype(float),
            "gap_to_leader_s": table["gap_to_leader_s"].astype(float),
            "tyre_life": table["tyre_life"].astype(float),
            "stint": table["stint"].astype(float),
            "laps_remaining_fraction": table[
                "laps_remaining_fraction"
            ].astype(float),
        }
    )
    for compound in ("SOFT", "MEDIUM", "HARD"):
        features[f"is_{compound.lower()}"] = (
            table["compound"].astype(str) == compound
        ).astype(float)
    return features


def gbdt_features(table: pd.DataFrame) -> pd.DataFrame:
    """Baseline forte (V5): gap, idade do pneu, posição, stint e equipe."""
    features = classifier_features(table)
    if "team" in table.columns:
        teams = sorted({str(t) for t in table["team"].dropna().unique()})
        for team in teams:
            features[f"team_{team}"] = (
                table["team"].astype(str) == team
            ).astype(float)
    return features


def reliability_diagram_ci(
    probability: np.ndarray,
    observed: np.ndarray,
    clusters: np.ndarray | None = None,
    bins: int = 5,
    reps: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Diagrama de confiabilidade com IC 95% por bootstrap de clusters."""
    frame = pd.DataFrame(
        {
            "p": np.asarray(probability, dtype=float),
            "y": np.asarray(observed, dtype=float),
            "cluster": (
                np.asarray(clusters)
                if clusters is not None
                else np.arange(len(probability))
            ),
        }
    )
    edges = np.linspace(0, 1, bins + 1)
    frame["bin"] = pd.cut(frame["p"], bins=edges, include_lowest=True)
    rng = np.random.default_rng(seed)
    unique_clusters = frame["cluster"].unique()
    rows = []
    for bin_label, group in frame.groupby("bin", observed=True):
        if group.empty:
            continue
        predicted = float(group["p"].mean())
        observed_rate = float(group["y"].mean())
        n = int(len(group))
        boot = np.empty(reps, dtype=float)
        for r in range(reps):
            chosen = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
            sample = frame[frame["cluster"].isin(chosen) & (frame["bin"] == bin_label)]
            boot[r] = float(sample["y"].mean()) if len(sample) else observed_rate
        rows.append(
            {
                "bin": str(bin_label),
                "n": n,
                "predicted": predicted,
                "observed": observed_rate,
                "observed_ci_low": float(np.percentile(boot, 2.5)),
                "observed_ci_high": float(np.percentile(boot, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def brier_score(probability: np.ndarray, observed: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability) - np.asarray(observed)) ** 2))


def log_loss(probability: np.ndarray, observed: np.ndarray) -> float:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(observed, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_bins(
    probability: np.ndarray,
    observed: np.ndarray,
    bins: int = 5,
) -> pd.DataFrame:
    """Probabilidade prevista média vs. frequência observada por faixa."""
    frame = pd.DataFrame({"p": np.asarray(probability), "y": np.asarray(observed)})
    frame["bin"] = pd.cut(
        frame["p"], bins=np.linspace(0, 1, bins + 1), include_lowest=True
    )
    grouped = frame.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")
    )
    return grouped.reset_index(drop=True)


def cluster_bootstrap_brier(
    table: pd.DataFrame,
    probability: np.ndarray,
    observed: np.ndarray,
    cluster_cols: tuple[str, ...] = ("season", "event", "cut_lap"),
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Brier score e IC 95% via bootstrap por cluster (corrida, corte)."""
    briers = (np.asarray(probability, dtype=float) - np.asarray(observed, dtype=float)) ** 2
    clusters = table.groupby(list(cluster_cols)).indices
    cluster_arrays = [briers[idx] for idx in clusters.values()]
    n_clusters = len(cluster_arrays)
    if n_clusters == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(reps, dtype=float)
    for r in range(reps):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        vals = np.concatenate([cluster_arrays[i] for i in chosen])
        boot[r] = float(np.mean(vals))
    return float(np.mean(briers)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def crps_from_samples(samples: np.ndarray, observed: np.ndarray) -> float:
    """CRPS empírico para amostras de posição/tempo (N_rollouts, N_drivers)."""
    x = np.asarray(samples, dtype=float)
    y = np.asarray(observed, dtype=float)
    term1 = np.mean(np.abs(x - y[None, :]), axis=0)
    # E|X - X'| = (2 / N^2) * sum_{i<j} |x_i - x_j| via ordenação em O(N log N)
    xs = np.sort(x, axis=0)
    n = xs.shape[0]
    weights = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    term2 = np.sum(weights * xs, axis=0) / (n * n)
    return float(np.mean(term1 - term2))
