"""SC/VSC: hazard hierárquico/global, duração global, SC vs VSC e compressão (Nível 4b).

O hazard agregado é calibrado em ~70 corridas (2023–2025) e pode ser
estimado por circuito via Beta-Binomial hierárquico. Durações, tempo extra
e custo de pit são separados entre SC completo e VSC, e o motor comprime
gaps acima de 1 s ao fim de cada período de SC completo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR

SC_STATUSES = ("SC", "VSC")


@dataclass
class SafetyCarPlan:
    """Plano de SC/VSC pré-sorteado, compartilhado entre estratégias (CRN)."""

    active: np.ndarray  # (N, laps_total + 1), indexado pela volta
    extra_s: np.ndarray  # (N, laps_total + 1), 0 em volta verde
    pit_extra_s: np.ndarray  # (N, laps_total + 1), custo de quem para sob SC
    is_full_sc: np.ndarray | None = None  # True para SC completo, False para VSC


@dataclass
class SafetyCarModel:
    start_probability: dict[str, float]
    durations: dict[str, np.ndarray]
    extra_s: dict[str, np.ndarray]
    pit_extra_s: dict[str, np.ndarray]
    global_start_probability: float
    global_durations: np.ndarray
    global_extra_s: np.ndarray
    global_pit_extra_s: np.ndarray
    prior_strength: float
    n_events: int
    n_races: int
    sc_share: float = 0.5
    sc_extra_s: np.ndarray | None = None
    vsc_extra_s: np.ndarray | None = None
    sc_pit_extra_s: np.ndarray | None = None
    vsc_pit_extra_s: np.ndarray | None = None

    def sample_plan(
        self,
        n_rollouts: int,
        laps_total: int,
        cut_lap: int,
        circuit: str,
        seed: int = 0,
    ) -> SafetyCarPlan:
        """Sorteia eventos para cada rollout a partir da volta de corte (SC vs VSC)."""
        rng = np.random.default_rng(seed)
        active = np.zeros((n_rollouts, laps_total + 1), dtype=bool)
        extra = np.zeros((n_rollouts, laps_total + 1), dtype=float)
        pit_extra = np.zeros((n_rollouts, laps_total + 1), dtype=float)
        is_full_sc = np.zeros((n_rollouts, laps_total + 1), dtype=bool)
        probability = self.start_probability.get(circuit, self.global_start_probability)
        durations = self.durations.get(circuit, self.global_durations)
        extras_fallback = self.extra_s.get(circuit, self.global_extra_s)
        pit_extras_fallback = self.pit_extra_s.get(circuit, self.global_pit_extra_s)
        if len(durations) == 0 or len(extras_fallback) == 0:
            return SafetyCarPlan(active, extra, pit_extra, is_full_sc)

        sc_ex = self.sc_extra_s if self.sc_extra_s is not None and len(self.sc_extra_s) else extras_fallback
        vsc_ex = self.vsc_extra_s if self.vsc_extra_s is not None and len(self.vsc_extra_s) else extras_fallback
        sc_pex = self.sc_pit_extra_s if self.sc_pit_extra_s is not None and len(self.sc_pit_extra_s) else pit_extras_fallback
        vsc_pex = self.vsc_pit_extra_s if self.vsc_pit_extra_s is not None and len(self.vsc_pit_extra_s) else pit_extras_fallback

        # Pré-sorteia matriz de uniformes em lote e itera apenas pelas voltas (~40),
        # atualizando todos os rollouts elegíveis de forma vetorizada.
        u_start = rng.random((n_rollouts, laps_total + 1))
        u_kind = rng.random((n_rollouts, laps_total + 1))
        starts = u_start < probability
        cooldown_until = np.full(n_rollouts, cut_lap, dtype=int)
        for lap in range(cut_lap + 1, laps_total + 1):
            eligible = starts[:, lap] & (lap > cooldown_until)
            if not eligible.any():
                continue
            rows = np.nonzero(eligible)[0]
            durs = np.maximum(1, rng.choice(durations, size=len(rows), replace=True))
            ends = np.minimum(laps_total, lap + durs - 1)
            full = u_kind[rows, lap] < self.sc_share
            cooldown_until[rows] = ends
            for idx, r in enumerate(rows):
                end = int(ends[idx])
                span = end - lap + 1
                is_full = bool(full[idx])
                active[r, lap : end + 1] = True
                is_full_sc[r, lap : end + 1] = is_full
                ex_pool = sc_ex if is_full else vsc_ex
                pex_pool = sc_pex if is_full else vsc_pex
                extra[r, lap : end + 1] = rng.choice(ex_pool, size=span, replace=True)
                pit_extra[r, lap : end + 1] = rng.choice(pex_pool, size=span, replace=True)
        return SafetyCarPlan(active, extra, pit_extra, is_full_sc)


def _race_status(laps: pd.DataFrame) -> pd.Series:
    """Status por volta da corrida, com SC prevalecendo sobre VSC."""
    def dominant(values: pd.Series) -> str:
        if (values == "SC").any():
            return "SC"
        if (values == "VSC").any():
            return "VSC"
        return "1"

    return laps.groupby("lap_number")["track_status"].agg(dominant).sort_index()


def _event_runs(status: pd.Series) -> list[tuple[int, int, str]]:
    runs: list[tuple[int, int, str]] = []
    start: int | None = None
    kind: str | None = None
    previous = None
    for lap, value in status.items():
        lap = int(lap)
        if value in SC_STATUSES:
            if start is None or value != kind:
                if start is not None and kind is not None:
                    runs.append((start, int(previous), kind))
                start, kind = lap, value
            previous = lap
        elif start is not None and kind is not None:
            runs.append((start, int(previous), kind))
            start, kind = None, None
    if start is not None and kind is not None:
        runs.append((start, int(previous), kind))
    return runs


def event_table(laps: pd.DataFrame, season: int | None = None) -> pd.DataFrame:
    """Lista eventos SC/VSC com duração em voltas e corrida de origem."""
    frame = laps if season is None else laps[laps["season"] == season]
    rows = []
    for (race_season, event, circuit), group in frame.groupby(
        ["season", "event", "circuit"]
    ):
        status = _race_status(group)
        green = float(group.loc[group["track_status"] == "1", "lap_time_s"].median())
        clean = group[
            group["track_status"].isin(SC_STATUSES)
            & ~group["pit_in"].fillna(False).astype(bool)
            & ~group["pit_out"].fillna(False).astype(bool)
        ]
        for start, end, kind in _event_runs(status):
            laps_in_event = clean[
                (clean["lap_number"] >= start) & (clean["lap_number"] <= end)
            ]["lap_time_s"].dropna()
            rows.append(
                {
                    "season": int(race_season),
                    "event": event,
                    "circuit": circuit,
                    "start_lap": start,
                    "end_lap": end,
                    "duration_laps": end - start + 1,
                    "kind": kind,
                    "green_median_s": green,
                    "median_extra_s": (
                        float(max(0.0, laps_in_event.median() - green))
                        if len(laps_in_event)
                        else np.nan
                    ),
                    "n_clean_laps": int(len(laps_in_event)),
                }
            )
    return pd.DataFrame(rows)


def _circuit_green_laps(laps: pd.DataFrame) -> pd.Series:
    """Voltas de corrida verdes por circuito (denominador do hazard)."""
    race_laps = laps.groupby(["season", "event", "circuit", "lap_number"])[
        "track_status"
    ].agg(lambda values: "SC" if (values == "SC").any()
          else ("VSC" if (values == "VSC").any() else "1"))
    race_laps = race_laps.reset_index()
    green = race_laps[race_laps["track_status"] == "1"]
    return green.groupby("circuit").size()


def _extra_values(laps: pd.DataFrame, statuses: tuple[str, ...] = SC_STATUSES) -> pd.Series:
    """Adicional de cada volta limpa sob SC/VSC em relação ao verde da corrida."""
    values = []
    for _, group in laps.groupby(["season", "event", "circuit"]):
        green = float(group.loc[group["track_status"] == "1", "lap_time_s"].median())
        clean = group[
            group["track_status"].isin(statuses)
            & ~group["pit_in"].fillna(False).astype(bool)
            & ~group["pit_out"].fillna(False).astype(bool)
        ]
        values.extend((clean["lap_time_s"] - green).clip(lower=0).dropna().tolist())
    return pd.Series(values, dtype=float)


def _pit_extra_values(laps: pd.DataFrame, statuses: tuple[str, ...] = SC_STATUSES) -> pd.Series:
    """Custo de uma volta de pit sob SC/VSC em relação ao verde da corrida."""
    values = []
    for _, group in laps.groupby(["season", "event", "circuit"]):
        green = float(group.loc[group["track_status"] == "1", "lap_time_s"].median())
        pit = group[
            group["track_status"].isin(statuses)
            & group["pit_in"].fillna(False).astype(bool)
        ]
        values.extend((pit["lap_time_s"] - green).clip(lower=0).dropna().tolist())
    return pd.Series(values, dtype=float)


def load_global_durations(path=None, max_duration: int = 15) -> np.ndarray | None:
    """Carrega as durações globais de SC/VSC de `sc_global_races.csv`."""
    path = OUTPUT_DIR / "sc_global_races.csv" if path is None else path
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "durations" not in frame.columns:
        return None
    vals: list[int] = []
    for item in frame["durations"].dropna():
        for part in str(item).split(","):
            part = part.strip()
            if part.isdigit():
                d = int(part)
                if 1 <= d <= max_duration:
                    vals.append(d)
    return np.array(vals, dtype=int) if vals else None


def fit_circuit_hazards(
    races: pd.DataFrame,
    prior_strength: float = 200.0,
) -> dict[str, float]:
    """Hazard Beta-Binomial hierárquico por circuito (encolhimento para a taxa global)."""
    if races.empty:
        return {}
    total_events = float(races["n_events"].sum())
    total_green = float(races["green_laps"].sum())
    global_rate = (total_events + 0.5) / (total_green + 1.0)
    alpha0 = global_rate * prior_strength
    beta0 = (1.0 - global_rate) * prior_strength
    out: dict[str, float] = {}
    for circuit, grp in races.groupby("circuit"):
        ev = float(grp["n_events"].sum())
        gr = float(grp["green_laps"].sum())
        out[str(circuit)] = float((alpha0 + ev) / (alpha0 + beta0 + gr))
    return out


def dispersion_test(races: pd.DataFrame) -> dict[str, float]:
    """Índice de dispersão (variância / média) dos eventos por corrida."""
    if races.empty or len(races) < 2:
        return {"mean_events": 0.0, "var_events": 0.0, "dispersion_ratio": 1.0}
    mean_ev = float(races["n_events"].mean())
    var_ev = float(races["n_events"].var(ddof=1))
    return {
        "mean_events": round(mean_ev, 4),
        "var_events": round(var_ev, 4),
        "dispersion_ratio": round(var_ev / mean_ev, 4) if mean_ev > 0 else 1.0,
    }


def load_global_hazard(path=None) -> float | None:
    """Hazard agregado estimado com todas as corridas 2023–2025.

    O hazard agregado é identificável com as mensagens de race control de todas
    as corridas, independentemente do recorte de três circuitos do modelo de
    ritmo. Se o arquivo não existir, o ajuste cai no hazard das corridas do
    escopo (comportamento antigo).
    """
    path = OUTPUT_DIR / "sc_global_hazard.csv" if path is None else path
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    row = frame[frame["scope"] == "total"]
    if row.empty:
        return None
    return float(row["hazard_per_lap"].iloc[0])


def fit_safety_car_model(
    laps: pd.DataFrame,
    season: int = 2023,
    prior_strength: float = 200.0,
    global_hazard: float | None = None,
) -> SafetyCarModel:
    """Ajusta hazard, duração e extra usando a temporada de treino.

    `global_hazard` substitui a taxa de início calculada só nas corridas do
    escopo pelo hazard agregado de 2023–2025 (ver `scripts/16_sc_global.py`).
    Duração e tempo extra continuam específicos do circuito, porque dependem
    de dados de volta que só existem nos três circuitos.
    """
    train = laps[laps["season"] == season]
    events = event_table(train)
    green_by_circuit = _circuit_green_laps(train)
    total_green = float(green_by_circuit.sum())
    total_events = float(len(events))
    global_rate = (
        float(global_hazard)
        if global_hazard is not None
        else (total_events + 0.5) / (total_green + 1.0)
    )

    circuits = sorted(train["circuit"].unique())
    start_probability: dict[str, float] = {}
    durations: dict[str, np.ndarray] = {}
    extras: dict[str, np.ndarray] = {}
    pit_extras: dict[str, np.ndarray] = {}

    global_durations = events["duration_laps"].to_numpy(dtype=int)
    if len(circuits) > 1:
        ext_durations = load_global_durations()
        if ext_durations is not None and len(ext_durations) > 0:
            global_durations = ext_durations
    if len(global_durations) == 0:
        global_durations = np.array([3], dtype=int)
    global_extra = _extra_values(train).to_numpy(dtype=float)
    if len(global_extra) == 0:
        global_extra = np.array([20.0])
    global_pit_extra = _pit_extra_values(train).to_numpy(dtype=float)
    if len(global_pit_extra) == 0:
        global_pit_extra = np.array([25.0])

    sc_extra = _extra_values(train, statuses=("SC",)).to_numpy(dtype=float)
    vsc_extra = _extra_values(train, statuses=("VSC",)).to_numpy(dtype=float)
    sc_pit_extra = _pit_extra_values(train, statuses=("SC",)).to_numpy(dtype=float)
    vsc_pit_extra = _pit_extra_values(train, statuses=("VSC",)).to_numpy(dtype=float)
    sc_share = float((events["kind"] == "SC").mean()) if len(events) > 0 else 0.5

    races_path = OUTPUT_DIR / "sc_global_races.csv"
    circuit_hazards = (
        fit_circuit_hazards(pd.read_csv(races_path), prior_strength=prior_strength)
        if len(circuits) > 1 and races_path.exists()
        else {}
    )

    for circuit in circuits:
        circuit_events = events[events["circuit"] == circuit]
        start_probability[circuit] = float(circuit_hazards.get(circuit, global_rate))
        own_durations = circuit_events["duration_laps"].to_numpy(dtype=int)
        durations[circuit] = (
            global_durations if (len(circuits) > 1 and len(global_durations) > len(own_durations)) else (own_durations if len(own_durations) else global_durations)
        )

        own_extra = _extra_values(train[train["circuit"] == circuit]).to_numpy(
            dtype=float
        )
        extras[circuit] = own_extra if len(own_extra) else global_extra

        own_pit_extra = _pit_extra_values(
            train[train["circuit"] == circuit]
        ).to_numpy(dtype=float)
        pit_extras[circuit] = (
            own_pit_extra if len(own_pit_extra) else global_pit_extra
        )

    return SafetyCarModel(
        start_probability=start_probability,
        durations=durations,
        extra_s=extras,
        pit_extra_s=pit_extras,
        global_start_probability=float(global_rate),
        global_durations=global_durations,
        global_extra_s=global_extra,
        global_pit_extra_s=global_pit_extra,
        prior_strength=float(prior_strength),
        n_events=int(total_events),
        n_races=int(train.groupby(["season", "event"]).ngroups),
        sc_share=sc_share,
        sc_extra_s=sc_extra if len(sc_extra) else None,
        vsc_extra_s=vsc_extra if len(vsc_extra) else None,
        sc_pit_extra_s=sc_pit_extra if len(sc_pit_extra) else None,
        vsc_pit_extra_s=vsc_pit_extra if len(vsc_pit_extra) else None,
    )


def summary_table(model: SafetyCarModel) -> pd.DataFrame:
    rows = []
    for circuit in sorted(model.start_probability):
        rows.append(
            {
                "circuit": circuit,
                "start_prob_per_lap": round(model.start_probability[circuit], 6),
                "durations_laps": list(map(int, model.durations[circuit])),
                "n_extra_samples": len(model.extra_s[circuit]),
                "extra_median_s": round(float(np.median(model.extra_s[circuit])), 2),
                "extra_p90_s": round(float(np.percentile(model.extra_s[circuit], 90)), 2),
                "pit_extra_median_s": round(
                    float(np.median(model.pit_extra_s[circuit])), 2
                ),
            }
        )
    return pd.DataFrame(rows)


def calibration_table(
    laps: pd.DataFrame,
    model: SafetyCarModel,
    season: int,
) -> pd.DataFrame:
    """Compara o hazard de **início** com a taxa observada por circuito.

    O alvo é a transição verde → SC/VSC, não a fração de voltas já sob SC:
    o hazard é a probabilidade de o evento começar naquela volta. Comparar com
    voltas ativas superestimaria a taxa observada em eventos longos.
    """
    frame = laps[laps["season"] == season]
    rows = []
    for (event, circuit), group in frame.groupby(["event", "circuit"]):
        status = _race_status(group)
        starts = np.zeros(len(status), dtype=float)
        for start, _, _ in _event_runs(status):
            if start in status.index:
                starts[list(status.index).index(start)] = 1.0
        predicted = model.start_probability.get(
            circuit, model.global_start_probability
        )
        labels = pd.Series(starts, index=status.index)
        # A volta de início ainda estava verde no começo; entra no risco.
        at_risk = (status == "1") | (labels == 1)
        n_starts = float(labels[at_risk].sum())
        observed = n_starts / float(at_risk.sum()) if at_risk.any() else 0.0
        rows.append(
            {
                "season": season,
                "event": event,
                "circuit": circuit,
                "n_green_laps": int(at_risk.sum()),
                "n_starts": int(n_starts),
                "predicted": round(predicted, 6),
                "observed": round(observed, 6),
                "brier": round(
                    float(np.mean((predicted - labels[at_risk]) ** 2)), 8
                ),
            }
        )
    return pd.DataFrame(rows)
