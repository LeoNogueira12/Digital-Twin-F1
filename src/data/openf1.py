"""Backend de dados OpenF1 (fonte em uso).

Por que OpenF1: em novembro de 2026 a API de livetiming da F1 passou a exigir
autenticação (HTTP 401) e o mirror público do FastF1 respondeu 404, então o
FastF1 não consegue mais baixar voltas sem credenciais de conta F1. O OpenF1
expõe as mesmas informações essenciais (tempo de volta, composto, idade do
pneu, posição, pit stops, SC/VSC) de 2023 em diante, sem autenticação.

Limitações conhecidas, registradas em data/NOTES.md:
- cobertura começa em 2023 (não há 2022);
- `pit` não tem dados para 2023 (duração de pit stop só a partir de 2024);
- não há coluna de volta "apagada"/"confiável" nem status de pista por volta:
  o status é derivado das mensagens de race control.
"""

from __future__ import annotations

import time

import pandas as pd
import requests

from src.config import RAW_DIR
from src.data.schema import LAP_COLUMNS

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = RAW_DIR / "openf1"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TIMEOUT_S = 60
MAX_ATTEMPTS = 6


def get(endpoint: str, refresh: bool = False, **params) -> pd.DataFrame:
    """GET com cache em disco (parquet). Cache é obrigatório para reprodutibilidade."""
    key = endpoint + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = CACHE_DIR / f"{key}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    for attempt in range(MAX_ATTEMPTS):
        response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=TIMEOUT_S)
        if response.status_code != 429:
            break
        # limite de requisições do OpenF1: espera o tempo pedido pelo servidor
        wait = float(response.headers.get("Retry-After", 2 ** attempt))
        print(f"[429] {endpoint} {params} — aguardando {wait:.0f}s")
        time.sleep(wait)
    else:
        raise RuntimeError(f"limite de requisições persistente em {endpoint} {params}")

    if response.status_code == 404:  # OpenF1 usa 404 para "No results found"
        frame = pd.DataFrame()
    else:
        response.raise_for_status()
        frame = pd.DataFrame(response.json())

    frame.to_parquet(path, index=False)
    return frame


def race_session(year: int, circuit: str, refresh: bool = False) -> pd.Series:
    """Localiza a sessão de corrida de um circuito em uma temporada."""
    sessions = get("sessions", refresh=refresh, year=year)
    if sessions.empty:
        raise ValueError(f"sem sessões em {year}")
    races = sessions[sessions["session_name"] == "Race"]
    match = races[races["circuit_short_name"].str.contains(circuit, case=False, na=False)]
    if match.empty:
        available = ", ".join(sorted(races["circuit_short_name"].unique()))
        raise ValueError(f"circuito '{circuit}' não encontrado em {year}: {available}")
    return match.sort_values("date_start").iloc[0]


def _stint_table(stints: pd.DataFrame, max_lap: int) -> pd.DataFrame:
    """Expande stints para uma linha por (piloto, volta), com composto e idade."""
    max_stint_by_driver = stints.groupby("driver_number")["stint_number"].max().to_dict()
    records = []
    for stint in stints.itertuples():
        end = stint.lap_end if pd.notna(stint.lap_end) else max_lap
        has_next_stint = int(stint.stint_number) < int(max_stint_by_driver[stint.driver_number])
        for lap in range(int(stint.lap_start), int(end) + 1):
            records.append(
                {
                    "driver_number": stint.driver_number,
                    "lap_number": lap,
                    "stint": stint.stint_number,
                    "compound": stint.compound,
                    "tyre_life": float(stint.tyre_age_at_start) + (lap - int(stint.lap_start)) + 1,
                    "fresh_tyre": bool(lap == int(stint.lap_start)
                                       and int(stint.tyre_age_at_start) == 0),
                    # D4: só marca pit_in se o piloto realmente abriu um stint seguinte
                    # (evita marcar pit_in na volta de abandono).
                    "pit_in": bool(lap == int(end) and lap < max_lap and has_next_stint),
                }
            )
    return pd.DataFrame(records)


def track_status_by_lap(messages: pd.DataFrame, total_laps: int) -> pd.Series:
    """Status de pista por volta, derivado das mensagens de race control.

    Reconhece SC, VSC e bandeira vermelha. Amarelas setoriais são ignoradas
    (limitação declarada: não há status por setor no schema do projeto).
    """
    status = pd.Series("1", index=range(1, total_laps + 1), dtype="object")
    if messages.empty:
        return status

    messages = messages.assign(
        date=pd.to_datetime(messages["date"], utc=True, format="ISO8601")
    )
    messages = messages.sort_values(["date", "lap_number"])
    current: str | None = None
    start_lap: int | None = None

    def fill(first: int, last: int, value: str) -> None:
        for lap in range(max(first, 1), min(last, total_laps) + 1):
            status.at[lap] = value

    for message in messages.itertuples():
        text = (message.message or "").upper()
        lap = message.lap_number if pd.notna(message.lap_number) else start_lap
        if lap is None:
            continue

        if message.category == "SafetyCar":
            if "DEPLOYED" in text:
                current = "VSC" if "VIRTUAL" in text else "SC"
                start_lap = int(lap)
            elif "ENDING" in text or "IN THIS LAP" in text:
                if current and start_lap is not None:
                    fill(start_lap, int(lap), current)
                current, start_lap = None, None
        elif message.flag == "RED":
            fill(int(lap), int(lap), "RED")

    if current and start_lap is not None:  # SC que terminou fora dos dados
        fill(start_lap, total_laps, current)
    return status


def track_status_by_time(
    laps: pd.DataFrame,
    messages: pd.DataFrame,
) -> pd.Series:
    """Cruza mensagens de race_control com o intervalo [date_start, date_end] de cada volta (D2)."""
    result = pd.Series("1", index=laps.index, dtype="object")
    if messages.empty or "date_start" not in laps.columns or "lap_duration" not in laps.columns:
        return result

    msgs = messages.assign(
        date=pd.to_datetime(messages["date"], utc=True, format="ISO8601")
    ).sort_values("date")

    intervals: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    current_kind: str | None = None
    start_ts: pd.Timestamp | None = None
    for msg in msgs.itertuples():
        text = (getattr(msg, "message", None) or "").upper()
        cat = getattr(msg, "category", None)
        flag = getattr(msg, "flag", None)
        ts = msg.date
        if pd.isna(ts):
            continue
        if cat == "SafetyCar":
            if "DEPLOYED" in text:
                current_kind = "VSC" if "VIRTUAL" in text else "SC"
                start_ts = ts
            elif ("ENDING" in text or "IN THIS LAP" in text) and current_kind and start_ts is not None:
                intervals.append((start_ts, ts, current_kind))
                current_kind, start_ts = None, None
        elif flag == "RED":
            if current_kind and start_ts is not None:
                intervals.append((start_ts, ts, current_kind))
            current_kind, start_ts = "RED", ts
        elif flag == "GREEN" and current_kind == "RED" and start_ts is not None:
            intervals.append((start_ts, ts, "RED"))
            current_kind, start_ts = None, None

    lap_starts = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    lap_ends = lap_starts + pd.to_timedelta(laps["lap_duration"].astype(float), unit="s")
    if current_kind and start_ts is not None and not lap_ends.empty:
        intervals.append((start_ts, lap_ends.max(), current_kind))

    for t0, t1, kind in intervals:
        overlap = (lap_starts <= t1) & (lap_ends >= t0)
        result.loc[overlap] = kind
    return result


def build_race_laps(year: int, circuit: str, refresh: bool = False) -> pd.DataFrame:
    """Monta a tabela de voltas de uma corrida no schema único do projeto."""
    session = race_session(year, circuit, refresh)
    session_key = int(session["session_key"])

    laps = get("laps", refresh=refresh, session_key=session_key)
    stints = get("stints", refresh=refresh, session_key=session_key)
    drivers = get("drivers", refresh=refresh, session_key=session_key)
    positions = get("position", refresh=refresh, session_key=session_key)
    messages = get("race_control", refresh=refresh, session_key=session_key)

    if laps.empty or "lap_duration" not in laps:
        raise ValueError(f"sem voltas disponíveis para {year} {circuit}")
    laps = laps[laps["lap_duration"].notna()].copy()
    total_laps = int(laps["lap_number"].max())

    # composto e idade do pneu vêm dos stints, não das voltas
    stints_map = _stint_table(stints, total_laps)
    laps = laps.merge(stints_map, on=["driver_number", "lap_number"], how="left")

    # posição: última posição registrada antes do início da volta
    positions = positions[["date", "driver_number", "position"]].copy()
    positions["date"] = pd.to_datetime(positions["date"], utc=True, format="ISO8601")
    positions = positions.sort_values("date")
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")

    def _attach_position(group: pd.DataFrame) -> pd.DataFrame:
        number = group["driver_number"].iloc[0]
        own = positions[positions["driver_number"] == number].drop(columns=["driver_number"])
        return pd.merge_asof(
            group.sort_values("date_start"),
            own,
            left_on="date_start",
            right_on="date",
            direction="backward",
        )

    laps = pd.concat(
        [_attach_position(group) for _, group in laps.groupby("driver_number")],
        ignore_index=True,
    )

    laps["pit_out"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    if "date_start" in laps.columns and "lap_duration" in laps.columns and not messages.empty:
        laps["track_status"] = track_status_by_time(laps, messages)
    else:
        status = track_status_by_lap(messages, total_laps)
        laps["track_status"] = laps["lap_number"].map(status).fillna("1")

    team_names = drivers.set_index("driver_number")["team_name"]
    acronyms = drivers.set_index("driver_number")["name_acronym"]

    frame = pd.DataFrame(
        {
            "season": year,
            "event": f"{session['circuit_short_name']} Grand Prix",
            "circuit": session["circuit_short_name"],
            "session_key": session_key,
            "driver": laps["driver_number"].map(acronyms),
            "driver_number": laps["driver_number"],
            "team": laps["driver_number"].map(team_names),
            "lap_number": laps["lap_number"].astype(int),
            "lap_time_s": laps["lap_duration"].astype(float),
            "compound": laps["compound"].astype("string"),
            "tyre_life": laps["tyre_life"].astype("Float64"),
            "fresh_tyre": laps["fresh_tyre"].astype("boolean"),
            "position": laps["position"].astype("Float64"),
            "stint": laps["stint"].astype("Float64"),
            "pit_in": laps["pit_in"].astype("boolean"),
            "pit_out": laps["pit_out"].astype(bool),
            "track_status": laps["track_status"].astype(str),
            "deleted": False,
            "is_accurate": True,
            "laps_total": total_laps,
        }
    )
    frame["laps_remaining"] = frame["laps_total"] - frame["lap_number"]
    return frame[LAP_COLUMNS].reset_index(drop=True)
