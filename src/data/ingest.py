"""Backend FastF1 — mantido, mas bloqueado em 2026.

A API de livetiming da F1 passou a responder HTTP 401 sem autenticação e o
mirror público do FastF1 respondeu 404, então este backend só funciona com
credenciais de conta F1 (variáveis F1_USERNAME / F1_PASSWORD). O backend em
uso é `src/data/openf1.py`; este arquivo fica como caminho de volta caso as
credenciais apareçam.
"""

from __future__ import annotations

import fastf1
import pandas as pd

from src.config import RAW_DIR
from src.data.schema import LAP_COLUMNS

_CACHE_ENABLED = False


def enable_cache(cache_dir=RAW_DIR) -> None:
    """Habilita o cache do FastF1 (idempotente)."""
    global _CACHE_ENABLED
    if not _CACHE_ENABLED:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_dir))
        _CACHE_ENABLED = True


def load_session(season: int, event: str | int, session_type: str = "R"):
    """Carrega uma sessão do FastF1 (apenas voltas; telemetria fica para depois)."""
    enable_cache()
    session = fastf1.get_session(season, event, session_type)
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    return session


def session_laps(session) -> pd.DataFrame:
    """Converte uma sessão carregada para o schema único do projeto."""
    laps = session.laps.copy()

    total_laps = getattr(session, "total_laps", None)
    if not total_laps:
        total_laps = int(laps["LapNumber"].max())

    frame = pd.DataFrame(
        {
            "season": int(session.event["Season"]),
            "event": str(session.event["EventName"]),
            "circuit": str(session.event["Location"]),
            "session_key": str(session.api_path),
            "driver": laps["Driver"].astype(str),
            "driver_number": pd.to_numeric(laps["DriverNumber"], errors="coerce"),
            "team": laps["Team"].astype(str),
            "lap_number": laps["LapNumber"].astype(int),
            "lap_time_s": pd.to_timedelta(laps["LapTime"]).dt.total_seconds(),
            "compound": laps["Compound"].astype("string"),
            "tyre_life": laps["TyreLife"].astype("Float64"),
            "fresh_tyre": laps["FreshTyre"].astype("boolean"),
            "position": laps["Position"].astype("Float64"),
            "stint": laps["Stint"].astype("Float64"),
            "pit_in": laps["PitInTime"].notna(),
            "pit_out": laps["PitOutTime"].notna(),
            "track_status": laps["TrackStatus"].astype(str),
            "deleted": laps["Deleted"].astype(bool),
            "is_accurate": laps["IsAccurate"].astype(bool),
            "laps_total": total_laps,
        }
    )
    frame["laps_remaining"] = frame["laps_total"] - frame["lap_number"]
    return frame[LAP_COLUMNS]


def load_race_laps(season: int, event: str | int) -> pd.DataFrame:
    """Atalho: carrega uma corrida e devolve a tabela de voltas."""
    return session_laps(load_session(season, event, "R"))
