"""Backend Jolpica/Ergast para pit stops e abandonos (README, Nível 2).

Por que este backend: o OpenF1 não expõe `pit` para 2023 e, em novembro de
2026, passou a exigir autenticação até para consultas históricas durante uma
sessão ao vivo (HTTP 401). O Jolpica (sucessor da API Ergast) fornece, sem
autenticação, a duração de cada pit stop e o status final de cada piloto, o que
permite respeitar a divisão por temporada (treino 2023, validação 2024).

Semântica importante: `duration` do Jolpica é o **tempo total na pit lane**
(entrada + parada + saída), não apenas o tempo parado no box. É esse tempo que
o simulador precisa somar ao trocar de pneu.
"""

from __future__ import annotations

import json
import time

import pandas as pd
import requests

from src.config import RAW_DIR

BASE_URL = "https://api.jolpi.ca/ergast/f1"
CACHE_DIR = RAW_DIR / "jolpica"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TIMEOUT_S = 60
MAX_ATTEMPTS = 6
PAGE_SIZE = 100

# Equipes que mudaram de nome entre temporadas, normalizadas para um único id:
# AlphaTauri virou RB em 2024; Alfa Romeo virou Sauber.
TEAM_ALIASES = {
    "alphatauri": "rb",
    "racing_bulls": "rb",
    "alfa": "sauber",
    "audi": "sauber",
}


def _get(path: str, refresh: bool = False, **params) -> dict:
    """GET com cache em JSON e retry no limite de requisições."""
    key = path.replace("/", "_").replace(".json", "")
    key += "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    cache_path = CACHE_DIR / f"{key}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    for attempt in range(MAX_ATTEMPTS):
        response = requests.get(f"{BASE_URL}/{path}", params=params, timeout=TIMEOUT_S)
        if response.status_code != 429:
            break
        wait = float(response.headers.get("Retry-After", 2**attempt))
        print(f"[429] {path} {params} — aguardando {wait:.0f}s")
        time.sleep(wait)
    else:
        raise RuntimeError(f"limite de requisições persistente em {path} {params}")

    response.raise_for_status()
    payload = response.json()
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _paginate(path: str, refresh: bool = False) -> list[dict]:
    """Percorre todas as páginas de um endpoint (o Jolpica limita a 100)."""
    pages: list[dict] = []
    offset = 0
    while True:
        payload = _get(path, refresh=refresh, limit=PAGE_SIZE, offset=offset)
        data = payload["MRData"]
        pages.append(data)
        offset += int(data["limit"])
        if offset >= int(data["total"]):
            break
    return pages


def schedule(season: int, refresh: bool = False) -> pd.DataFrame:
    """Calendário da temporada: etapa, circuito e data."""
    data = _get(f"{season}.json", refresh=refresh)["MRData"]
    rows = []
    for race in data["RaceTable"]["Races"]:
        rows.append(
            {
                "season": int(race["season"]),
                "round": int(race["round"]),
                "circuit_id": race["Circuit"]["circuitId"],
                "circuit_name": race["Circuit"]["circuitName"],
                "race_name": race["raceName"],
                "date": race["date"],
            }
        )
    return pd.DataFrame(rows)


def parse_duration(value: str) -> float:
    """Converte '24.205' ou '1:14.773' (min:seg) em segundos."""
    if value is None or value == "":
        return float("nan")
    text = str(value)
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return int(minutes) * 60 + float(seconds)
    return float(text)


def pit_stops(
    season: int,
    circuits: tuple[str, ...] | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Pit stops da temporada, opcionalmente restritos a alguns circuitos.

    Cada linha é uma parada: piloto, volta, ordem da parada e duração total na
    pit lane (segundos). Circuitos fora de `circuits` não são baixados.
    """
    calendar = schedule(season, refresh=refresh)
    if circuits is not None:
        calendar = calendar[calendar["circuit_id"].isin(circuits)]
    if calendar.empty:
        raise ValueError(f"nenhuma etapa de {circuits} em {season}")

    rows = []
    for race in calendar.itertuples():
        for data in _paginate(f"{season}/{race.round}/pitstops.json", refresh=refresh):
            races = data["RaceTable"]["Races"]
            if not races:
                continue
            for stop in races[0].get("PitStops", []):
                rows.append(
                    {
                        "season": season,
                        "round": race.round,
                        "circuit_id": race.circuit_id,
                        "race_name": race.race_name,
                        "driver_id": stop["driverId"],
                        "lap": int(stop["lap"]),
                        "stop": int(stop["stop"]),
                        "duration_s": parse_duration(stop["duration"]),
                    }
                )
    return pd.DataFrame(rows)


def race_results(season: int, refresh: bool = False) -> pd.DataFrame:
    """Resultados de todas as etapas da temporada, com status de abandono.

    `started` exclui quem não largou (DNS/retirado antes da largada).
    `failed` marca apenas abandono em pista (`positionText == "R"`), o que
    separa falha mecânica/acidente de desclassificação, que não é fenômeno
    modelado aqui.
    """
    rows = []
    for data in _paginate(f"{season}/results.json", refresh=refresh):
        for race in data["RaceTable"]["Races"]:
            for result in race["Results"]:
                status = result["status"]
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": int(race["round"]),
                        "circuit_id": race["Circuit"]["circuitId"],
                        "race_name": race["raceName"],
                        "driver_id": result["Driver"]["driverId"],
                        "constructor_id": result["Constructor"]["constructorId"],
                        "grid": pd.to_numeric(result.get("grid"), errors="coerce"),
                        "position": pd.to_numeric(result.get("position"), errors="coerce"),
                        "position_text": result["positionText"],
                        "points": pd.to_numeric(result.get("points"), errors="coerce"),
                        "status": status,
                        "laps": pd.to_numeric(result.get("laps"), errors="coerce"),
                        "started": status not in {"Did not start", "Withdrew"},
                        "failed": result["positionText"] == "R",
                    }
                )
    frame = pd.DataFrame(rows)
    frame["constructor_id"] = frame["constructor_id"].replace(TEAM_ALIASES)
    return frame
