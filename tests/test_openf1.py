"""Testes da derivação de status de pista a partir das mensagens de race control."""

from __future__ import annotations

import pandas as pd

from src.data.openf1 import track_status_by_lap


def messages(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["date", "lap_number", "category", "flag", "message"],
    )


def test_virtual_safety_car_window_is_marked():
    frame = messages(
        ("2023-01-01T00:00:00+00:00", 41, "SafetyCar", None, "VIRTUAL SAFETY CAR DEPLOYED"),
        ("2023-01-01T00:00:10+00:00", 42, "SafetyCar", None, "VIRTUAL SAFETY CAR ENDING"),
    )
    status = track_status_by_lap(frame, total_laps=5)
    assert (status == "1").all()  # janela fora do intervalo pedido


def test_safety_car_and_green_laps():
    frame = messages(
        ("2023-01-01T00:00:00+00:00", 2, "SafetyCar", None, "SAFETY CAR DEPLOYED"),
        ("2023-01-01T00:00:10+00:00", 4, "SafetyCar", None, "SAFETY CAR IN THIS LAP"),
    )
    status = track_status_by_lap(frame, total_laps=6)
    assert status.tolist() == ["1", "SC", "SC", "SC", "1", "1"]


def test_red_flag_marks_its_lap():
    frame = messages(
        ("2023-01-01T00:00:00+00:00", 8, "Flag", "RED", "RED FLAG"),
    )
    status = track_status_by_lap(frame, total_laps=10)
    assert status.at[8] == "RED"
    assert status.at[9] == "1"
