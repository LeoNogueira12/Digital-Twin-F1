"""Schema único da tabela de voltas, independente da fonte de dados.

Tanto o backend FastF1 (mantido, mas hoje bloqueado por autenticação da API da
F1) quanto o backend OpenF1 (usado atualmente) produzem exatamente estas
colunas. Todo o resto do projeto — estado, modelos, simulação — depende só
deste schema.
"""

from __future__ import annotations

LAP_COLUMNS: list[str] = [
    "season",          # temporada
    "event",           # nome do GP
    "circuit",         # nome curto do circuito
    "session_key",     # identificador da sessão na fonte
    "driver",          # sigla de 3 letras
    "driver_number",
    "team",
    "lap_number",      # volta 1..N
    "lap_time_s",      # duração da volta, segundos
    "compound",        # SOFT / MEDIUM / HARD / INTERMEDIATE / WET
    "tyre_life",       # idade do pneu em voltas (1 = primeiro uso)
    "fresh_tyre",      # pneu novo colocado nesta volta
    "position",        # posição ao final da volta
    "stint",           # número do stint
    "pit_in",          # entrou no pit ao fim desta volta
    "pit_out",         # saiu do pit no início desta volta
    "track_status",    # "1" verde, "SC", "VSC", "RED"
    "deleted",         # volta invalidada
    "is_accurate",     # volta considerada confiável pela fonte
    "laps_total",      # distância da corrida em voltas
    "laps_remaining",
]
