"""evquant — sistema quantitativo +EV/CLV para apostas desportivas.

Grafo de camadas (unidirecional, sem ciclos):
core_contracts -> ingestion_cache -> normalization_alignment -> modeling_calibration
-> risk_bankroll -> presentation_alerts
"""

__version__ = "0.1.0"
