"""Nearest-neighbour TSP heuristic."""
from __future__ import annotations
import time
import numpy as np
from .tsp_utils import route_cost

def solve_nn(dist: np.ndarray, start: int = 0) -> dict:
    started = time.perf_counter()
    n = len(dist)
    if not 0 <= start < n:
        raise ValueError("Invalid start node")
    remaining = set(range(n)); remaining.remove(start)
    route = [start]; current = start; history = []
    while remaining:
        nxt = min(remaining, key=lambda node: dist[current, node])
        route.append(nxt); remaining.remove(nxt); current = nxt
        history.append(route_cost(route, dist))
    return {"algorithm":"Nearest Neighbour", "route":route, "cost":route_cost(route, dist), "execution_time":time.perf_counter()-started, "history":history}
