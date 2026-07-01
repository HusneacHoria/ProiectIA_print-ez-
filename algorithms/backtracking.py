"""Exact backtracking solver with safe stopping modes."""
from __future__ import annotations
import time
import numpy as np
from .tsp_utils import route_cost

def solve_backtracking(dist: np.ndarray, start: int = 0, max_seconds: float = 3.0, max_states: int = 500_000, use_pruning: bool = True) -> dict:
    """Find the optimum TSP tour for small inputs; safely stops on configured limits."""
    begun = time.perf_counter(); n = len(dist)
    if n > 11:
        raise ValueError("Backtracking is intentionally limited to <= 11 nodes.")
    best_route = None; best_cost = float("inf"); explored = 0; stopped_reason = "completed"; history=[]
    remaining = set(range(n)); remaining.remove(start)
    min_out = np.min(np.where(np.eye(n, dtype=bool), np.inf, dist), axis=1)
    def dfs(route: list[int], remaining_nodes: set[int], partial: float):
        nonlocal best_route, best_cost, explored, stopped_reason
        if time.perf_counter() - begun >= max_seconds:
            stopped_reason = "time limit"; return
        if explored >= max_states:
            stopped_reason = "state limit"; return
        explored += 1
        if not remaining_nodes:
            cost = partial + dist[route[-1], start]
            if cost < best_cost:
                best_cost = float(cost); best_route = route[:]; history.append(best_cost)
            return
        if use_pruning:
            optimistic = partial + min_out[route[-1]] + sum(min_out[node] for node in remaining_nodes)
            if optimistic >= best_cost: return
        current = route[-1]
        for nxt in sorted(remaining_nodes, key=lambda k: dist[current,k]):
            dfs(route+[nxt], remaining_nodes-{nxt}, partial + dist[current,nxt])
            if stopped_reason != "completed": return
    dfs([start], remaining, 0.0)
    return {"algorithm":"Backtracking (exact / limited)", "route":best_route or [start], "cost":best_cost if best_route else None, "execution_time":time.perf_counter()-begun, "history":history, "explored_states":explored, "stopped_reason":stopped_reason}
