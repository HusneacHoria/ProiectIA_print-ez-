"""2-opt hill climbing for TSP."""
from __future__ import annotations
import time, random
import numpy as np
from .tsp_utils import route_cost, random_route, two_opt_swap
from .nearest_neighbor import solve_nn

def solve_hill_climbing(dist: np.ndarray, restarts: int = 10, max_iterations: int = 1000, initial_method: str = "Nearest Neighbour", seed: int = 42) -> dict:
    begun=time.perf_counter(); rng=random.Random(seed); n=len(dist)
    global_best=None; global_cost=float("inf"); history=[]
    for restart in range(restarts):
        if initial_method == "Nearest Neighbour" and restart == 0:
            route = solve_nn(dist,0)["route"][:]
        else:
            route = random_route(n, 0, rng.randint(0, 10**9))
        cost=route_cost(route,dist); improved=True; iterations=0
        while improved and iterations<max_iterations:
            improved=False; candidate=route; candidate_cost=cost
            for i in range(1,n-1):
                for j in range(i+1,n):
                    trial=two_opt_swap(route,i,j); trial_cost=route_cost(trial,dist)
                    if trial_cost + 1e-10 < candidate_cost:
                        candidate,candidate_cost=trial,trial_cost
            if candidate_cost + 1e-10 < cost:
                route,cost=candidate,candidate_cost; improved=True
            iterations += 1
            history.append(min(global_cost,cost))
        if cost < global_cost:
            global_best,global_cost=route[:],cost
        history.append(global_cost)
    return {"algorithm":"Hill Climbing (2-opt)","route":global_best,"cost":global_cost,"execution_time":time.perf_counter()-begun,"history":history,"restarts":restarts}
