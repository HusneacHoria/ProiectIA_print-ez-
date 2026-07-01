"""Simulated annealing for TSP."""
from __future__ import annotations
import time, random, math
import numpy as np
from .tsp_utils import route_cost, random_route, two_opt_swap
from .nearest_neighbor import solve_nn

def solve_sa(dist: np.ndarray, temperature: float = 1000.0, cooling_rate: float = .995, iterations: int = 5000, initial_method: str = "Nearest Neighbour", seed: int = 42) -> dict:
    begun=time.perf_counter(); rng=random.Random(seed); n=len(dist)
    current=solve_nn(dist,0)["route"][:] if initial_method=="Nearest Neighbour" else random_route(n,0,seed)
    current_cost=route_cost(current,dist); best=current[:]; best_cost=current_cost; history=[]; temperatures=[]; t=float(temperature)
    for _ in range(iterations):
        i,j=sorted(rng.sample(range(1,n),2)) if n>2 else (0,1)
        candidate=two_opt_swap(current,i,j); candidate_cost=route_cost(candidate,dist)
        delta=candidate_cost-current_cost
        if delta < 0 or rng.random() < math.exp(-delta/max(t,1e-12)):
            current,current_cost=candidate,candidate_cost
        if current_cost<best_cost:
            best,best_cost=current[:],current_cost
        history.append(best_cost); temperatures.append(t); t*=cooling_rate
        if t<1e-9: break
    return {"algorithm":"Simulated Annealing","route":best,"cost":best_cost,"execution_time":time.perf_counter()-begun,"history":history,"temperatures":temperatures}
