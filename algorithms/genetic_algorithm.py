"""Permutation genetic algorithm for TSP using OX crossover and swap mutation."""
from __future__ import annotations
import time, random
import numpy as np
from .tsp_utils import route_cost

def _ox(p1:list[int], p2:list[int], rng:random.Random)->list[int]:
    n=len(p1); a,b=sorted(rng.sample(range(1,n),2)) if n>3 else (1,n-1)
    child=[None]*n; child[0]=p1[0]; child[a:b+1]=p1[a:b+1]
    fill=[x for x in p2[1:] if x not in child]
    positions=[i for i in range(1,n) if child[i] is None]
    for pos,gene in zip(positions,fill): child[pos]=gene
    return child

def _tournament(pop, costs, k, rng):
    ids=rng.sample(range(len(pop)), min(k,len(pop)))
    return pop[min(ids, key=lambda idx: costs[idx])][:]

def solve_ga(dist: np.ndarray, population_size:int=80, generations:int=250, mutation_rate:float=.12, crossover_rate:float=.85, elitism:int=4, tournament_k:int=3, seed:int=42)->dict:
    begun=time.perf_counter(); rng=random.Random(seed); n=len(dist)
    base=list(range(n)); population=[]
    for _ in range(population_size):
        tail=base[1:]; rng.shuffle(tail); population.append([0]+tail)
    history=[]; avg_history=[]
    for _ in range(generations):
        costs=[route_cost(ind,dist) for ind in population]
        order=sorted(range(len(population)),key=lambda i:costs[i])
        next_pop=[population[i][:] for i in order[:max(1,elitism)]]
        history.append(costs[order[0]]); avg_history.append(float(np.mean(costs)))
        while len(next_pop)<population_size:
            p1=_tournament(population,costs,tournament_k,rng); p2=_tournament(population,costs,tournament_k,rng)
            child=_ox(p1,p2,rng) if rng.random()<crossover_rate else p1[:]
            if rng.random()<mutation_rate:
                i,j=rng.sample(range(1,n),2); child[i],child[j]=child[j],child[i]
            next_pop.append(child)
        population=next_pop
    costs=[route_cost(ind,dist) for ind in population]; best_idx=int(np.argmin(costs))
    return {"algorithm":"Genetic Algorithm (OX + swap)","route":population[best_idx],"cost":costs[best_idx],"execution_time":time.perf_counter()-begun,"history":history,"average_history":avg_history}
