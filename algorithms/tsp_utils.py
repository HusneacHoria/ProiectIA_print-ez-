"""Shared TSP utilities."""
from __future__ import annotations
import random
from typing import Iterable
import numpy as np
import matplotlib.pyplot as plt

IT_NAMES = [
    "Control Center", "Server Rack A", "Network Rack B", "Backup Node C",
    "Security Gateway D", "Workstation Zone E", "Cloud Sync Point F",
    "Database Server G", "Firewall Node H", "Monitoring Station I",
    "Virtualization Host J", "Storage Array K",
]

def location_name(index: int) -> str:
    return IT_NAMES[index] if index < len(IT_NAMES) else f"IT Incident Zone {index + 1}"

def generate_locations(n: int, seed: int = 42, width: float = 100, height: float = 100) -> list[tuple[float,float]]:
    rng = random.Random(seed)
    return [(rng.uniform(5, width - 5), rng.uniform(5, height - 5)) for _ in range(n)]

def distance_matrix(locations: list[tuple[float,float]]) -> np.ndarray:
    arr = np.asarray(locations, dtype=float)
    diff = arr[:, None, :] - arr[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))

def route_cost(route: Iterable[int], dist: np.ndarray) -> float:
    r = list(route)
    if len(r) < 2:
        return 0.0
    return float(sum(dist[r[i], r[(i + 1) % len(r)]] for i in range(len(r))))

def random_route(n: int, start: int = 0, seed: int | None = None) -> list[int]:
    other = [i for i in range(n) if i != start]
    random.Random(seed).shuffle(other)
    return [start] + other

def two_opt_swap(route: list[int], i: int, j: int) -> list[int]:
    result = route[:]
    result[i:j+1] = reversed(result[i:j+1])
    return result

def plot_route(locations: list[tuple[float,float]], route: list[int], title: str):
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    xs, ys = zip(*locations)
    ax.scatter(xs, ys, s=85)
    for i, (x, y) in enumerate(locations):
        ax.annotate(str(i), (x, y), xytext=(6, 6), textcoords="offset points")
    if route:
        closed = route + [route[0]]
        ax.plot([locations[i][0] for i in closed], [locations[i][1] for i in closed], linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Data-center map X")
    ax.set_ylabel("Data-center map Y")
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig

def plot_history(history: list[float], title: str, xlabel: str = "Iteration"):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(history, linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Best route cost")
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig
