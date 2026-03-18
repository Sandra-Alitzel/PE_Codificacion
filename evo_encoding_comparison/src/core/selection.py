import numpy as np
from src.models.individual import Individual


def tournament_selection(
    population: list[Individual],
    tournament_size: int,
    rng: np.random.Generator,
    minimize: bool = True,
) -> Individual:
    candidates = list(rng.choice(population, size=tournament_size, replace=False))
    if minimize:
        return min(candidates, key=lambda ind: ind.fitness)
    return max(candidates, key=lambda ind: ind.fitness)