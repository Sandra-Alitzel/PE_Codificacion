from dataclasses import dataclass


@dataclass
class EAConfig:
    population_size: int = 100
    generations: int = 200
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    elite_size: int = 2
    tournament_size: int = 3
    seed: int = 42
    max_evaluations: int | None = None