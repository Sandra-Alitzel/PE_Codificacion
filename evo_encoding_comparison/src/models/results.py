from dataclasses import dataclass
from typing import Any


@dataclass
class RunResult:
    problem_name: str
    encoding_name: str
    best_fitness: float
    best_solution: Any
    history_best: list[float]
    history_mean: list[float]
    valid_ratio_history: list[float]
    repair_ratio_history: list[float]
    diversity_history: list[float]
    best_solution_history: list[Any]
    evaluations: int
    elapsed_seconds: float
    seed: int