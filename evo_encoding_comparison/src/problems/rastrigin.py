from dataclasses import dataclass
import math
from src.problems.base import Problem


@dataclass
class RastriginProblem(Problem):
    dimension: int = 2
    lower_bound: float = -5.12
    upper_bound: float = 5.12
    name: str = "rastrigin"

    def evaluate(self, phenotype: list[float]) -> float:
        n = len(phenotype)
        return 10.0 * n + sum(
            x * x - 10.0 * math.cos(2.0 * math.pi * x)
            for x in phenotype
        )

    def is_valid(self, phenotype: list[float]) -> bool:
        return len(phenotype) == self.dimension and all(
            self.lower_bound <= x <= self.upper_bound for x in phenotype
        )