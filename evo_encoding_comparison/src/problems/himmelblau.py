from dataclasses import dataclass
from src.problems.base import Problem


@dataclass
class HimmelblauProblem(Problem):
    dimension: int = 2
    lower_bound: float = -5.0
    upper_bound: float = 5.0
    name: str = "himmelblau"

    def evaluate(self, phenotype: list[float]) -> float:
        x, y = phenotype
        return (x * x + y - 11.0) ** 2 + (x + y * y - 7.0) ** 2

    def is_valid(self, phenotype: list[float]) -> bool:
        return len(phenotype) == 2 and all(
            self.lower_bound <= v <= self.upper_bound for v in phenotype
        )