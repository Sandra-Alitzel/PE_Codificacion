from dataclasses import dataclass
import math
from src.problems.base import Problem


@dataclass
class EggholderProblem(Problem):
    dimension: int = 2
    lower_bound: float = -512.0
    upper_bound: float = 512.0
    name: str = "eggholder"

    def evaluate(self, phenotype: list[float]) -> float:
        x, y = phenotype
        term1 = -(y + 47.0) * math.sin(math.sqrt(abs(x / 2.0 + y + 47.0)))
        term2 = -x * math.sin(math.sqrt(abs(x - (y + 47.0))))
        return term1 + term2

    def is_valid(self, phenotype: list[float]) -> bool:
        return len(phenotype) == 2 and all(
            self.lower_bound <= v <= self.upper_bound for v in phenotype
        )