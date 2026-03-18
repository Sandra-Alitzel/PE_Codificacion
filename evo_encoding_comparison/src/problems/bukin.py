from dataclasses import dataclass
import math
from src.problems.base import Problem


@dataclass
class BukinProblem(Problem):
    dimension: int = 2
    x_lower: float = -15.0
    x_upper: float = -5.0
    y_lower: float = -3.0
    y_upper: float = 3.0
    name: str = "bukin"

    def evaluate(self, phenotype: list[float]) -> float:
        x, y = phenotype
        return 100.0 * math.sqrt(abs(y - 0.01 * x * x)) + 0.01 * abs(x + 10.0)

    def repair(self, phenotype: list[float]) -> list[float]:
        x, y = phenotype
        x = min(max(x, self.x_lower), self.x_upper)
        y = min(max(y, self.y_lower), self.y_upper)
        return [x, y]

    def is_valid(self, phenotype: list[float]) -> bool:
        if len(phenotype) != 2:
            return False
        x, y = phenotype
        return self.x_lower <= x <= self.x_upper and self.y_lower <= y <= self.y_upper