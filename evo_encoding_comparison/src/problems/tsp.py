from dataclasses import dataclass
import numpy as np
from src.problems.base import Problem


@dataclass
class TSPProblem(Problem):
    distance_matrix: np.ndarray
    name: str = "tsp"
    minimize: bool = True

    def __post_init__(self) -> None:
        self.dimension = int(self.distance_matrix.shape[0])

    def evaluate(self, phenotype: list[int]) -> float:
        n = len(phenotype)
        total = 0.0
        for i in range(n):
            a = phenotype[i]
            b = phenotype[(i + 1) % n]
            total += float(self.distance_matrix[a, b])
        return total

    def repair(self, phenotype: list[int]) -> list[int]:
        n = self.dimension
        used = set()
        repaired: list[int] = []

        for v in phenotype:
            if 0 <= v < n and v not in used:
                repaired.append(v)
                used.add(v)

        missing = [i for i in range(n) if i not in used]
        repaired.extend(missing)
        return repaired[:n]

    def is_valid(self, phenotype: list[int]) -> bool:
        return (
            len(phenotype) == self.dimension
            and sorted(phenotype) == list(range(self.dimension))
        )