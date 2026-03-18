from dataclasses import dataclass
from collections import Counter
from src.problems.base import Problem


@dataclass
class NQueensProblem(Problem):
    dimension: int = 16
    name: str = "nqueens"
    minimize: bool = True

    def evaluate(self, phenotype: list[int]) -> float:
        diag1 = Counter()
        diag2 = Counter()

        for row, col in enumerate(phenotype):
            diag1[row - col] += 1
            diag2[row + col] += 1

        attacks = 0
        for count in diag1.values():
            if count > 1:
                attacks += count * (count - 1) // 2
        for count in diag2.values():
            if count > 1:
                attacks += count * (count - 1) // 2

        return float(attacks)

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