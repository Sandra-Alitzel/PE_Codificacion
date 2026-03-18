from dataclasses import dataclass
import numpy as np
from src.encodings.base import Encoding


@dataclass
class IntegerEncoding(Encoding):
    mutation_rate: float = 0.2
    name: str = "integer"

    def initialize(self, problem, rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(problem.dimension)

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator):
        n = len(parent1)
        left, right = sorted(rng.choice(n, size=2, replace=False))

        child1 = self._ordered_crossover(parent1, parent2, left, right)
        child2 = self._ordered_crossover(parent2, parent1, left, right)
        return child1, child2

    def _ordered_crossover(
        self,
        base_parent: np.ndarray,
        fill_parent: np.ndarray,
        left: int,
        right: int,
    ) -> np.ndarray:
        n = len(base_parent)
        child = np.full(n, -1, dtype=int)
        child[left:right] = base_parent[left:right]

        used = set(child[left:right].tolist())
        fill_values = [int(v) for v in fill_parent if int(v) not in used]

        idx = right % n
        for value in fill_values:
            while child[idx] != -1:
                idx = (idx + 1) % n
            child[idx] = value

        return child

    def mutate(self, genotype: np.ndarray, problem, rng: np.random.Generator) -> np.ndarray:
        mutated = genotype.copy()
        if rng.random() < self.mutation_rate:
            i, j = rng.choice(len(mutated), size=2, replace=False)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        return mutated

    def decode(self, genotype: np.ndarray, problem):
        return genotype.tolist()