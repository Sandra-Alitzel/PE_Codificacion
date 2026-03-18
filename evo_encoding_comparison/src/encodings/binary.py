from dataclasses import dataclass
import numpy as np
from src.encodings.base import Encoding


@dataclass
class BinaryEncoding(Encoding):
    bits_per_variable: int = 16
    mutation_rate: float = 0.01
    name: str = "binary"

    def initialize(self, problem, rng: np.random.Generator) -> np.ndarray:
        if problem.name in {"tsp", "nqueens"}:
            total_bits = problem.dimension * problem.dimension
        else:
            total_bits = problem.dimension * self.bits_per_variable

        return rng.integers(0, 2, size=total_bits, dtype=np.int8)

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator):
        if len(parent1) < 2:
            return parent1.copy(), parent2.copy()

        point = rng.integers(1, len(parent1))
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2

    def mutate(self, genotype: np.ndarray, problem, rng: np.random.Generator) -> np.ndarray:
        mutated = genotype.copy()
        mask = rng.random(len(mutated)) < self.mutation_rate
        mutated[mask] = 1 - mutated[mask]
        return mutated

    def decode(self, genotype: np.ndarray, problem):
        if problem.name in {"tsp", "nqueens"}:
            return self._decode_binary_matrix_to_permutation(genotype, problem.dimension)

        return self._decode_continuous(genotype, problem)

    def _decode_binary_matrix_to_permutation(self, genotype: np.ndarray, n: int) -> list[int]:
        matrix = genotype.reshape((n, n))
        permutation: list[int] = []

        for row in matrix:
            ones = np.where(row == 1)[0]
            if len(ones) == 0:
                permutation.append(-1)
            else:
                permutation.append(int(ones[0]))

        return permutation

    def _decode_continuous(self, genotype: np.ndarray, problem) -> list[float]:
        values: list[float] = []
        b = self.bits_per_variable
        max_int = (1 << b) - 1

        for i in range(problem.dimension):
            chunk = genotype[i * b:(i + 1) * b]
            integer_value = 0
            for bit in chunk:
                integer_value = (integer_value << 1) | int(bit)

            if problem.name == "bukin":
                if i == 0:
                    lower, upper = problem.x_lower, problem.x_upper
                else:
                    lower, upper = problem.y_lower, problem.y_upper
            else:
                lower, upper = problem.lower_bound, problem.upper_bound

            real_value = lower + (integer_value / max_int) * (upper - lower)
            values.append(float(real_value))

        return values