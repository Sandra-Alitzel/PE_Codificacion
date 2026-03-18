from dataclasses import dataclass
import numpy as np
from src.encodings.base import Encoding


@dataclass
class RealEncoding(Encoding):
    sigma: float = 0.1
    alpha: float = 0.5
    name: str = "real"

    def initialize(self, problem, rng: np.random.Generator) -> np.ndarray:
        if problem.name in {"tsp", "nqueens"}:
            return rng.uniform(0.0, 1.0, size=problem.dimension)

        if problem.name == "bukin":
            return np.array(
                [
                    rng.uniform(problem.x_lower, problem.x_upper),
                    rng.uniform(problem.y_lower, problem.y_upper),
                ],
                dtype=float,
            )

        return rng.uniform(problem.lower_bound, problem.upper_bound, size=problem.dimension)

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator):
        beta = self.alpha
        child1 = beta * parent1 + (1.0 - beta) * parent2
        child2 = beta * parent2 + (1.0 - beta) * parent1
        return child1, child2

    def mutate(self, genotype: np.ndarray, problem, rng: np.random.Generator) -> np.ndarray:
        mutated = genotype + rng.normal(0.0, self.sigma, size=len(genotype))

        if problem.name in {"tsp", "nqueens"}:
            return np.clip(mutated, 0.0, 1.0)

        if problem.name == "bukin":
            mutated[0] = np.clip(mutated[0], problem.x_lower, problem.x_upper)
            mutated[1] = np.clip(mutated[1], problem.y_lower, problem.y_upper)
            return mutated

        return np.clip(mutated, problem.lower_bound, problem.upper_bound)

    def decode(self, genotype: np.ndarray, problem):
        if problem.name in {"tsp", "nqueens"}:
            return list(np.argsort(genotype))

        if problem.name == "bukin":
            x = float(np.clip(genotype[0], problem.x_lower, problem.x_upper))
            y = float(np.clip(genotype[1], problem.y_lower, problem.y_upper))
            return [x, y]

        clipped = np.clip(genotype, problem.lower_bound, problem.upper_bound)
        return clipped.tolist()