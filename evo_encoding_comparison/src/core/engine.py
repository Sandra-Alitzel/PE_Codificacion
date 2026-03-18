import time
import numpy as np

from src.models.individual import Individual
from src.models.results import RunResult
from src.core.selection import tournament_selection
from src.core.elitism import get_elites


class EvolutionaryEngine:
    def __init__(self, problem, encoding, config):
        self.problem = problem
        self.encoding = encoding
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.evaluations = 0

    def _evaluate_individual(self, individual: Individual) -> None:
        phenotype = self.encoding.decode(individual.genotype, self.problem)
        repaired = self.problem.repair(phenotype)
        is_valid = self.problem.is_valid(repaired)

        if not is_valid:
            fitness = self.problem.penalty_value()
        else:
            fitness = self.problem.evaluate(repaired)

        individual.phenotype = repaired
        individual.fitness = float(fitness)
        individual.is_valid = bool(is_valid)
        individual.repaired = repaired != phenotype
        self.evaluations += 1

    def _create_initial_population(self) -> list[Individual]:
        population: list[Individual] = []
        for _ in range(self.config.population_size):
            genotype = self.encoding.initialize(self.problem, self.rng)
            individual = Individual(genotype=genotype)
            self._evaluate_individual(individual)
            population.append(individual)
        return population

    def _best_individual(self, population: list[Individual]) -> Individual:
        if self.problem.minimize:
            return min(population, key=lambda ind: ind.fitness)
        return max(population, key=lambda ind: ind.fitness)

    def _population_diversity(self, population: list[Individual]) -> float:
        if not population:
            return 0.0

        if self.encoding.name == "binary":
            genotypes = np.array([ind.genotype for ind in population], dtype=float)
            center = np.mean(genotypes, axis=0)
            distances = np.mean(np.abs(genotypes - center), axis=1)
            return float(np.mean(distances))

        if self.encoding.name == "real":
            genotypes = np.array([ind.genotype for ind in population], dtype=float)
            return float(np.mean(np.std(genotypes, axis=0)))

        if self.encoding.name == "integer":
            best = self._best_individual(population).genotype
            distances = []
            for ind in population:
                distances.append(np.mean(ind.genotype != best))
            return float(np.mean(distances))

        return 0.0

    def run(self) -> RunResult:
        start = time.perf_counter()
        population = self._create_initial_population()

        history_best: list[float] = []
        history_mean: list[float] = []
        valid_ratio_history: list[float] = []
        repair_ratio_history: list[float] = []
        diversity_history: list[float] = []
        best_solution_history: list[object] = []

        for _ in range(self.config.generations):
            if self.config.max_evaluations is not None and self.evaluations >= self.config.max_evaluations:
                break

            elites = get_elites(
                population=population,
                elite_size=self.config.elite_size,
                minimize=self.problem.minimize,
            )

            offspring: list[Individual] = []
            target_size = self.config.population_size - self.config.elite_size

            while len(offspring) < target_size:
                p1 = tournament_selection(
                    population,
                    self.config.tournament_size,
                    self.rng,
                    minimize=self.problem.minimize,
                )
                p2 = tournament_selection(
                    population,
                    self.config.tournament_size,
                    self.rng,
                    minimize=self.problem.minimize,
                )

                g1 = p1.genotype.copy()
                g2 = p2.genotype.copy()

                if self.rng.random() < self.config.crossover_rate:
                    c1, c2 = self.encoding.crossover(g1, g2, self.rng)
                else:
                    c1, c2 = g1, g2

                c1 = self.encoding.mutate(c1, self.problem, self.rng)
                c2 = self.encoding.mutate(c2, self.problem, self.rng)

                child1 = Individual(genotype=c1)
                self._evaluate_individual(child1)
                offspring.append(child1)

                if len(offspring) < target_size:
                    child2 = Individual(genotype=c2)
                    self._evaluate_individual(child2)
                    offspring.append(child2)

                if self.config.max_evaluations is not None and self.evaluations >= self.config.max_evaluations:
                    break

            population = offspring + elites

            best = self._best_individual(population)
            history_best.append(float(best.fitness))
            history_mean.append(float(np.mean([ind.fitness for ind in population])))
            valid_ratio_history.append(float(np.mean([ind.is_valid for ind in population])))
            repair_ratio_history.append(float(np.mean([ind.repaired for ind in population])))
            diversity_history.append(self._population_diversity(population))
            best_solution_history.append(best.phenotype)

        best = self._best_individual(population)
        elapsed = time.perf_counter() - start

        return RunResult(
            problem_name=self.problem.name,
            encoding_name=self.encoding.name,
            best_fitness=float(best.fitness),
            best_solution=best.phenotype,
            history_best=history_best,
            history_mean=history_mean,
            valid_ratio_history=valid_ratio_history,
            repair_ratio_history=repair_ratio_history,
            diversity_history=diversity_history,
            best_solution_history=best_solution_history,
            evaluations=self.evaluations,
            elapsed_seconds=elapsed,
            seed=self.config.seed,
        )