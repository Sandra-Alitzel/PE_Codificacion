import pandas as pd

from src.models.config import EAConfig
from src.core.experiment_runner import run_multiple
from src.analytics.statistics import compute_experiment_summary, compute_problem_winners
from src.analytics.reporting import save_results, save_run_history
from src.problems.rastrigin import RastriginProblem
from src.problems.bukin import BukinProblem
from src.problems.himmelblau import HimmelblauProblem
from src.problems.eggholder import EggholderProblem
from src.encodings.binary import BinaryEncoding
from src.encodings.real import RealEncoding


def main() -> None:
    config = EAConfig(
        population_size=100,
        generations=200,
        crossover_rate=0.9,
        mutation_rate=0.1,
        elite_size=2,
        tournament_size=3,
    )

    seeds = list(range(30))
    problems = [
        RastriginProblem(dimension=2),
        RastriginProblem(dimension=5),
        BukinProblem(),
        HimmelblauProblem(),
        EggholderProblem(),
    ]
    encodings = [
        BinaryEncoding(bits_per_variable=16, mutation_rate=0.01),
        RealEncoding(sigma=0.15, alpha=0.5),
    ]

    frames = []
    for problem in problems:
        for encoding in encodings:
            df, run_results = run_multiple(problem, encoding, config, seeds)
            frames.append(df)

            for result in run_results:
                save_run_history(
                    result,
                    f"results/raw/histories/{result.problem_name}_{result.encoding_name}_seed_{result.seed}.json",
                )

    all_results = pd.concat(frames, ignore_index=True)
    summary = compute_experiment_summary(all_results)
    ranking = compute_problem_winners(summary)

    save_results(all_results, "results/raw/parametric_runs.csv")
    save_results(summary, "results/processed/parametric_summary.csv")
    save_results(ranking, "results/processed/parametric_ranking.csv")

    print(summary)
    print(ranking)


if __name__ == "__main__":
    main()