import copy
import pandas as pd
from src.core.engine import EvolutionaryEngine


def run_multiple(problem, encoding, config, seeds: list[int]):
    rows = []
    run_results = []

    for seed in seeds:
        local_config = copy.deepcopy(config)
        local_config.seed = seed

        engine = EvolutionaryEngine(problem, encoding, local_config)
        result = engine.run()
        run_results.append(result)

        rows.append(
            {
                "problem": result.problem_name,
                "encoding": result.encoding_name,
                "seed": result.seed,
                "best_fitness": result.best_fitness,
                "evaluations": result.evaluations,
                "elapsed_seconds": result.elapsed_seconds,
                "final_valid_ratio": result.valid_ratio_history[-1] if result.valid_ratio_history else 0.0,
                "final_repair_ratio": result.repair_ratio_history[-1] if result.repair_ratio_history else 0.0,
                "final_diversity": result.diversity_history[-1] if result.diversity_history else 0.0,
            }
        )

    return pd.DataFrame(rows), run_results