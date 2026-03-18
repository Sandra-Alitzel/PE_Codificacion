from pathlib import Path
import json
import pandas as pd


def save_results(df: pd.DataFrame, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_run_history(result, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "problem_name": result.problem_name,
        "encoding_name": result.encoding_name,
        "best_fitness": result.best_fitness,
        "best_solution": result.best_solution,
        "history_best": result.history_best,
        "history_mean": result.history_mean,
        "valid_ratio_history": result.valid_ratio_history,
        "repair_ratio_history": result.repair_ratio_history,
        "diversity_history": result.diversity_history,
        "best_solution_history": result.best_solution_history,
        "evaluations": result.evaluations,
        "elapsed_seconds": result.elapsed_seconds,
        "seed": result.seed,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)