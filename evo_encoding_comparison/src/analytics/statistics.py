import pandas as pd

def compute_problem_winners(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with the best encoding for each problem based on best_mean fitness.
    """
    winners = summary_df.loc[summary_df.groupby('problem')['best_mean'].idxmin()]
    return winners[['problem', 'encoding', 'best_mean']].reset_index(drop=True)

def build_automatic_conclusions(summary_df: pd.DataFrame) -> list:
    """
    Generates automatic conclusions based on the summary DataFrame.
    """
    conclusions = []
    winners = compute_problem_winners(summary_df)
    for _, row in winners.iterrows():
        conclusions.append(
            f"Para el problema {row['problem']}, la codificación ganadora fue {row['encoding']} (fitness promedio: {row['best_mean']:.4f})."
        )
    return conclusions


def compute_experiment_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["problem", "encoding"])
        .agg(
            runs=("best_fitness", "count"),
            best_min=("best_fitness", "min"),
            best_mean=("best_fitness", "mean"),
            best_median=("best_fitness", "median"),
            best_std=("best_fitness", "std"),
            time_mean=("elapsed_seconds", "mean"),
            eval_mean=("evaluations", "mean"),
            valid_mean=("final_valid_ratio", "mean"),
            repair_mean=("final_repair_ratio", "mean"),
        )
        .reset_index()
    )
    return summary


def compute_problem_winners(summary_df: pd.DataFrame) -> pd.DataFrame:
    winners = []
    for problem_name, group in summary_df.groupby("problem"):
        ordered = group.sort_values("best_mean", ascending=True).copy()
        ordered["rank"] = range(1, len(ordered) + 1)
        winners.append(ordered)
    return pd.concat(winners, ignore_index=True)