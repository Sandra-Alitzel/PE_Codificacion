import pandas as pd


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["problem", "encoding"])
        .agg(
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


def rank_encodings(df_summary: pd.DataFrame) -> pd.DataFrame:
    ranked_frames = []

    for problem_name, group in df_summary.groupby("problem"):
        ordered = group.sort_values("best_mean", ascending=True).copy()
        ordered["rank"] = range(1, len(ordered) + 1)
        ranked_frames.append(ordered)

    return pd.concat(ranked_frames, ignore_index=True)