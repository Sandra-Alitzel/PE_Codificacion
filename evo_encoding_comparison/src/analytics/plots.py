import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_comparison_histories(results: list):
    fig, ax = plt.subplots()

    for result in results:
        ax.plot(result.history_best, label=result.encoding_name)

    ax.set_xlabel("Generación")
    ax.set_ylabel("Mejor fitness")
    ax.set_title("Comparación de convergencia")
    ax.legend()
    return fig


def plot_average_histories(grouped_results: dict[str, list]):
    fig, ax = plt.subplots()

    for encoding_name, result_list in grouped_results.items():
        if not result_list:
            continue

        min_len = min(len(r.history_best) for r in result_list)
        truncated = [r.history_best[:min_len] for r in result_list]
        mean_curve = pd.DataFrame(truncated).mean(axis=0)
        ax.plot(range(1, min_len + 1), mean_curve, label=encoding_name)

    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness promedio del mejor")
    ax.set_title("Convergencia promedio por codificación")
    ax.legend()
    return fig


def plot_boxplot_from_dataframe(df: pd.DataFrame, problem_name: str):
    subset = df[df["problem"] == problem_name]
    encodings = list(subset["encoding"].unique())
    data = [subset[subset["encoding"] == enc]["best_fitness"].tolist() for enc in encodings]

    fig, ax = plt.subplots()
    ax.boxplot(data, tick_labels=encodings)
    ax.set_title(f"Distribución de fitness final - {problem_name}")
    ax.set_ylabel("Best fitness")
    return fig


def plot_validity_repair_histories(grouped_results: dict[str, list]):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    for encoding_name, result_list in grouped_results.items():
        if not result_list:
            continue

        min_len = min(len(r.valid_ratio_history) for r in result_list)
        valid_curves = [r.valid_ratio_history[:min_len] for r in result_list]
        repair_curves = [r.repair_ratio_history[:min_len] for r in result_list]

        valid_mean = pd.DataFrame(valid_curves).mean(axis=0)
        repair_mean = pd.DataFrame(repair_curves).mean(axis=0)

        axes[0].plot(range(1, min_len + 1), valid_mean, label=encoding_name)
        axes[1].plot(range(1, min_len + 1), repair_mean, label=encoding_name)

    axes[0].set_title("Validez promedio")
    axes[0].set_xlabel("Generación")
    axes[0].set_ylabel("Proporción")
    axes[0].legend()

    axes[1].set_title("Reparación promedio")
    axes[1].set_xlabel("Generación")
    axes[1].set_ylabel("Proporción")
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_diversity_histories(grouped_results: dict[str, list]):
    fig, ax = plt.subplots()

    for encoding_name, result_list in grouped_results.items():
        if not result_list:
            continue

        min_len = min(len(r.diversity_history) for r in result_list)
        diversity_curves = [r.diversity_history[:min_len] for r in result_list]
        diversity_mean = pd.DataFrame(diversity_curves).mean(axis=0)
        ax.plot(range(1, min_len + 1), diversity_mean, label=encoding_name)

    ax.set_title("Diversidad promedio por codificación")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Diversidad")
    ax.legend()
    return fig


def plot_nqueens_board(solution: list[int]):
    n = len(solution)
    board = np.zeros((n, n), dtype=int)
    for row, col in enumerate(solution):
        if 0 <= col < n:
            board[row, col] = 1

    fig, ax = plt.subplots()
    ax.imshow(board, interpolation="nearest")
    ax.set_title("Tablero N-Reinas")
    ax.set_xlabel("Columna")
    ax.set_ylabel("Fila")
    return fig


def build_tsp_edges_table(route: list[int]) -> pd.DataFrame:
    rows = []
    n = len(route)

    for i in range(n):
        a = route[i]
        b = route[(i + 1) % n]
        rows.append({"from": a, "to": b})

    return pd.DataFrame(rows)