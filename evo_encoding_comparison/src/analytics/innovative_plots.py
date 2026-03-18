from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import plotly.graph_objects as go


def compute_normalized_performance(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte best_mean en score [0, 1] por problema:
    1 = mejor codificación del problema
    0 = peor codificación del problema
    """
    rows = []

    for problem_name, group in summary_df.groupby("problem"):
        best_val = group["best_mean"].min()
        worst_val = group["best_mean"].max()

        denom = worst_val - best_val
        if abs(denom) < 1e-12:
            scores = [1.0] * len(group)
        else:
            scores = (worst_val - group["best_mean"]) / denom

        temp = group.copy()
        temp["performance_score"] = scores
        rows.append(temp)

    return pd.concat(rows, ignore_index=True)


def build_problem_metadata() -> pd.DataFrame:
    """
    Metadatos conceptuales para explicar por qué una codificación puede rendir mejor.
    Escalas de 0 a 1.
    """
    data = [
        ("rastrigin", "continuo_multimodal", 1.0, 0.0, 0.2),
        ("bukin", "continuo_estrecho", 1.0, 0.0, 0.4),
        ("himmelblau", "continuo_multimodal", 1.0, 0.0, 0.2),
        ("eggholder", "continuo_irregular", 1.0, 0.0, 0.3),
        ("tsp", "permutacional", 0.0, 1.0, 1.0),
        ("nqueens", "permutacional", 0.0, 1.0, 1.0),
    ]
    return pd.DataFrame(
        data,
        columns=["problem", "problem_type", "continuous_level", "permutation_level", "constraint_level"],
    )


def infer_problem_type(problem_name: str) -> str:
    problem_name = problem_name.lower()
    if problem_name in {"tsp", "nqueens"}:
        return "Permutacional"
    if problem_name == "bukin":
        return "Continuo estrecho"
    if problem_name == "eggholder":
        return "Continuo irregular"
    return "Continuo"


def plot_narrative_heatmap(summary_df: pd.DataFrame):
    """
    Heatmap principal:
    - color = performance_score
    - número = best_mean
    - círculo interno = repair_mean
    - borde = valid_mean
    """
    df = compute_normalized_performance(summary_df.copy())

    problems = list(df["problem"].unique())
    encodings = [enc for enc in ["binary", "real", "integer"] if enc in df["encoding"].unique()]

    fig, ax = plt.subplots(figsize=(1.9 * len(encodings) + 2, 0.9 * len(problems) + 2))

    score_matrix = np.full((len(problems), len(encodings)), np.nan)
    repair_matrix = np.full((len(problems), len(encodings)), np.nan)
    valid_matrix = np.full((len(problems), len(encodings)), np.nan)
    mean_matrix = np.full((len(problems), len(encodings)), np.nan)

    for i, p in enumerate(problems):
        for j, e in enumerate(encodings):
            sub = df[(df["problem"] == p) & (df["encoding"] == e)]
            if not sub.empty:
                row = sub.iloc[0]
                score_matrix[i, j] = row["performance_score"]
                repair_matrix[i, j] = row.get("repair_mean", np.nan)
                valid_matrix[i, j] = row.get("valid_mean", np.nan)
                mean_matrix[i, j] = row["best_mean"]

    im = ax.imshow(score_matrix, aspect="auto", interpolation="nearest")

    for i in range(len(problems)):
        for j in range(len(encodings)):
            if np.isnan(score_matrix[i, j]):
                continue

            # texto principal: fitness medio
            ax.text(
                j,
                i - 0.08,
                f"{mean_matrix[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white" if score_matrix[i, j] < 0.45 else "black",
            )

            # círculo pequeño = reparación
            repair_val = repair_matrix[i, j] if not np.isnan(repair_matrix[i, j]) else 0.0
            radius = 0.05 + 0.16 * min(max(repair_val, 0.0), 1.0)
            circ = Circle((j, i + 0.23), radius=radius, fill=False, linewidth=1.8)
            ax.add_patch(circ)

            # borde validez
            valid_val = valid_matrix[i, j] if not np.isnan(valid_matrix[i, j]) else 0.0
            alpha = 0.2 + 0.8 * min(max(valid_val, 0.0), 1.0)
            rect = Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, linewidth=2.2, alpha=alpha)
            ax.add_patch(rect)

    ax.set_xticks(range(len(encodings)))
    ax.set_xticklabels([e.capitalize() for e in encodings], fontsize=11)
    ax.set_yticks(range(len(problems)))
    ax.set_yticklabels([p.capitalize() for p in problems], fontsize=11)
    ax.set_title("Mapa narrativo de desempeño por problema y codificación", fontsize=14, pad=14)
    ax.set_xlabel("Codificación")
    ax.set_ylabel("Problema")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Score normalizado de desempeño (1 = mejor del problema)")

    fig.tight_layout()
    return fig
def plot_bubble_matrix(summary_df: pd.DataFrame):
    """
    Burbuja:
    - x = encoding
    - y = problem
    - color = performance_score
    - tamaño = estabilidad (menos std = más grande)
    - grosor borde = repair_mean
    """
    df = compute_normalized_performance(summary_df.copy())

    problems = list(df["problem"].unique())
    encodings = [enc for enc in ["binary", "real", "integer"] if enc in df["encoding"].unique()]

    x_map = {e: i for i, e in enumerate(encodings)}
    y_map = {p: i for i, p in enumerate(problems)}

    x = []
    y = []
    sizes = []
    colors = []
    line_widths = []
    labels = []

    for _, row in df.iterrows():
        x.append(x_map[row["encoding"]])
        y.append(y_map[row["problem"]])

        std = float(row.get("best_std", 0.0) if pd.notna(row.get("best_std", 0.0)) else 0.0)
        size = 500 / (1.0 + 8.0 * std)
        size = max(size, 70)
        sizes.append(size)

        colors.append(row["performance_score"])

        repair = float(row.get("repair_mean", 0.0) if pd.notna(row.get("repair_mean", 0.0)) else 0.0)
        line_widths.append(1.0 + 8.0 * repair)

        labels.append(
            f"{row['problem']}<br>"
            f"{row['encoding']}<br>"
            f"mean={row['best_mean']:.4f}<br>"
            f"std={row.get('best_std', 0.0):.4f}<br>"
            f"repair={row.get('repair_mean', 0.0):.4f}"
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=[row["encoding"][0].upper() for _, row in df.iterrows()],
            textposition="middle center",
            hovertext=labels,
            hoverinfo="text",
            marker=dict(
                size=sizes,
                color=colors,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Score"),
                line=dict(width=line_widths, color="black"),
                opacity=0.85,
            ),
        )
    )

    fig.update_layout(
        title="Bubble matrix: desempeño, estabilidad y reparación",
        xaxis=dict(
            tickmode="array",
            tickvals=list(x_map.values()),
            ticktext=[e.capitalize() for e in encodings],
            title="Codificación",
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=list(y_map.values()),
            ticktext=[p.capitalize() for p in problems],
            title="Problema",
            autorange="reversed",
        ),
        height=500,
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_problem_encoding_sankey(summary_df: pd.DataFrame):
    """
    Sankey:
    Tipo de problema -> problema -> codificación ganadora
    """
    df = compute_normalized_performance(summary_df.copy())

    winners = []
    for problem_name, group in df.groupby("problem"):
        best_row = group.sort_values("best_mean", ascending=True).iloc[0]
        winners.append(
            {
                "problem": problem_name,
                "problem_type": infer_problem_type(problem_name),
                "winner": best_row["encoding"],
                "winner_score": best_row["performance_score"],
            }
        )
    winners_df = pd.DataFrame(winners)

    left_nodes = list(winners_df["problem_type"].unique())
    mid_nodes = list(winners_df["problem"].unique())
    right_nodes = list(winners_df["winner"].unique())

    labels = left_nodes + mid_nodes + right_nodes
    idx = {label: i for i, label in enumerate(labels)}

    source = []
    target = []
    value = []

    for _, row in winners_df.iterrows():
        source.append(idx[row["problem_type"]])
        target.append(idx[row["problem"]])
        value.append(1)

        source.append(idx[row["problem"]])
        target.append(idx[row["winner"]])
        value.append(1)

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=18,
                    line=dict(width=0.5),
                    label=labels,
                ),
                link=dict(source=source, target=target, value=value),
            )
        ]
    )

    fig.update_layout(
        title="Flujo conceptual: tipo de problema -> problema -> codificación ganadora",
        height=520,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_encoding_fingerprint():
    """
    Fingerprint conceptual, no experimental.
    Resume compatibilidad estructural.
    """
    categories = [
        "Continuidad",
        "Permutación válida",
        "Baja reparación",
        "Interpretabilidad",
        "Precisión local",
    ]

    profiles = {
        "Binaria": [0.35, 0.30, 0.40, 0.60, 0.45],
        "Real": [0.95, 0.55, 0.80, 0.85, 0.95],
        "Entera": [0.20, 0.98, 0.95, 0.80, 0.75],
    }

    fig = go.Figure()

    for name, vals in profiles.items():
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=name,
                opacity=0.35,
            )
        )

    fig.update_layout(
        title="Fingerprint estructural de las codificaciones",
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=520,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def build_auto_insights(summary_df: pd.DataFrame) -> list[str]:
    df = compute_normalized_performance(summary_df.copy())
    insights: list[str] = []

    if df.empty:
        return insights

    winners = (
        df.sort_values(["problem", "best_mean"], ascending=[True, True])
        .groupby("problem", as_index=False)
        .first()
    )

    winner_counts = winners["encoding"].value_counts().to_dict()
    for enc, count in winner_counts.items():
        insights.append(f"{enc.capitalize()} ganó en {count} problema(s).")

    if "repair_mean" in df.columns:
        repair_avg = df.groupby("encoding")["repair_mean"].mean().sort_values()
        if not repair_avg.empty:
            insights.append(
                f"La codificación con menor reparación promedio fue {repair_avg.index[0].capitalize()}."
            )

    if "best_std" in df.columns:
        std_avg = df.groupby("encoding")["best_std"].mean().sort_values()
        if not std_avg.empty:
            insights.append(
                f"La codificación más estable en promedio fue {std_avg.index[0].capitalize()}."
            )

    return insights