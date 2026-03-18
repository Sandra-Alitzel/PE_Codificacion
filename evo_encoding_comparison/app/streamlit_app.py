import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import pandas as pd

from src.models.config import EAConfig
from src.core.engine import EvolutionaryEngine
from src.core.experiment_runner import run_multiple
from src.analytics.statistics import (
    compute_experiment_summary,
    compute_problem_winners,
    build_automatic_conclusions,
)
from src.analytics.plots import (
    plot_comparison_histories,
    plot_average_histories,
    plot_boxplot_from_dataframe,
    plot_validity_repair_histories,
    plot_diversity_histories,
    plot_nqueens_board,
    build_tsp_edges_table,
)
from src.analytics.innovative_plots import (
    plot_narrative_heatmap,
    plot_bubble_matrix,
    plot_problem_encoding_sankey,
    plot_encoding_fingerprint,
    build_auto_insights,
)
from src.problems.rastrigin import RastriginProblem
from src.problems.bukin import BukinProblem
from src.problems.himmelblau import HimmelblauProblem
from src.problems.eggholder import EggholderProblem
from src.problems.nqueens import NQueensProblem
from src.problems.tsp import TSPProblem
from src.encodings.binary import BinaryEncoding
from src.encodings.real import RealEncoding
from src.encodings.integer import IntegerEncoding
from src.utils.io_utils import load_distance_matrix

st.set_page_config(page_title="Comparación de codificaciones", layout="wide")

st.title("Plataforma experimental de codificaciones en algoritmos evolutivos - Versión 4")

st.sidebar.header("Configuración experimental")

problem_option = st.sidebar.selectbox(
    "Problema",
    [
        "Rastrigin 2D",
        "Rastrigin 5D",
        "Bukin",
        "Himmelblau",
        "Eggholder",
        "TSP 17",
        "N-Reinas 16",
    ],
)

mode_option = st.sidebar.radio(
    "Modo de análisis",
    ["Corrida individual", "Comparación simple", "Experimento múltiple"],
)

encoding_option = st.sidebar.selectbox(
    "Codificación",
    ["Binaria", "Real", "Entera"],
)

population_size = st.sidebar.slider("Tamaño de población", 20, 300, 100)
generations = st.sidebar.slider("Generaciones", 10, 500, 200)
seed = st.sidebar.number_input("Semilla base", value=42, step=1)
num_runs = st.sidebar.slider("Número de corridas", 2, 30, 10)
run_button = st.sidebar.button("Ejecutar análisis")


def build_problem(name: str):
    if name == "Rastrigin 2D":
        return RastriginProblem(dimension=2)
    if name == "Rastrigin 5D":
        return RastriginProblem(dimension=5)
    if name == "Bukin":
        return BukinProblem()
    if name == "Himmelblau":
        return HimmelblauProblem()
    if name == "Eggholder":
        return EggholderProblem()
    if name == "TSP 17":
        matrix = load_distance_matrix("data/Matriz_de_Distancias_17.csv")
        return TSPProblem(distance_matrix=matrix)
    return NQueensProblem(dimension=16)


def build_encoding(name: str):
    if name == "Binaria":
        return BinaryEncoding(bits_per_variable=16, mutation_rate=0.01)
    if name == "Real":
        return RealEncoding(sigma=0.15, alpha=0.5)
    return IntegerEncoding(mutation_rate=0.2)


def available_encodings(problem):
    encs = [
        BinaryEncoding(bits_per_variable=16, mutation_rate=0.01),
        RealEncoding(sigma=0.15, alpha=0.5),
    ]
    if problem.name in {"tsp", "nqueens"}:
        encs.append(IntegerEncoding(mutation_rate=0.2))
    return encs


problem = build_problem(problem_option)

config = EAConfig(
    population_size=population_size,
    generations=generations,
    crossover_rate=0.9,
    mutation_rate=0.1,
    elite_size=2,
    tournament_size=3,
    seed=int(seed),
)

st.markdown("## Storytelling pedagógico")
with st.expander("1. Qué problema tenemos", expanded=True):
    st.write(
        "Buscamos analizar cómo impacta la representación del individuo "
        "en la calidad de la solución, la convergencia, la estabilidad y la validez."
    )

with st.expander("2. Qué mantenemos fijo", expanded=True):
    st.write(
        "La selección por torneo y el elitismo permanecen constantes para que "
        "la comparación sea atribuible principalmente a la codificación."
    )

with st.expander("3. Qué medimos", expanded=True):
    st.write(
        "Fitness final, convergencia, validez, reparación, diversidad poblacional "
        "y estabilidad entre corridas."
    )

if run_button:
    if mode_option == "Corrida individual":
        encoding = build_encoding(encoding_option)

        if encoding.name == "integer" and problem.name not in {"tsp", "nqueens"}:
            st.error("La codificación entera solo aplica a TSP y N-Reinas.")
            st.stop()

        result = EvolutionaryEngine(problem, encoding, config).run()

        c1, c2, c3 = st.columns(3)
        c1.metric("Mejor fitness", f"{result.best_fitness:.6f}")
        c2.metric("Evaluaciones", result.evaluations)
        c3.metric("Tiempo (s)", f"{result.elapsed_seconds:.4f}")

        st.markdown("## Mejor solución")
        st.write(result.best_solution)

        df_history = pd.DataFrame(
            {
                "generacion": range(1, len(result.history_best) + 1),
                "best": result.history_best,
                "mean": result.history_mean,
                "valid_ratio": result.valid_ratio_history,
                "repair_ratio": result.repair_ratio_history,
                "diversity": result.diversity_history,
            }
        )

        st.markdown("## Trazas del proceso")
        st.dataframe(df_history, use_container_width=True)
        st.line_chart(df_history.set_index("generacion")[["best", "mean"]])
        st.line_chart(df_history.set_index("generacion")[["valid_ratio", "repair_ratio"]])
        st.line_chart(df_history.set_index("generacion")[["diversity"]])

        if problem.name == "nqueens":
            st.markdown("## Visualización del tablero")
            st.pyplot(plot_nqueens_board(result.best_solution))

        if problem.name == "tsp":
            st.markdown("## Tour encontrado")
            st.dataframe(build_tsp_edges_table(result.best_solution), use_container_width=True)

    elif mode_option == "Comparación simple":
        results = []
        rows = []

        for encoding in available_encodings(problem):
            result = EvolutionaryEngine(problem, encoding, config).run()
            results.append(result)
            rows.append(
                {
                    "encoding": result.encoding_name,
                    "best_fitness": result.best_fitness,
                    "evaluations": result.evaluations,
                    "elapsed_seconds": result.elapsed_seconds,
                    "final_valid_ratio": result.valid_ratio_history[-1] if result.valid_ratio_history else 0.0,
                    "final_repair_ratio": result.repair_ratio_history[-1] if result.repair_ratio_history else 0.0,
                    "final_diversity": result.diversity_history[-1] if result.diversity_history else 0.0,
                }
            )

        comparison_df = pd.DataFrame(rows).sort_values("best_fitness", ascending=True)

        st.markdown("## Tabla comparativa")
        st.dataframe(comparison_df, use_container_width=True)

        st.markdown("## Curvas de convergencia")
        st.pyplot(plot_comparison_histories(results))

        winner = comparison_df.iloc[0]
        st.success(
            f"En esta corrida, la mejor codificación fue "
            f"{winner['encoding']} con fitness {winner['best_fitness']:.6f}."
        )

    else:
        seeds = list(range(int(seed), int(seed) + num_runs))
        all_frames = []
        grouped_results = {}

        for encoding in available_encodings(problem):
            df, run_results = run_multiple(problem, encoding, config, seeds)
            all_frames.append(df)
            grouped_results[encoding.name] = run_results

        results_df = pd.concat(all_frames, ignore_index=True)
        summary_df = compute_experiment_summary(results_df)
        ranking_df = compute_problem_winners(summary_df)
        conclusions = build_automatic_conclusions(summary_df)

        st.markdown("## Resultados de corridas múltiples")
        st.dataframe(results_df, use_container_width=True)

        st.markdown("## Resumen estadístico")
        st.dataframe(summary_df, use_container_width=True)


        st.markdown("## Visualizaciones innovadoras para comparación global")

        tab1, tab2 = st.tabs([
            "Bubble matrix",
            "Fingerprint",
        ])

        with tab1:
            st.plotly_chart(plot_bubble_matrix(summary_df), use_container_width=True)
            st.caption(
                "Color = score de desempeño. "
                "Tamaño = estabilidad relativa. "
                "Borde = reparación promedio."
            )

        with tab2:
            st.plotly_chart(plot_encoding_fingerprint(), use_container_width=True)
            st.caption(
                "Resumen conceptual de compatibilidad estructural entre codificación y problema."
            )

        st.markdown("## Deducciones automáticas")
        for insight in build_auto_insights(summary_df):
            st.write(f"- {insight}")

        st.markdown("## Ranking de codificaciones")
        st.dataframe(ranking_df, use_container_width=True)

        st.markdown("## Boxplot de fitness final")
        st.pyplot(plot_boxplot_from_dataframe(results_df, problem.name))

        st.markdown("## Convergencia promedio")
        st.pyplot(plot_average_histories(grouped_results))

        st.markdown("## Validez y reparación promedio")
        st.pyplot(plot_validity_repair_histories(grouped_results))

        st.markdown("## Diversidad promedio")
        st.pyplot(plot_diversity_histories(grouped_results))

        st.markdown("## Conclusiones automáticas")
        for conclusion in conclusions:
            st.write(f"- {conclusion}")

        winner = ranking_df.iloc[0]
        st.success(
            f"Según el promedio de {num_runs} corridas, la mejor codificación para "
            f"{winner['problem']} fue {winner['encoding']}."
        )

        csv_results = results_df.to_csv(index=False).encode("utf-8")
        csv_summary = summary_df.to_csv(index=False).encode("utf-8")
        csv_ranking = ranking_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Descargar corridas CSV",
            data=csv_results,
            file_name=f"runs_{problem.name}.csv",
            mime="text/csv",
        )

        st.download_button(
            "Descargar resumen CSV",
            data=csv_summary,
            file_name=f"summary_{problem.name}.csv",
            mime="text/csv",
        )

        st.download_button(
            "Descargar ranking CSV",
            data=csv_ranking,
            file_name=f"ranking_{problem.name}.csv",
            mime="text/csv",
        )