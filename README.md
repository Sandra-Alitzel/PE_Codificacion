# 🧬 Comparación de Codificaciones en Algoritmos Evolutivos

## 🎯 Objetivo del proyecto

Este proyecto implementa un **Algoritmo Evolutivo (AE)** para analizar el impacto de distintas **codificaciones (binaria, real y entera)** en problemas de optimización:

* Funciones continuas (Rastrigin, Bukin, Himmelblau, Eggholder)
* Problemas combinatorios (TSP, N-Reinas)

El objetivo es evaluar:

* Calidad de la solución
* Velocidad de convergencia
* Estabilidad entre ejecuciones
* Necesidad de reparación
* Adecuación entre problema y representación

---

# 🧩 Estructura del proyecto

```text
src/
├── core/               # Motor evolutivo (selección, elitismo, ejecución)
├── encodings/          # Codificaciones (binaria, real, entera)
├── problems/           # Problemas de optimización
├── analytics/          # Métricas, estadísticas y gráficas
├── models/             # Configuración y estructuras de datos
├── utils/              # Utilidades (lectura de datos, etc.)

experiments/            # Scripts de ejecución masiva
app/                    # Interfaz Streamlit
tests/                  # Pruebas unitarias
results/                # Resultados generados
```

---

# 📊 Criterios de evaluación y dónde se cumplen

---

## 1️⃣ Implementación de las codificaciones

### ✔️ Requisito:

* Implementar codificación binaria, real y entera
* Mapeo binario con precisión adecuada
* Decodificación correcta

### 📍 Dónde está en el proyecto:

* **Binaria**

  * `src/encodings/binary.py`
  * Mapeo:

    ```python
    real_value = lower + (integer_value / max_int) * (upper - lower)
    ```
  * Soporte para:

    * funciones continuas
    * problemas combinatorios (matriz binaria + decodificación)

* **Real**

  * `src/encodings/real.py`
  * Representación directa + random keys para combinatorios

* **Entera**

  * `src/encodings/integer.py`
  * Permutaciones válidas con OX + swap

### 💡 Qué demuestra:

* Cada codificación está alineada con el tipo de problema
* Se respeta la relación genotipo → fenotipo

---

## 2️⃣ Resolución de problemas de optimización

### ✔️ Requisito:

* Resolver correctamente todos los problemas
* Generar soluciones válidas

### 📍 Dónde está:

* Problemas:

  * `src/problems/rastrigin.py`
  * `src/problems/bukin.py`
  * `src/problems/himmelblau.py`
  * `src/problems/eggholder.py`
  * `src/problems/tsp.py`
  * `src/problems/nqueens.py`

* Evaluación:

  ```python
  fitness = self.problem.evaluate(repaired)
  ```

* Validación:

  ```python
  self.problem.is_valid(phenotype)
  ```

### 💡 Qué demuestra:

* El algoritmo produce soluciones válidas en todos los dominios
* Se respetan restricciones del problema

---

## 3️⃣ Diseño experimental

### ✔️ Requisito:

* Experimentos comparables y replicables
* Parámetros controlados

### 📍 Dónde está:

* Configuración:

  * `src/models/config.py`

* Runner:

  * `src/core/experiment_runner.py`

* Seeds controladas:

  ```python
  seeds = list(range(30))
  ```

* Ejecución batch:

  * `experiments/run_parametric.py`
  * `experiments/run_combinatorial.py`

### 💡 Qué demuestra:

* Comparaciones justas
* Reproducibilidad
* Control experimental

---

## 4️⃣ Análisis comparativo entre codificaciones

### ✔️ Requisito:

* Analizar impacto de cada codificación

### 📍 Dónde está:

* Estadística:

  * `src/analytics/statistics.py`
  * `compute_experiment_summary()`

* Ranking:

  * `compute_problem_winners()`

* Conclusiones automáticas:

  * `build_automatic_conclusions()`

* Visualizaciones:

  * `src/analytics/plots.py`
  * `src/analytics/innovative_plots.py`

### 💡 Qué demuestra:

* Comparación objetiva
* Identificación de patrones
* Relación entre estructura del problema y representación

---

## 5️⃣ Presentación de resultados

### ✔️ Requisito:

* Tablas, gráficas y métricas claras

### 📍 Dónde está:

* Tablas:

  * `summary_df`, `ranking_df`

* Gráficas:

  * Convergencia
  * Boxplots
  * Heatmap narrativo
  * Bubble matrix
  * Sankey
  * Fingerprint

* Interfaz:

  * `app/streamlit_app.py`

### 💡 Qué demuestra:

* Resultados interpretables
* Comparación visual directa
* Storytelling claro

---

## 6️⃣ Validez y reparación

### ✔️ Requisito:

* Permutaciones válidas
* Sin duplicados ni omisiones
* Reparación coherente
* Clipping en continuos

### 📍 Dónde está:

* Reparación:

  * `src/problems/tsp.py`
  * `src/problems/nqueens.py`

```python
repaired = problem.repair(phenotype)
```

* Clipping:

  * `src/encodings/real.py`

```python
np.clip(...)
```

* Validación:

  ```python
  problem.is_valid(...)
  ```

### 💡 Qué demuestra:

* Robustez del algoritmo
* Soluciones siempre factibles
* Cumplimiento de restricciones

---

# 🧠 Principales conclusiones del proyecto

* La **codificación real** domina en problemas continuos
* La **codificación entera** domina en problemas permutacionales
* La **codificación binaria** es generalista pero menos eficiente estructuralmente
* El rendimiento depende de:

  * la geometría del espacio de búsqueda
  * la estructura de la solución
  * la compatibilidad con operadores evolutivos

---

# 🚀 Cómo ejecutar

## Instalar dependencias

```bash
pip install -r requirements.txt
```

## Ejecutar experimentos

```bash
python experiments/run_parametric.py
python experiments/run_combinatorial.py
```

## Ejecutar app

```bash
streamlit run app/streamlit_app.py
```

---

# 📈 Visualizaciones destacadas

* Heatmap narrativo (comparación global)
* Bubble matrix (desempeño + estabilidad)
* Sankey (tipo de problema → codificación)
* Fingerprint (análisis estructural)

---

# 🧪 Pruebas

```bash
pytest
```

Incluyen:

* decodificación
* reparación
* funciones objetivo
* random keys

---

# 📌 Conclusión final

Este proyecto demuestra que:

> La eficiencia de un algoritmo evolutivo no depende solo del operador,
> sino de qué tan bien la representación respeta la estructura del problema.

---

#