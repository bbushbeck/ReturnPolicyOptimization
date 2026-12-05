# Optimización del contexto de LLMs mediante Knapsack adaptativo para devoluciones

**TC2038.603 — Análisis y Diseño de Algoritmos Avanzados — Equipo 2 — Tecnológico de Monterrey, Ago–Dic 2026**

María Fernanda Espinosa Vásquez · Hugo Guajardo González · José Ricardo Alfaro Montelongo · María Fernanda García Bushbeck

Póster A0: [`poster/poster.pdf`](llm-return-policy-optimization/poster/poster.pdf) · Reporte IEEE: [`paper/Midterm2.pdf`](llm-return-policy-optimization/paper/Midterm2.pdf)

---

## 1. Problema y motivación

Un sistema que decide devoluciones con un LLM suele enviarle el manual de políticas completo. Eso aumenta los tokens de entrada, el costo y la latencia, y además mete reglas irrelevantes que pueden confundir al modelo. Si en cambio se recorta el contexto sin cuidado, se pueden perder justo las condiciones y excepciones que cambian la decisión (por ejemplo, venta final + producto dañado).

Proponemos **seleccionar la evidencia como un problema de optimización combinatoria**: enviar al LLM el subconjunto de reglas más barato que conserve la relevancia necesaria y respete las dependencias entre reglas.

## 2. Pregunta de investigación e hipótesis

**Pregunta:** ¿Cuánto puede reducir la selección de reglas con Knapsack los tokens de entrada de un LLM para decidir devoluciones, y cómo cambian la exactitud y la completitud de citas frente al manual completo?

**Hipótesis y umbrales fijados antes del benchmark final (M3):**

| Meta | Umbral |
|---|---|
| Ahorro de tokens reales de entrada | ≥ 50 % |
| Pérdida de exactitud frente al manual completo | ≤ 2 puntos porcentuales |
| Completitud de citas | ≥ 95 % |
| Excepciones con evidencia completa | 100 % |
| Determinismo del selector (configuración fija) | Medido y reportado |

**Entradas:** consulta *q*, política de *n* reglas con costo *cᵢ* > 0 y relevancia *rᵢ* ≥ 0, presupuesto *B*.
**Salidas:** subconjunto de reglas → contexto reducido → decisión del LLM (`APPROVE`, `REJECT`, `REVIEW`, `INSUFFICIENT_CONTEXT`), citas y justificación.

## 3. De M1–M2 a M3–M4

| Etapa | Qué se hizo | Dónde |
|---|---|---|
| **M1** — Algoritmo base | Knapsack 0/1 por programación dinámica sobre 8 reglas: 64.16 % de reducción de costo sintético. | `m1_knapsack_experiment.py` |
| **M2** — Evaluación controlada | 10 consultas × 30 repeticiones: 64.28 % de reducción y cobertura completa, pero con relevancia de un *oráculo* que conocía las reglas necesarias. | `m2_robustness_experiment.py`, `results/m2_*` |
| **M3** — Calidad y asignación de recursos | Se reemplaza el oráculo por **BM25** calculado solo con el texto de la consulta y la política; se agrega **presupuesto adaptativo** (mínimo costo con relevancia objetivo) y **grupos de reglas dependientes**. Umbral α calibrado en un conjunto de desarrollo separado. | `final_benchmark.py`, `src/adaptive.py` |
| **M4** — Benchmark y sistema final | 200 consultas de prueba, 5 métodos, 3 repeticiones; ablación; escalabilidad; **180 inferencias reales** con Qwen2.5:3B. | `final_*.py`, `llm_evaluation.py`, `results/final/`, `results/llm_final/` |

La limitación principal de M2 (relevancia con oráculo) es lo que motivó M3: la prueba `test_no_gold_in_retrieval` verifica que la selección nunca use las respuestas de referencia.

## 4. Arquitectura

```
Solicitud de devolución + política textual (16 reglas)
        │
        ▼
Fragmentación por regla  →  costo cᵢ (unidades léxicas)  +  relevancia rᵢ (BM25)
        │
        ▼
Agrupación en paquetes de reglas dependientes
        │
        ▼
Selector: DP de mínimo costo con relevancia ≥ R(q)
        │
        ▼
Contexto reducido  →  LLM local (Ollama)  →  decisión + citas + justificación
```

## 5. Algoritmo y justificación

Integra dos temas del curso: **recuperación/ranking (BM25)** y **programación dinámica para optimización combinatoria (Knapsack 0/1)**.

**Relevancia.** BM25 con k₁ = 1.2, b = 0.75 sobre el texto de cada regla; puntuaciones × 1000 redondeadas a enteros. El costo es un conteo léxico de palabras y signos (aproximación, no el tokenizador del modelo).

**Knapsack 0/1 (M1, métodos de comparación).** *F[i, b]* = máxima relevancia con las primeras *i* reglas en *b* unidades:

```
F[i, b] = F[i−1, b]                                   si cᵢ > b
F[i, b] = max(F[i−1, b], rᵢ + F[i−1, b−cᵢ])           si cᵢ ≤ b
F[0, b] = 0
```

Por inducción, toda solución óptima incluye o excluye la regla *i*, y la recurrencia evalúa ambos casos, así que el resultado es óptimo para costos enteros y utilidad aditiva.

**Contribución (M3): presupuesto adaptativo con dependencias.**

1. Calcular costo y BM25 de cada regla.
2. Agrupar reglas dependientes en paquetes disjuntos (plazo/recibo/reembolso/cambio; venta final/daños) y sumar costos y relevancias.
3. Llenar la tabla DP hasta el costo total *T* de la política.
4. Buscar el menor *b* con *F[m, b] ≥ R(q)*, donde *R(q) = ⌈α · Σ rᵢ⌉* y α = 0.75 se calibró solo en desarrollo.
5. Reconstruir los paquetes y expandir sus reglas. Si no hay señal BM25, enviar el manual completo.

**Garantías:** costo mínimo exacto dentro del modelo de paquetes disjuntos y umbral aditivo; desempate y orden fijos → mismas decisiones con la misma entrada. **No garantiza** calidad semántica ni optimalidad para grafos de precedencia arbitrarios.

| Método | Tiempo | Espacio adicional |
|---|---|---|
| Top-k / Greedy | O(n log n) | O(n) |
| Knapsack fijo | O(nB) | O(nB) |
| Adaptativo | O(mT + n) | O(mT + n) |

*n* = reglas, *m* = paquetes, *T* = costo total. La DP es pseudopolinomial; se conserva la tabla para reconstruir la solución.

## 6. Instalación y reproducción

**Requisitos:** Python 3.10+ (probado con 3.13.5). El selector no usa dependencias externas. Para la evaluación con LLM: [Ollama](https://ollama.com/) y el modelo `qwen2.5:3b`.

```bash
cd llm-return-policy-optimization

# Pruebas de correctitud (11 pruebas)
python3 -m unittest discover -s tests -v

# M4: benchmark del selector, ablación y escalabilidad
python3 final_benchmark.py --repetitions 3      # → results/final/
python3 final_ablation.py                       # → results/final/ablation.csv
python3 final_scalability.py                    # → results/final/scaling.csv

# M4: evaluación generativa (180 llamadas locales)
ollama pull qwen2.5:3b
python3 llm_evaluation.py --model qwen2.5:3b --cases 12 --repetitions 3 --out results/llm_final

# Históricos M1–M2
python3 m1_knapsack_experiment.py
python3 m2_robustness_experiment.py
```

Las latencias cambian según la máquina; las selecciones no.

## 7. Configuración experimental

| Elemento | Valor |
|---|---|
| Política | 16 reglas textuales sintéticas, 12 escenarios (`results/final/policy.json`) |
| Consultas | 48 de desarrollo (semilla 42) y 200 de prueba (semilla 43), con reglas requeridas y etiqueta de referencia (`results/final/cases.json`) |
| Métodos | Manual completo (baseline sin optimizar), Top-k, Greedy por cociente, Knapsack fijo (B = 292) y Adaptativo |
| Repeticiones | 3 por método (3000 selecciones) |
| LLM | Qwen2.5:3B vía Ollama 0.40.19, digest en `results/llm_final/config.json` |
| Muestreo | temperatura 0, top-p 1, semilla 42, máx. 128 tokens de salida, ventana 4096 |
| Software del selector | Python 3.13.5, Linux x86_64 (metadatos del benchmark sintético) |
| Entorno de inferencia | Windows, Ollama 0.40.19 |
| Hardware | Inferencia: Intel Core i5-10300H @ 2.50 GHz, NVIDIA GeForce GTX 1650, Intel UHD Graphics, 24 GB RAM. No se registró el reparto CPU/GPU. Hardware del benchmark sintético no registrado. |

## 8. Resultados

**Selector (200 consultas, unidades léxicas)** — `results/final/final_summary.csv`

| Método | Unidades | Ahorro | Cobertura | Excepciones completas | Consistencia | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Manual | 585.0 | 0.00 % | 100.0 % | 100.0 % | 100 % | 0.0005 |
| Top-k | 279.4 | 52.25 % | 98.50 % | 76.47 % | 100 % | 0.0072 |
| Greedy | 283.0 | 51.63 % | 96.00 % | 76.47 % | 100 % | 0.0066 |
| Knapsack fijo | 285.1 | 51.26 % | 99.33 % | 76.47 % | 100 % | 0.5664 |
| **Adaptativo** | 285.9 | 51.13 % | **100.0 %** | **100.0 %** | 100 % | 0.6145 |

**Ablación de dependencias** — `results/final/ablation.csv`: sin grupos, cobertura 95.83 % y excepciones 76.47 % (254.25 unidades); con grupos, 100 % y 100 % (285.87 unidades).

**Escalabilidad** — `results/final/scaling.csv`: n ∈ {16…256}, B ∈ {128…1024}, 3 ensayos. Con 256 reglas y B = 1024, Knapsack tarda ≈ 35 ms y ≈ 4.2 MiB.

**Generación con LLM (12 casos × 5 métodos × 3 repeticiones = 180 inferencias)** — `results/llm_final/summary.csv`

| Método | Tokens entrada | Ahorro | Exactitud | Completitud de citas | Acuerdo decisión | Latencia (s) |
|---|---:|---:|---:|---:|---:|---:|
| Manual | 739.7 | 0.00 % | 41.67 % | 68.98 % | 97.22 % | 3.69 |
| Top-k | 419.1 | 43.34 % | 58.33 % | 77.78 % | 100.00 % | 3.88 |
| Greedy | 418.9 | 43.36 % | 50.00 % | 72.22 % | 97.22 % | 3.94 |
| Knapsack fijo | 424.7 | 42.59 % | 55.56 % | 91.67 % | 97.22 % | 3.70 |
| Adaptativo | 432.8 | 41.48 % | 50.00 % | 78.24 % | 97.22 % | 3.73 |

**Recursos y consistencia adicionales** (promedios reportados en CSV):

| Método | Tokens salida | Pico selector (KiB) | Acuerdo decisión + citas | Excepciones citadas completas |
|---|---:|---:|---:|---:|
| Manual | 77.11 | 0.00 | 97.22 % | 0 % |
| Top-k | 70.64 | 0.81 | 100 % | 100 % |
| Greedy | 72.06 | 0.83 | 97.22 % | 100 % |
| Knapsack fijo | 66.25 | 99.90 | 97.22 % | 100 % |
| Adaptativo | 74.31 | 171.92 | 94.44 % | 0 % |

Las excepciones citadas se evaluaron sobre un único caso, repetido tres veces. La memoria corresponde al selector (asignaciones Python, no RAM/VRAM de Ollama). La latencia generativa registrada corresponde a la llamada local al modelo; no incluye toda la tubería de recuperación y selección. No se midieron energía, memoria del LLM, perplejidad ni corrección semántica manual de las justificaciones. Tarifa de API local: 0 USD; no equivale a costo total cero.

**Contra los umbrales:**

| Meta | Resultado (adaptativo) | ¿Se cumple? |
|---|---|---|
| Ahorro de tokens reales ≥ 50 % | 41.48 % | No |
| Pérdida de exactitud ≤ 2 pp | +8.33 pp (mejora) | Sí |
| Completitud de citas ≥ 95 % | 78.24 % | No |
| Excepciones con evidencia completa = 100 % | 100 % de evidencia; 0 % citadas completas (1 caso) | Parcial |
| Determinismo del selector | 100 % en las 3 repeticiones | Sí |

El diagnóstico completo (9 respuestas truncadas a 128 tokens, ningún `APPROVE` emitido, caso T001) está en `results/llm_final/audit.md`; las respuestas crudas, en `raw.jsonl`.

## 9. Limitaciones y trabajo futuro

- El ahorro léxico del selector (51 %) no se traduce igual en tokens reales (41 %). Nuestra hipótesis es que las instrucciones fijas del prompt limitan el ahorro total y los paquetes conservadores retienen reglas vinculadas. Los dos experimentos también usan distintas muestras y unidades; no se aislaron estos efectos.
- Política y consultas sintéticas, generadas a partir de plantillas; 12 casos en la evaluación con LLM. No equivalen a solicitudes reales independientes.
- Tener la evidencia no garantiza que el modelo la cite: la completitud de citas depende del LLM.
- La agrupación en paquetes disjuntos no resuelve precedencias arbitrarias.

**Siguiente paso:** medir por separado los tokens de instrucciones y de política, usar el tokenizador del modelo como costo, probar dependencias no disjuntas y validar con políticas reales y revisión humana de las justificaciones.

## 10. Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `src/optimizer.py` | Knapsack DP, Greedy, Top-k, baseline |
| `src/adaptive.py` | Selección de mínimo costo con relevancia objetivo |
| `final_benchmark.py` | BM25, agrupación, benchmark M4 de 5 métodos |
| `final_ablation.py` / `final_scalability.py` | Ablación de dependencias y escalabilidad |
| `llm_evaluation.py` | Evaluación generativa con Ollama |
| `tests/` | 11 pruebas: optimalidad contra fuerza bruta, dependencias, determinismo, que no se usen etiquetas de referencia |
| `results/final/` | Política, casos, calibración y resultados del selector |
| `results/llm_final/` | Configuración, trazas crudas, métricas por ejecución y auditoría |
| `poster/`, `paper/` | Póster A0 y reporte IEEE |
| `m1_*.py`, `m2_*.py`, `benchmark.py`, `scalability.py` | Experimentos históricos de Midterm 1 |

## Referencias

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020.
2. H. Kellerer, U. Pferschy y D. Pisinger, *Knapsack Problems*, Springer, 2004.
3. S. Robertson y H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," FnT IR, 2009.
4. P. Liang et al., "Holistic Evaluation of Language Models," TMLR, 2023.
