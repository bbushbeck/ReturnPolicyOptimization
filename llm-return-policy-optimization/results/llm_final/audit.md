# Auditoría de resultados LLM (sin nuevas inferencias)

- 180 registros únicos: 12 casos × 5 métodos × 3 repeticiones. Las filas de raw.jsonl coinciden con runs.csv y las métricas principales recalculadas coinciden con summary.csv. El identificador de política coincide con los metadatos del selector.
- 9 respuestas INVALID; las nueve finalizaron por `length` a 128 tokens de salida. Se mantienen en el denominador.
- Ninguna respuesta emitió APPROVE, incluyendo las 45 inferencias correspondientes a los tres casos con esa etiqueta de referencia.
- T001, venta final dañada: adaptativo seleccionó R03/R04/R05, decidió REVIEW correctamente 3/3, pero citó solamente R03/R05 3/3. Citas completas de excepción = 0/3; completitud en ese caso = 2/3.
- No se realizó revisión semántica exhaustiva de las 180 justificaciones. No se cambió el modelo, prompt, umbral ni los resultados del benchmark.
- El costo de API local es cero; no se midió consumo eléctrico, hardware ni memoria del LLM.
