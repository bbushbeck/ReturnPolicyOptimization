# Código y resultados — ReturnPolicyOptimization

La documentación completa del proyecto (problema, hipótesis, arquitectura, algoritmo, reproducción y resultados de M1–M4) está en el [README principal](../README.md).

```bash
python3 -m unittest discover -s tests -v
python3 final_benchmark.py --repetitions 3
python3 final_ablation.py
python3 final_scalability.py
python3 llm_evaluation.py --model qwen2.5:3b --cases 12 --repetitions 3 --out results/llm_final
```
