"""Use completed real model results only; never generates fictitious metrics."""
import argparse,csv,json
from pathlib import Path
NAMES={'baseline':'Manual','top_k':'Top-k','greedy':'Greedy','knapsack':'Knapsack','adaptive':'Adaptativo'}
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',default='results/llm');a=p.parse_args();root=Path(a.results);rows=list(csv.DictReader((root/'summary.csv').open()));config=json.loads((root/'config.json').read_text());expected=len(config['case_ids'])*config['repetitions'];assert all(int(r['runs'])==expected for r in rows), 'Incomplete benchmark';assert {r['method'] for r in rows}==set(config['methods']);
 model=esc(config['model']); count=len(config['case_ids']); reps=config['repetitions']; header=fr'Modelo local {model}, {count} casos sintéticos, {reps} repeticiones por método, temperatura 0, top-p 1 y semilla 42. Tokens de entrada reportados por el modelo (prompt completo); exactitud por etiqueta, completitud de citas y acuerdo de decisión.'
 table=[r'\begin{center}\begin{tabular}{lrrrr}\toprule Método & Tokens & Ahorro & Exact. & Citas \\\midrule']
 for r in rows:table.append(f"{NAMES[r['method']]} & {float(r['mean_prompt_tokens']):.0f} & {float(r['prompt_savings_pct']):.1f}\\% & {float(r['accuracy_pct']):.1f}\\% & {float(r['citation_completeness_pct']):.1f}\\% \\\\")
 table.append(r'\bottomrule\end{tabular}\end{center}')
 arow=next((r for r in rows if r['method']=='adaptive'),None);note=''
 if arow:
  targets=(float(arow['prompt_savings_pct'])>=50 and float(arow['accuracy_delta_pp'])>=-2 and float(arow['citation_completeness_pct'])>=95 and arow['exception_citations_pct']!='' and float(arow['exception_citations_pct'])==100)
  note=fr"Adaptativo: acuerdo {float(arow['decision_agreement_pct']):.1f}\%, latencia media {float(arow['mean_wall_seconds']):.2f} s; cambio de exactitud {float(arow['accuracy_delta_pp']):+.1f} pp. " + (r'Metas iniciales satisfechas en esta muestra.' if targets else r'No se alcanzaron todas las metas iniciales en esta muestra.')
 text=header+'\n'+'\n'.join(table)+'\n'+note+r' Tarifa de API local: 0 USD (no incluye electricidad ni hardware). La corrección semántica de la justificación requiere revisión humana.'+'\n'
 for path in (Path('poster/llm_results.tex'),Path('paper/llm_results.tex')):path.write_text(text,encoding='utf8')
 print('Actualizado:',model,count,reps,'casos/repeticiones.')
if __name__=='__main__':main()
