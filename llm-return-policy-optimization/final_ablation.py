"""Ablation: keep the development-calibrated ratio fixed; remove grouping only."""
import csv,json,math
from pathlib import Path
from statistics import mean
from final_benchmark import BM25,adaptive,coverage,write_csv
from src.optimizer import knapsack

def no_groups(rules,ratio):
 total=sum(r.cost for r in rules); target=math.ceil(ratio*sum(r.relevance for r in rules));
 if target==0:return rules
 dp=[[0]*(total+1) for _ in range(len(rules)+1)]
 for i,r in enumerate(rules,1):
  for b in range(total+1):dp[i][b]=max(dp[i-1][b],dp[i-1][b-r.cost]+r.relevance) if b>=r.cost else dp[i-1][b]
 b=next(b for b,v in enumerate(dp[-1]) if v>=target);sel=[]
 for i in range(len(rules),0,-1):
  if dp[i][b]!=dp[i-1][b]:sel.append(rules[i-1]);b-=rules[i-1].cost
 return sel[::-1]
def main():
 p=Path('results/final');cases=json.loads((p/'cases.json').read_text())['test'];ratio=json.loads((p/'final_metadata.json').read_text())['adaptive_ratio'];bm=BM25();rows=[]
 for label,f in [('without_groups',no_groups),('with_groups',adaptive)]:
  results=[(c,f(bm.score(c['query']),ratio)) for c in cases];rows.append(dict(method=label,ratio=ratio,mean_units=mean(sum(r.cost for r in s) for c,s in results),coverage_pct=100*mean(coverage(c,s)[0] for c,s in results),all_evidence_pct=100*mean(coverage(c,s)[1] for c,s in results),exception_pct=100*mean(coverage(c,s)[1] for c,s in results if c['scenario']=='final_damage')))
 write_csv(p/'ablation.csv',rows);print(rows)
if __name__=='__main__':main()
