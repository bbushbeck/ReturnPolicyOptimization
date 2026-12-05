import random,tracemalloc
from statistics import mean
from time import perf_counter
from pathlib import Path
from src.optimizer import Rule,knapsack,greedy_ratio,top_relevance
from final_benchmark import BM25,make_cases,coverage,select,write_csv
import json

def main():
 out=Path('results/final'); out.mkdir(exist_ok=True,parents=True);rows=[]
 for n in [16,32,64,128,256]:
  for b in [128,256,512,1024]:
   for name,func in [('knapsack',knapsack),('greedy',greedy_ratio),('top_k',top_relevance)]:
    times=[];peaks=[]
    for trial in range(3):
     rng=random.Random(42+n*10000+b*100+trial);rules=[Rule(f'R{i:04d}',rng.randint(10,60),rng.randint(1,100)) for i in range(n)];t=perf_counter();func(rules,b);times.append((perf_counter()-t)*1000);tracemalloc.start();func(rules,b);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks.append(peak/1024)
    rows.append(dict(n=n,budget=b,method=name,trials=3,mean_ms=mean(times),peak_kib=mean(peaks)))
 write_csv(out/'scaling.csv',rows)
 bm=BM25();full=sum(bm.costs.values());cases=json.loads((out/'cases.json').read_text())['test'];ratio=json.loads((out/'final_metadata.json').read_text())['adaptive_ratio'];sweep=[]
 for frac in [.25,.5,.75]:
  for method in ['top_k','greedy','knapsack']:
   pairs=[(c,select(method,bm.score(c['query']),int(full*frac),ratio)) for c in cases];sweep.append(dict(method=method,budget=int(full*frac),coverage_pct=100*mean(coverage(c,s)[0] for c,s in pairs),mean_units=mean(sum(r.cost for r in s) for c,s in pairs)))
 write_csv(out/'budget_sweep.csv',sweep);print('Scaling and budget sweep saved.')
if __name__=='__main__':main()
