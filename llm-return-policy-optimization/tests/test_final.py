import unittest
from itertools import combinations
from final_benchmark import BM25, POLICY,GROUPS,adaptive,select,make_cases,coverage
class FinalTests(unittest.TestCase):
 def setUp(self): self.bm=BM25();self.rules=self.bm.score('Final-sale item arrived damaged and defective.')
 def test_no_gold_in_retrieval(self):
  a={'query':'return unused item with receipt','required':['R01']};b={**a,'required':['R12']};self.assertEqual(self.bm.score(a['query']),self.bm.score(b['query']))
 def test_bundle_partition(self): self.assertEqual(sorted(r for g in GROUPS for r in g),sorted(POLICY))
 def test_dependencies(self):
  for c in make_cases(48,42,'D'):
   picked={r.name for r in adaptive(self.bm.score(c['query']),.75)}
   for g in GROUPS:self.assertTrue(not picked.intersection(g) or set(g)<=picked)
 def test_exact_grouped_min_cost(self):
  import math
  by={r.name:r for r in self.rules};threshold=math.ceil(.75*sum(r.relevance for r in self.rules));best=10**9
  for n in range(len(GROUPS)+1):
   for groups in combinations(GROUPS,n):
    subset=[by[r] for g in groups for r in g]
    if sum(r.relevance for r in subset)>=threshold: best=min(best,sum(r.cost for r in subset))
  self.assertEqual(sum(r.cost for r in adaptive(self.rules,.75)),best)
 def test_fixed_budget(self):
  for m in ('top_k','greedy','knapsack'):self.assertLessEqual(sum(r.cost for r in select(m,self.rules,292,.75)),292)
 def test_determinism(self): self.assertEqual(adaptive(self.rules,.75),adaptive(self.rules,.75))
if __name__=='__main__':unittest.main()
