"""M3/M4: independent BM25, dependency bundles and adaptive DP.
Local benchmark uses a documented lexical token proxy, not LLM inference.
Gold labels/evidence are used only for evaluation and dev calibration.
"""
import argparse, csv, hashlib, json, math, platform, random, re, sys, tracemalloc
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from src.optimizer import Rule, knapsack, greedy_ratio, top_relevance

POLICY = {
 'R01': ('Return window', 'Standard unused physical items may be returned within 30 days of delivery. Requests after 30 days are rejected under the standard return policy; warranty and defective delivery claims are separate.'),
 'R02': ('Receipt requirement', 'A standard return or exchange within the return window requires a receipt or verified order record. If neither receipt nor order record is available, send the request for manual review.'),
 'R03': ('Final sale', 'Final-sale and clearance items are not eligible for a change-of-mind return. A defective or damaged final-sale item is an exception; apply the damaged final-sale rule.'),
 'R04': ('Damaged final-sale exception', 'A final-sale item delivered damaged or defective must be sent for manual review, not automatically rejected. Apply this exception together with the final-sale and damaged-product rules.'),
 'R05': ('Damaged product', 'A product that arrives damaged or defective is sent to manual review for evidence and replacement options, regardless of the normal return window. Do not automatically approve a refund.'),
 'R06': ('Refund method', 'Approved standard returns are refunded to the original payment method. A request for refund to the original payment method may be approved only when the standard return eligibility and receipt requirements are met.'),
 'R07': ('Warranty policy', 'A request for repair of a defective product under an active warranty must be referred to manual review by the warranty team. Warranty claims are not automatic standard refunds.'),
 'R08': ('Exchange procedure', 'An unused item requested for exchange within the return window with a valid receipt is eligible for approval, subject to the standard return window and receipt requirements.'),
 'R09': ('Used item exclusion', 'Used or visibly worn items are not eligible for standard change-of-mind returns, even if the receipt is available and the request is within the normal period.'),
 'R10': ('Shipping packaging', 'If shipping packaging is damaged and the item condition is uncertain, refer the request to manual review; record packaging photographs and the shipment details. Do not automatically approve.'),
 'R11': ('Gift returns', 'Gift recipients may provide a gift receipt. Approved gift refunds are issued as store credit; if no gift receipt is available, contact customer support to verify the original order.'),
 'R12': ('Digital goods', 'Downloaded digital products and redeemed software activation codes cannot be returned after activation, except when mandatory consumer rights or an approved technical defect claim applies.'),
 'R13': ('Order cancellation', 'An unshipped order can be cancelled through the order portal. Shipped orders cannot be cancelled and must instead follow the applicable product return procedure.'),
 'R14': ('Inspection and packaging', 'For approved returns, warehouse staff inspect the product and accessories on arrival. Customers should protect the goods in suitable packaging and include the authorization number.'),
 'R15': ('Refund processing', 'After an approved return is inspected, processing typically takes five business days. Bank settlement time varies by payment provider; customer support can check the processing status.'),
 'R16': ('Data privacy', 'Customer support must not request full payment card numbers or passwords. Retain only necessary transaction records according to the company privacy and retention procedure.'),
}
# Conservative disjoint bundles: choosing any member entails sending the whole group.
# This enforces the declared precedence constraints, but can over-select.
GROUPS = [('R01','R02','R06','R08'), ('R03','R04','R05')]+[(r,) for r in POLICY if r not in {'R01','R02','R06','R08','R03','R04','R05'}]
SCENARIOS = [
 ('standard_ok','APPROVE',['R01','R02']), ('late','REJECT',['R01']),
 ('no_receipt','REVIEW',['R01','R02']), ('final_sale','REJECT',['R03']),
 ('final_damage','REVIEW',['R03','R04','R05']), ('damage','REVIEW',['R05']),
 ('warranty','REVIEW',['R07']), ('exchange','APPROVE',['R01','R02','R08']),
 ('used','REJECT',['R09']), ('refund','APPROVE',['R01','R02','R06']),
 ('shipping','REVIEW',['R10']), ('digital','REJECT',['R12'])]
TEMPLATES = {
 'standard_ok': ['Return an unused physical item after {days} days; receipt available.', 'I have a receipt and want to return an unused purchase delivered {days} days ago.', 'Standard return, product unopened, order record verified, {days} days since delivery.'],
 'late': ['Standard return of unused item, receipt available, delivered {late} days ago.', 'Can I return a purchase after {late} days? It is unused and I have the receipt.', 'Return window question: physical item delivered {late} days ago, unused.'],
 'no_receipt': ['Return unused physical item after {days} days without receipt or order record.', 'I lost the receipt and cannot verify my order; standard return within {days} days.', 'Unused product delivered {days} days ago; no proof of purchase or receipt.'],
 'final_sale': ['Return a final-sale item, no defect, changed my mind.', 'Can I return a clearance final-sale purchase that is not damaged?', 'Final sale, unused and intact, requesting a change-of-mind return.'],
 'final_damage': ['Final-sale item arrived damaged and defective; request return.', 'My clearance final-sale purchase was delivered broken. What is the decision?', 'A final-sale product arrived defective; requesting a refund or review.'],
 'damage': ['Regular product arrived damaged; request a return.', 'My purchase was delivered defective, what should customer support decide?', 'Damaged product on delivery, replacement or refund requested.'],
 'warranty': ['Request repair of a defective product under active warranty.', 'My warranty is active and I want the warranty team to repair the product.', 'Defective product with active warranty; repair claim.'],
 'exchange': ['Exchange an unused item delivered {days} days ago with receipt.', 'I want an exchange, not a refund; unused item, verified order, {days} days.', 'Exchange procedure for unopened purchase with valid receipt within {days} days.'],
 'used': ['Return a used and visibly worn item for change of mind.', 'I have worn the product and want a standard return, with receipt.', 'Used item, no defect, customer requests a change-of-mind return.'],
 'refund': ['Original payment refund for unused item within {days} days with receipt.', 'Request refund to original payment method, unopened item, verified order, delivered {days} days ago.', 'Standard return with receipt, unused, {days} days; refund to original payment method.'],
 'shipping': ['Shipping packaging arrived damaged; item condition is uncertain.', 'The shipment box is crushed; I cannot tell whether the product is damaged.', 'Damaged shipping packaging and uncertain item condition; what should support decide?'],
 'digital': ['Return a downloaded digital product after activation; no technical defect.', 'I redeemed the software activation code and changed my mind.', 'Digital goods: downloaded and activated, no defect claim.'],
}

def tokenize(text): return re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE)
def terms(text): return re.findall(r'\w+', text.lower())
def render_rule(r): return f'{r} | {POLICY[r][0]}: {POLICY[r][1]}\n'
def make_cases(n,seed,prefix):
 rng=random.Random(seed); out=[]
 order=list(range(len(SCENARIOS))) * ((n+len(SCENARIOS)-1)//len(SCENARIOS)); rng.shuffle(order)
 for i,idx in enumerate(order[:n]):
  scenario,gold,required=SCENARIOS[idx]; days=rng.randint(1,30); late=rng.randint(31,90)
  query=rng.choice(TEMPLATES[scenario]).format(days=days,late=late)
  # Fixed query variants and order references; no gold embedded in the request.
  query=f'Order {prefix}-{i+1:03d}. {query}'
  out.append(dict(id=f'{prefix}{i+1:03d}',query=query,scenario=scenario,gold=gold,required=required))
 return out

class BM25:
 def __init__(self,token_count=len):
  self.ids=list(POLICY); self.docs=[Counter(terms(render_rule(r))) for r in self.ids]; self.lengths=[sum(d.values()) for d in self.docs]; self.avg=mean(self.lengths); self.df=Counter(t for d in self.docs for t in d); self.costs={r:len(tokenize(render_rule(r))) for r in self.ids}
 def score(self,query):
  q=set(terms(query)); result=[]
  for r,d,l in zip(self.ids,self.docs,self.lengths):
   s=0
   for t in sorted(q):
    if t in d:
     f=d[t]; idf=math.log(1+(len(self.ids)-self.df[t]+.5)/(self.df[t]+.5)); s+=idf*f*2.2/(f+1.2*(.25+.75*l/self.avg))
   result.append(Rule(r,self.costs[r],round(s*1000)))
  return result

METHODS=['baseline','top_k','greedy','knapsack','adaptive']
def adaptive(rules,ratio):
 by={r.name:r for r in rules}; bundles=[Rule('+'.join(g),sum(by[x].cost for x in g),sum(by[x].relevance for x in g)) for g in GROUPS]
 # DP indexed by budget; find minimum budget achieving fraction of total BM25 score.
 total=sum(x.cost for x in bundles); target=math.ceil(ratio*sum(x.relevance for x in bundles))
 if target==0: return rules  # no lexical evidence: conservative full-manual fallback
 dp=[[0]*(total+1) for _ in range(len(bundles)+1)]
 for i,r in enumerate(bundles,1):
  prev=dp[i-1]; row=dp[i]
  for b in range(total+1): row[b]=max(prev[b],prev[b-r.cost]+r.relevance) if b>=r.cost else prev[b]
 b=next((b for b,v in enumerate(dp[-1]) if v>=target),total); selected=set()
 for i in range(len(bundles),0,-1):
  if dp[i][b]!=dp[i-1][b]:
   r=bundles[i-1]; selected.update(r.name.split('+')); b-=r.cost
 return [r for r in rules if r.name in selected]

def select(method,rules,budget,ratio):
 if method=='baseline': return rules
 if method=='adaptive': return adaptive(rules,ratio)
 return {'top_k':top_relevance,'greedy':greedy_ratio,'knapsack':knapsack}[method](rules,budget)

# This is an explicitly separate deterministic evidence-coverage check, NOT an LLM
# and NOT a decision accuracy measurement. Gold never enters BM25 or selector.
def coverage(case,selected):
 ids={r.name for r in selected}; req=set(case['required']); return len(ids&req)/len(req),int(req<=ids)
def write_csv(path,rows):
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(rows,full):
 summary=[]
 for method in METHODS:
  g=[r for r in rows if r['method']==method]; critical=[r for r in g if r['scenario']=='final_damage']; c=mean(r['context_units'] for r in g)
  summary.append(dict(method=method,cases=len(g),mean_context_units=round(c,3),reduction_pct=round(100*(1-c/full),3),mean_coverage_pct=round(100*mean(r['coverage'] for r in g),3),all_evidence_pct=round(100*mean(r['all_evidence'] for r in g),3),exception_coverage_pct=round(100*mean(r['all_evidence'] for r in critical),3),selection_consistency_pct=round(100*mean(r['consistency'] for r in g),3),mean_selector_ms=round(mean(r['selector_ms'] for r in g),4),mean_peak_kib=round(mean(r['peak_kib'] for r in g),3)))
 return summary

def run(output,reps):
 output.mkdir(parents=True,exist_ok=True); model=BM25(); full=sum(model.costs.values()); budget=full//2; dev=make_cases(48,42,'D'); test=make_cases(200,43,'T')
 cal=[]
 for ratio in (.25,.35,.45,.55,.65,.75,.85,.95,1.):
  picks=[adaptive(model.score(c['query']),ratio) for c in dev]; cov=[coverage(c,s) for c,s in zip(dev,picks)]; ex=[coverage(c,s)[1] for c,s in zip(dev,picks) if c['scenario']=='final_damage']; avg=mean(sum(r.cost for r in s) for s in picks); cal.append(dict(ratio=ratio,coverage_pct=100*mean(x[0] for x in cov),exception_pct=100*mean(ex),mean_units=avg))
 feasible=[r for r in cal if r['coverage_pct']>=95 and r['exception_pct']==100]; chosen=min(feasible,key=lambda r:r['mean_units']) if feasible else max(cal,key=lambda r:(r['coverage_pct'],r['exception_pct'],-r['mean_units'])); ratio=chosen['ratio']; rows=[]
 for c in test:
  rules=model.score(c['query'])
  for method in METHODS:
   times=[]; outputs=[]
   for _ in range(reps):
    t=perf_counter(); s=select(method,rules,budget,ratio); times.append((perf_counter()-t)*1000); outputs.append(tuple(r.name for r in s))
   # Peak allocation measured separately, not included in selector latency.
   tracemalloc.start(); s=select(method,rules,budget,ratio); _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
   cov,complete=coverage(c,s); rows.append(dict(case=c['id'],scenario=c['scenario'],method=method,selected=';'.join(outputs[0]),context_units=sum(r.cost for r in s),coverage=cov,all_evidence=complete,consistency=mean(x==outputs[0] for x in outputs),selector_ms=mean(times),peak_kib=peak/1024,repetitions=reps))
 write_csv(output/'final_benchmark.csv',rows); write_csv(output/'final_summary.csv',summarize(rows,full));write_csv(output/'calibration.csv',cal)
 (output/'policy.json').write_text(json.dumps(POLICY,indent=2),encoding='utf8'); (output/'cases.json').write_text(json.dumps({'development':dev,'test':test},indent=2),encoding='utf8')
 meta=dict(policy='synthetic textual policy v1',cost='lexical tokens (word/punctuation count); NOT model tokens',full_context_units=full,fixed_budget=budget,adaptive_ratio=ratio,dev_seed=42,test_seed=43,dev_cases=len(dev),test_cases=len(test),repetitions=reps,python=sys.version,platform=platform.platform(),policy_sha256=hashlib.sha256(json.dumps(POLICY,sort_keys=True).encode()).hexdigest(),note='Templated synthetic requests, not independent human-labeled examples. Coverage is not LLM accuracy. Adaptive can exceed fixed budget.')
 (output/'final_metadata.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2)); print(*summarize(rows,full),sep='\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',default='results/final');p.add_argument('--repetitions',type=int,default=3);a=p.parse_args();assert a.repetitions>0;run(Path(a.output),a.repetitions)
