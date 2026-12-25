from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).parent
def load(name):return pd.read_csv(R/(name+'_summary.csv'),keep_default_na=False,na_values=['','None'])
def point(s,w,method='triangle',q=None,rule=None,depth=216):
 g=s[(s.world==w)&(s.method==method)&(s.depth==depth)]
 if q is not None:g=g[g.q==q]
 if rule is not None:g=g[g.rule==rule]
 assert len(g)==1,(len(g),w,method,q,rule)
 return g.iloc[0]
def pct(x):return f'{x:.2%}' if np.isfinite(x) else '—'
def row(cells):return '| '+' | '.join(cells)+' |'
def compile_report():
 names=['benchmark','robust','causal','selection','transport']
 tables=[load(n) for n in names]
 b,r,c,s,t=tables
 ledger=[]
 for name,df in zip(names,tables):
  with open(R/(name+'.jsonl')) as f:
   meta=json.loads(next(f));data=[json.loads(line) for line in f]
  assert len(data)==df.seeds.iloc[0]
  ledger.append(row([f'[{name}]({name}_summary.csv)',str(len(data)),f"{meta['seed']}–{data[-1]['seed']}",f"{meta['steps']*meta['batch']*len(data):,}",f"{data[-1]['elapsed']/60:.1f}"]))
 main=[];stress=[];cause=[]
 for k in ['dyad','global','neighbor','triangle']:
  a=point(s,'subfamily',k,.25,'extended')
  h=point(t,'subfamily',k,.25,'extended')
  main.append(row([k,pct(a.top),pct(a.correct),pct(a.wrong),pct(h.correct),pct(h.wrong)]))
 for w,label in [('triad0','Two fixed triads'),('size0','Two and four'),('switch','Triads, changed follower'),('wander0','Triads moving between sites'),('fading','First season only'),('drift0','Seasonal subgroup redraw')]:
  h=point(t,w,rule='extended')
  if w=='drift0':left=['—','—']
  else:left=[pct(point(s,w,rule=rule).fpr) for rule in ['extended','selected']]
  stress.append(row([label,*left,pct(point(t,w,rule='original').fpr),pct(h.fpr),pct(point(t,w,rule='selected').fpr)]))
 for k in ['difference','mlp','graph','disclosed']:
  a=point(c,'standard',k,depth=432)
  cause.append(row([k,f'{a.auc:.3f}',pct(a.fpr),pct(a.power),pct(a.correct)]))
 def brief(z):return point(c,z,'graph',depth=432)
 x=point(t,'ordinary',q=.25,rule='extended')
 mimic=point(t,'mimic',q=.25,rule='extended')
 assert np.isclose(x.correct+x.wrong,mimic.fpr)
 assert all(np.allclose(c[c.world==w].auc,.5,atol=1e-4) for w in ['observe','sham','invalid'])
 a=point(s,'subfamily',q=.25,rule='extended')
 diag=point(t,'subfamily',q=.25,rule='extended')
 paired=[]
 for name in ['selection','transport']:
  ds=pd.read_csv(R/(name+'_triangle_minus_neighbor.csv'))
  v=ds[(ds.depth==216)&(ds.world=='subfamily')&(ds.q==.25)&(ds.rule=='extended')].iloc[0]
  paired.append(f'{100*v.correct:+.2f} ± {100*v.correct_se:.2f}')
 report=f"""# What the RTX experiments recover

**Persistent statistical signatures can be ranked in simulated graphs. Mechanism recovery requires additional identifying information.** None of these percentages is an estimate of the proportion of real social ties recovered. All field data stayed local. The RTX 3060 ran only synthetic generators, with one new draw per training batch. Independent seeds quantify computational variability inside each scenario. The design changed as failures were discovered.

## Five batches

[Independent numerical replay](../verify_gpu.py)

| Run | Seeds | Range | Training families | GPU job minutes |
|---|---:|---|---:|---:|
{chr(10).join(ledger)}

Jobs overlapped. The minutes are elapsed time per job, not dedicated device time or distinct hours. In the causal batch each base family supplies two paired potential outcomes. These are training counts, excluding calibration and testing. [Run settings](../README.md)

## Identifying which pair

The first, second, fourth and fifth experiments simulate families of six, 15 possible undirected pairs, eight locations, two seasons, missing reads and site-level failures. An active simulated pair copies a visit probabilistically. Its presence is unknown. Train and evaluate on different draws. A response probability of .25 refers to a prospective leader visit, not to all occasions. At most one persistent signature is planted in each family.

**Initial failure.** At 216 occasions per season and response .25, count-based ranking placed a planted pair first 49.2% of the time versus 78.5% for a graph model. Yet with two synchronized subgroups and no planted link it named at least one link in 99.16% of families at its original .5 threshold. The first detector lacked training examples of such subgroups. The earliest transient negative also includes a wraparound case in which the follower becomes the leader. It is excluded from our conclusions. Audit

**Family-aware training.** A 16-class model allowed either no persistent pair or one of 15 alternatives. With a shared calibration rule, the triangle model placed the true link first in 70.02% of positive two-triad families, but issued a correct call in only 34.25%. The false-call probability in a matched two-triad null was 2.36%. It rose to 28.51% under an unseen two-and-four split. The differences between runs combine changes to supervision, calibration and architecture.

**Equal-size follow-up.** Every architecture now uses the same number of trainable parameters and the same data. The dyad model uses its own features, the global model also aggregates the other edges, the neighbor model uses links touching either endpoint, and the triangle model compares how both endpoints relate to each third bird. We score the primary challenge at 216 occasions, two triads, response .25 and the expanded null thresholds. Ranking and calling are different. The columns below condition on an active signature. Unassigned remaining probability after correct and wrong calls represents abstention.

| Model | V4 ranked first | V4 correct call | V4 wrong call | V5 correct call | V5 wrong call |
|---|---:|---:|---:|---:|---:|
{chr(10).join(main)}

Measured in percentage points, the paired correct-call gain of triangle over neighboring-link models across seeds was {paired[0]} in V4 and {paired[1]} in V5 (mean ± one Monte Carlo standard error). The model comparison is retrospective. [V4 plan](selection_plan.md) · [V5 plan](transport_plan.md)

## When shared cues change

Calibrate on separate simulated families without a stable signature. The decision threshold is the maximum across nuisance strata of each best-link score's order statistic at rank ceil(.95 × (n+1)). Call only for a strict exceedance. Within any calibrated stratum this controls the marginal probability of any call in an all-null family at .05 under exchangeable sampling. The claim does not cover unrepresented subgroups, selection across models or causal inference.

V4 uses six null strata. V5 trains with mobile group examples and compares those six thresholds with nine including mobile groups. The “screened” columns recalibrate within families whose top first-season association index is at least .40 with a winning pair meeting three or more times. Entries are probabilities of any erroneous call in the specified null condition at 216 occasions.

| Scenario | V4 six | V4 screened | V5 six | V5 nine | V5 screened |
|---|---:|---:|---:|---:|---:|
{chr(10).join(stress)}

The moving-location condition motivated V5 after observing V4. Improvement there is adaptation to a known failure. Compare V5 six to V5 nine to isolate the calibration change under the same trained weights. The seasonal redraw keeps the original unordered partition 10% of the time. The first-season-only signal remains a concern even after expanding the nulls. The selected threshold refers to this simulated screen only. Selection audit · Transport audit

A common plan can also schedule the exact same records as a pair that follows. Under this causal reinterpretation the V5 triangle model makes a call in {pct(mimic.fpr)} of ordinary active families at .25, exactly its detection rate using the same observations with following labels. This is a paired equality check. Calling the signature may be useful while attributing its cause remains unjustified.

## What additional information could help?

In a different simulation a directed candidate out of 30 is chosen, both birds have ordered visit times, and a hidden schedule or a direct response can produce identical records. A hypothetical independent assignment can prevent one bird's visit. Under following this can cancel its partner's response. Under the shared plan the partner can still arrive. No such randomized assignment is established in this archive.

At 432 opportunities per season in the valid simulated design with a .28 assignment probability, detection means any positive call and identification means naming the correct directed edge. The disclosed model is given the actual edge, so it only classifies mechanisms.

| Model | Mechanism AUC | False positive | Detection | Identification |
|---|---:|---:|---:|---:|
{chr(10).join(cause)}

The graph model has AUC {brief('rare').auc:.3f} when assignments are rare and {brief('loss').auc:.3f} with heavier read loss. If assignment partly changes the shared plan itself, its transported false-call rate is {pct(brief('spill').transfer_fp)}. Pure observation, reader-only masking and a direct effect that cancels both plans identically all give AUC .500 for every model. These equality controls are structural, verified on paired records. Reader downtime cannot act as the simulated intervention. Independent binary and exact-test audit

**Decision.** Keep the triangle model as a simulator benchmark for identifying stable statistical signatures under tested observation conditions. For field forecasting retain the simpler local comparison. For the 20 real relationships use the audited observations and conditional evidence, without converting simulation scores to bond probabilities.
"""
 (R/'REPORT.md').write_text(report)
if __name__=='__main__':compile_report()
