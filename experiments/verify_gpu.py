"""Reconstruct means and SE from JSONL, compare printed report and per-model CSVs."""
from pathlib import Path
import csv, math, json, re, statistics
P=Path(__file__).resolve().parent/'gpu'
report=(P/'REPORT.md').read_text()
exports={}
def pct(x):return f'{x:.2%}'
def line(*parts):
 text='| '+' | '.join(str(p) for p in parts)+' |'
 assert text in report,text
checks=0
for name,methods,labels,ngrid in [
 ('benchmark','count sri linear mlp gnn','top auc loss brier count nullfp active',40),
 ('robust','sri linear mlp gnn triangle','top correct wrong nullfp loss limit active',68),
 ('causal','difference mlp graph disclosed','fpr power correct reverse top auc transfer_fp transfer_power transfer_correct cut',40),
 ('selection','dyad global neighbor triangle','positives negatives correct wrong fpr top loss mincal',272),
 ('transport','dyad global neighbor triangle','positives negatives correct wrong fpr top loss mincal',104)]:
 methods=methods.split();labels=labels.split()
 with open(P/(name+'_summary.csv')) as f:summary=list(csv.DictReader(f))
 assert len(summary)==len(methods)*ngrid
 n=int(summary[0]['seeds'])
 assert all(int(r['seeds'])==n for r in summary)
 with open(P/(name+'.jsonl')) as f:
  meta=json.loads(next(f));seeds=[json.loads(next(f)) for _ in range(n)]
 assert all(s['seed']==meta['seed']+k and len(s['metrics'])==ngrid and set(s['metrics'])==set(seeds[0]['metrics']) for k,s in enumerate(seeds))
 assert all(x['cost']<=x['elapsed']+1e-2 and x['cost']+x['elapsed']<=meta['budget'] for x in seeds[:-1])
 done=seeds[-1]['cost']+seeds[-1]['elapsed']>meta['budget']
 assert done or name=='transport'
 line(f'[{name}]({name}_summary.csv)',n,f"{meta['seed']}–{seeds[-1]['seed']}",f"{n*meta['batch']*meta['steps']:,}",f"{seeds[-1]['elapsed']/60:.1f}")
 tab={}
 total=0
 for row in summary:
  key='/'.join(row[k] for k in ('depth','scenario','world','q','rule') if k in row)
  med=row['method']
  values=[]
  for seed in seeds:
   raw=seed['metrics'][key][methods.index(med)]
   if name in ('transport','selection'):
    p,a,r,w,b,t,l,h=raw
    v=[p,a,r/p if p else None,w/p if p else None,b/a if a else None,t/p if p else None,l/(p+a) if p+a and not key.split('/')[1]=='mimic' else None,h]
    assert r+w<=p+.001 and b<=a+.001 and t<=p+.001 and r<=t+.001
    if 'mimic' in key:
     rr=seed['metrics'][key.replace('mimic','ordinary')][methods.index(med)]
     assert rr[0]==a and abs(rr[2]+rr[3]-b)<.001
    if '/extended' in key:
     before=seed['metrics'][key.replace('/extended','/original')][methods.index(med)]
     assert all(raw[j]<=before[j]+.001 for j in (2,3,4))
   else:
    v=list(raw)
    if name=='benchmark' and med in ('sri','count'):v[2:6]=[None]*4
    if name=='robust' and med=='sri':v[4]=None
    if name=='causal':
     if med=='disclosed':
      for j in (2,3,4,8):v[j]=None
     if key.split('/')[1] in ('observe','invalid','sham'):assert abs(v[5]-.5)<1e-5 and v[0]==v[1]
    elif v[-1]==0:
     for j in range(2 if name=='benchmark' else 3):v[j]=None
   values.append(v)
  for label,col in zip(labels,zip(*values)):
   vals=[x for x in col if x is not None]
   for suffix,stat in [('',statistics.fmean(vals) if vals else None),('_se',statistics.stdev(vals)/math.sqrt(len(vals)) if len(vals)>1 else None)]:
    actual=row[label+suffix]
    if stat is None:assert actual==''
    else:assert math.isclose(float(actual),stat,rel_tol=1e-10,abs_tol=2e-12),(name,label,stat,actual,key)
    total+=1
   tab[key,med,label]=vals
 assert len(tab)==len(summary)*len(labels)
 checks+=total
 print(name,n,total,'finished' if done else 'still collecting')
 exports[name]=tab
def vals(n,k,m,v):return exports[n][k,m,v]
def elt(*args):return statistics.fmean(vals(*args))
for name,key,m,v,fmt in [('benchmark','216/matched/0.25','count','top','.1%'),('benchmark','216/matched/0.25','gnn','top','.1%'),('benchmark','216/null/0.35','gnn','nullfp','.2%'),('robust','216/subfamily/0.25','triangle','top','.2%'),('robust','216/subfamily/0.25','triangle','correct','.2%'),('robust','216/triad0/None','triangle','nullfp','.2%'),('robust','216/size0/None','triangle','nullfp','.2%')]:
 x=format(elt(name,key,m,v),fmt)
 assert x in report,(name,key,m,v,x)
key='216/subfamily/0.25/extended'
for m in ['dyad','global','neighbor','triangle']:
 line(m,*(pct(elt('selection',key,m,j)) for j in ('top','correct','wrong')),*(pct(elt('transport',key,m,j)) for j in ('correct','wrong')))
for job in ['selection','transport']:
 diff=[100*(a-b) for a,b in zip(vals(job,key,'triangle','correct'),vals(job,key,'neighbor','correct'))]
 assert f'{statistics.fmean(diff):+.2f} ± {statistics.stdev(diff)/math.sqrt(len(diff)):.2f}' in report
for w,title in [('triad0','Two fixed triads'),('size0','Two and four'),('switch','Triads, changed follower'),('wander0','Triads moving between sites'),('fading','First season only'),('drift0','Seasonal subgroup redraw')]:
 def f(j,r):return '—' if w=='drift0' and j=='selection' else pct(elt(j,f'216/{w}/None/{r}','triangle','fpr'))
 line(title,f('selection','extended'),f('selection','selected'),f('transport','original'),f('transport','extended'),f('transport','selected'))
assert pct(elt('transport','216/mimic/0.25/extended','triangle','fpr')) in report
for m in ['difference','mlp','graph','disclosed']:
 def value(j):return elt('causal','432/standard',m,j)
 line(m,f"{value('auc'):.3f}",pct(value('fpr')),pct(value('power')),'—' if m=='disclosed' else pct(value('correct')))
for w,j,fmt in [('rare','auc','.3f'),('loss','auc','.3f'),('spill','transfer_fp','.2%')]:
 assert format(elt('causal','432/'+w,'graph',j),fmt) in report
print('PASS',checks,'summary cells, all four report tables, hardcoded rates and paired gains')
