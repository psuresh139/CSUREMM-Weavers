"""Run: .venv/bin/python -m rebuild.run"""
import argparse,json,hashlib,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from dataset.reader import connect,DEFAULT_DATABASE
from rebuild.networks import prepare,memberships,associations,affiliations,colony_graph,metrics

ROOT=Path(__file__).resolve().parents[1]

def csv(df,path):
    path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False)

def build(database,out):
    start=time.time();out.mkdir(parents=True,exist_ok=True)
    with connect(database) as db:
        birds=pd.read_sql_query('SELECT * FROM birds',db).set_index('bird_id')
        contexts=pd.read_sql_query("SELECT year,plot,period,COUNT(*) readings,MIN(date) first_date,MAX(date) last_date FROM canonical_detections GROUP BY year,plot,period",db)
    csv(contexts,out/'contexts.csv');summaries=[];allnodes=[];sensitivity=[];comparisons=[]
    for ctx in contexts.itertuples(index=False):
        base=out/'networks'/str(ctx.year)/ctx.plot/ctx.period
        print(f'{ctx.year} {ctx.plot} {ctx.period}: loading {ctx.readings:,}',flush=True)
        with connect(database) as db:
            raw=pd.read_sql_query('SELECT bird_id,location_id,timestamp,behavioral_date,colony FROM canonical_detections WHERE timestamp>=? AND timestamp<? AND plot=? AND period=?',db,params=[f'{ctx.year}-01-01',f'{ctx.year+1}-01-01',ctx.plot,ctx.period])
        d=prepare(raw);q,home,ties=affiliations(d);csv(q,base/'affiliations.csv')
        for cutoff in [.01,.05,.10]:
            for threshold in [1,3,5]:
                cg,ce,cc=colony_graph(q,cutoff,threshold)
                sensitivity.append(dict(year=ctx.year,plot=ctx.plot,period=ctx.period,cutoff=cutoff,threshold=threshold,colony_nodes=len(cg),edges=cg.number_of_edges(),supercolonies=sum(len(c)>1 for c in nx.connected_components(cg)),isolates=len(list(nx.isolates(cg)))))
                if cutoff==.05 and threshold==3:
                    csv(ce,base/'colony_edges.csv');csv(cc,base/'colony_components.csv')
                    cm=metrics(cg).rename(columns={'bird_id':'colony'});csv(cm,base/'colony_metrics.csv')
        methodedges={}
        for method in ['fixed5','gmm']:
            dest=base/method;m,fits=memberships(d,method)
            csv(m,dest/'all_memberships.csv.gz')
            edges,support,m=associations(m)
            g=nx.Graph()
            for b in support.bird_id:
                meta=birds.loc[b] if b in birds.index else {}
                g.add_node(b,home_colony=home.get(b),home_tied=ties.get(b,False),sex=meta.get('sex'),canonical_uid=meta.get('canonical_uid'))
            for e in edges.itertuples(index=False):
                g.add_edge(e.bird_a,e.bird_b,weight=e.weight,distance=1/e.weight)
            if len(edges):
                edges['same_home_colony']=[home[a]==home[b] and not ties[a] and not ties[b] for a,b in zip(edges.bird_a,edges.bird_b)]
                edges['sex_pair']=[''.join(sorted([str(birds.loc[a,'sex']),str(birds.loc[b,'sex'])])) if birds.loc[a,'sex'] in ['M','F'] and birds.loc[b,'sex'] in ['M','F'] else 'unknown' for a,b in zip(edges.bird_a,edges.bird_b)]
                edges['paper_5_95_both']=(edges.fraction_a.between(.05,.95)&edges.fraction_b.between(.05,.95))
            nm=metrics(g).merge(support,on='bird_id',how='left') if len(g) else support
            for col,val in [('year',ctx.year),('plot',ctx.plot),('period',ctx.period),('method',method)]:nm[col]=val
            csv(edges,dest/'edges.csv');csv(nm,dest/'nodes.csv');csv(m,dest/'memberships.csv.gz')
            if len(fits):csv(fits,dest/'gmm_fits.csv')
            allnodes.append(nm);methodedges[method]=edges
            row=dict(year=ctx.year,plot=ctx.plot,period=ctx.period,method=method,source_readings=ctx.readings,occupied_bird_minutes=len(d),eligible_birds=len(g),events=m.event.nunique(),edges=g.number_of_edges(),density=nx.density(g),isolates=len(list(nx.isolates(g))),components=nx.number_connected_components(g),mean_clustering=nx.average_clustering(g,weight='weight') if len(g) else None)
            if len(edges):
                for name,grp in edges.groupby('same_home_colony'):row['mean_sri_'+('intra' if name else 'inter')]=float(grp.weight.mean())
                for name,grp in edges.groupby('sex_pair'):row['mean_sri_'+name]=float(grp.weight.mean());row['edges_'+name]=len(grp)
            summaries.append(row);csv(pd.DataFrame(summaries),out/'graph_summary.csv')
            print(f'  {method}: {len(g)} birds, {g.number_of_edges()} positive ties, {m.event.nunique()} events',flush=True)
        a,b=methodedges.values();merged=a.merge(b,on=['bird_a','bird_b'],how='outer',suffixes=('_fixed','_gmm')).fillna({'weight_fixed':0,'weight_gmm':0})
        na=len(a);nb=len(b);inter=len(a.merge(b,on=['bird_a','bird_b']))
        comparisons.append(dict(year=ctx.year,plot=ctx.plot,period=ctx.period,edge_jaccard=inter/(na+nb-inter) if na+nb else None,weight_spearman=spearmanr(merged.weight_fixed,merged.weight_gmm).statistic if len(merged)>2 else None))
    csv(pd.concat(allnodes,ignore_index=True),out/'bird_metrics.csv');csv(pd.DataFrame(sensitivity),out/'colony_sensitivity.csv');csv(pd.DataFrame(comparisons),out/'binning_comparison.csv')
    manifest=dict(version=2,database=Path(database).name,database_bytes=Path(database).stat().st_size,canonical_validation=json.loads((Path(database).parent/'validation.json').read_text()),parameters=dict(years=sorted(contexts.year.unique().tolist()),season='observed field season within calendar year',daytime='06:30 inclusive to 18:00 exclusive',night='behavioral date starts at 06:30; midnight continuous',precision='occupied bird-nest minutes',fixed_bin_minutes=5,gmm_kmax=8,gmm_max_fit_samples=2000,gmm_reg_covar_seconds_squared=1,gmm_max_gap_seconds=600,minimum_events=3,minimum_days=2,main_weight='daily detection-conditional SRI',colony_affiliation='occupied bird-colony five-minute bins',bridge_affiliation=[.05,.95],minimum_shared_birds=3,seed=42),python=platform.python_version(),seconds=time.time()-start)
    (out/'build_manifest.json').write_text(json.dumps(manifest,indent=2,default=str))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--database',type=Path,default=DEFAULT_DATABASE);p.add_argument('--output',type=Path,default=ROOT/'workspace'/'rebuild_v2');p.add_argument('--skip-graphs',action='store_true');args=p.parse_args()
    if not args.skip_graphs:build(args.database,args.output)
    from rebuild.learning import run_learning
    run_learning(args.output)
    from rebuild.report import write_report
    write_report(args.output,args.database)
