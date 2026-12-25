"""Export auditable figures, source/parameter provenance, and results narrative."""
from pathlib import Path
import hashlib,json,importlib.metadata
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rebuild.run import csv


def write_report(out,database=None):
    out=Path(out);fig=out/'figures';fig.mkdir(exist_ok=True)
    summary=pd.read_csv(out/'graph_summary.csv');compare=pd.read_csv(out/'binning_comparison.csv')
    for i,r in compare.iterrows():
        base=out/'networks'/str(int(r.year))/r['plot']/r.period
        a=pd.read_csv(base/'fixed5'/'edges.csv');b=pd.read_csv(base/'gmm'/'edges.csv')
        common=set(pd.read_csv(base/'fixed5'/'nodes.csv').bird_id)&set(pd.read_csv(base/'gmm'/'nodes.csv').bird_id)
        sa={tuple(p) for p in a[['bird_a','bird_b']].itertuples(index=False,name=None) if set(p)<=common};sb={tuple(p) for p in b[['bird_a','bird_b']].itertuples(index=False,name=None) if set(p)<=common}
        compare.loc[i,'common_eligible_birds']=len(common);compare.loc[i,'common_node_edge_jaccard']=len(sa&sb)/len(sa|sb) if sa|sb else np.nan
    csv(compare,out/'binning_comparison.csv')
    plt.rcParams.update({'font.size':10,'figure.dpi':150})
    for period in ['daytime','nighttime']:
        s=summary[summary.period==period]
        f,ax=plt.subplots(1,2,figsize=(12,4))
        for (plot,method),h in s.groupby(['plot','method']):
            h=h.sort_values('year');label=f'{plot} {method}'
            ax[0].plot(h.year,h.edges,marker='o',label=label);ax[1].plot(h.year,h.mean_clustering,marker='o',label=label)
        ax[0].set(ylabel='Positive bird associations',xlabel='Field season');ax[1].set(ylabel='Weighted clustering',xlabel='Field season');ax[0].legend(fontsize=8);ax[0].set_xticks(sorted(summary.year.unique()));ax[1].set_xticks(sorted(summary.year.unique()));f.suptitle(period);f.tight_layout();f.savefig(fig/f'graph_trends_{period}.png');plt.close(f)
    # Every graph gets a consistent, seeded layout; edge widths encode daily SRI.
    for path in sorted((out/'networks').glob('*/*/*/*/edges.csv')):
        nodes=pd.read_csv(path.with_name('nodes.csv'));edges=pd.read_csv(path);g=nx.Graph();g.add_nodes_from(nodes.bird_id)
        for e in edges.itertuples():g.add_edge(e.bird_a,e.bird_b,weight=e.weight)
        colors={c:i for i,c in enumerate(sorted(nodes.home_colony.dropna().unique()))};homes=nodes.set_index('bird_id').home_colony.to_dict()
        pos=nx.spring_layout(g,seed=42,weight='weight',iterations=100)
        f,ax=plt.subplots(figsize=(7,6));nx.draw_networkx_nodes(g,pos,node_size=20,node_color=[colors.get(homes[n],-1) for n in g],cmap='tab20',ax=ax);nx.draw_networkx_edges(g,pos,width=[.2+2*e['weight'] for _,_,e in g.edges(data=True)],alpha=.35,ax=ax)
        context='_'.join(path.relative_to(out/'networks').parts[:-1]);ax.set_title(context.replace('_',' '));ax.axis('off');f.tight_layout();f.savefig(fig/f'network_{context}.png');plt.close(f)
    for path in sorted((out/'networks').glob('*/*/*/colony_edges.csv')):
        edges=pd.read_csv(path);components=pd.read_csv(path.with_name('colony_components.csv'));g=nx.Graph();g.add_nodes_from(components.colony)
        for e in edges.itertuples():g.add_edge(e.colony_a,e.colony_b,weight=e.shared_birds)
        f,ax=plt.subplots(figsize=(9,7));pos=nx.spring_layout(g,seed=42,weight='weight');color=components.set_index('colony').component.to_dict()
        nx.draw_networkx(g,pos,node_size=180,font_size=7,node_color=[color[n] for n in g],cmap='tab20',width=[.5+np.log1p(e['weight']) for _,_,e in g.edges(data=True)],ax=ax)
        context='_'.join(path.relative_to(out/'networks').parts[:-1]);ax.set_title('Colony bridges: '+context.replace('_',' '));ax.axis('off');f.tight_layout();f.savefig(fig/f'colonies_{context}.png');plt.close(f)
    learning=pd.read_csv(out/'learning'/'link_model_summary.csv') if (out/'learning'/'link_model_summary.csv').exists() else pd.DataFrame()
    if len(learning):
        f,ax=plt.subplots(figsize=(10,5));q=learning.pivot(index='model',columns='method',values='mean_ap');q.plot.barh(ax=ax);ax.set_xlabel('Mean held-out average precision across contexts');f.tight_layout();f.savefig(fig/'link_prediction.png');plt.close(f)
    roles=pd.read_csv(out/'learning'/'role_scores.csv')
    learning_findings=[]
    if len(learning):
        for method,h in learning.groupby('method'):
            prior=float(h[h.model=='previous_sri'].mean_ap.iloc[0]);gcn=float(h[h.model.str.startswith('gcn')].mean_ap.mean());best=h.loc[h.mean_ap.idxmax()]
            learning_findings.append(f'{method}: best measured mean AP is {best.model} ({best.mean_ap:.3f}); previous SRI {prior:.3f}; three-seed GCN mean {gcn:.3f}.')
    findings=' '.join(learning_findings)
    scores=pd.read_csv(out/'learning'/'link_scores.csv')
    paired=[]
    key=['year','plot','period','method']
    baseline=scores[scores.model=='previous_sri'][key+['average_precision']].rename(columns={'average_precision':'baseline_ap'})
    for model,h in scores.groupby('model'):
        z=h.merge(baseline,on=key);delta=z.average_precision-z.baseline_ap
        for method,w in z.assign(delta=delta).groupby('method'):
            paired.append(dict(method=method,model=model,contexts=len(w),mean_ap_gain_over_previous_sri=w.delta.mean(),wins=int((w.delta>1e-12).sum()),losses=int((w.delta< -1e-12).sum())))
    csv(pd.DataFrame(paired),out/'learning'/'paired_baseline_comparison.csv')
    inter=[]
    paths=[]
    for path in sorted((out/'networks').glob('*/*/*/colony_edges.csv')):
        e=pd.read_csv(path); c=pd.read_csv(path.with_name('colony_components.csv'));g=nx.Graph();g.add_nodes_from(c.colony)
        for row in e.itertuples():g.add_edge(row.colony_a,row.colony_b,distance=1/row.shared_birds)
        hops=dict(nx.all_pairs_shortest_path_length(g));weighted=dict(nx.all_pairs_dijkstra_path_length(g,weight='distance'))
        from itertools import combinations
        for a,b in combinations(sorted(g),2):paths.append(dict(year=int(path.parents[2].name),plot=path.parents[1].name,period=path.parent.name,colony_a=a,colony_b=b,connected=b in hops[a],hops=hops[a].get(b),inverse_strength_distance=weighted[a].get(b)))
    csv(pd.DataFrame(paths),out/'colony_geodesics.csv')
    for path in sorted((out/'networks').glob('*/*/*/*/edges.csv')):
        e=pd.read_csv(path); method=path.parent.name;period=path.parents[1].name;plot=path.parents[2].name;year=int(path.parents[3].name)
        if len(e):
            for (same,sex),h in e.groupby(['same_home_colony','sex_pair']):
                inter.append(dict(year=year,plot=plot,period=period,method=method,relation='intra' if same else 'inter_or_tied_home',sex_pair=sex,dyads=len(h),mean_sri=h.weight.mean(),median_sri=h.weight.median(),total_strength=h.weight.sum(),mean_event_sri=h.event_sri.mean()))
    csv(pd.DataFrame(inter),out/'inter_intra_scores.csv')
    sens=pd.read_csv(out/'colony_sensitivity.csv');central=sens[(sens.cutoff==.05)&(sens.threshold==3)]
    text=f'''# Network reconstruction

Compared {len(summary)} graph snapshots across {len(compare)} input contexts.
The median Jaccard similarity between fixed windows and mixture events is
{compare.edge_jaccard.median():.3f}. This metric compares edge sets, not
individual identities. Association scores describe observed co-use.

## Temporal prediction

{findings}

Scores depend on coverage, candidate eligibility and the observation window.
The task is to predict co-detection among observed individuals. An unobserved
pair cannot be assumed to lack a social relationship.
'''
    (out/'REPORT.md').write_text(text)
    errors=[]
    for path in (out/'networks').glob('*/*/*/*/edges.csv'):
        e=pd.read_csv(path)
        if len(e) and (not e.weight.between(0,1,inclusive='right').all() or (e.bird_a==e.bird_b).any() or e.duplicated(['bird_a','bird_b']).any()):errors.append(str(path))
    if (out/'learning'/'split_coverage.csv').exists():
        c=pd.read_csv(out/'learning'/'split_coverage.csv')
        if len(c) and not (c.validation_end<c.test_start).all():errors.append('temporal boundary')
    pred=pd.read_csv(out/'learning'/'link_predictions.csv.gz')
    if not np.isfinite(pred.score).all():errors.append('nonfinite model score')
    if (pred.bird_a==pred.bird_b).any():errors.append('self-pair prediction')
    for _,h in pred.groupby(['year','plot','period','method']):
        reference=None
        for model,q in h.groupby('model'):
            pairs=set(zip(q.bird_a,q.bird_b,q.label))
            if reference is None:reference=pairs
            elif pairs!=reference:errors.append('different model candidates')
            if len(pairs)!=len(q):errors.append('duplicate prediction pair')
    validation=dict(passed=not errors,errors=errors,networks=len(summary),contexts=len(compare),checks=['positive finite SRI <=1','no self ties','unique unordered edges','chronological whole-day splits','finite model scores','identical candidate pairs and labels across models','unique non-self prediction pairs'])
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    build_manifest=json.loads((out/'build_manifest.json').read_text())
    canonical_manifest=Path(database or build_manifest['database']).parent/'artifact_manifest.json'
    canonical=json.loads(canonical_manifest.read_text())
    build_manifest['canonical_database_sha256']=next(a['sha256'] for a in canonical['artifacts'] if a['path']=='study.sqlite')
    build_manifest['analysis_code_sha256']={str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    (out/'build_manifest.json').write_text(json.dumps(build_manifest,indent=2))
    software={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','networkx','matplotlib','torch']}
    (out/'software_versions.json').write_text(json.dumps(software,indent=2))
    manifest=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name!='artifact_manifest.json':
            digest=hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1024*1024),b''):digest.update(b)
            manifest.append(dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest.hexdigest()))
    (out/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
    if errors:raise RuntimeError(f'Validation failed: {errors}')
