"""Fixed statistical estimands; no parameter selection from target results."""
import itertools
import numpy as np


def _values(rows):
    classes=sorted({q['label'] for q in rows})
    c=[q['metric_contribution'] for q in rows]
    return {'micro_hit_at_5':np.mean([x['hit_at_5'] for x in c]),
            'micro_recall_at_5':sum(x['retrieved_relevant'] for x in c)/sum(x['eligible_relevant'] for x in c),
            'macro_hit_at_5':np.mean([np.mean([q['metric_contribution']['hit_at_5'] for q in rows if q['label']==label]) for label in classes]),
            'macro_recall_at_5':np.mean([np.mean([q['metric_contribution']['recall_at_5'] for q in rows if q['label']==label]) for label in classes])}


def bootstrap_report(queries, spec):
    rows=sorted([q for q in queries if q['metric_contribution'] is not None],key=lambda q:q['group_id'])
    if not rows: return {'reason':'no eligible queries','ci':None}
    rng=np.random.default_rng(spec['bootstrap_seed'])
    labels=sorted({q['label'] for q in rows}); strata=[[q for q in rows if q['label']==label] for label in labels]
    samples={k:[] for k in _values(rows)}; per_class={label: {'hit_at_5':[],'recall_at_5':[]} for label in labels}
    for _ in range(spec['bootstrap_replicates']):
        draw=[]
        for label,s in zip(labels,strata):
            picked=[s[i] for i in rng.integers(0,len(s),len(s))]; draw.extend(picked)
            for key in per_class[label]: per_class[label][key].append(np.mean([q['metric_contribution'][key] for q in picked]))
        for k,v in _values(draw).items(): samples[k].append(v)
    alpha=(1-spec['ci'])/2
    ci=lambda a:np.quantile(a,[alpha,1-alpha]).tolist()
    return {'seed':spec['bootstrap_seed'],'replicates':spec['bootstrap_replicates'],'method':spec['method'],'eligible_ids':[q['group_id'] for q in rows],'intervals':{k:ci(v) for k,v in samples.items()},'per_class_intervals':{label:{k:ci(v) for k,v in values.items()} for label,values in per_class.items()}}


def paired_seed_analysis(v4, v2, seeds=(101,102,103,104,105)):
    if set(v4)!=set(seeds) or set(v2)!=set(seeds): raise ValueError('Require exactly the five registered paired seeds')
    a=np.array([v4[s] for s in seeds],dtype=float); b=np.array([v2[s] for s in seeds],dtype=float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()): raise ValueError('Nonfinite paired scores')
    diff=a-b; effect=float(diff.mean()); sd=float(diff.std(ddof=1))
    permutation=[abs(np.mean(diff*np.array(signs))) for signs in itertools.product((-1,1),repeat=5)]
    return {'seeds':list(seeds),'v4_mean':float(a.mean()),'v4_sd':float(a.std(ddof=1)),'v2_mean':float(b.mean()),'v2_sd':float(b.std(ddof=1)),'paired_difference':effect,'difference_sd':sd,'cohen_dz':effect/sd if sd else None,'exact_two_sided_p':float(np.mean(np.array(permutation)>=abs(effect)-1e-15)),'n_sign_flips':32}


def aggregate_seed_reports(reports, spec):
    if set(reports)!={101,102,103,104,105}: raise ValueError('Require all five registered seeds')
    values={seed:sorted([q for q in qs if q['metric_contribution'] is not None],key=lambda q:q['group_id']) for seed,qs in reports.items()}
    ids=[q['group_id'] for q in values[101]]
    if not ids or any([q['group_id'] for q in qs]!=ids for qs in values.values()): raise ValueError('Eligible IDs differ; no silent complete-case seed comparison')
    labels=[q['label'] for q in values[101]]
    if any([q['label'] for q in qs]!=labels for qs in values.values()): raise ValueError('Labels differ across seeds')
    rng=np.random.default_rng(spec['bootstrap_seed']); strata=[np.flatnonzero(np.array(labels)==label) for label in sorted(set(labels))]
    points={s:_values(qs) for s,qs in values.items()}; samples={k:[] for k in points[101]}
    for _ in range(spec['bootstrap_replicates']):
        chosen=rng.choice([101,102,103,104,105],5,replace=True)
        indices=np.concatenate([rng.choice(x,len(x),replace=True) for x in strata])
        draws=[_values([values[int(s)][i] for i in indices]) for s in chosen]
        for k in samples: samples[k].append(np.mean([x[k] for x in draws]))
    alpha=(1-spec['ci'])/2
    return {k:{'mean':float(np.mean([v[k] for v in points.values()])),'sd':float(np.std([v[k] for v in points.values()],ddof=1)),'ci':np.quantile(a,[alpha,1-alpha]).tolist()} for k,a in samples.items()}
