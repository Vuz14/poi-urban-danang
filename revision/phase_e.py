"""Phase-E sealed-report aggregation. No data loader, model, training or target reader."""
import csv,json,math,os,stat,subprocess,sys,datetime
from pathlib import Path
from collections import Counter
import numpy as np
from revision.recovery import read,sha,create,files,confined
from revision.statistics import _values,bootstrap_report,aggregate_seed_reports,paired_seed_analysis
from revision.stage2_recovery import MANIFEST,CAMPAIGN,load_manifest,guard_paths,access_guard,preflight,require,finite

SEEDS=(101,102,103,104,105)
METRICS=('micro_hit_at_5','micro_recall_at_5','macro_hit_at_5','macro_recall_at_5')
STRATA=('strict','strict_broad')
AMENDMENT='research/phase_e_protocol_clarification.yaml'

def eligible(qs):return sorted([q for q in qs if q['metric_contribution'] is not None],key=lambda q:q['group_id'])
def paired_rows(a,b):
    require(set(a)==set(b)==set(SEEDS),'Require five paired seeds')
    aa={s:eligible(a[s]) for s in SEEDS};bb={s:eligible(b[s]) for s in SEEDS}
    signature=lambda qs:[(q['group_id'],q['label']) for q in qs]
    ref=signature(aa[101])
    for s in SEEDS:require(signature(aa[s])==signature(bb[s])==ref,'Eligibility/label mismatch; no filtering')
    return aa,bb

def paired_intervals(a,b,spec):
    aa,bb=paired_rows(a,b)
    if not aa[101]:
        return {k:{'paired_difference':None,'difference_sd':None,'ci_lower':None,'ci_upper':None,'ci_width':None,'cohen_dz':None,'exact_two_sided_p':None,'n_sign_flips':None,'supported_direction':'undefined_no_eligible_queries','reason':'No eligible queries; frozen no-estimate policy'} for k in METRICS}
    labels=[q['label'] for q in aa[101]]
    strata=[np.flatnonzero(np.array(labels)==label) for label in sorted(set(labels))]
    rng=np.random.Generator(np.random.PCG64(spec['rng_seed']))
    draws={k:[] for k in METRICS}
    for _ in range(spec['replicates']):
        chosen=rng.choice(list(SEEDS),len(SEEDS),replace=True)
        indices=np.concatenate([rng.choice(x,len(x),replace=True) for x in strata])
        differences=[]
        for seed in chosen:
            av=_values([aa[int(seed)][int(i)] for i in indices]);bv=_values([bb[int(seed)][int(i)] for i in indices])
            differences.append({k:av[k]-bv[k] for k in METRICS})
        for k in METRICS:draws[k].append(float(np.mean([d[k] for d in differences])))
    points_a={s:_values(aa[s]) for s in SEEDS};points_b={s:_values(bb[s]) for s in SEEDS}
    result={}
    for k in METRICS:
        frozen=paired_seed_analysis({s:points_a[s][k] for s in SEEDS},{s:points_b[s][k] for s in SEEDS})
        lo,hi=np.quantile(draws[k],spec['quantiles'],method='linear').tolist()
        result[k]={**frozen,'ci_lower':lo,'ci_upper':hi,'ci_width':hi-lo,'ci_provenance':'prospective_phase_e_amendment','supported_direction':'V4_greater' if lo>0 else 'V4_lower' if hi<0 else 'no_direction_supported','cohen_dz_reason':None if frozen['cohen_dz'] is not None else 'undefined: zero sample SD of paired seed differences'}
    return result

def reconcile(summary,qs):
    """Reproduce frozen evaluator arithmetic order, without embeddings or reevaluation."""
    finite(summary);finite(qs)
    require(len(qs)==len({q['group_id'] for q in qs}),'Duplicate query IDs')
    require([q['group_id'] for q in qs]==sorted(q['group_id'] for q in qs),'Unsorted report')
    byid={q['group_id']:q for q in qs};active=[]
    initial_exclusions={'singleton_class','no_relevant_after_overlap_exclusion'}
    pool=[q for q in qs if q['exclusion_reason'] is None or q['exclusion_reason'] in initial_exclusions]
    support=dict(Counter(q['label'] for q in pool))
    for q in qs:
        c=q['metric_contribution']
        if q['exclusion_reason']:require(c is None,'Excluded contribution')
        else:require(c is not None,'Missing contribution')
        if q in pool:
            expected_ids={v['group_id'] for v in pool if v['group_id']!=q['group_id'] and not set(v['member_ids'])&set(q['member_ids'])}
            ids=q['ranked_candidate_ids'];ds=q['ranked_distances']
            require(set(ids)==expected_ids and len(ids)==len(expected_ids),'Candidate pool mismatch')
            require(list(zip(ds,ids))==sorted(zip(ds,ids)) and len(ds)==len(ids),'Ranking mismatch')
            n=sum(byid[i]['label']==q['label'] for i in ids);r=sum(byid[i]['label']==q['label'] for i in ids[:5])
            require(q['eligible_relevant_count']==n,'Relevant denominator mismatch')
            if n:require(c=={'hit_at_5':int(r>0),'recall_at_5':r/n,'retrieved_relevant':r,'eligible_relevant':n},'Contribution arithmetic mismatch')
            else:require(c is None,'Zero relevant query contributed')
        if c is not None:active.append(q)
    cs=[q['metric_contribution'] for q in active];per_class={}
    for label in sorted({q['label'] for q in active}):
        rows=[q['metric_contribution'] for q in active if q['label']==label]
        per_class[label]={'support':len(rows),'hit_at_5':sum(c['hit_at_5'] for c in rows)/len(rows),'recall_at_5':sum(c['recall_at_5'] for c in rows)/len(rows)}
    expected={'k':5,'total_groups':len(qs),'eligible_queries':len(active),'excluded_groups':len(qs)-len(active),'exclusion_counts':dict(Counter(q['exclusion_reason'] for q in qs if q['exclusion_reason'])),'per_class_support_before_query_exclusions':support,'per_class':per_class,'micro_hit_at_5':sum(c['hit_at_5'] for c in cs)/len(cs) if cs else None,'macro_hit_at_5':sum(c['hit_at_5'] for c in per_class.values())/len(per_class) if per_class else None,'micro_recall_at_5':sum(c['retrieved_relevant'] for c in cs)/sum(c['eligible_relevant'] for c in cs) if cs else None,'macro_recall_at_5':sum(c['recall_at_5'] for c in per_class.values())/len(per_class) if per_class else None,'mean_query_recall_at_5':sum(c['recall_at_5'] for c in cs)/len(cs) if cs else None}
    for k,v in expected.items():require(summary[k]==v,'Exact reconciliation failed: '+k)
    require(summary['silhouette']['retained_ids']==[q['group_id'] for q in active],'Silhouette retained IDs mismatch')
    value=summary['silhouette']['value']
    require(value is None or -1<=value<=1,'Invalid silhouette')
    if value is None:require(bool(summary['silhouette']['reason']),'Undefined silhouette requires reason')
    return True

def summarize_config(config,reports,spec):
    summaries={s:reports[s]['metrics'] for s in SEEDS};qs={s:reports[s]['queries'] for s in SEEDS}
    for s in SEEDS:reconcile(summaries[s],qs[s])
    baseline=config in ('B0','B1')
    if baseline:
        require(len({reports[s]['checkpoint_sha256'] for s in SEEDS})==1,'Fixed baseline checkpoints differ')
        for s in SEEDS:require(summaries[s]==summaries[101] and qs[s]==qs[101],'Deterministic baseline reports differ; do not average')
        boot=bootstrap_report(qs[101],spec)
        result={k:{'mean':summaries[101][k],'sd':None,'ci':boot.get('intervals',{}).get(k),'sd_reason':'one deterministic estimate, not five independent training seeds'} for k in METRICS}
    elif eligible(qs[101]):result=aggregate_seed_reports(qs,spec)
    else:
        require(all(not eligible(qs[s]) for s in SEEDS),'Eligibility differs across seeds')
        result={k:{'mean':None,'sd':None,'ci':None,'reason':'no eligible queries'} for k in METRICS}
    silhouettes=[summaries[s]['silhouette']['value'] for s in SEEDS]
    if baseline:silmean=silhouettes[0];silsd=None
    elif all(x is not None for x in silhouettes):silmean=float(np.mean(silhouettes));silsd=float(np.std(silhouettes,ddof=1))
    else:silmean=None;silsd=None
    result['silhouette']={'mean':silmean,'sd':silsd,'ci':None,'reason':'secondary; no query-level silhouette contributions/embeddings saved; no supported CI; undefined seeds never dropped'}
    for value in result.values():
        ci=value.get('ci');value.update(ci_lower=ci[0] if ci else None,ci_upper=ci[1] if ci else None,ci_width=ci[1]-ci[0] if ci else None)
    return {'kind':'fixed_deterministic_baseline' if baseline else 'five_training_seeds','independent_training_seeds':0 if baseline else 5,'deterministic_estimates':1 if baseline else None,'receipt_count':5,'metrics':result,'identical_retrieval_results_across_receipts':all([summaries[s][k] for k in METRICS]==[summaries[101][k] for k in METRICS] for s in SEEDS),'zero_variance_fixed_repeats':baseline,'per_seed_support':{s:{'eligible_queries':summaries[s]['eligible_queries'],'excluded_groups':summaries[s]['excluded_groups'],'exclusions':summaries[s]['exclusion_counts'],'per_class':summaries[s]['per_class'],'support_before':summaries[s]['per_class_support_before_query_exclusions']} for s in SEEDS}}

def write_csv(path,rows):
    require(bool(rows),'Empty output table')
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def records(root,m,states):
    data={};inputs={}
    def pin(p):
        p=Path(p);inputs[p.relative_to(root).as_posix()]=sha(p)
    # Include every artifact read by the existing source/report preflight, plus code/protocol.
    for rel in [MANIFEST,str(Path(MANIFEST).with_suffix('.sha256')),m['original_manifest'],str(Path(m['original_manifest']).with_suffix('.sha256')),AMENDMENT,'research/PHASE_E_AMENDMENT.md','research/phase_d_preregistration.yaml','revision/statistics.py','revision/recovery.py','revision/stage2_recovery.py','revision/phase_e.py','scripts/aggregate_phase_e.py'] :pin(root/rel)
    original=read(root/m['original_manifest'])
    for rel in original['scientific_fingerprint']:pin(root/rel)
    for directory in [root/CAMPAIGN,root/m['incident']['directory']]+[root/j['source_dir'] for j in m['jobs']]:
        for rel,digest in files(directory).items():inputs[(directory/rel).relative_to(root).as_posix()]=digest
    for j,state in zip(m['jobs'],states):
        e=j['selection'];config,seed=e['key'].rsplit('_',1);seed=int(seed);d=Path(state['directory'])
        for stratum,folder in [('strict','target_report'),('strict_broad','target_report_strict_broad')]:
            summary=read(d/folder/'metrics.json')
            with (d/folder/'queries.jsonl').open(encoding='utf-8') as f:qs=[json.loads(line) for line in f]
            reconcile(summary,qs)
            uncertainty=summary['uncertainty']
            if eligible(qs):
                require(uncertainty['seed']==42001 and uncertainty['replicates']==10000,'Stored bootstrap settings changed')
                require(uncertainty['eligible_ids']==[q['group_id'] for q in eligible(qs)],'Stored bootstrap query IDs differ')
            data.setdefault((config,stratum),{})[seed]={'metrics':summary,'queries':qs,'checkpoint_sha256':e['checkpoint_sha256'],'provenance':read(d/'completion.json')['status'],'child_exit_status':None if state['status']=='adopted' else read(d.with_name(d.name+'.exit.json'))['returncode']}
    return data,inputs

def aggregate(root,run_id):
    root=Path(root).resolve()
    require(run_id.startswith('phase_e_') and all(c.isalnum() or c in '_-' for c in run_id),'Require safe Phase-E run ID')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--','revision','scripts','tests/revision','research'],cwd=root,text=True)
    require(not dirty.strip(),'Commit implementation and amendment before reading reports')
    amend_commit=subprocess.check_output(['git','log','-1','--format=%H','--',AMENDMENT],cwd=root,text=True).strip()
    require(amend_commit!=head,'Implementation must be a later commit than clarification')
    subprocess.run(['git','merge-base','--is-ancestor',amend_commit,head],cwd=root,check=True)
    amendment=read(root/AMENDMENT);spec=read(root/'research/phase_d_preregistration.yaml')
    require(spec['statistics']==spec['registry_snapshot']['statistics'],'Frozen statistical snapshots differ')
    require(spec['statistics']['bootstrap_replicates']==10000 and spec['statistics']['bootstrap_seed']==42001 and spec['statistics']['sd_ddof']==1,'Frozen statistical plan changed')
    m=load_manifest(root);sources,targets=guard_paths(root,m)
    out=root/'results/revision'/run_id;require(not out.exists(),'Never overwrite aggregate results')
    with access_guard(sources+[root/CAMPAIGN],targets) as (guard,events):
        m,states=preflight(root)
        require(len(states)==55 and all(s['status'] in ('adopted','complete') for s in states),'All55 report pairs required')
        campaign=root/CAMPAIGN/'campaign_complete.json'
        require(campaign.with_suffix('.sha256').read_text().strip()==sha(campaign),'Campaign seal mismatch')
        terminal=read(campaign)
        require(terminal['source_manifest_sha256']==sha(root/MANIFEST) and terminal['jobs']==states,'Campaign receipt mismatch')
        require(terminal['report_receipts']=={s['key']:sha(Path(s['directory'])/'completion.json') for s in states},'Completion receipt hashes changed')
        data,inputs=records(root,m,states);out.mkdir(exist_ok=False)
        summaries={};byseed=[];support_rows=[];exclusion_rows=[];paired={}
        for stratum in STRATA:
            for config in spec['matrix']:
                print('Aggregate',stratum,config,flush=True)
                summaries[config+':'+stratum]=value=summarize_config(config,data[(config,stratum)],spec['statistics'])
                for seed in SEEDS:
                    record=data[(config,stratum)][seed];metric=record['metrics']
                    byseed.append({'config':config,'stratum':stratum,'receipt_seed':seed,'kind':value['kind'],'provenance':record['provenance'],'historical_child_exit_status':record['child_exit_status'],'checkpoint_sha256':record['checkpoint_sha256'],**{k:metric[k] for k in METRICS},'silhouette':metric['silhouette']['value'],'eligible_queries':metric['eligible_queries'],'excluded_groups':metric['excluded_groups'],'exclusions':json.dumps(metric['exclusion_counts'],sort_keys=True),'per_class_support':json.dumps({k:v['support'] for k,v in metric['per_class'].items()},sort_keys=True)})
                    for label in sorted(set(metric['per_class_support_before_query_exclusions'])|set(metric['per_class'])):support_rows.append({'config':config,'stratum':stratum,'receipt_seed':seed,'class':label,'before_query_exclusions':metric['per_class_support_before_query_exclusions'].get(label,0),'eligible_query_support':metric['per_class'].get(label,{}).get('support',0)})
                    for reason,count in sorted(metric['exclusion_counts'].items()):exclusion_rows.append({'config':config,'stratum':stratum,'receipt_seed':seed,'reason':reason,'count':count})
            print('Paired V4 minus V2',stratum,flush=True)
            paired[stratum]=paired_intervals({s:data[('V4',stratum)][s]['queries'] for s in SEEDS},{s:data[('V2',stratum)][s]['queries'] for s in SEEDS},amendment['paired_difference_ci'])
        write_csv(out/'metrics_by_seed.csv',byseed);write_csv(out/'class_supports.csv',support_rows)
        if exclusion_rows:write_csv(out/'exclusions.csv',exclusion_rows)
        for stratum in STRATA:
            rows=[]
            for config in spec['matrix']:
                value=summaries[config+':'+stratum]
                for metric,v in value['metrics'].items():rows.append({'config':config,'stratum':stratum,'kind':value['kind'],'metric':metric,'estimate':v['mean'],'sample_sd':v['sd'],'ci_lower':v['ci_lower'],'ci_upper':v['ci_upper'],'ci_width':v['ci_width'],'receipt_count':5,'independent_training_seeds':value['independent_training_seeds'],'identical_retrieval_results':value['identical_retrieval_results_across_receipts'],'note':v.get('reason',v.get('sd_reason','frozen nested seed/query bootstrap'))})
            write_csv(out/('metrics_summary_'+stratum+'.csv'),rows)
        paired_csv=[{'stratum':st,'metric':metric,**{k:v[k] for k in ('paired_difference','difference_sd','ci_lower','ci_upper','ci_width','cohen_dz','exact_two_sided_p','n_sign_flips','supported_direction')}} for st in STRATA for metric,v in paired[st].items()]
        write_csv(out/'paired_v4_v2.csv',paired_csv)
        create(out/'aggregate_results.json',{'summary':summaries,'paired_v4_v2':paired,'statistical_plan':spec['statistics'],'amendment':amendment,'clarification_commit':amend_commit,'implementation_commit':head,'numpy_version':np.__version__})
        lines=['# Phase-E results interpretation','','Paired intervals are a prospective Phase-E amendment, not original preregistration. Earlier structural report access is disclosed in the amendment.','Only metric/stratum-specific V4-minus-V2 directions are assessed; no overall method superiority or extra comparisons.','B0/B1 are one deterministic estimate each, not five independent training seeds. Query bootstrap uncertainty remains meaningful.','Silhouette is secondary and has no CI because frozen query-level silhouette contributions are absent.','Counts and interval widths are numeric only; no small/wide thresholds. Exact sign-flip p-values and Cohen dz use the unchanged frozen function.','']
        fmt=lambda x:'undefined' if x is None else format(x,'.9g')
        for row in paired_csv:lines.append(f"{row['stratum']} {row['metric']}: difference={fmt(row['paired_difference'])}; CI=[{fmt(row['ci_lower'])}, {fmt(row['ci_upper'])}]; dz={fmt(row['cohen_dz'])}; exact p={fmt(row['exact_two_sided_p'])}; {row['supported_direction']}.")
        lines += ['','Identical retrieval values across all five receipts: '+', '.join(key for key,v in summaries.items() if v['identical_retrieval_results_across_receipts']), 'No claim of statistical independence for fixed baseline repeats; null dz denotes zero paired-difference SD, not zero effect.']
        (out/'RESULTS_INTERPRETATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        audit=['# Stage-2 final audit','','55 source selections,55 completion receipts,55 strict and55 strict+broad reports verified against original/recovery/campaign/output seals.','B0/101 remains adopted_historical_completion; historical child exit status is unknown.','All existing numeric report fields are finite; registered undefined values remain null. Query contributions and aggregate retrieval metrics reconcile exactly, with original Python arithmetic ordering.','Silhouette scalar is hash-verified and range-checked; retained query IDs reconcile. It cannot be recomputed from saved contributions alone; no raw data/embeddings are loaded.','Stored per-run bootstrap intervals are seal-verified, not recomputed for trainable runs; aggregate intervals use the unchanged frozen10000-replicate routine. Fixed baselines use the frozen query bootstrap once.','No report was edited; no training, model construction, Stage2 rerun or raw target access occurred.','Target-open events: '+json.dumps(events),'Clarification commit: '+amend_commit,'Implementation commit: '+head,'Input files are rehashed after aggregation and before final sealing.']
        (out/'STAGE2_FINAL_AUDIT.md').write_text('\n'.join(audit)+'\n',encoding='utf-8')
        for rel,digest in inputs.items():require(sha(root/rel)==digest,'Input changed during aggregation: '+rel)
        outputs=files(out)
        manifest={'schema':'phase_e_aggregate_v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'clarification_commit':amend_commit,'implementation_commit':head,'original_selection_manifest_sha256':m['original_sha256'],'recovery_manifest_sha256':sha(root/MANIFEST),'inputs':inputs,'outputs':outputs,'self_sealing':'aggregate_manifest.json is sealed by aggregate_manifest.sha256; both excluded from recursive output hash list','target_open_events':events}
        create(out/'aggregate_manifest.json',manifest)
        digest=sha(out/'aggregate_manifest.json')
        with (out/'aggregate_manifest.sha256').open('x') as f:f.write(digest+'\n')
        for p in out.iterdir():
            if p.is_file():p.chmod(stat.S_IREAD)
        print('SEALED',out,digest,flush=True)
        return out
