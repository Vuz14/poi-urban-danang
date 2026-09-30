"""Fixed five-seed aggregate and paired V4-vs-V2 analysis of sealed reports."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from revision.statistics import aggregate_seed_reports,paired_seed_analysis,_values

def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign-dir',type=Path,required=True);a=p.parse_args()
    meta=json.loads((a.campaign_dir/'campaign.json').read_text());spec=meta['preregistration'];reg=spec['registry_snapshot']
    reports={};summary={}
    for config in spec['matrix']:
        for stratum,folder in [('strict','target_report'),('strict_broad','target_report_strict_broad')]:
            qs={seed:[json.loads(line) for line in (ROOT/'results/revision'/(a.campaign_dir.name+'_'+config+'_'+str(seed))/folder/'queries.jsonl').read_text(encoding='utf-8').splitlines()] for seed in spec['training_seeds']}
            reports[(config,stratum)]=qs
            if any(not any(x['metric_contribution'] is not None for x in rows) for rows in qs.values()):value={'reason':'No eligible queries; no estimate or significance claim'}
            else:value=aggregate_seed_reports(qs,reg['statistics'])
            summary[config+':'+stratum]=value
    paired={}
    for stratum in ('strict','strict_broad'):
        a4=reports[('V4',stratum)];a2=reports[('V2',stratum)]
        eligible=lambda rows:sorted([q for q in rows if q['metric_contribution'] is not None],key=lambda q:q['group_id'])
        for seed in spec['training_seeds']:
            if [(q['group_id'],q['label']) for q in eligible(a4[seed])]!=[(q['group_id'],q['label']) for q in eligible(a2[seed])]:raise ValueError('Unpaired eligibility; no silent filtering')
        if not eligible(a4[101]):paired[stratum]={'reason':'No eligible queries'};continue
        v4={s:_values(eligible(q)) for s,q in a4.items()};v2={s:_values(eligible(q)) for s,q in a2.items()}
        paired[stratum]={k:paired_seed_analysis({s:v[k] for s,v in v4.items()},{s:v[k] for s,v in v2.items()}) for k in v4[101]}
    with (a.campaign_dir/'aggregate_report.json').open('x',encoding='utf-8') as f:json.dump({'aggregate':summary,'paired_v4_v2':paired,'limitations':spec['limitations']},f,indent=2,allow_nan=False)
if __name__=='__main__':main()
