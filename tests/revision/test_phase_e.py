import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from revision.phase_e import reconcile,summarize_config,paired_intervals,paired_rows,SEEDS,METRICS
from revision.statistics import bootstrap_report,aggregate_seed_reports,paired_seed_analysis,_values
from revision.metrics import evaluate
from test_phase_b import report_fixture

STAT={'bootstrap_seed':42001,'bootstrap_replicates':40,'ci':.95,'method':'fixture'}
PAIR={'rng_seed':42001,'replicates':40,'quantiles':[.025,.975]}

def fixture(seed=101,variant=0):
    groups,emb=report_fixture()
    if variant:
        rng=np.random.Generator(np.random.PCG64(seed+variant))
        emb={g['group_id']:rng.normal(size=3).tolist() for g in groups}
    report=evaluate(groups,emb)
    return {'metrics':report['summary'],'queries':report['queries'],'checkpoint_sha256':'fixed'}

class ReconciliationTests(unittest.TestCase):
    def test_frozen_arithmetic_exact_and_macro_tampering_detected(self):
        r=fixture();self.assertTrue(reconcile(r['metrics'],r['queries']))
        for key in ('macro_hit_at_5','micro_recall_at_5','mean_query_recall_at_5'):
            bad=copy.deepcopy(r);bad['metrics'][key]+=1e-15
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Exact reconciliation'):reconcile(bad['metrics'],bad['queries'])
    def test_query_denominator_nan_and_missing_contribution_fail(self):
        for field in ('denominator','nan','missing'):
            r=fixture()
            if field=='denominator':r['queries'][0]['eligible_relevant_count']+=1
            elif field=='nan':r['metrics']['macro_hit_at_5']=float('nan')
            else:r['queries'][0]['metric_contribution']=None
            with self.subTest(field=field),self.assertRaises(ValueError):reconcile(r['metrics'],r['queries'])
    def test_baseline_single_estimate_sd_undefined_and_hash_identity(self):
        reports={s:fixture() for s in SEEDS};result=summarize_config('B0',reports,STAT)
        self.assertEqual(result['independent_training_seeds'],0);self.assertEqual(result['deterministic_estimates'],1)
        self.assertTrue(result['zero_variance_fixed_repeats'])
        for k in METRICS:
            self.assertIsNone(result['metrics'][k]['sd'])
            self.assertEqual(result['metrics'][k]['ci'],bootstrap_report(reports[101]['queries'],STAT)['intervals'][k])
        reports[105]['checkpoint_sha256']='different'
        with self.assertRaisesRegex(ValueError,'checkpoints differ'):summarize_config('B0',reports,STAT)
    def test_baseline_disagreement_not_averaged(self):
        reports={s:fixture() for s in SEEDS};reports[105]=fixture(105,1)
        with self.assertRaisesRegex(ValueError,'reports differ'):summarize_config('B1',reports,STAT)
    def test_trainable_mean_sample_sd_and_ci_equal_frozen(self):
        reports={s:fixture(s,1) for s in SEEDS};result=summarize_config('V4',reports,STAT)
        expected=aggregate_seed_reports({s:r['queries'] for s,r in reports.items()},STAT)
        for k in METRICS:
            for field in ('mean','sd','ci'):self.assertEqual(result['metrics'][k][field],expected[k][field])
        self.assertIsNone(result['metrics']['silhouette']['ci'])

class PairingTests(unittest.TestCase):
    def test_reference_shared_seed_and_query_draws_and_frozen_inference(self):
        a={s:fixture(s,1)['queries'] for s in SEEDS};b={s:fixture(s,2)['queries'] for s in SEEDS}
        actual=paired_intervals(a,b,PAIR);aa,bb=paired_rows(a,b)
        labels=[q['label'] for q in aa[101]];strata=[np.flatnonzero(np.array(labels)==label) for label in sorted(set(labels))]
        rng=np.random.Generator(np.random.PCG64(42001));replicates={k:[] for k in METRICS}
        for _ in range(40):
            chosen=rng.choice(list(SEEDS),5,replace=True);ids=np.concatenate([rng.choice(v,len(v),replace=True) for v in strata])
            per_seed=[]
            for seed in chosen:
                left=_values([aa[int(seed)][i] for i in ids]);right=_values([bb[int(seed)][i] for i in ids])
                per_seed.append([left[k]-right[k] for k in METRICS])
            for i,k in enumerate(METRICS):replicates[k].append(float(np.mean([v[i] for v in per_seed])))
        for k in METRICS:
            ci=np.quantile(replicates[k],[.025,.975],method='linear').tolist()
            self.assertEqual([actual[k]['ci_lower'],actual[k]['ci_upper']],ci)
            frozen=paired_seed_analysis({s:_values(aa[s])[k] for s in SEEDS},{s:_values(bb[s])[k] for s in SEEDS})
            for key,value in frozen.items():self.assertEqual(actual[k][key],value)
    def test_identical_pair_ci_zero_and_null_dz_p_one(self):
        a={s:fixture()['queries'] for s in SEEDS};result=paired_intervals(a,a,PAIR)
        for value in result.values():
            self.assertEqual((value['paired_difference'],value['ci_lower'],value['ci_upper']),(0.,0.,0.))
            self.assertIsNone(value['cohen_dz']);self.assertEqual(value['exact_two_sided_p'],1.)
    def test_order_invariance_and_eligibility_mismatch_failure(self):
        a={s:fixture(s,1)['queries'] for s in SEEDS};b={s:fixture(s,2)['queries'] for s in SEEDS}
        expected=paired_intervals(a,b,PAIR)
        self.assertEqual(expected,paired_intervals({s:list(reversed(a[s])) for s in reversed(SEEDS)},b,PAIR))
        b[105][0]['metric_contribution']=None
        with self.assertRaisesRegex(ValueError,'Eligibility'):paired_intervals(a,b,PAIR)
    def test_no_eligible_queries_no_inference(self):
        result=paired_intervals({s:[] for s in SEEDS},{s:[] for s in SEEDS},PAIR)
        for value in result.values():
            self.assertIsNone(value['ci_lower']);self.assertIsNone(value['exact_two_sided_p'])
            self.assertEqual(value['supported_direction'],'undefined_no_eligible_queries')
    def test_minimum_two_sided_p_and_zero_difference_variance_unchanged(self):
        result=paired_seed_analysis({s:1. for s in SEEDS},{s:0. for s in SEEDS})
        self.assertEqual(result['exact_two_sided_p'],2/32);self.assertIsNone(result['cohen_dz'])
    def test_10000_replicate_deterministic_fixture(self):
        a={s:fixture()['queries'] for s in SEEDS}
        result=paired_intervals(a,a,dict(PAIR,replicates=10000))
        self.assertTrue(all(v['ci_width']==0 for v in result.values()))
class EndToEndTests(unittest.TestCase):
    def test_55_synthetic_pairs_seals_exports_and_raw_target_guard(self):
        import csv,shutil,contextlib
        from types import SimpleNamespace
        from revision import phase_e as e
        from revision import stage2_recovery as recovery
        from revision.recovery import read,create,sha,files
        from test_stage2_isolation import PreflightTests
        code_root=Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m,original_digest=PreflightTests().fixture(root)
            template=root/m['jobs'][0]['adopted']['directory']
            for folder in ('target_report','target_report_strict_broad'):
                p=template/folder/'metrics.json';v=read(p);v['uncertainty']['replicates']=10000;v['uncertainty']['seed']=42001;p.write_text(json.dumps(v))
            adoption=read(template/'completion.json');adoption['validation']=recovery.validate_reports(template,57)
            (template/'completion.json').write_text(json.dumps(adoption));m['jobs'][0]['adopted']['artifacts']=files(template)
            for job in m['jobs'][1:]:
                d=root/recovery.CAMPAIGN/job['selection']['key']/'attempt-001'
                for folder in ('target_report','target_report_strict_broad'):shutil.copytree(template/folder,d/folder)
                create(d/'completion.json',{'status':'completed','selection':job['selection'],'child_exit_status':None,'validation':recovery.validate_reports(d,57)})
                recovery.seal_attempt(d,'completion.json');create(d.with_name(d.name+'.exit.json'),{'returncode':0,'output_seal_sha256':sha(d/'output_seal.json')})
            (root/recovery.MANIFEST).write_text(json.dumps(m));(root/recovery.MANIFEST).with_suffix('.sha256').write_text(sha(root/recovery.MANIFEST))
            spec=read(root/'research/phase_d_preregistration.yaml');full_spec=read(code_root/'research/phase_d_preregistration.yaml')
            spec.update(statistics=full_spec['statistics'],registry_snapshot={'statistics':full_spec['statistics']})
            (root/'research/phase_d_preregistration.yaml').write_text(json.dumps(spec))
            for rel in (e.AMENDMENT,'research/PHASE_E_AMENDMENT.md','revision/statistics.py','revision/recovery.py','revision/stage2_recovery.py','revision/phase_e.py','scripts/aggregate_phase_e.py'):
                p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((code_root/rel).read_bytes())
            with patch.object(recovery,'ORIGINAL_SHA',original_digest):
                _,states=recovery.preflight(root)
                terminal=root/recovery.CAMPAIGN/'campaign_complete.json'
                create(terminal,{'source_manifest_sha256':sha(root/recovery.MANIFEST),'jobs':states,'report_receipts':{v['key']:sha(Path(v['directory'])/'completion.json') for v in states}})
                terminal.with_suffix('.sha256').write_text(sha(terminal))
                frozen_aggregate=e.aggregate_seed_reports;frozen_bootstrap=e.bootstrap_report;paired=e.paired_intervals
                def git_output(cmd,**kwargs):
                    return 'implementation\n' if cmd[1]=='rev-parse' else 'clarification\n' if cmd[1]=='log' else ''
                with patch.object(e.subprocess,'check_output',side_effect=git_output),patch.object(e.subprocess,'run',return_value=SimpleNamespace(returncode=0)),patch.object(e,'aggregate_seed_reports',side_effect=lambda r,s:frozen_aggregate(r,dict(s,bootstrap_replicates=2))),patch.object(e,'bootstrap_report',side_effect=lambda q,s:frozen_bootstrap(q,dict(s,bootstrap_replicates=2))),patch.object(e,'paired_intervals',side_effect=lambda a,b,s:paired(a,b,dict(s,replicates=2))):
                    out=e.aggregate(root,'phase_e_synthetic')
                manifest=read(out/'aggregate_manifest.json')
                self.assertEqual(manifest['target_open_events'],[])
                for name,digest in manifest['outputs'].items():self.assertEqual(sha(out/name),digest)
                with (out/'metrics_by_seed.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),110)
                with (out/'paired_v4_v2.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),8)
                self.assertFalse((root/'synthetic.csv').exists())

if __name__=='__main__':unittest.main()
