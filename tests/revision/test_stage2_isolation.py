import contextlib,copy,io,json,os,stat,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from revision import stage2_recovery as r
from revision import pipeline
from revision.metrics import evaluate,persist
from revision.statistics import bootstrap_report
from test_phase_b import group,report_fixture
ROOT=Path(__file__).resolve().parents[2]
STAT={'bootstrap_seed':42,'bootstrap_replicates':10,'ci':.95,'method':'fixture'}

def reports(directory,n=57):
    gs=[group('q'+str(i),'a' if i<n//2 else 'b') for i in range(n)]
    embeddings={g['group_id']:[1.,0.] if g['label']=='a' else [0.,1.] for g in gs}
    for suffix,stratum in [('target_report','strict'),('target_report_strict_broad','strict_broad')]:
        report=evaluate(gs,embeddings)
        report['summary'].update(mapping_stratum=stratum,role='primary' if stratum=='strict' else 'secondary_sensitivity',target_asset_hashes={},target_data_audit={'csv_sha256':'a'*64,'total_rows':n*4,'real_pois':n*4,'excluded_voids':0},image_failures=[],uncertainty=bootstrap_report(report['queries'],STAT))
        persist(report,directory/suffix)

class ReportTests(unittest.TestCase):
    def test_valid_adoption_and_structural_rejections(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);reports(d);v=r.validate_reports(d,57)
            self.assertEqual(v['reports']['strict']['unique_query_ids'],57)
            p=d/'target_report/queries.jsonl';original=p.read_text();lines=original.splitlines();lines[1]=lines[0];p.write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError,'Repeated'):r.validate_reports(d,57)
            p.write_text(original);q=json.loads(lines[0]);q['metric_contribution']=None;lines=original.splitlines();lines[0]=json.dumps(q);p.write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError,'Incomplete'):r.validate_reports(d,57)
            p.write_text(original);m=d/'target_report/metrics.json';s=r.read(m);s['micro_hit_at_5']=float('nan');m.write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,'Nonfinite'):r.validate_reports(d,57)
    def test_source_writes_denied_target_access_attempts_and_success_separate(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source';source.mkdir();p=source/'checkpoint';p.write_text('fixed')
            target=root/'synthetic_target.csv';target.write_text('synthetic')
            ledger=io.StringIO()
            with r.access_guard([source],[target],ledger) as (state,events):
                for action in (lambda:p.write_text('bad'),lambda:p.unlink(),lambda:p.rename(source/'other'),lambda:os.open(p,os.O_WRONLY)):
                    with self.assertRaises(PermissionError):action()
                import subprocess,sys
                with self.assertRaises(PermissionError):subprocess.run([sys.executable,'-c','pass'])
                with self.assertRaises(PermissionError):target.read_text()
                state['enabled']=True;self.assertEqual(target.read_text(),'synthetic')
                with self.assertRaises(PermissionError):target.write_text('bad')
            self.assertEqual([x['event'] for x in events],['attempted_open','successful_open'])
            self.assertEqual(p.read_text(),'fixed')
    def test_failed_attempt_sealed_not_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);d=root/r.CAMPAIGN/'V1_101/attempt-001';d.mkdir(parents=True)
            selection={'key':'V1_101'};r.create(d/'reservation.json',{'selection':selection})
            job={'selection':selection,'attempt':'attempt-001','reservation_sha256':r.sha(d/'reservation.json')}
            r.create(d/'failure.json',{'selection':selection,'status':'failed'});r.seal_attempt(d,'failure.json');before=r.files(d)
            self.assertEqual(r.attempt_state(root,job)['status'],'failed')
            with self.assertRaises(FileExistsError):r.seal_attempt(d,'failure.json')
            self.assertEqual(before,r.files(d))

class PipelineParityTests(unittest.TestCase):
    def test_full_stage2_synthetic_reports_byte_identical_old_vs_isolated(self):
        namespace={'__file__':str(ROOT/'revision/pipeline.py')}
        exec(compile((ROOT/'research/revision/recovery/stage2_isolation/pipeline_before.py.txt').read_text(),'<old-pipeline>','exec'),namespace)
        gs,embeddings=report_fixture();rows=[{'entity_id':e,'label':g['label'],'mapping_type':'strict','coords':(0.,0.)} for g in gs for e in g['member_ids']]
        class Model(torch.nn.Module):
            def forward(self,features):return features
        def batch(members,*args,**kwargs):return {'features':torch.tensor([[1.,0.] if row['label']=='a' else [0.,1.] for row in members])},[]
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'configs/revision').mkdir(parents=True)
            for name in ('mapping','target_mapping','synthetic_target.csv'):(root/name).write_text('synthetic')
            reg={'mapping':'mapping','target_mapping':'target_mapping','target_snapshot':{'path':str(root/'synthetic_target.csv'),'sha256':r.sha(root/'synthetic_target.csv')},'grouping':{'group_size':4},'statistics':STAT}
            r.create(root/'configs/revision/registry.json',reg)
            old=root/'old';new=root/'source';out=root/'output'
            for d in (old,new,out):d.mkdir()
            for d in (old,new):
                torch.save({'baseline':'fixture'},d/'checkpoint.pt')
                r.create(d/'selection.json',{'stage':'source_only_complete','target_opened':False,'config':{'switches':{'baseline':'fixture'}},'checkpoint':'checkpoint.pt','checkpoint_sha256':r.sha(d/'checkpoint.pt'),'registry_sha256':r.sha(root/'configs/revision/registry.json'),'mapping_sha256':r.sha(root/'mapping'),'target_mapping_sha256':r.sha(root/'target_mapping')})
            audit={'csv_sha256':reg['target_snapshot']['sha256'],'total_rows':len(rows),'real_pois':len(rows),'excluded_voids':0}
            mocks={'check_data_gate':lambda root:[],'_models':lambda *a:(Model(),torch.nn.Identity()),'load_rows':lambda *a,**k:(rows,audit),'build_groups':lambda *a:gs,'batch_modalities':batch}
            namespace.update(mocks);namespace['stage2'](root,reg,old,root/'synthetic_target.csv',root,root)
            before=r.files(new)
            with contextlib.ExitStack() as stack:
                for name,value in mocks.items():stack.enter_context(patch.object(pipeline,name,value))
                pipeline.stage2(root,reg,new,root/'synthetic_target.csv',root,root,output_dir=out)
            self.assertEqual(before,r.files(new))
            for sub in ('target_report','target_report_strict_broad'):
                self.assertEqual(r.files(old/sub),r.files(out/sub))
            r.validate_reports(out,10)

class PreflightTests(unittest.TestCase):
    def fixture(self,root):
        configs=['B0','B1','V1','V2','V3','V4','V4-G0','V4-D0','V4-H0','V4-F0','V4-M0'];seeds=list(range(101,106));jobs=[];selections=[]
        r.create(root/'research/phase_d_preregistration.yaml',{'matrix':configs,'training_seeds':seeds,'paths':{'target_csv':str(root/'synthetic.csv'),'target_images':str(root/'photos'),'target_geometry':str(root/'geometry')}})
        for cfg in configs:r.create(root/'configs/revision'/(cfg+'.json'),{'id':cfg})
        r.create(root/'configs/revision/registry.json',{})
        campaign=root/r.CAMPAIGN;campaign.mkdir(parents=True)
        for cfg in configs:
            for seed in seeds:
                key=f'{cfg}_{seed}';d=root/'sources'/key;d.mkdir(parents=True)
                config=r.read(root/'configs/revision'/(cfg+'.json'));(d/'checkpoint.pt').write_bytes(b'fixture')
                r.create(d/'selection.json',{'config':config,'seed':seed,'stage':'source_only_complete','target_opened':False})
                r.create(d/'stage1_metadata.json',{'config':config,'seed':seed,'code_revision':'fixture'})
                e={'key':key,'run_dir':d.relative_to(root).as_posix(),'checkpoint':'checkpoint.pt','checkpoint_sha256':r.sha(d/'checkpoint.pt'),'receipt_sha256':r.sha(d/'selection.json'),'metadata_sha256':r.sha(d/'stage1_metadata.json'),'config_sha256':r.sha(root/'configs/revision'/(cfg+'.json')),'source_revision':'fixture'}
                selections.append(e);j={'selection':e,'source_dir':e['run_dir'],'source_artifacts':r.files(d)}
                if key=='B0_101':
                    adopted=campaign/key/'adopted-001';adopted.mkdir(parents=True);reports(adopted)
                    r.create(adopted/'completion.json',{'status':'adopted_historical_completion','selection':e,'child_exit_status':None,'validation':r.validate_reports(adopted,57)})
                    j['adopted']={'directory':adopted.relative_to(root).as_posix(),'artifacts':r.files(adopted)}
                else:
                    attempt=campaign/key/'attempt-001';attempt.mkdir(parents=True);r.create(attempt/'reservation.json',{'selection':e})
                    j.update(attempt='attempt-001',reservation_sha256=r.sha(attempt/'reservation.json'))
                jobs.append(j)
        original=root/'original.json';r.create(original,{'selections':selections,'scientific_fingerprint':{}});digest=r.sha(original);original.with_suffix('.sha256').write_text(digest)
        incident=root/'incident';incident.mkdir();(incident/'evidence').write_text('unchanged')
        m={'campaign':r.CAMPAIGN,'original_manifest':'original.json','original_sha256':digest,'pipeline_transition':{},'incident':{'directory':'incident','artifacts':r.files(incident)},'jobs':jobs}
        r.create(root/r.MANIFEST,m);(root/r.MANIFEST).with_suffix('.sha256').write_text(r.sha(root/r.MANIFEST))
        return m,digest
    def test_all55_and_adoption_preflight_no_model_or_target_access(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m,digest=self.fixture(root)
            with patch.object(r,'ORIGINAL_SHA',digest):
                sources,targets=r.guard_paths(root,m)
                with r.access_guard(sources,targets):_,states=r.preflight(root)
                self.assertEqual(Counter(s['status'] for s in states),{'adopted':1,'pending':54})
                job=m['jobs'][-1];p=root/job['source_dir']/'checkpoint.pt';p.write_bytes(b'tampered')
                with patch.object(r,'committed_operational_revision',return_value='fixture'),patch('revision.pipeline._models') as models:
                    with self.assertRaises(ValueError):r.run_child(root,root/r.MANIFEST,root/m['jobs'][1]['source_dir'],root/r.CAMPAIGN/'B0_102/attempt-001')
                    models.assert_not_called()
    def test_extra_source_and_bad_reservation_abort_all_before_dispatch(self):
        for kind in ('extra','reservation'):
            with tempfile.TemporaryDirectory() as t:
                root=Path(t);m,digest=self.fixture(root)
                if kind=='extra':(root/m['jobs'][-1]['source_dir']/'extra').write_text('bad')
                else:(root/r.CAMPAIGN/'V4-M0_105/attempt-001/reservation.json').write_text('{}')
                with patch.object(r,'ORIGINAL_SHA',digest),patch.object(r,'committed_operational_revision',return_value='fixture'):
                    with self.assertRaises(ValueError):r.coordinate(root,root/r.MANIFEST,execute=lambda *a,**kw:self.fail('No child may launch'))
    def test_child_failure_new_retry_success_and_seal_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m,digest=self.fixture(root);job=m['jobs'][1];source=root/job['source_dir'];out=root/r.CAMPAIGN/'B0_102/attempt-001'
            def fail(*args,**kw):
                (kw['output_dir']/'partial.log').write_text('synthetic failure')
                raise RuntimeError('fixture failure')
            with patch.object(r,'ORIGINAL_SHA',digest),patch.object(r,'committed_operational_revision',return_value='fixture'):
                with patch('revision.pipeline.stage2',side_effect=fail):
                    with self.assertRaisesRegex(RuntimeError,'failed and sealed'):r.run_child(root,root/r.MANIFEST,source,out)
                before=r.files(out);self.assertEqual(r.attempt_state(root,job)['status'],'failed')
                retry=r.reserve_retry(root,'B0_102');self.assertEqual(retry.name,'attempt-002');self.assertEqual(before,r.files(out))
                with patch('revision.pipeline.stage2',side_effect=lambda *a,**kw:reports(kw['output_dir'])):
                    r.run_child(root,root/r.MANIFEST,source,retry)
                self.assertEqual(r.attempt_state(root,job)['status'],'complete')
                self.assertEqual(before,r.files(out))
                (retry/'target_report/metrics.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'Output seal'):r.attempt_state(root,job)
    def test_parent_skips_adopted_and_completed(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m,digest=self.fixture(root)
            states=[{'key':j['selection']['key'],'status':'adopted' if i==0 else 'complete','directory':str(root/(j['adopted']['directory'] if i==0 else r.CAMPAIGN+'/'+j['selection']['key']+'/attempt-001'))} for i,j in enumerate(m['jobs'])]
            # Synthetic already-completed status fixtures isolate dispatch behavior.
            for state in states[1:]:r.create(Path(state['directory'])/'completion.json',{'synthetic':True})
            with patch.object(r,'ORIGINAL_SHA',digest),patch.object(r,'committed_operational_revision',return_value='fixture'),patch.object(r,'preflight',return_value=(m,states)):
                r.coordinate(root,root/r.MANIFEST,execute=lambda *a,**kw:self.fail('Unexpected repeat target job'))
            self.assertTrue((root/r.CAMPAIGN/'campaign_complete.sha256').is_file())
    def test_adopted_job_cannot_run(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m,digest=self.fixture(root)
            with patch.object(r,'ORIGINAL_SHA',digest),patch.object(r,'committed_operational_revision',return_value='fixture'),patch('revision.pipeline._models') as model:
                with self.assertRaisesRegex(ValueError,'adopted job forbidden'):r.run_child(root,root/r.MANIFEST,root/m['jobs'][0]['source_dir'],root/m['jobs'][0]['adopted']['directory'])
                model.assert_not_called()
from collections import Counter
if __name__=='__main__':unittest.main()
