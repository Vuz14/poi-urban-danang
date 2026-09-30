import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from revision.recovery import BASE,PLAN,create,sha,files,inspect,coordinate,coordinator_guard,verify_job,require_selection_manifest

class RecoveryTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'source.csv';source.write_text('synthetic source')
        cfg={'id':'V1','switches':{'version':1}}
        reg={'source_csv':str(source),'source_csv_sha256':sha(source),'training':{'epochs':1},'mapping':'mapping.json','target_mapping':'taxonomy.json'}
        create(root/'configs/revision/registry.json',reg);create(root/'configs/revision/V1.json',cfg)
        create(root/'mapping.json',{});create(root/'taxonomy.json',{})
        create(root/'research/phase_d_preregistration.yaml',{'matrix':['V1'],'training_seeds':[104,105],'paths':{'source_images':'source_images','source_geometry':'source_geometry','target_csv':str(root/'locked.csv'),'target_images':str(root/'locked_images'),'target_geometry':str(root/'locked_geometry')}})
        jobs=[{'key':'V1_104','config':'V1','seed':104,'run_dir':'results/original_104'}, {'key':'V1_105','config':'V1','seed':105,'run_dir':'results/original_105_retry-1','retry_of':'results/original_105'}]
        old=root/'results/original_105';old.mkdir(parents=True);(old/'checkpoint_epoch_005.pt').write_bytes(b'old incomplete weights')
        self.finish(root,jobs[0],reg,cfg,original=True)
        jobs[0]['immutable_artifacts']=files(root/jobs[0]['run_dir'])
        pins={p:sha(root/p) for p in ['configs/revision/registry.json','configs/revision/V1.json','research/phase_d_preregistration.yaml','mapping.json','taxonomy.json']}
        plan={'preregistration_commit':BASE,'scientific_fingerprint':pins,'jobs':jobs,'runtime_dir':'results/recovery','interrupted_runs':[{'run_dir':'results/original_105','immutable_artifacts':files(old)}]}
        create(root/PLAN,plan)
        return plan,reg,cfg
    def finish(self,root,job,reg,cfg,original=False):
        d=root/job['run_dir'];d.mkdir(parents=True,exist_ok=True)
        (d/'checkpoint.pt').write_bytes(b'complete synthetic weights')
        history=[{'epoch':1,'source_val_loss':1.,'train_loss':2.}]
        create(d/'history.json',history)
        create(d/'stage1_metadata.json',{'config':cfg,'seed':job['seed'],'registry':reg,'registry_sha256':sha(root/'configs/revision/registry.json'),'code_revision':BASE})
        create(d/'selection.json',{'stage':'source_only_complete','target_opened':False,'config':cfg,'seed':job['seed'],'registry_sha256':sha(root/'configs/revision/registry.json'),'mapping_sha256':sha(root/reg['mapping']),'target_mapping_sha256':sha(root/reg['target_mapping']),'source_audit':{'csv_sha256':reg['source_csv_sha256']},'checkpoint':'checkpoint.pt','checkpoint_sha256':sha(d/'checkpoint.pt'),'selected':history[0]})
        if not original:create(d/'recovery_provenance.json',{'plan_sha256':sha(root/PLAN),'job_key':job['key'],'operational_commit':BASE,'retry_of':job.get('retry_of'),'initial_epoch':0,'checkpoint_loaded':False})
    def test_completed_skipped_retry_provenance_and_old_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,reg,cfg=self.fixture(root);old=files(root/'results/original_105');completed=files(root/'results/original_104');calls=[]
            def execute(cmd,**kw):
                calls.append(cmd);self.assertEqual(cmd[3],'stage1');self.assertNotIn('stage2',cmd)
                self.finish(root,plan['jobs'][1],reg,cfg);return SimpleNamespace(returncode=0)
            payload=coordinate(root,plan,execute)
            self.assertEqual(len(calls),1);self.assertIn('original_105_retry-1',calls[0])
            self.assertEqual(old,files(root/'results/original_105'));self.assertEqual(completed,files(root/'results/original_104'))
            self.assertEqual(len(payload['selections']),2)
            # Coordinator re-entry skips all completed jobs, without modifying source artifacts.
            coordinate(root,plan,lambda *a,**k:self.fail('Unexpected dispatch'))
    def test_completed_checkpoint_tampering_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root);(root/'results/original_104/checkpoint.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):inspect(root,plan)
    def test_scientific_fingerprint_tampering_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root);(root/'configs/revision/V1.json').write_text('{}')
            with self.assertRaises(ValueError):inspect(root,plan)
    def test_interrupted_retry_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root);d=root/plan['jobs'][1]['run_dir'];d.mkdir();(d/'partial.pt').write_bytes(b'partial')
            before=files(d)
            with self.assertRaises(ValueError):coordinate(root,plan,lambda *a,**k:self.fail('Unexpected training'))
            self.assertEqual(before,files(d))
    def test_target_files_and_aliases_denied(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'alias.csv';p.write_text('synthetic')
            with coordinator_guard([p]):
                with self.assertRaises(PermissionError):p.read_text()
                with self.assertRaises(PermissionError):open(Path(t)/'foody.csv')
    def test_stage2_and_shell_invocation_denied(self):
        with coordinator_guard():
            with self.assertRaises(PermissionError):subprocess.run([sys.executable,'-B','scripts/run_experiment.py','stage2'])
            with self.assertRaises(PermissionError):subprocess.run([sys.executable,'-c','pass'])
    def test_absent_or_incomplete_manifest_blocks_stage2(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root)
            with self.assertRaises(ValueError):require_selection_manifest(root,root/'results/recovery/selection_manifest.json')
    def test_malformed_matrix_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root);plan['jobs'].pop()
            with self.assertRaises(ValueError):inspect(root,plan)
    def test_original_interrupted_changes_fail(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,_,_=self.fixture(root);(root/'results/original_105/new.txt').write_text('not allowed')
            with self.assertRaises(ValueError):inspect(root,plan)
if __name__=='__main__':unittest.main()
