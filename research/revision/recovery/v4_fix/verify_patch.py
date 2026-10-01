import sys,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from revision.recovery import *
from collections import Counter
from revision.guards import source_only
out=Path(__file__).parent
cmd=[sys.executable,'-B','-m','unittest','discover','-s','tests/revision','-p','test*.py','-v']
start=time.monotonic()
with (out/'tests_stdout.log').open('x',encoding='utf-8') as stdout,(out/'tests_stderr.log').open('x',encoding='utf-8') as stderr:
 result=subprocess.run(cmd,cwd=ROOT,stdout=stdout,stderr=stderr,text=True)
create(out/'tests.json',{'command':cmd,'returncode':result.returncode,'elapsed_seconds':time.monotonic()-start})
print('tests exit',result.returncode,flush=True)
if result.returncode:raise SystemExit(result.returncode)
spec=read(ROOT/'research/phase_d_preregistration.yaml')
with source_only([spec['paths'][x] for x in ('target_csv','target_images','target_geometry')]):
 plan=read(ROOT/PLAN);states=inspect(ROOT,plan)
 baseline=read(out/'baseline.json')
 assert sha(ROOT/PLAN)==baseline['plan_sha256']
 assert files(ROOT/plan['runtime_dir'])==baseline['runtime_hashes']
 for entry in read(out/'preserved_artifacts.json'):assert files(ROOT/entry['run_dir'])==entry['artifacts']
 overlay=read(ROOT/'research/revision/overlay_provenance.json')
 for entry in overlay['overlay_files']:assert sha(ROOT/entry['path'])==entry['result_sha256']
 counts=dict(Counter(s['status'] for s in states));assert counts=={'complete':25,'retry_planned':1,'pending':29},counts
 before=read(out/'before.json');after=read(out/'after.json')
 assert before['result']=='backward_failed' and 'CUDABoolType [24]' in before['error']
 assert after['result']=='backward_passed' and after['finite_gradients']
 for key in ('source_ids','source_asset_hashes','processor','image_processor','transformers'):assert before[key]==after[key]
 create(out/'campaign_status.json',{'counts':counts,'jobs':states,'preserved_artifacts_unchanged':True,'runtime_artifacts_unchanged':True,'frozen_overlay_unchanged':True,'base_plan_unchanged':True,'target_access':False,'training_executed':False,'diagnostic_optimizer_steps':0,'deviation_sha256':sha(ROOT/V4_DEVIATION),'retry_directory_policy':'create exclusively on next authorized launch; no existing attempt overwritten'})
 print(counts,flush=True)
