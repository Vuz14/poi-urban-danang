"""Revision runner. Never import the historical training entrypoint."""
import argparse
import contextlib
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from revision.data import check_data_gate,sha256

class Tee:
    def __init__(self,*streams):
        if not streams: raise ValueError('Tee requires a primary stream')
        self.streams=streams
    def __getattr__(self,name):
        # Preserve primary stream capabilities (fileno, encoding, errors, etc.).
        return getattr(object.__getattribute__(self,'streams')[0],name)
    def isatty(self):
        try: return bool(self.streams[0].isatty())
        except (AttributeError,OSError,ValueError,TypeError): return False
    def write(self,text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()
    def detach_logs(self):
        # Cached colorama/atexit references must outlive the log files safely.
        self.streams=self.streams[:1]


@contextlib.contextmanager
def captured_streams(out,err):
    original_stdout,original_stderr=sys.stdout,sys.stderr
    stdout,stderr=Tee(original_stdout,out),Tee(original_stderr,err)
    sys.stdout,sys.stderr=stdout,stderr
    try:
        yield stdout,stderr
    finally:
        # Restore before the caller closes logs, even if a library replaced streams.
        sys.stdout,sys.stderr=original_stdout,original_stderr
        stdout.detach_logs();stderr.detach_logs()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['data-gate','stage1','stage2'])
    p.add_argument('--config',choices=['B0','B1','V1','V2','V3','V4','V4-G0','V4-D0','V4-H0','V4-F0','V4-M0'],default='V4')
    p.add_argument('--seed',type=int,choices=range(101,106),default=101)
    p.add_argument('--run-id'); p.add_argument('--run-dir',type=Path)
    p.add_argument('--image-dir',type=Path); p.add_argument('--geometry-dir',type=Path); p.add_argument('--target-csv',type=Path)
    p.add_argument('--recovery-plan',type=Path)
    p.add_argument('--selection-manifest',type=Path)
    args=p.parse_args()
    if args.stage=='stage2':
        if not args.selection_manifest or not args.run_dir:p.error('Stage 2 requires an immutable all-source selection manifest')
        from revision.recovery import require_selection_manifest
        require_selection_manifest(ROOT,args.selection_manifest,args.run_dir)
    failures=check_data_gate(ROOT)
    if args.stage=='data-gate':
        print(json.dumps({'status':'BLOCKED' if failures else 'CONDITIONAL_PASS','failures':failures},indent=2,ensure_ascii=True)); return 2 if failures else 0
    if failures: p.error('DATA GATE BLOCKED; no experiment started. Run data-gate for details.')
    if not args.image_dir or not args.geometry_dir: p.error('Explicit image and geometry directories required')
    registry=json.loads((ROOT/'configs/revision/registry.json').read_text())
    revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--','revision','scripts/run_experiment.py','configs/revision',registry['mapping'],registry['target_mapping'],'research/revision/data_gate.json','research/revision/phase_b1/clip_preprocessor_config.json','research/revision/phase_b3','research/phase_d_preregistration.yaml','research/revision/recovery','scripts/recover_phase_d_stage1.py','scripts/report_phase_d_stage2.py'],text=True)
    if status.strip(): p.error('Commit reviewed revision code, registry and data gate before experiments')
    overlay=json.loads((ROOT/'research/revision/overlay_provenance.json').read_text())
    for entry in overlay['overlay_files']:
        if sha256(ROOT/entry['path'])!=entry['result_sha256']: p.error('Frozen compatibility source changed: '+entry['path'])
    from revision.pipeline import stage1,stage2
    if args.stage=='stage1':
        if args.target_csv is not None: p.error('Stage 1 cannot accept a target CSV')
        if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id): p.error('Require a safe unique --run-id')
        run=ROOT/'results/revision'/args.run_id
        recovery_job=None
        if args.recovery_plan:
            from revision.recovery import PLAN,read,verify_protocol,committed_operational_revision,effective_plan
            if args.recovery_plan.resolve()!=(ROOT/PLAN).resolve():p.error('Unregistered recovery plan')
            plan=effective_plan(ROOT,read(ROOT/PLAN));verify_protocol(ROOT,plan);committed_operational_revision(ROOT)
            recovery_job=next((x for x in plan['jobs'] if (ROOT/x['run_dir']).resolve()==run.resolve()),None)
            if not recovery_job or recovery_job.get('immutable_artifacts') or recovery_job['config']!=args.config or recovery_job['seed']!=args.seed:p.error('Recovery job fingerprint mismatch')
            spec=read(ROOT/'research/phase_d_preregistration.yaml')
            if args.image_dir.resolve()!=Path(spec['paths']['source_images']).resolve() or args.geometry_dir.resolve()!=Path(spec['paths']['source_geometry']).resolve():p.error('Registered source asset paths required')
            if run.exists() and any(run.iterdir()):p.error('Existing attempt is not pristine; never overwrite or warm-resume')
            run.mkdir(parents=True,exist_ok=True)
        else:run.mkdir(parents=True,exist_ok=False)
        config=json.loads((ROOT/f'configs/revision/{args.config}.json').read_text())
    else:
        if not args.run_dir or not args.target_csv: p.error('Stage 2 requires --run-dir and --target-csv')
        run=args.run_dir.resolve()
        if not run.is_relative_to((ROOT/'results/revision').resolve()): p.error('Run directory must stay inside isolated revision outputs')
        config=None
        source_metadata=json.loads((run/'stage1_metadata.json').read_text())
        # Operational recovery permits mixed commits only after immutable scientific fingerprint validation above.
    metadata={'command':sys.argv,'code_revision':revision,'config':config,'registry':registry,'seed':args.seed if args.stage=='stage1' else None,'python':sys.version,'platform':platform.platform(),'packages':{name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','numpy','pandas','scikit-learn','Pillow')},'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'registry_sha256':sha256(ROOT/'configs/revision/registry.json')}
    if args.stage=='stage1' and args.recovery_plan:
        with (run/'recovery_provenance.json').open('x',encoding='utf-8') as f:
            json.dump({'job_key':recovery_job['key'],'retry_of':recovery_job.get('retry_of'),'plan_sha256':sha256(ROOT/PLAN),'attempt_extension_sha256':plan.get('_attempt_extension_sha256'),'implementation_deviation_sha256':plan.get('_implementation_deviation_sha256'),'operational_commit':revision,'preregistration_commit':plan['preregistration_commit'],'initial_epoch':0,'checkpoint_loaded':False,'reason':recovery_job.get('retry_reason','technical rerun after interruption' if recovery_job.get('retry_of') else 'pending source job')},f,indent=2)
    with (run/(args.stage+'_metadata.json')).open('x',encoding='utf-8') as f: json.dump(metadata,f,indent=2)
    with (run/(args.stage+'_stdout.log')).open('x',encoding='utf-8') as out,(run/(args.stage+'_stderr.log')).open('x',encoding='utf-8') as err:
        with captured_streams(out,err):
            try:
                if args.stage=='stage1': stage1(ROOT,config,registry,args.seed,run,args.image_dir,args.geometry_dir)
                else: stage2(ROOT,registry,run,args.target_csv,args.image_dir,args.geometry_dir)
            except BaseException:
                import traceback
                traceback.print_exc(); raise
    return 0

if __name__=='__main__': raise SystemExit(main())
