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
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['data-gate','stage1','stage2'])
    p.add_argument('--config',choices=['B0','B1','V1','V2','V3','V4','V4-G0','V4-D0','V4-H0','V4-F0','V4-M0'],default='V4')
    p.add_argument('--seed',type=int,choices=range(101,106),default=101)
    p.add_argument('--run-id'); p.add_argument('--run-dir',type=Path)
    p.add_argument('--image-dir',type=Path); p.add_argument('--geometry-dir',type=Path); p.add_argument('--target-csv',type=Path)
    args=p.parse_args()
    failures=check_data_gate(ROOT)
    if args.stage=='data-gate':
        print(json.dumps({'status':'BLOCKED' if failures else 'CONDITIONAL_PASS','failures':failures},indent=2,ensure_ascii=True)); return 2 if failures else 0
    if failures: p.error('DATA GATE BLOCKED; no experiment started. Run data-gate for details.')
    if not args.image_dir or not args.geometry_dir: p.error('Explicit image and geometry directories required')
    registry=json.loads((ROOT/'configs/revision/registry.json').read_text())
    revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--','revision','scripts/run_experiment.py','configs/revision',registry['mapping'],registry['target_mapping'],'research/revision/data_gate.json','research/revision/phase_b1/clip_preprocessor_config.json','research/revision/phase_b3','research/phase_d_preregistration.yaml'],text=True)
    if status.strip(): p.error('Commit reviewed revision code, registry and data gate before experiments')
    overlay=json.loads((ROOT/'research/revision/overlay_provenance.json').read_text())
    for entry in overlay['overlay_files']:
        if sha256(ROOT/entry['path'])!=entry['result_sha256']: p.error('Frozen compatibility source changed: '+entry['path'])
    from revision.pipeline import stage1,stage2
    if args.stage=='stage1':
        if args.target_csv is not None: p.error('Stage 1 cannot accept a target CSV')
        if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id): p.error('Require a safe unique --run-id')
        run=ROOT/'results/revision'/args.run_id; run.mkdir(parents=True,exist_ok=False)
        config=json.loads((ROOT/f'configs/revision/{args.config}.json').read_text())
    else:
        if not args.run_dir or not args.target_csv: p.error('Stage 2 requires --run-dir and --target-csv')
        run=args.run_dir.resolve()
        if not run.is_relative_to((ROOT/'results/revision').resolve()): p.error('Run directory must stay inside isolated revision outputs')
        config=None
        source_metadata=json.loads((run/'stage1_metadata.json').read_text())
        if source_metadata['code_revision']!=revision:p.error('Code revision changed after source selection')
    metadata={'command':sys.argv,'code_revision':revision,'config':config,'registry':registry,'seed':args.seed if args.stage=='stage1' else None,'python':sys.version,'platform':platform.platform(),'packages':{name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','numpy','pandas','scikit-learn','Pillow')},'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'registry_sha256':sha256(ROOT/'configs/revision/registry.json')}
    with (run/(args.stage+'_metadata.json')).open('x',encoding='utf-8') as f: json.dump(metadata,f,indent=2)
    with (run/(args.stage+'_stdout.log')).open('x',encoding='utf-8') as out,(run/(args.stage+'_stderr.log')).open('x',encoding='utf-8') as err:
        with contextlib.redirect_stdout(Tee(sys.stdout,out)),contextlib.redirect_stderr(Tee(sys.stderr,err)):
            try:
                if args.stage=='stage1': stage1(ROOT,config,registry,args.seed,run,args.image_dir,args.geometry_dir)
                else: stage2(ROOT,registry,run,args.target_csv,args.image_dir,args.geometry_dir)
            except BaseException:
                import traceback
                traceback.print_exc(); raise
    return 0

if __name__=='__main__': raise SystemExit(main())
