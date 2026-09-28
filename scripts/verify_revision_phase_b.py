"""Synthetic-only verification with unique output, code hashes and captured logs."""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True

def main():
    out=ROOT/'research/revision/verification'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    files=sorted([*ROOT.joinpath('revision').glob('*.py'),*ROOT.joinpath('tests/revision').glob('*.py'),ROOT/'scripts/run_experiment.py',ROOT/'scripts/verify_revision_phase_b.py',*ROOT.joinpath('configs/revision').glob('*.json')])
    hashes={str(f.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f in files:
        if f.suffix=='.py': compile(f.read_text(encoding='utf-8'),str(f),'exec')
        else: json.loads(f.read_text(encoding='utf-8'))
    command=[sys.executable,'-B','-m','unittest','discover','-s','tests/revision','-p','test_phase_b*.py','-v']
    start=time.perf_counter()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONIOENCODING='utf-8')
    result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
    (out/'stdout.log').write_text(result.stdout,encoding='utf-8');(out/'stderr.log').write_text(result.stderr,encoding='utf-8')
    record={'command':command,'cwd':str(ROOT),'code_revision':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'code_hashes':hashes,'config_snapshot':json.loads((ROOT/'configs/revision/registry.json').read_text()),'environment':{'python':sys.version,'platform':platform.platform(),'packages':{name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','numpy','pandas','scikit-learn','Pillow')},'offline':True},'seed':'synthetic fixtures; fixed bootstrap/validation seeds in test code','elapsed_seconds':time.perf_counter()-start,'returncode':result.returncode,'syntax_compile':'PASS','interpretation':'Synthetic regression only. No training, target dataset access, pretrained-model download, target evaluation or performance claim.'}
    (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(result.stdout);print(result.stderr);print('Verification directory:',out)
    return result.returncode

if __name__=='__main__': raise SystemExit(main())
