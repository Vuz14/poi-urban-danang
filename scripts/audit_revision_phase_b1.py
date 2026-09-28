"""Run authorized metadata-only audit in a new isolated directory."""
import argparse
import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True

def prevent_models(event,args):
    if event=='import' and args and str(args[0]).startswith(('torch','transformers','revision.pipeline','revision.encoder','revision.metrics','src.encoder','src.models')):
        raise PermissionError('Phase B.1 metadata audit cannot import model/retrieval modules')
sys.addaudithook(prevent_models)
from revision.audit_b1 import run_audit,sha,dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    if not args.run_id.replace('_','').replace('-','').isalnum():p.error('Safe unique run ID required')
    out=ROOT/'research/revision/phase_b1'/args.run_id
    started=time.perf_counter();summary=run_audit(Path('D:/poi_urban'),out)
    dump(out/'run_manifest.json',{'command':sys.argv,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-started,'code_revision':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'code_hashes':{str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'scripts/audit_revision_phase_b1.py',*ROOT.joinpath('revision').glob('*.py')]},'environment':{'python':sys.version,'platform':platform.platform(),'Pillow':importlib.metadata.version('Pillow'),'numpy':importlib.metadata.version('numpy')},'output_hashes':{f.name:sha(f) for f in out.iterdir() if f.is_file()},'interpretation':'Authorized metadata audit only; no model or retrieval imports; human evidence remains pending.'})
    print('Audit directory:',out)
    print(json.dumps({k:{'images':v['images']['counts'],'text':v['text']['counts'],'duplicates':v['identity']['duplicate_native_id_groups'],'split':v['identity'].get('split_isolation',{}).get('duplicate_group_overlap')} for k,v in summary.items()}))
    return 0
if __name__=='__main__':raise SystemExit(main())
