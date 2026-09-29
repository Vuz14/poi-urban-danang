"""Metadata only; no model, retrieval, training or image processing imports."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True

def guard(event,args):
    if event=='import' and args and str(args[0]).startswith(('torch','transformers','revision.pipeline','revision.encoder','revision.metrics','src.models','src.encoder')):
        raise PermissionError('Phase B.2 is metadata-only')
sys.addaudithook(guard)
from revision.audit_b2 import run,sha,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
    if not a.run_id.replace('_','').replace('-','').isalnum():p.error('Safe unique run ID required')
    out=ROOT/'research/revision/phase_b2'/a.run_id;t=time.perf_counter()
    summary,_=run(Path('D:/poi_urban'),ROOT,out)
    write_json(out/'run_manifest.json',{'command':[sys.executable,*sys.argv],'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-t,'python':sys.version,'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'code_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'revision/audit_b2.py',ROOT/'revision/identity.py',ROOT/'revision/grouping.py',ROOT/'revision/text_policy.py']},'output_hashes':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'scope':'Source coordinates and source/target text metadata only. No model imports.'})
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
