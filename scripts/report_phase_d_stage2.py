"""Explicit isolated Stage-2 recovery; default is target-free preflight only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from revision.stage2_recovery import MANIFEST,load_manifest,guard_paths,access_guard,preflight,coordinate,reserve_retry
from revision.recovery import committed_operational_revision

def main():
    p=argparse.ArgumentParser();p.add_argument('--recovery-manifest',type=Path,default=ROOT/MANIFEST);mode=p.add_mutually_exclusive_group();mode.add_argument('--execute',action='store_true');mode.add_argument('--reserve-retry',metavar='JOB_KEY');a=p.parse_args()
    committed_operational_revision(ROOT)
    if a.reserve_retry:
        if a.recovery_manifest.resolve()!=(ROOT/MANIFEST).resolve():p.error('Unregistered recovery manifest')
        print(reserve_retry(ROOT,a.reserve_retry))
    elif a.execute:coordinate(ROOT,a.recovery_manifest)
    else:
        m=load_manifest(ROOT,a.recovery_manifest);sources,targets=guard_paths(ROOT,m)
        with access_guard(sources,targets):m,states=preflight(ROOT,a.recovery_manifest)
        from collections import Counter
        print(json.dumps({'target_access':False,'counts':dict(Counter(s['status'] for s in states))},indent=2))
if __name__=='__main__':main()
