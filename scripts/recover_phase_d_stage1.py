"""Explicit Stage-1-only entrypoint. No automatic target reporting."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from revision.recovery import PLAN,read,inspect,coordinate,committed_operational_revision,coordinator_guard

def main():
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args()
    plan=read(ROOT/PLAN)
    if a.execute:
        committed_operational_revision(ROOT);coordinate(ROOT,plan)
    else:
        spec=read(ROOT/'research/phase_d_preregistration.yaml')
        with coordinator_guard([spec['paths']['target_csv'],spec['paths']['target_images'],spec['paths']['target_geometry']]):print(json.dumps(inspect(ROOT,plan),indent=2))
if __name__=='__main__':main()
