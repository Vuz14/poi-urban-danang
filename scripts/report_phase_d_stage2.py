"""Separate explicit target-report command; requires sealed complete source selections."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from revision.recovery import require_selection_manifest,committed_operational_revision,read

def main():
    p=argparse.ArgumentParser();p.add_argument('--selection-manifest',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    committed_operational_revision(ROOT)
    value=require_selection_manifest(ROOT,a.selection_manifest)
    if not a.execute:print('All source selections verified; no target access');return
    spec=read(ROOT/'research/phase_d_preregistration.yaml')
    for entry in value['selections']:
        run=ROOT/entry['run_dir']
        if (run/'target_report_started.json').exists():raise RuntimeError('Existing target attempt; no automatic repeated report')
        subprocess.run([sys.executable,'-B','scripts/run_experiment.py','stage2','--selection-manifest',str(a.selection_manifest.resolve()),'--run-dir',str(run),'--target-csv',spec['paths']['target_csv'],'--image-dir',spec['paths']['target_images'],'--geometry-dir',spec['paths']['target_geometry']],cwd=ROOT,check=True)
if __name__=='__main__':main()
