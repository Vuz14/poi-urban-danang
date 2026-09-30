"""Execute the fixed matrix; all source selection finishes before any target report."""
import argparse,datetime,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True

def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign-id',required=True);a=p.parse_args()
    if not a.campaign_id.replace('_','').replace('-','').isalnum():p.error('Safe unique ID required')
    prereg=ROOT/'research/phase_d_preregistration.yaml'
    spec=json.loads(prereg.read_text()) # JSON is valid YAML 1.2; stdlib parser avoids extra dependency.
    subprocess.run(['git','diff','--exit-code','HEAD','--',str(prereg)],cwd=ROOT,check=True)
    subprocess.run(['git','ls-files','--error-unmatch',str(prereg)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    campaign=ROOT/'results/revision'/a.campaign_id;campaign.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (campaign/'campaign.json').write_text(json.dumps({'preregistration':spec,'commit':commit,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    runs=[]
    def execute(cmd):
        print('COMMAND '+json.dumps(cmd),flush=True)
        with (campaign/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':cmd,'event':'start'})+'\n')
        result=subprocess.run(cmd,cwd=ROOT,env=env)
        with (campaign/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':cmd,'exit_code':result.returncode,'event':'end'})+'\n')
        if result.returncode:raise RuntimeError('Stopped on failed run; no automatic retries or target reports')
    for config in spec['matrix']:
        for seed in spec['training_seeds']:
            rid=a.campaign_id+'_'+config+'_'+str(seed);runs.append(rid)
            execute([sys.executable,'-B','scripts/run_experiment.py','stage1','--config',config,'--seed',str(seed),'--run-id',rid,'--image-dir',spec['paths']['source_images'],'--geometry-dir',spec['paths']['source_geometry']])
    (campaign/'all_source_selected.json').write_text(json.dumps({'runs':runs,'count':len(runs)},indent=2))
    for rid in runs:
        execute([sys.executable,'-B','scripts/run_experiment.py','stage2','--run-dir',str(ROOT/'results/revision'/rid),'--target-csv',spec['paths']['target_csv'],'--image-dir',spec['paths']['target_images'],'--geometry-dir',spec['paths']['target_geometry']])
    execute([sys.executable,'-B','scripts/summarize_phase_d.py','--campaign-dir',str(campaign)])
    print('PHASE D COMPLETE',flush=True)
if __name__=='__main__':main()
