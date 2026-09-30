"""Operational recovery only: immutable attempts, source-only dispatch, sealed selection."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

BASE='a77dee9ec70615b9e7d5edd6afac35f95ead78d5'
PLAN='research/revision/recovery/campaign_status.json'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def create(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def confined(root,rel):
    p=(Path(root)/rel).resolve()
    if not p.is_relative_to(Path(root).resolve()):raise ValueError('Path escapes revision')
    return p

def files(directory):return {p.relative_to(directory).as_posix():sha(p) for p in sorted(Path(directory).rglob('*')) if p.is_file()}
def verify_files(root,hashes):
    for rel,digest in hashes.items():
        p=confined(root,rel)
        if not p.is_file() or sha(p)!=digest:raise ValueError('Fingerprint mismatch: '+str(p))

def verify_protocol(root,plan):
    if plan['preregistration_commit']!=BASE:raise ValueError('Unexpected registration')
    verify_files(root,plan['scientific_fingerprint'])
    reg=read(Path(root)/'configs/revision/registry.json')
    if sha(reg['source_csv'])!=reg['source_csv_sha256']:raise ValueError('Source input changed')
    for path,digest in plan.get('source_asset_hashes',{}).items():
        if 'foody' in path.casefold() or sha(path)!=digest:raise ValueError('Source asset fingerprint mismatch')
    return reg

def verify_job(root,job,plan):
    d=confined(root,job['run_dir'])
    if job.get('immutable_artifacts'):verify_files(d,job['immutable_artifacts'])
    if not (d/'selection.json').is_file():return None
    rec=read(d/'selection.json');meta=read(d/'stage1_metadata.json')
    cfg=read(Path(root)/'configs/revision'/ (job['config']+'.json'))
    reg=read(Path(root)/'configs/revision/registry.json')
    if rec['stage']!='source_only_complete' or rec['target_opened'] is not False:raise ValueError('Invalid completion receipt')
    if any(x['seed']!=job['seed'] or x['config']!=cfg for x in (rec,meta)):raise ValueError('Config/seed mismatch')
    if meta['registry']!=reg:raise ValueError('Registry snapshot mismatch')
    for key,rel in [('registry_sha256','configs/revision/registry.json'),('mapping_sha256',reg['mapping']),('target_mapping_sha256',reg['target_mapping'])]:
        if rec[key]!=sha(Path(root)/rel):raise ValueError('Receipt protocol hash mismatch')
    if meta['registry_sha256']!=rec['registry_sha256'] or rec['source_audit']['csv_sha256']!=reg['source_csv_sha256']:raise ValueError('Input fingerprint mismatch')
    if job.get('immutable_artifacts') and meta['code_revision']!=BASE:raise ValueError('Original run revision mismatch')
    if not job.get('immutable_artifacts'):
        provenance=read(d/'recovery_provenance.json')
        if provenance['plan_sha256']!=sha(Path(root)/PLAN) or provenance['job_key']!=job['key']:raise ValueError('Missing recovery provenance')
        if provenance['operational_commit']!=meta['code_revision']:raise ValueError('Operational revision mismatch')
        if provenance.get('retry_of')!=job.get('retry_of') or provenance.get('initial_epoch')!=0 or provenance.get('checkpoint_loaded') is not False:raise ValueError('Not a pristine technical rerun')
    cp=confined(d,rec['checkpoint'])
    if cp.parent!=d or sha(cp)!=rec['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
    if 'baseline' not in cfg['switches']:
        history=read(d/'history.json')
        if [x['epoch'] for x in history]!=list(range(1,reg['training']['epochs']+1)) or not all(math.isfinite(x['source_val_loss']) for x in history):raise ValueError('Incomplete validation history')
        if rec['selected']!=min(history,key=lambda x:(x['source_val_loss'],x['epoch'])):raise ValueError('Source selection mismatch')
    return {'key':job['key'],'run_dir':job['run_dir'],'receipt_sha256':sha(d/'selection.json'),'checkpoint':rec['checkpoint'],'checkpoint_sha256':rec['checkpoint_sha256'],'metadata_sha256':sha(d/'stage1_metadata.json'),'config_sha256':sha(Path(root)/'configs/revision'/(job['config']+'.json')),'source_revision':meta['code_revision']}

def inspect(root,plan):
    verify_protocol(root,plan)
    for old in plan['interrupted_runs']:
        d=confined(root,old['run_dir']);verify_files(d,old['immutable_artifacts'])
        if files(d)!=old['immutable_artifacts']:raise ValueError('Interrupted attempt changed')
    spec=read(Path(root)/'research/phase_d_preregistration.yaml')
    expected={(c,s) for c in spec['matrix'] for s in spec['training_seeds']}
    if len(plan['jobs'])!=len(expected) or {(j['config'],j['seed']) for j in plan['jobs']}!=expected:raise ValueError('Incomplete/duplicate job matrix')
    if len({j['run_dir'] for j in plan['jobs']})!=len(expected):raise ValueError('Repeated attempt directory')
    states=[]
    for job in plan['jobs']:
        value=verify_job(root,job,plan);d=confined(root,job['run_dir'])
        seal=confined(root,plan['runtime_dir'])/'completed'/(job['key']+'.json')
        if value:
            if seal.exists():verify_files(d,read(seal)['artifacts'])
            states.append(dict(job_key=job['key'],status='complete',selection=value))
        elif d.exists() and any(d.iterdir()):
            states.append(dict(job_key=job['key'],status='interrupted_requires_new_attempt'))
        else:states.append(dict(job_key=job['key'],status='retry_planned' if job.get('retry_of') else 'pending'))
    return states

@contextlib.contextmanager
def coordinator_guard(target_paths=()):
    # Process-level accidental-access guard, not an adversarial OS security boundary.
    active=[True];blocked=[str(Path(x).resolve()).casefold() for x in target_paths]
    def audit(event,args):
        if not active[0]:return
        if event=='subprocess.Popen':
            cmd=args[1]
            if not isinstance(cmd,(list,tuple)) or len(cmd)<4 or str(cmd[0])!=sys.executable or list(cmd[1:4])!=['-B','scripts/run_experiment.py','stage1']:raise PermissionError('Coordinator can spawn only the Stage-1 runner')
            if any('foody' in str(x).casefold() or str(x) in ('stage2','--target-csv') for x in cmd):raise PermissionError('Target invocation denied')
        elif event in ('os.system','os.fork','os.posix_spawn'):raise PermissionError('Unapproved process launch')
        elif event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=str(Path(os.fsdecode(args[0])).resolve()).casefold()
            if 'foody' in path or any(path==p or path.startswith(p+os.sep) for p in blocked):raise PermissionError('Coordinator target access denied')
    sys.addaudithook(audit)
    try:yield
    finally:active[0]=False

@contextlib.contextmanager
def campaign_lock(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'coordinator.lock').open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

def command(job,spec):
    return [sys.executable,'-B','scripts/run_experiment.py','stage1','--config',job['config'],'--seed',str(job['seed']),'--run-id',Path(job['run_dir']).name,'--image-dir',spec['paths']['source_images'],'--geometry-dir',spec['paths']['source_geometry'],'--recovery-plan',PLAN]

def coordinate(root,plan,execute=subprocess.run):
    runtime=confined(root,plan['runtime_dir']);spec=read(Path(root)/'research/phase_d_preregistration.yaml')
    with campaign_lock(runtime),coordinator_guard([spec['paths']['target_csv'],spec['paths']['target_images'],spec['paths']['target_geometry']]):
        states=inspect(root,plan)
        create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'jobs':states})
        if any(x['status']=='interrupted_requires_new_attempt' for x in states):raise ValueError('An interrupted retry/pending attempt needs a new explicit recovery plan; no overwrite')
        for job,state in zip(plan['jobs'],states):
            if state['status']!='complete':
                result=execute(command(job,spec),cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
                if result.returncode:
                    create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'jobs':inspect(root,plan),'stopped_job':job['key'],'exit_code':result.returncode})
                    raise RuntimeError('Stage 1 failed; original attempt preserved')
            selection=verify_job(root,job,plan)
            if selection is None:raise ValueError('Process returned without valid selection')
            seal=runtime/'completed'/(job['key']+'.json')
            if not seal.exists():create(seal,{'selection':selection,'artifacts':files(confined(root,job['run_dir']))})
        states=inspect(root,plan)
        payload={'preregistration_commit':BASE,'plan_sha256':sha(Path(root)/PLAN),'scientific_fingerprint':plan['scientific_fingerprint'],'selections':[x['selection'] for x in states]}
        manifest=runtime/'selection_manifest.json'
        if manifest.exists():
            if read(manifest)!=payload:raise ValueError('Selection manifest changed')
        else:create(manifest,payload)
        seal=manifest.with_suffix('.sha256')
        if seal.exists():
            if seal.read_text().strip()!=sha(manifest):raise ValueError('Selection seal changed')
        else:
            with seal.open('x') as f:f.write(sha(manifest)+'\n')
        create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'status':'all_source_selections_complete','jobs':states,'manifest_sha256':sha(manifest)})
        return payload

def require_selection_manifest(root,manifest,run_dir=None):
    plan=read(Path(root)/PLAN);expected=confined(root,plan['runtime_dir'])/'selection_manifest.json'
    if Path(manifest).resolve()!=expected:raise ValueError('Unregistered selection manifest')
    if not expected.is_file() or expected.with_suffix('.sha256').read_text().strip()!=sha(expected):raise ValueError('Missing/invalid immutable selection manifest')
    states=inspect(root,plan)
    if len(states)!=55 or any(x['status']!='complete' for x in states):raise ValueError('All 55 source selections required')
    value=read(expected)
    if value['plan_sha256']!=sha(Path(root)/PLAN) or value['scientific_fingerprint']!=plan['scientific_fingerprint'] or value['selections']!=[x['selection'] for x in states]:raise ValueError('Selection fingerprint mismatch')
    if run_dir is not None and str(Path(run_dir).resolve()) not in {str(confined(root,x['run_dir'])) for x in value['selections']}:raise ValueError('Run not selected')
    return value

def committed_operational_revision(root):
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=root,check=True)
    changes=subprocess.check_output(['git','status','--porcelain','--','revision','scripts','configs/revision','research/revision/recovery','research/phase_d_preregistration.yaml'],cwd=root,text=True)
    if changes.strip():raise ValueError('Commit operational patch before execution')
    return head
