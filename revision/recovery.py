"""Operational recovery only: immutable attempts, source-only dispatch, sealed selection."""
import contextlib
import hashlib
import json
import math
import os
import re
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

def _tee_plan(root,plan):
    """Apply the explicitly approved V2 logging-failure retry without rewriting base plan."""
    extension=Path(root)/'research/revision/recovery/tee_fix/attempt_extension.json'
    if not extension.is_file():return plan
    if plan.get('_attempt_extension_sha256'):
        if plan['_attempt_extension_sha256']!=sha(extension):raise ValueError('Attempt extension changed')
        return plan
    import copy
    extra=read(extension)
    if extra['base_plan_sha256']!=sha(Path(root)/PLAN):raise ValueError('Base recovery plan changed')
    result=copy.deepcopy(plan)
    for entry in extra['preserved_runs']:
        verify_files(confined(root,entry['run_dir']),entry['artifacts'])
    retry=extra['retry'];matches=[j for j in result['jobs'] if j['key']==retry['job_key']]
    if len(matches)!=1 or matches[0]['run_dir']!=retry['retry_of'] or matches[0].get('immutable_artifacts'):raise ValueError('Invalid approved retry')
    failed=next(x for x in extra['preserved_runs'] if x['run_dir']==retry['retry_of'])
    result['interrupted_runs'].append({'run_dir':failed['run_dir'],'immutable_artifacts':failed['artifacts'],'status':'pre_training_logging_compatibility_failure'})
    matches[0].update(run_dir=retry['run_dir'],retry_of=retry['retry_of'],initial_epoch=0,load_old_checkpoint=False,status='retry_planned',attempt_extension_required=True,retry_reason='technical rerun after pre-training logging-compatibility failure')
    result['_attempt_extension_sha256']=sha(extension)
    return result


V4_DEVIATION='research/revision/recovery/v4_fix/implementation_deviation.json'
V4_ENCODER_OLD='93da868e49cd23c563a4cae3c8d8b3520c1d0cc2514546d38befdeb0c3fc508f'
V4_ENCODER_NEW='69c242cc224a93913de966412d4ad75fa407bdde351348aacd7adb93c662f405'

def effective_plan(root,plan):
    """Exact, recorded implementation deviation; never a general fingerprint waiver."""
    import copy
    plan=_tee_plan(root,plan)
    path=Path(root)/V4_DEVIATION
    if not path.is_file():return plan
    extra=read(path);digest=sha(path)
    if plan.get('_implementation_deviation_sha256'):
        if plan['_implementation_deviation_sha256']!=digest:raise ValueError('Implementation deviation changed')
        return plan
    expected={'revision/encoder.py':{'before':V4_ENCODER_OLD,'after':V4_ENCODER_NEW}}
    if extra['fingerprint_changes']!=expected or extra['base_plan_sha256']!=sha(Path(root)/PLAN):raise ValueError('Unapproved scientific fingerprint transition')
    result=copy.deepcopy(plan)
    for rel,change in expected.items():
        if result['scientific_fingerprint'].get(rel)!=change['before'] or sha(Path(root)/rel)!=change['after']:raise ValueError('Implementation fingerprint mismatch')
        result['scientific_fingerprint'][rel]=change['after']
    preserved=read(Path(root)/extra['preserved_manifest'])
    if sha(Path(root)/extra['preserved_manifest'])!=extra['preserved_manifest_sha256']:raise ValueError('Preservation manifest changed')
    completed=set()
    for entry in preserved:
        directory=confined(root,entry['run_dir'])
        if files(directory)!=entry['artifacts']:raise ValueError('Pre-fix artifact tree changed')
        if entry['status']=='complete':completed.add(entry['run_dir'])
    retry=extra['retry']
    if retry!={'job_key':'V4_101','retry_of':'results/revision/phase_d_20260930_v1_V4_101','run_dir':'results/revision/phase_d_20260930_v1_V4_101_retry-1','initial_epoch':0,'checkpoint_loaded':False}:raise ValueError('Unapproved V4 retry')
    job=next(j for j in result['jobs'] if j['key']==retry['job_key'])
    if job['run_dir']!=retry['retry_of']:raise ValueError('V4 attempt changed')
    failed=next(e for e in preserved if e['run_dir']==retry['retry_of'])
    if failed['status']!='interrupted_requires_new_attempt':raise ValueError('Not a failed V4 attempt')
    result['interrupted_runs'].append({'run_dir':failed['run_dir'],'immutable_artifacts':failed['artifacts'],'status':'implementation_bug_before_epoch_1'})
    job.update(run_dir=retry['run_dir'],retry_of=retry['retry_of'],initial_epoch=0,load_old_checkpoint=False,status='retry_planned',retry_reason='preregistered implementation-bug deviation: Boolean-mask storage; epoch0 technical rerun')
    for j in result['jobs']:
        if j['run_dir'] not in completed:j['implementation_deviation_required']=True
    result['_implementation_deviation_sha256']=digest
    return result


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
        if job.get('attempt_extension_required') and provenance.get('attempt_extension_sha256')!=plan.get('_attempt_extension_sha256'):raise ValueError('Retry extension provenance mismatch')
        if job.get('implementation_deviation_required') and provenance.get('implementation_deviation_sha256')!=plan.get('_implementation_deviation_sha256'):raise ValueError('Implementation deviation provenance mismatch')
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
    plan=effective_plan(root,plan)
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
        else:
            status='retry_planned' if job.get('retry_of') else 'pending'
            report=Path(root)/'research/revision/recovery/windows_launch_fix/observation.json'
            if report.is_file():
                blocked=read(report)
                if blocked.get('run_dir')==job['run_dir'] and blocked.get('classification')=='pre_spawn_blocked':status='pre_spawn_blocked'
            states.append(dict(job_key=job['key'],status=status))
    return states

def windows_argv(command_line):
    """Decode the Windows audit command line without invoking a shell/process."""
    if os.name!='nt':raise PermissionError('String process arguments require Windows parsing')
    import ctypes
    from ctypes import wintypes
    shell32=ctypes.WinDLL('shell32',use_last_error=True)
    kernel32=ctypes.WinDLL('kernel32',use_last_error=True)
    parse=shell32.CommandLineToArgvW
    parse.argtypes=[wintypes.LPCWSTR,ctypes.POINTER(ctypes.c_int)]
    parse.restype=ctypes.POINTER(wintypes.LPWSTR)
    kernel32.LocalFree.argtypes=[wintypes.HLOCAL];kernel32.LocalFree.restype=wintypes.HLOCAL
    count=ctypes.c_int();ptr=parse(command_line,ctypes.byref(count))
    if not ptr:raise PermissionError('Invalid Windows command line')
    try:return [ptr[i] for i in range(count.value)]
    finally:kernel32.LocalFree(ctypes.cast(ptr,wintypes.HLOCAL))


def validate_stage1_spawn(executable,args,cwd,root=None):
    """Validate process identity and typed flags, not a literal serialized string."""
    root=Path(root or Path(__file__).resolve().parents[1]).resolve()
    base=Path(cwd or Path.cwd()).resolve()
    def resolved(value):
        p=Path(os.fsdecode(value))
        return os.path.normcase(str((p if p.is_absolute() else base/p).resolve()))
    expected_exe=resolved(sys.executable)
    if executable is not None and resolved(executable)!=expected_exe:raise PermissionError('Only current Python executable is permitted; no shell')
    if isinstance(args,str):argv=windows_argv(args)
    elif isinstance(args,(list,tuple)):argv=[os.fsdecode(x) for x in args]
    else:raise PermissionError('Unsupported process argument representation')
    if any(not isinstance(x,str) or '\x00' in x for x in argv):raise PermissionError('Invalid process arguments')
    if len(argv)<4 or resolved(argv[0])!=expected_exe or argv[1]!='-B':raise PermissionError('Require current Python and -B')
    if resolved(argv[2])!=resolved(root/'scripts/run_experiment.py') or argv[3]!='stage1':raise PermissionError('Only registered Stage-1 runner is permitted')
    if any('foody' in x.casefold() or x.casefold()=='stage2' or x.casefold().startswith('--target') or any(c in x for c in ('&','|',';','\r','\n','`')) for x in argv):raise PermissionError('Target or shell arguments denied')
    allowed={'--config','--seed','--run-id','--image-dir','--geometry-dir','--recovery-plan'}
    tail=argv[4:];options={}
    if len(tail)!=2*len(allowed):raise PermissionError('Require exactly the registered Stage-1 flags')
    for flag,value in zip(tail[::2],tail[1::2]):
        if flag not in allowed or flag in options or value.startswith('-'):raise PermissionError('Unknown, duplicate or missing flag')
        options[flag]=value
    if set(options)!=allowed:raise PermissionError('Missing Stage-1 flag')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',options['--run-id']):raise PermissionError('Unsafe run ID')
    if resolved(options['--recovery-plan'])!=resolved(root/PLAN):raise PermissionError('Unregistered recovery plan')
    spec=read(root/'research/phase_d_preregistration.yaml')
    for flag,key in [('--image-dir','source_images'),('--geometry-dir','source_geometry')]:
        if resolved(options[flag])!=resolved(spec['paths'][key]):raise PermissionError('Only registered source asset paths permitted')
    plan=effective_plan(root,read(root/PLAN))
    matching=[j for j in plan['jobs'] if Path(j['run_dir']).name==options['--run-id'] and j['config']==options['--config'] and str(j['seed'])==options['--seed']]
    if len(matching)!=1 or matching[0].get('immutable_artifacts'):raise PermissionError('Not a pending registered config/seed attempt')
    return argv


@contextlib.contextmanager
def coordinator_guard(target_paths=()):
    # Process-level accidental-access guard, not an adversarial OS security boundary.
    active=[True];blocked=[str(Path(x).resolve()).casefold() for x in target_paths]
    def audit(event,args):
        if not active[0]:return
        if event=='subprocess.Popen':
            validate_stage1_spawn(args[0],args[1],args[2])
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
    plan=effective_plan(root,plan)
    runtime=confined(root,plan['runtime_dir']);spec=read(Path(root)/'research/phase_d_preregistration.yaml')
    with campaign_lock(runtime),coordinator_guard([spec['paths']['target_csv'],spec['paths']['target_images'],spec['paths']['target_geometry']]):
        states=inspect(root,plan)
        create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'jobs':states})
        if any(x['status']=='interrupted_requires_new_attempt' for x in states):raise ValueError('An interrupted retry/pending attempt needs a new explicit recovery plan; no overwrite')
        for job,state in zip(plan['jobs'],states):
            if state['status']!='complete':
                try:
                    result=execute(command(job,spec),cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
                except OSError as error:
                    attempt=confined(root,job['run_dir'])
                    empty=not attempt.exists() or not any(attempt.iterdir())
                    create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'stopped_job':job['key'],'classification':'pre_spawn_blocked' if empty else 'blocked_nonempty_attempt','exception':type(error).__name__,'message':str(error),'attempt_artifacts':files(attempt) if attempt.exists() else {},'policy':'Preserved; empty attempt keeps same identity; nonempty attempts are never overwritten'})
                    raise
                if result.returncode:
                    create(runtime/('status_'+uuid.uuid4().hex+'.json'),{'jobs':inspect(root,plan),'stopped_job':job['key'],'exit_code':result.returncode})
                    raise RuntimeError('Stage 1 failed; original attempt preserved')
            selection=verify_job(root,job,plan)
            if selection is None:raise ValueError('Process returned without valid selection')
            seal=runtime/'completed'/(job['key']+'.json')
            if not seal.exists():create(seal,{'selection':selection,'artifacts':files(confined(root,job['run_dir']))})
        states=inspect(root,plan)
        payload={'preregistration_commit':BASE,'plan_sha256':sha(Path(root)/PLAN),'attempt_extension_sha256':plan.get('_attempt_extension_sha256'),'implementation_deviation_sha256':plan.get('_implementation_deviation_sha256'),'scientific_fingerprint':plan['scientific_fingerprint'],'selections':[x['selection'] for x in states]}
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
    plan=effective_plan(root,read(Path(root)/PLAN));expected=confined(root,plan['runtime_dir'])/'selection_manifest.json'
    if Path(manifest).resolve()!=expected:raise ValueError('Unregistered selection manifest')
    if not expected.is_file() or expected.with_suffix('.sha256').read_text().strip()!=sha(expected):raise ValueError('Missing/invalid immutable selection manifest')
    states=inspect(root,plan)
    if len(states)!=55 or any(x['status']!='complete' for x in states):raise ValueError('All 55 source selections required')
    value=read(expected)
    if value.get('implementation_deviation_sha256')!=plan.get('_implementation_deviation_sha256'):raise ValueError('Implementation deviation seal mismatch')
    if value.get('attempt_extension_sha256')!=plan.get('_attempt_extension_sha256'):raise ValueError('Attempt extension seal mismatch')
    if value['plan_sha256']!=sha(Path(root)/PLAN) or value['scientific_fingerprint']!=plan['scientific_fingerprint'] or value['selections']!=[x['selection'] for x in states]:raise ValueError('Selection fingerprint mismatch')
    if run_dir is not None and str(Path(run_dir).resolve()) not in {str(confined(root,x['run_dir'])) for x in value['selections']}:raise ValueError('Run not selected')
    return value

def committed_operational_revision(root):
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=root,check=True)
    changes=subprocess.check_output(['git','status','--porcelain','--','revision','scripts','configs/revision','research/revision/recovery','research/phase_d_preregistration.yaml'],cwd=root,text=True)
    if changes.strip():raise ValueError('Commit operational patch before execution')
    return head
