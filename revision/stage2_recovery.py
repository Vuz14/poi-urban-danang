"""Stage-2 recovery: exact source snapshots, separate exclusive outputs, no implicit retries."""
import builtins,contextlib,datetime,io,json,math,os,re,stat,sys,subprocess,uuid
from pathlib import Path
from collections import Counter
from revision.recovery import read,sha,create,confined,files,committed_operational_revision,campaign_lock

MANIFEST='research/revision/recovery/stage2_isolation/source_locations.json'
ORIGINAL_SHA='c6509ddfc9d0c070c9680150f55d53c7e864dcc45bcba23e114226a880ce5f01'
CAMPAIGN='results/revision/phase_d_stage2_recovery_v1'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def require(ok,message):
    if not ok:raise ValueError(message)
def exact(directory,expected):
    directory=Path(directory)
    require(directory.is_dir(),'Missing artifact tree: '+str(directory))
    require(not directory.is_symlink(),'Symlink artifact tree')
    for p in directory.rglob('*'):
        require(not p.is_symlink(),'Symlink artifact')
    require(files(directory)==expected,'Exact artifact tree changed: '+str(directory))
def finite(value):
    if isinstance(value,float):require(math.isfinite(value),'Nonfinite report value')
    elif isinstance(value,dict):
        for x in value.values():finite(x)
    elif isinstance(value,list):
        for x in value:finite(x)
def validate_reports(directory,expected_count=None):
    """Validate generated records only; never opens the paths named in their audits."""
    directory=Path(directory);result={};identity=None;query_ids=None
    for suffix,stratum in [('target_report','strict'),('target_report_strict_broad','strict_broad')]:
        summary=read(directory/suffix/'metrics.json')
        with (directory/suffix/'queries.jsonl').open(encoding='utf-8') as f:qs=[json.loads(line) for line in f]
        finite(summary);finite(qs)
        keys={'k','total_groups','eligible_queries','excluded_groups','exclusion_counts','per_class','per_class_support_before_query_exclusions','silhouette','mapping_stratum','role','target_asset_hashes','target_data_audit','image_failures','uncertainty','micro_hit_at_5','macro_hit_at_5','micro_recall_at_5','macro_recall_at_5','mean_query_recall_at_5'}
        require(keys<=summary.keys(),'Missing metric schema')
        require(summary['k']==5 and summary['mapping_stratum']==stratum,'Wrong report protocol')
        require(summary['role']==('primary' if stratum=='strict' else 'secondary_sensitivity'),'Wrong report role')
        require(summary['total_groups']==len(qs) and (expected_count is None or len(qs)==expected_count),'Wrong query count')
        ids=[q['group_id'] for q in qs];require(len(ids)==len(set(ids)),'Repeated query ID')
        require(query_ids is None or query_ids==set(ids),'Report pair group mismatch');query_ids=set(ids)
        eligible=[]
        for q in qs:
            require({'group_id','member_ids','label','purity','exclusion_reason','ranked_candidate_ids','ranked_distances','candidate_exclusions','metric_contribution'}<=q.keys(),'Missing query schema')
            require(len(q['member_ids'])==len(set(q['member_ids'])) and 0<=q['purity']<=1,'Invalid member/purity')
            candidates=q['ranked_candidate_ids'];distances=q['ranked_distances']
            require(len(candidates)==len(distances) and len(candidates)==len(set(candidates)) and set(candidates)<=set(ids),'Invalid candidates')
            require(q['group_id'] not in candidates,'Self retrieval')
            require(list(zip(distances,candidates))==sorted(zip(distances,candidates)),'Unstable ranking')
            c=q['metric_contribution']
            if q['exclusion_reason']:require(c is None,'Excluded query contributes')
            else:
                require(isinstance(c,dict) and set(c)=={'hit_at_5','recall_at_5','retrieved_relevant','eligible_relevant'},'Incomplete metric contribution')
                n,r=c['eligible_relevant'],c['retrieved_relevant']
                require(isinstance(n,int) and isinstance(r,int) and n>0 and 0<=r<=min(5,n),'Invalid contribution counts')
                require(q.get('eligible_relevant_count')==n and c['hit_at_5']==int(r>0) and math.isclose(c['recall_at_5'],r/n),'Contribution mismatch')
                eligible.append(q)
        require(summary['eligible_queries']==len(eligible) and summary['excluded_groups']==len(qs)-len(eligible),'Support mismatch')
        require(summary['exclusion_counts']==dict(Counter(q['exclusion_reason'] for q in qs if q['exclusion_reason'])),'Exclusion count mismatch')
        require(sum(c['support'] for c in summary['per_class'].values())==len(eligible),'Class support mismatch')
        if eligible:
            cs=[q['metric_contribution'] for q in eligible]
            expected={'micro_hit_at_5':sum(c['hit_at_5'] for c in cs)/len(cs),'micro_recall_at_5':sum(c['retrieved_relevant'] for c in cs)/sum(c['eligible_relevant'] for c in cs),'mean_query_recall_at_5':sum(c['recall_at_5'] for c in cs)/len(cs)}
            for name,value in expected.items():require(isinstance(summary[name],(int,float)) and math.isclose(summary[name],value),'Aggregate contribution mismatch')
            for name in ('macro_hit_at_5','macro_recall_at_5'):require(isinstance(summary[name],(int,float)) and 0<=summary[name]<=1,'Invalid macro metric')
        require(isinstance(summary['image_failures'],list),'Missing image failure status')
        assets=summary['target_asset_hashes'];audit=summary['target_data_audit']
        require(isinstance(assets,dict) and all(isinstance(v,str) and len(v)==64 for v in assets.values()),'Invalid target identity audit')
        require({'csv_sha256','total_rows','real_pois','excluded_voids'}<=audit.keys(),'Missing CSV audit')
        require(identity is None or identity==[assets,audit],'Report pair input mismatch');identity=[assets,audit]
        result[stratum]={'query_records':len(qs),'unique_query_ids':len(set(ids)),'eligible_queries':len(eligible),'image_failures':summary['image_failures'],'finite_values':True,'complete_contributions':True}
    return {'reports':result,'target_file_identity_audit':{'asset_hashes':identity[0],'csv_audit':identity[1],'distinct_recorded_files':1+len(identity[0]),'open_operation_count':None}}

def load_manifest(root,path=None):
    root=Path(root);p=Path(path or root/MANIFEST).resolve()
    require(p==(root/MANIFEST).resolve(),'Unregistered recovery manifest')
    require(p.with_suffix('.sha256').read_text().strip()==sha(p),'Recovery manifest seal mismatch')
    m=read(p);require(m['original_sha256']==ORIGINAL_SHA,'Wrong original selection manifest')
    require(m['campaign']==CAMPAIGN,'Wrong recovery campaign')
    return m

def _single_attempt_state(root,job):
    base=confined(root,CAMPAIGN)/job['selection']['key']
    adopted=job.get('adopted')
    if adopted:
        d=confined(root,adopted['directory']);exact(d,adopted['artifacts'])
        receipt=read(d/'completion.json')
        require(receipt['status']=='adopted_historical_completion' and receipt['selection']==job['selection'],'Invalid adoption receipt')
        require(receipt['child_exit_status'] is None,'Historical exit status must remain unknown')
        require(validate_reports(d,57)==receipt['validation'],'Adopted validation mismatch')
        return {'status':'adopted','directory':str(d)}
    d=base/job['attempt'];require(d.is_dir(),'Missing reserved output directory')
    reservation=read(d/'reservation.json')
    require(sha(d/'reservation.json')==job['reservation_sha256'] and reservation['selection']==job['selection'],'Reservation mismatch')
    # Terminal seals are stored inside the attempt; their own bytes are excluded from the tree hash.
    seal=d/'output_seal.json'
    current=files(d)
    if seal.exists():
        exit_path=base/(job['attempt']+'.exit.json')
        if exit_path.exists():
            exit_record=read(exit_path);require(exit_record['output_seal_sha256']==sha(seal),'Parent exit seal mismatch')
            require(isinstance(exit_record['returncode'],int),'Missing child exit code')
        recorded=read(seal);current.pop('output_seal.json')
        require(current==recorded['artifacts'],'Output seal mismatch')
        terminal=read(d/recorded['receipt'])
        require(terminal['selection']==job['selection'],'Terminal selection mismatch')
        if terminal['status']=='completed':
            require(not exit_path.exists() or exit_record['returncode']==0,'Reports completed but child exit failed: audit required, no automatic retry')
            require(validate_reports(d)==terminal['validation'],'Completed report mismatch')
            return {'status':'complete','directory':str(d)}
        require(terminal['status']=='failed','Invalid terminal status')
        return {'status':'failed','directory':str(d)}
    require(current=={'reservation.json':job['reservation_sha256']},'Unsealed/nonempty attempt: explicit new attempt required')
    return {'status':'pending','directory':str(d)}

def attempt_state(root,job):
    base=confined(root,CAMPAIGN)/job['selection']['key']
    if job.get('adopted'):
        require({p.name for p in base.iterdir()}=={Path(job['adopted']['directory']).name},'Unexpected adopted output')
        return _single_attempt_state(root,job)
    names={p.name for p in base.iterdir()}
    attempts=sorted(n for n in names if re.fullmatch(r'attempt-\d{3}',n))
    require(attempts and attempts==[f'attempt-{i:03d}' for i in range(1,len(attempts)+1)],'Invalid attempt sequence')
    require(names<=set(attempts)|{n+'.exit.json' for n in attempts},'Unexpected job output')
    previous=None
    for index,name in enumerate(attempts):
        current=dict(job,attempt=name)
        if index:
            require(previous['status']=='failed','New attempt requires sealed previous failure')
            reservation=read(base/name/'reservation.json')
            require(reservation['previous_output_seal_sha256']==sha(base/attempts[index-1]/'output_seal.json') and reservation['source_manifest_sha256']==sha(Path(root)/MANIFEST),'Retry chain changed')
            require(reservation['authorization']=='explicit_reserve_retry','Retry authorization missing')
            current['reservation_sha256']=sha(base/name/'reservation.json')
        previous=_single_attempt_state(root,current)
    return previous

def reserve_retry(root,key):
    """Explicit metadata-only action. Never automatically re-executes a failed target job."""
    root=Path(root);committed_operational_revision(root);m=load_manifest(root)
    sources,targets=guard_paths(root,m)
    with campaign_lock(root/CAMPAIGN),access_guard(sources,targets):
        # All hashes/reservations must still validate; only sealed failures may be present.
        _,states=preflight(root,allow_failed=True)
        pair=[(j,s) for j,s in zip(m['jobs'],states) if s['key']==key]
        require(len(pair)==1 and pair[0][1]['status']=='failed','Only a sealed failure can receive an explicit retry')
        job,state=pair[0];old=Path(state['directory']);number=int(old.name.split('-')[1])+1
        new=old.with_name(f'attempt-{number:03d}');new.mkdir(exist_ok=False)
        create(new/'reservation.json',{'selection':job['selection'],'source_manifest_sha256':sha(root/MANIFEST),'previous_output_seal_sha256':sha(old/'output_seal.json'),'authorization':'explicit_reserve_retry','created_utc':now()})
        return new


def preflight(root,path=None,allow_failed=False):
    root=Path(root);m=load_manifest(root,path)
    original=confined(root,m['original_manifest'])
    require(sha(original)==ORIGINAL_SHA and original.with_suffix('.sha256').read_text().strip()==ORIGINAL_SHA,'Original manifest changed')
    original_value=read(original);selections=original_value['selections']
    require(len(selections)==55 and len(m['jobs'])==55,'Require all55 selections')
    require([j['selection'] for j in m['jobs']]==selections,'Recovery selections differ')
    require([j['selection']['key'] for j in m['jobs'] if j.get('adopted')]==['B0_101'],'Exactly one historical B0/101 adoption required')
    spec=read(root/'research/phase_d_preregistration.yaml')
    require({e['key'] for e in selections}=={f'{c}_{s}' for c in spec['matrix'] for s in spec['training_seeds']},'Registered matrix differs')
    for rel,digest in original_value['scientific_fingerprint'].items():
        transition=m['pipeline_transition']
        if rel=='revision/pipeline.py':
            require(digest==transition['before'] and sha(root/rel)==transition['after'],'Pipeline transition mismatch')
        else:require(sha(root/rel)==digest,'Scientific fingerprint changed: '+rel)
    incident=m['incident'];exact(confined(root,incident['directory']),incident['artifacts'])
    statuses=[]
    require({p.name for p in confined(root,CAMPAIGN).iterdir()} <= {j['selection']['key'] for j in m['jobs']}|{'coordinator.lock','campaign_complete.json','campaign_complete.sha256'},'Unexpected campaign output')
    for j in m['jobs']:
        e=j['selection'];source=confined(root,j['source_dir']);exact(source,j['source_artifacts'])
        expected={'selection.json':e['receipt_sha256'],e['checkpoint']:e['checkpoint_sha256'],'stage1_metadata.json':e['metadata_sha256']}
        for rel,digest in expected.items():require(sha(source/rel)==digest,'Selected artifact mismatch')
        config=e['key'].rsplit('_',1)[0]
        require(sha(root/'configs/revision'/(config+'.json'))==e['config_sha256'],'Config changed')
        receipt=read(source/'selection.json');metadata=read(source/'stage1_metadata.json')
        require(receipt['config']==metadata['config']==read(root/'configs/revision'/(config+'.json')) and receipt['seed']==metadata['seed']==int(e['key'].rsplit('_',1)[1]),'Selection config/seed mismatch')
        require(metadata['code_revision']==e['source_revision'] and receipt['stage']=='source_only_complete' and receipt['target_opened'] is False,'Source provenance mismatch')
        if j.get('snapshot'):
            for p in source.rglob('*'):
                if p.is_file():require(p.stat().st_nlink==1 and not (p.stat().st_mode & stat.S_IWRITE),'Snapshot must be independent/read-only')
        else:require(j['source_dir']==e['run_dir'],'Unexpected source relocation')
        state=attempt_state(root,j);statuses.append(dict(key=e['key'],**state))
    require(allow_failed or not any(s['status']=='failed' for s in statuses),'Failed attempt preserved; explicit --reserve-retry required')
    return m,statuses

@contextlib.contextmanager
def access_guard(source_dirs,target_paths,ledger=None):
    """Protect immutable sources; target opens disabled until validated preflight ends."""
    source=[str(Path(p).resolve()).casefold() for p in source_dirs]
    targets=[str(Path(p).resolve()).casefold() for p in target_paths]
    state={'enabled':False,'active':True};events=[]
    def pathstr(p):return str(Path(os.fsdecode(p)).resolve()).casefold() if isinstance(p,(str,bytes,os.PathLike)) else ''
    def within(p,roots):return any(p==r or p.startswith(r+os.sep) for r in roots)
    def record(kind,p):
        event={'utc':now(),'event':kind,'path':str(p)};events.append(event)
        if ledger is not None:ledger.write(json.dumps(event)+'\n');ledger.flush()
    def audit(event,args):
        if not state['active']:return
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn'):raise PermissionError('Guarded target worker cannot spawn child processes')
        if event=='open':
            p=pathstr(args[0]);mode=args[1];flags=args[2]
            writing=bool(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if writing and within(p,source):raise PermissionError('Stage-1 source write denied')
            if within(p,targets) or 'foody' in p:
                if not state['enabled'] or writing:raise PermissionError('Target access before preflight or target write denied')
                record('attempted_open',args[0])
        elif event in ('os.remove','os.rename','os.rmdir','os.mkdir','os.chmod','os.link','os.symlink','os.utime'):
            for arg in args[:2]:
                p=pathstr(arg)
                if within(p,source) or within(p,targets) or 'foody' in p:raise PermissionError('Protected path mutation denied')
        elif event in ('os.listdir','os.scandir'):
            p=pathstr(args[0])
            if (within(p,targets) or 'foody' in p) and not state['enabled']:raise PermissionError('Target listing before preflight denied')
    sys.addaudithook(audit)
    original_builtin,original_io,original_path,original_os=builtins.open,io.open,Path.open,os.open
    import threading
    depth=threading.local()
    def wrap(original):
        def opened(file,*args,**kwargs):
            level=getattr(depth,'value',0);depth.value=level+1
            try:
                handle=original(file,*args,**kwargs)
                p=pathstr(file)
                if level==0 and state['active'] and (within(p,targets) or 'foody' in p):record('successful_open',file)
                return handle
            finally:depth.value=level
        return opened
    builtins.open,io.open,Path.open,os.open=wrap(original_builtin),wrap(original_io),wrap(original_path),wrap(original_os)
    try:yield state,events
    finally:
        state['active']=False;builtins.open,io.open,Path.open,os.open=original_builtin,original_io,original_path,original_os

def guard_paths(root,m):
    sources=[confined(root,j['source_dir']) for j in m['jobs']]+[confined(root,m['incident']['directory'])]
    sources += [p for p in (Path(root)/'results/revision').glob('phase_d_20260930_v1_*') if p.is_dir()]
    sources += [confined(root,j['adopted']['directory']) for j in m['jobs'] if j.get('adopted')]
    sources += [p.parent for p in (Path(root)/CAMPAIGN).glob('*/*/output_seal.json')]
    targets=read(Path(root)/'research/phase_d_preregistration.yaml')['paths']
    return sources,[targets[k] for k in ('target_csv','target_images','target_geometry')]

def seal_attempt(directory,receipt):
    d=Path(directory);create(d/'output_seal.json',{'receipt':receipt,'artifacts':files(d),'utc':now()})
    (d/'output_seal.json').chmod(stat.S_IREAD)

def run_child(root,manifest,source_dir,output_dir):
    root=Path(root);committed_operational_revision(root);m=load_manifest(root,manifest)
    sources,targets=guard_paths(root,m)
    with access_guard(sources,targets):m,states=preflight(root,manifest)
    matches=[(j,s) for j,s in zip(m['jobs'],states) if confined(root,j['source_dir'])==Path(source_dir).resolve() and Path(s['directory'])==Path(output_dir).resolve()]
    require(len(matches)==1 and matches[0][1]['status']=='pending','Only reserved pending job may execute; adopted job forbidden')
    job,state=matches[0];d=Path(state['directory']);e=job['selection']
    spec=read(root/'research/phase_d_preregistration.yaml');registry=read(root/'configs/revision/registry.json')
    import importlib.metadata,platform
    environment={'python':sys.version,'platform':platform.platform(),'packages':{name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','numpy','pandas','scikit-learn','Pillow')}}
    create(d/'started.json',{'utc':now(),'selection':e,'recovery_manifest_sha256':sha(root/MANIFEST),'command':sys.argv,'code_revision':committed_operational_revision(root),'environment':environment,'source_config':read(Path(source_dir)/'selection.json')['config'],'source_seed':read(Path(source_dir)/'selection.json')['seed']})
    from scripts.run_experiment import captured_streams
    import traceback
    failed=None
    with (d/'target_access.jsonl').open('x',encoding='utf-8') as ledger,(d/'stage2_stdout.log').open('x',encoding='utf-8') as out,(d/'stage2_stderr.log').open('x',encoding='utf-8') as err:
        with captured_streams(out,err),access_guard(sources,targets,ledger) as (guard,events):
            try:
                guard['enabled']=True
                from revision.pipeline import stage2
                stage2(root,registry,Path(source_dir),spec['paths']['target_csv'],spec['paths']['target_images'],spec['paths']['target_geometry'],output_dir=d)
                validation=validate_reports(d)
                create(d/'completion.json',{'status':'completed','utc':now(),'selection':e,'validation':validation,'child_exit_status':None,'meaning':'evaluation and report validation returned successfully; process exit is recorded by parent'})
            except BaseException as error:
                traceback.print_exc();failed=error
                create(d/'failure.json',{'status':'failed','utc':now(),'selection':e,'exception':type(error).__name__,'message':str(error)})
    seal_attempt(d,'failure.json' if failed else 'completion.json')
    if failed:raise RuntimeError('Stage-2 attempt failed and sealed') from failed
    return 0

def coordinate(root,manifest,execute=subprocess.run):
    root=Path(root);committed_operational_revision(root);m=load_manifest(root,manifest)
    sources,targets=guard_paths(root,m)
    with campaign_lock(root/CAMPAIGN):
        with access_guard(sources,targets):m,states=preflight(root,manifest)
        for j,state in zip(m['jobs'],states):
            if state['status'] in ('adopted','complete'):continue
            cmd=[sys.executable,'-B','scripts/run_experiment.py','stage2','--recovery-manifest',str(root/MANIFEST),'--source-run-dir',str(confined(root,j['source_dir'])),'--output-dir',state['directory']]
            result=execute(cmd,cwd=root,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
            attempt=Path(state['directory']);output_seal=attempt/'output_seal.json'
            create(attempt.with_name(attempt.name+'.exit.json'),{'returncode':result.returncode,'utc':now(),'output_seal_sha256':sha(output_seal) if output_seal.exists() else None})
            if result.returncode:raise RuntimeError('Child failed; preserve attempt; no automatic repeated evaluation')
            require(attempt_state(root,j)['status']=='complete','Child returned without sealed report pair')
        with access_guard(sources,targets):m,states=preflight(root,manifest)
        require(len(states)==55 and all(s['status'] in ('adopted','complete') for s in states),'Require55 valid report pairs')
        p=root/CAMPAIGN/'campaign_complete.json'
        payload={'source_manifest_sha256':sha(root/MANIFEST),'jobs':states,'report_receipts':{s['key']:sha(Path(s['directory'])/'completion.json') for s in states}}
        if p.exists():
            require(read(p)==payload and p.with_suffix('.sha256').read_text().strip()==sha(p),'Campaign completion seal changed')
        else:
            create(p,payload)
            with p.with_suffix('.sha256').open('x') as f:f.write(sha(p)+'\n')
        return states
