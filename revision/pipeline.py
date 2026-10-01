"""Two stages: source-only optimization, then one sealed target report."""
import json
import math
import random
from pathlib import Path
from revision.data import load_rows, source_split, batch_modalities, sha256, check_data_gate
from revision.grouping import build_groups, haversine
from revision.guards import source_only
from revision.cohorts import supervision_label,supervision_group_label,apply_stratum


def select_checkpoint(history):
    if not history or any(not math.isfinite(x['source_val_loss']) for x in history):
        raise ValueError('Require finite source validation losses')
    return min(history,key=lambda x:(x['source_val_loss'],x['epoch']))


def validate_fixed(model, group_model, evaluate_fn, seed=4242):
    """Reset validation RNG independently of training, restore modes and RNG after use."""
    import torch
    import numpy as np
    py_state=random.getstate(); np_state=np.random.get_state()
    modes=(model.training, group_model.training)
    devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model.eval(); group_model.eval()
            with torch.no_grad():
                return evaluate_fn()
    finally:
        random.setstate(py_state); np.random.set_state(np_state)
        model.train(modes[0]); group_model.train(modes[1])


def _models(config, registry, device):
    import torch
    pinned=json.loads((Path(__file__).resolve().parents[1]/'research/revision/phase_b3/pretrained_weights.json').read_text())
    if any(sha256(path)!=digest for path,digest in pinned.items()):raise ValueError('Pretrained cache changed')
    if 'baseline' in config['switches']:
        from revision.baselines import FrozenClipBaseline
        return FrozenClipBaseline(config['switches']['baseline']).to(device),torch.nn.Identity().to(device)
    from revision.encoder import MaskedMultimodalEncoder
    from src.models.building_group import BuildingGroupEncoder
    from torchvision.models import ResNet50_Weights
    # Fail instead of implicitly downloading pretrained weights.
    weights=Path(torch.hub.get_dir())/'checkpoints'/Path(ResNet50_Weights.DEFAULT.url).name
    if not weights.exists():
        raise FileNotFoundError('Pre-cache and hash ResNet weights before any experiment: '+str(weights))
    import os
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from src.encoder.multimodal_encoder import _resolve_clip_source
    switches=config['switches']
    if switches.get('version',1) in (2,3,4) and not Path(_resolve_clip_source()).is_dir():
        raise FileNotFoundError('Pre-cache and review CLIP model snapshot before experiments')
    model=MaskedMultimodalEncoder(registry['training']['embedding_dim'],switches['version'],switches.get('modality_dropout',registry['training']['modality_dropout']),switches.get('fusion','gated')).to(device)
    if hasattr(model,'clip_model'):
        for p in model.clip_model.parameters(): p.requires_grad=False
        model.clip_model.eval()
    group=BuildingGroupEncoder(embed_dim=registry['training']['embedding_dim'],num_heads=4).to(device)
    return model,group


def _aggregate(features, rows, group, switches):
    import torch
    if switches.get('group_encoder')=='mean' or 'baseline' in switches:
        return features.mean(0,keepdim=True)
    distances=torch.tensor([[haversine(a['coords'],b['coords']) for b in rows] for a in rows],dtype=features.dtype,device=features.device)
    if switches.get('distance_bias') is False:
        # DistanceBias(0) is not necessarily zero: bypass the bias module itself.
        attention=group.dist_attn
        original=attention.dist_bias
        class ZeroBias(torch.nn.Module):
            def forward(self,x): return torch.zeros_like(x)
        attention.dist_bias=ZeroBias()
        try: return group(features.unsqueeze(0),distances)
        finally: attention.dist_bias=original
    return group(features.unsqueeze(0),distances)


def _epoch(rows, groups, model, group_model, config, registry, image_dir, geom_dir, device, optimizer=None, asset_hashes=None):
    import torch
    import torch.nn.functional as F
    from src.models.loss_functions import SemanticAwareContrastiveLoss
    cfg=registry['training']; switches=config['switches']; size=registry['grouping']['group_size']
    lookup={x['entity_id']:x for x in rows}
    labels={x:i for i,x in enumerate(sorted({supervision_label(x) for x in rows if supervision_label(x)!='UNRESOLVED'}))}
    loss_fn=SemanticAwareContrastiveLoss(temperature=cfg['temperature'],margin=cfg['margin'],supcon_weight=cfg['supcon_weight'],hard_negative_margin=cfg['hard_negative_margin'])
    work=[g for g in groups if len(g['member_ids'])==size]
    if optimizer is not None: random.shuffle(work)
    per_batch=cfg['batch_size_poi']//size; total=0.; count=0; errors=[]
    for start in range(0,len(work),per_batch):
        chosen=work[start:start+per_batch]
        if len(chosen)<2: continue
        flat=[lookup[e] for g in chosen for e in g['member_ids']]
        args,failures=batch_modalities(flat,image_dir,geom_dir,device,asset_hashes); errors.extend(failures)
        if optimizer is not None: optimizer.zero_grad()
        features=model(**args)
        encoded=[F.normalize(_aggregate(features[i*size:(i+1)*size],flat[i*size:(i+1)*size],group_model,switches),dim=-1) for i in range(len(chosen))]
        anchor=features[:size]
        noisy=anchor+torch.randn_like(anchor)*registry['validation']['noise_std']
        noisy=noisy*(torch.rand_like(noisy)>registry['validation']['feature_dropout'])
        positive=F.normalize(_aggregate(noisy,flat[:size],group_model,switches),dim=-1)
        negatives=torch.cat(encoded[1:])
        weights=[]
        anchor_label=supervision_group_label([lookup[e] for e in chosen[0]['member_ids']])
        for g in chosen[1:]:
            negative_label=supervision_group_label([lookup[e] for e in g['member_ids']])
            hard=anchor_label is not None and negative_label is not None and anchor_label!=negative_label
            weights.append(switches.get('negative_weight',cfg['hard_negative_weight'] if hard else 1.0))
        loss=loss_fn(encoded[0],positive,negatives,batch_features=features,category_labels=torch.tensor([labels.get(supervision_label(x),-1) for x in flat],device=device),negative_weights=torch.tensor(weights,device=device))
        if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
        if optimizer is not None: loss.backward(); optimizer.step()
        total+=float(loss.detach()); count+=1
    if not count: raise ValueError('No valid contrastive batches; do not select a zero-loss checkpoint')
    return total/count,errors


def stage1(root, config, registry, seed, run_dir, image_dir, geom_dir):
    import torch
    import numpy as np
    torch.set_num_threads(4)
    with source_only():
        failures=check_data_gate(root)
        if failures: raise RuntimeError('DATA GATE BLOCKED: '+'; '.join(failures))
        if seed not in registry['trainable_seeds']: raise ValueError('Unregistered seed')
        if sha256(registry['source_csv'])!=registry['source_csv_sha256']: raise ValueError('Source snapshot changed')
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        rows,audit=load_rows(registry['source_csv'],'google_maps',Path(root)/registry['mapping'],source_only=True)
        train,val=source_split(rows,registry['source_split_seed'],registry['source_val_fraction'])
        train_groups=build_groups(train,registry['grouping']['group_size']); val_groups=build_groups(val,registry['grouping']['group_size'])
        run_dir=Path(run_dir)
        (run_dir/'source_inputs.json').write_text(json.dumps({'audit':audit,'train_ids':[x['entity_id'] for x in train],'val_ids':[x['entity_id'] for x in val],'train_groups':train_groups,'val_groups':val_groups},indent=2),encoding='utf-8')
        if 'baseline' in config['switches']:
            checkpoint=run_dir/'fixed_baseline.pt'
            torch.save({'baseline':config['switches']['baseline']},checkpoint)
            receipt={'stage':'source_only_complete','seed':seed,'config':config,'selected':{'epoch':0,'source_val_loss':None,'selection':'fixed pretrained baseline; no optimization/checkpoint search'},'checkpoint':checkpoint.name,'checkpoint_sha256':sha256(checkpoint),'registry_sha256':sha256(Path(root)/'configs/revision/registry.json'),'mapping_sha256':sha256(Path(root)/registry['mapping']),'target_mapping_sha256':sha256(Path(root)/registry['target_mapping']),'source_audit':audit,'target_opened':False}
            (run_dir/'selection.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            print(json.dumps(receipt['selected']),flush=True)
            return receipt
        device='cuda' if torch.cuda.is_available() else 'cpu'; model,group=_models(config,registry,device)
        cfg=registry['training']; lr=cfg['lr']
        params=[{'params':model.resnet.parameters(),'lr':lr*.1},{'params':group.parameters(),'lr':lr}]
        for name in ('text_projection','image_projection','fusion_proj','gate'):
            if hasattr(model,name): params.append({'params':getattr(model,name).parameters(),'lr':lr*.5 if name=='gate' else lr})
        if hasattr(model,'modality_prior'): params.append({'params':[model.modality_prior],'lr':lr*.5})
        optimizer=torch.optim.Adam(params,weight_decay=cfg['weight_decay']); scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=cfg['scheduler_step'],gamma=cfg['scheduler_gamma'])
        history=[]; best=math.inf; errors=[]; checkpoint=None; asset_hashes={}
        for epoch in range(1,cfg['epochs']+1):
            model.train(); group.train()
            loss,err=_epoch(train,train_groups,model,group,config,registry,image_dir,geom_dir,device,optimizer,asset_hashes); errors.extend(err)
            val_loss,err=validate_fixed(model,group,lambda:_epoch(val,val_groups,model,group,config,registry,image_dir,geom_dir,device,asset_hashes=asset_hashes),registry['validation']['augmentation_seed']); errors.extend(err)
            history.append({'epoch':epoch,'train_loss':loss,'source_val_loss':val_loss}); scheduler.step()
            if val_loss<best:
                best=val_loss; checkpoint=run_dir/f'checkpoint_epoch_{epoch:03d}.pt'
                if checkpoint.exists(): raise FileExistsError(checkpoint)
                torch.save({'model':{k:v for k,v in model.state_dict().items() if not k.startswith('clip_model.')},'group':group.state_dict(),'epoch':epoch,'frozen_clip_omitted':True},checkpoint)
            print(json.dumps(history[-1]),flush=True)
        selected=select_checkpoint(history)
        (run_dir/'source_asset_hashes.json').write_text(json.dumps(asset_hashes,indent=2),encoding='utf-8')
        (run_dir/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        (run_dir/'image_failures.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
        receipt={'stage':'source_only_complete','seed':seed,'config':config,'selected':selected,'checkpoint':checkpoint.name,'checkpoint_sha256':sha256(checkpoint),'registry_sha256':sha256(Path(root)/'configs/revision/registry.json'),'mapping_sha256':sha256(Path(root)/registry['mapping']),'target_mapping_sha256':sha256(Path(root)/registry['target_mapping']),'source_audit':audit,'target_opened':False}
        (run_dir/'selection.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        return receipt


def reserve_target_report(run_dir, checkpoint_sha256):
    with (Path(run_dir)/'target_report_started.json').open('x',encoding='utf-8') as f:
        json.dump({'checkpoint_sha256':checkpoint_sha256},f)


def stage2(root, registry, run_dir, target_csv, image_dir, geom_dir, *, output_dir):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    from revision.metrics import evaluate,persist
    from revision.statistics import bootstrap_report
    failures=check_data_gate(root)
    if failures: raise RuntimeError('DATA GATE BLOCKED')
    run_dir=Path(run_dir); receipt=json.loads((run_dir/'selection.json').read_text())
    if receipt['stage']!='source_only_complete' or receipt['target_opened'] is not False: raise ValueError('Invalid source receipt')
    if sha256(Path(root)/'configs/revision/registry.json')!=receipt['registry_sha256'] or sha256(Path(root)/registry['mapping'])!=receipt['mapping_sha256']: raise ValueError('Protocol changed after source selection')
    if sha256(Path(root)/registry['target_mapping'])!=receipt['target_mapping_sha256']:raise ValueError('Target taxonomy changed after selection')
    checkpoint=run_dir/receipt['checkpoint']
    if sha256(checkpoint)!=receipt['checkpoint_sha256']: raise ValueError('Selected checkpoint changed')
    if Path(target_csv).resolve()!=Path(registry['target_snapshot']['path']).resolve(): raise ValueError('Unregistered target snapshot path')
    if sha256(target_csv)!=registry['target_snapshot']['sha256']: raise ValueError('Target snapshot hash mismatch')
    # Exclusive marker reserves exactly one report attempt, including failed attempts.
    reserve_target_report(Path(output_dir),receipt['checkpoint_sha256'])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,group=_models(receipt['config'],registry,device)
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    if 'baseline' not in receipt['config']['switches']:
        incompatible=model.load_state_dict(state['model'],strict=False)
        if incompatible.unexpected_keys or any(not k.startswith('clip_model.') for k in incompatible.missing_keys):raise ValueError('Checkpoint missing non-CLIP state')
        group.load_state_dict(state['group'])
    model.eval(); group.eval()
    rows,audit=load_rows(target_csv,'foody',Path(root)/registry['mapping'])
    groups=build_groups(rows,registry['grouping']['group_size']); lookup={x['entity_id']:x for x in rows}; embeddings={}; errors=[]; asset_hashes={}
    with torch.no_grad():
        for g in groups:
            if len(g['member_ids'])!=registry['grouping']['group_size']: continue
            members=[lookup[x] for x in g['member_ids']]
            args,err=batch_modalities(members,image_dir,geom_dir,device,asset_hashes); errors.extend(err)
            features=model(**args)
            embeddings[g['group_id']]=F.normalize(_aggregate(features,members,group,receipt['config']['switches']),dim=-1).squeeze(0).cpu().tolist()
    # The primary output is STRICT. Wider taxonomy results are explicit sensitivities.
    summaries={}
    for stratum,suffix in [('strict','target_report'),('strict_broad','target_report_strict_broad')]:
        cohort=apply_stratum(groups,lookup,stratum)
        report=evaluate(cohort,embeddings,5)
        report['summary']['mapping_stratum']=stratum
        report['summary']['role']='primary' if stratum=='strict' else 'secondary_sensitivity'
        report['summary']['target_asset_hashes']=asset_hashes
        report['summary']['target_data_audit']=audit;report['summary']['image_failures']=errors
        report['summary']['uncertainty']=bootstrap_report(report['queries'],registry['statistics'])
        persist(report,Path(output_dir)/suffix);summaries[stratum]=report['summary']
    return summaries['strict']
