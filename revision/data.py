"""Explicit stage-specific readers; immutable input paths and no implicit enrichment."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from revision.identity import record_identity, isolated_source_split
from revision.text_policy import build_model_text


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path, platform, mapping, source_only=False):
    if source_only and platform != 'google_maps':
        raise PermissionError('Stage 1 accepts only google_maps')
    with Path(mapping).open(encoding='utf-8-sig',newline='') as f:
        mapping_rows=list(csv.DictReader(f))
    source_map={x['raw_label']:x for x in mapping_rows}
    target_map={};target_types={}
    if platform!='google_maps':
        target_file=Path(mapping).with_name('target_taxonomy_review_queue.csv')
        if not target_file.is_file():raise ValueError('Explicit target taxonomy review table required')
        with target_file.open(encoding='utf-8-sig',newline='') as f:
            for x in csv.DictReader(f):
                target_map[x['raw_label']]=x['canonical_group'];target_types[x['raw_label']]=x['mapping_type']
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    excluded_reviews=set()
    policy=Path(mapping).with_name('text_exclusions.json')
    if platform=='foody' and policy.is_file():
        excluded_reviews=set(json.loads(policy.read_text())['excluded_review_record_ids'])
    result=[]; seen=set(); voids=0
    for row in raw:
        if 'void' in row.get('Source','').casefold():
            voids+=1; continue
        if 'Source' not in row:
            raise ValueError('Missing Source: cannot verify real POI status')
        identity=record_identity(platform,row)
        eid=identity['record_id']
        if eid in seen:
            raise ValueError('Duplicate record Global_ID; do not infer or merge place identities: '+eid)
        seen.add(eid)
        raw_label=row.get('Category','').strip()
        mapped=source_map.get(raw_label)
        label=mapped['canonical_group'] if platform=='google_maps' and mapped else target_map.get(raw_label,'UNRESOLVED') if platform!='google_maps' else 'UNRESOLVED'
        if label in ('unmapped','UNRESOLVED',''):label='UNRESOLVED'
        # Reconstruct allowlisted spans; label values cannot influence model text.
        model_text,text_audit=build_model_text(row,excluded_fields=('reviews',) if eid in excluded_reviews else ())
        result.append({**identity,'entity_id':eid,'coords':(float(row['Lat']),float(row['Lon'])),'label':label,'raw_label':raw_label,'mapping_type':mapped['mapping_type'] if platform=='google_maps' and mapped else target_types.get(raw_label,'fallback'),'text':model_text,'text_audit':text_audit,'image_key':row.get('Global_ID','') if platform=='google_maps' else row.get('RestaurantID',''),'geometry_key':row.get('Global_ID','')})
    return result, {'total_rows':len(raw),'real_pois':len(result),'excluded_voids':voids,'csv_sha256':sha256(path)}


def source_split(rows, seed=42, fraction=.15):
    return isolated_source_split(rows,seed,fraction)


def check_data_gate(root):
    root=Path(root)
    gate=json.loads((root/'research/revision/data_gate.json').read_text(encoding='utf-8'))
    registry=json.loads((root/'configs/revision/registry.json').read_text(encoding='utf-8'))
    if gate.get('policy_version')=='conditional_b3_v1':
        from revision.protocol_b3 import conditional_gate
        return conditional_gate(root,gate,registry)
    failures=[name for name,ok in gate['checks'].items() if ok is not True]
    for name,ok in gate['checks'].items():
        if ok is not True:continue
        evidence=gate.get('evidence',{}).get(name,{})
        if evidence.get('kind')=='automated':
            report=(root/evidence.get('report','')).resolve()
            if not report.is_relative_to(root.resolve()) or not report.is_file() or sha256(report)!=evidence.get('sha256'):
                failures.append(name+': invalid automated evidence')
            elif json.loads(report.read_text()).get('checks',{}).get(name) is not True:
                failures.append(name+': report does not pass the check')
        elif not all(evidence.get(k) for k in ('reviewer','reviewed_at','evidence')):
            failures.append(name+': missing human evidence')
    for key,expected in [('mapping',126),('target_mapping',18)]:
        with (root/registry[key]).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=expected or len({x['raw_label'] for x in rows})!=expected:
            failures.append(key+': expected '+str(expected)+' unique raw labels')
        for row in rows:
            if row['mapping_type'] not in {'strict','broad','weak','fallback'}:
                failures.append('invalid mapping type: '+row['raw_label'])
            if not (row.get('reviewer_decision')=='approve' and row.get('review_status')=='approved' and all(row.get(k) for k in ('reviewer','reviewer_date','reviewed_at','approval_evidence'))):
                failures.append('pending human '+key+' review: '+row['raw_label'])
            if row['mapping_type']=='strict' and row['canonical_group'] in {'','unmapped','UNRESOLVED'}:
                failures.append('strict mapping has no canonical intent: '+row['raw_label'])
    if gate.get('status')!='PASS':failures.append('gate status is not PASS')
    return failures


def batch_modalities(rows, image_dir, geometry_dir, device, asset_hashes=None):
    import torch
    from revision.assets import image_candidates,load_asset
    images=torch.zeros(len(rows),5,3,224,224);geometry=torch.zeros(len(rows),3,224,224)
    image_slots=torch.zeros(len(rows),5,dtype=torch.bool);geom_mask=torch.zeros(len(rows),dtype=torch.bool)
    image_paths=[[None]*5 for _ in rows];geometry_paths=[None]*len(rows);errors=[]
    for i,row in enumerate(rows):
        for j,path in enumerate(image_candidates(image_dir,row.get('image_key'))):
            values,info=load_asset(path,'image')
            if values is not None:
                images[i,j]=torch.from_numpy(values);image_slots[i,j]=True;image_paths[i][j]=str(path)
                if asset_hashes is not None and str(path) not in asset_hashes:asset_hashes[str(path)]=sha256(path)
            else:errors.append(dict(info,record_id=row['entity_id']))
        geom_key=row.get('geometry_key')
        if geom_key and any(c in geom_key for c in ('/','\\','..')):raise ValueError('Invalid geometry key')
        path=Path(geometry_dir)/(geom_key+'.png') if geom_key else None
        values,info=load_asset(path,'geometry')
        if values is not None:
            geometry[i]=torch.from_numpy(values);geom_mask[i]=True;geometry_paths[i]=str(path)
            if asset_hashes is not None and str(path) not in asset_hashes:asset_hashes[str(path)]=sha256(path)
        elif info['reason']!='missing':errors.append(dict(info,record_id=row['entity_id']))
    masks={'image':image_slots.any(1).to(device),'image_slots':image_slots.to(device),'geom_image':geom_mask.to(device),'text':torch.tensor([bool(x['text']) for x in rows],dtype=torch.bool,device=device),'image_assets':image_paths,'geometry_assets':geometry_paths}
    return {'geom_images':geometry.to(device),'images':images.to(device),'texts':[x['text'] or '' for x in rows],'modality_masks':masks},errors
