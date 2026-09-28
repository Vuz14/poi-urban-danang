"""Explicit stage-specific readers; immutable input paths and no implicit enrichment."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from revision.grouping import entity_id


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
    target_map={}
    target_types={}
    severity={'strict':0,'broad':1,'weak':2,'fallback':3}
    for x in mapping_rows:
        if x['Foody_label']:
            old=target_map.setdefault(x['Foody_label'],x['canonical_group'])
            prev=target_types.get(x['Foody_label'],'strict')
            target_types[x['Foody_label']]=max((prev,x['mapping_type']),key=lambda t:severity[t])
            if old != x['canonical_group']:
                raise ValueError('Ambiguous target mapping requires review')
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    result=[]; seen=set(); voids=0
    for row in raw:
        if 'void' in row.get('Source','').casefold():
            voids+=1; continue
        if 'Source' not in row:
            raise ValueError('Missing Source: cannot verify real POI status')
        keys=('Place_id','RestaurantID','Global_ID') if platform=='google_maps' else ('RestaurantID',)
        native=next((row[k] for k in keys if row.get(k,'').strip() and row[k].casefold() not in {'nan','none'}),None)
        if native is None:
            raise ValueError('No stable entity key')
        eid=entity_id(platform,native)
        if eid in seen:
            raise ValueError('Duplicate entity requires human decision: '+eid)
        seen.add(eid)
        raw_label=row.get('Category','').strip()
        mapped=source_map.get(raw_label)
        label=mapped['canonical_group'] if platform=='google_maps' and mapped else target_map.get(raw_label,'UNRESOLVED') if platform!='google_maps' else 'UNRESOLVED'
        # Target category is evaluation metadata only, never model input or grouping input.
        result.append({'entity_id':eid,'coords':(float(row['Lat']),float(row['Lon'])),'label':label,'raw_label':raw_label,'mapping_type':mapped['mapping_type'] if platform=='google_maps' and mapped else target_types.get(raw_label,'fallback'),'text':row.get('LLM_Input_Text','').strip(),'image_key':row.get('Global_ID','') if platform=='google_maps' else row.get('RestaurantID',''),'geometry_key':row.get('Global_ID',''),'row':row})
    return result, {'total_rows':len(raw),'real_pois':len(result),'excluded_voids':voids,'csv_sha256':sha256(path)}


def source_split(rows, seed=42, fraction=.15):
    grouped=defaultdict(list)
    for row in sorted(rows,key=lambda x:x['entity_id']):
        grouped[row['raw_label']].append(row)
    rng=random.Random(seed); train=[]; val=[]
    for label, values in sorted(grouped.items()):
        rng.shuffle(values)
        n=min(len(values)-1,max(1,round(len(values)*fraction))) if len(values)>1 else 0
        val.extend(values[:n]); train.extend(values[n:])
    return sorted(train,key=lambda x:x['entity_id']),sorted(val,key=lambda x:x['entity_id'])


def check_data_gate(root):
    root=Path(root)
    gate=json.loads((root/'research/revision/data_gate.json').read_text(encoding='utf-8'))
    failures=[name for name,ok in gate['checks'].items() if ok is not True]
    for name,ok in gate['checks'].items():
        evidence=gate.get('evidence',{}).get(name,{})
        if ok is True and not all(evidence.get(k) for k in ('reviewer','reviewed_at','evidence')):
            failures.append(name+': missing human evidence')
    with (root/'research/revision/category_mapping_126.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=126 or len({x['raw_label'] for x in rows})!=126:
        failures.append('mapping must cover exactly 126 unique raw source labels')
    for row in rows:
        if row['mapping_type'] not in {'strict','broad','weak','fallback'} or row['canonical_group']=='UNRESOLVED':
            failures.append('unresolved mapping: '+row['raw_label'])
        if row['mapping_type'] in {'broad','weak','fallback'} and not (row['review_status']=='approved' and all(row[k] for k in ('reviewer','reviewed_at','approval_evidence'))):
            failures.append('pending human mapping review: '+row['raw_label'])
    if gate.get('status')!='PASS':
        failures.append('gate status is not PASS')
    return failures


def batch_modalities(rows, image_dir, geometry_dir, device, asset_hashes=None):
    import torch
    from PIL import Image
    from torchvision import transforms
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    images=torch.zeros(len(rows),5,3,224,224); geometry=torch.zeros(len(rows),3,224,224)
    image_slots=torch.zeros(len(rows),5,dtype=torch.bool); geom_mask=torch.zeros(len(rows),dtype=torch.bool)
    errors=[]
    for i,row in enumerate(rows):
        key=row['image_key'].replace(':','_')
        if not key or any(c in key for c in ('/','\\','..')):
            raise ValueError('Invalid image key')
        # Canonical audit found single key.jpg files; additional key_*.jpg are explicit slots.
        paths=sorted(set([*Path(image_dir).glob(key+'.jpg'),*Path(image_dir).glob(key+'.png'),*Path(image_dir).glob(key+'_*.jpg')]))[:5]
        for j,path in enumerate(paths):
            try:
                with Image.open(path) as im: images[i,j]=transform(im.convert('RGB'))
                if asset_hashes is not None and str(path) not in asset_hashes: asset_hashes[str(path)]=sha256(path)
                image_slots[i,j]=True
            except (OSError,ValueError) as exc:
                errors.append({'entity_id':row['entity_id'],'path':str(path),'error':str(exc)})
        geom_key=row['geometry_key']
        if not geom_key or any(c in geom_key for c in ('/','\\','..')): raise ValueError('Invalid geometry key')
        path=Path(geometry_dir)/(geom_key+'.png')
        if path.exists():
            try:
                with Image.open(path) as im:
                    rgba=im.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba); geometry[i]=transform(bg.convert('RGB'))
                geom_mask[i]=True
                if asset_hashes is not None and str(path) not in asset_hashes: asset_hashes[str(path)]=sha256(path)
            except (OSError,ValueError) as exc:
                errors.append({'entity_id':row['entity_id'],'path':str(path),'error':str(exc)})
    masks={'image':image_slots.any(1).to(device),'image_slots':image_slots.to(device),'geom_image':geom_mask.to(device),'text':torch.tensor([bool(x['text']) for x in rows],dtype=torch.bool,device=device)}
    return {'geom_images':geometry.to(device),'images':images.to(device),'texts':[x['text'] for x in rows],'modality_masks':masks},errors
