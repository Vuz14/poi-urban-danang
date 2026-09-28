"""Metadata, leakage and image-decoding audits only. No model/retrieval imports."""
import collections
import csv
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from revision.identity import record_identity,isolated_source_split
from revision.text_policy import build_model_text,counterfactual_separation,PATTERN,forbidden_field_marker
from revision.assets import image_candidates,load_asset,CLIP_SPEC
from revision.grouping import haversine


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def dump(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=True,indent=2,allow_nan=False)


def csv_out(path,rows,fields):
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def coordinate_audit(rows, split=None, radius=10.0):
    # ECEF grid finds radius candidates without a learned model or feature retrieval.
    parent=list(range(len(rows)));sizes=[1]*len(rows);buckets=collections.defaultdict(list)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=root(i),root(j)
        if a!=b:
            if sizes[a]<sizes[b]:a,b=b,a
            parent[b]=a;sizes[a]+=sizes[b]
    pairs=nonzero=cross=0
    exact=collections.Counter(tuple(x['coords']) for x in rows)
    for i,row in enumerate(rows):
        lat,lon=map(math.radians,row['coords']);earth=6371000.
        xyz=(earth*math.cos(lat)*math.cos(lon),earth*math.cos(lat)*math.sin(lon),earth*math.sin(lat))
        cell=tuple(math.floor(v/radius) for v in xyz)
        for offset in itertools.product((-1,0,1),repeat=3):
            for j in buckets.get(tuple(a+b for a,b in zip(cell,offset)),()):
                distance=haversine(row['coords'],rows[j]['coords'])
                if distance<=radius:
                    pairs+=1;nonzero+=distance>0;union(i,j)
                    cross+=bool(split and split[row['entity_id']]!=split[rows[j]['entity_id']])
        buckets[cell].append(i)
    components=collections.Counter(root(i) for i in range(len(rows)))
    return {'radius_m':radius,'policy':'audit-only connected components; not place identities or merge instructions','exact_coordinate_groups':sum(n>1 for n in exact.values()),'records_in_exact_coordinate_groups':sum(n for n in exact.values() if n>1),'near_duplicate_pairs_including_zero':pairs,'nonzero_near_duplicate_pairs':nonzero,'near_duplicate_components':sum(n>1 for n in components.values()),'records_in_near_duplicate_components':sum(n for n in components.values() if n>1),'cross_source_split_near_pairs':cross if split else None,'largest_component_records':max(components.values(),default=0)}


def lineage(a,platform,current):
    filename='poi_processed_gmap.csv' if platform=='google_maps' else 'poi_processed_foody.csv'
    upstream=a/'dataset/processed'/filename
    intermediate=a/f'dataset/processed/clean_v2/master_nodes_{platform}_clean_v2_20260726_clean_v2c.csv'
    earlier=read_csv(upstream);middle=read_csv(intermediate)
    valid=[];excluded=[]
    for index,row in enumerate(earlier):
        try:lat,lon=float(row['Lat']),float(row['Lon']);ok=math.isfinite(lat) and math.isfinite(lon)
        except (ValueError,TypeError):ok=False
        if not ok:reason='invalid_coordinates'
        elif not(15.9<=lat<=16.2 and 108<=lon<=108.35):reason='outside_registered_bbox'
        else:valid.append(row);continue
        excluded.append({'upstream_record_number':index+1,'native_audit_value':row.get('RestaurantID'),'reason':reason})
    def norm_id(v):
        try:
            n=float(v)
            if n.is_integer():return str(int(n))
        except (ValueError,TypeError):pass
        return str(v).strip()
    def key(x):return (norm_id(x.get('RestaurantID')),round(float(x['Lat']),7),round(float(x['Lon']),7),x['Category'])
    middle_real=[x for x in middle if 'void' not in x.get('Source','')]
    expected=[x for x in middle if (a/f'dataset/building_images_{platform}'/(x['Global_ID']+'.png')).is_file()]
    expected_real=[x for x in expected if 'void' not in x.get('Source','')]
    current_real=[x for x in current if 'void' not in x.get('Source','')]
    matches=collections.Counter(map(key,valid))==collections.Counter(map(key,middle_real))
    expected_ids=collections.Counter(x['Global_ID'] for x in expected)
    actual_ids=collections.Counter(x['Global_ID'] for x in current)
    return {'processed_input_rows':len(earlier),'coordinate_invalid':sum(x['reason']=='invalid_coordinates' for x in excluded),'outside_bbox':sum(x['reason']=='outside_registered_bbox' for x in excluded),'bbox_kept':len(valid),'intermediate_real':len(middle_real),'removed_real_missing_footprint':len(middle_real)-len(expected_real),'final_real':len(current_real),'intermediate_void':len(middle)-len(middle_real),'removed_void_missing_footprint':(len(middle)-len(middle_real))-(len(expected)-len(expected_real)),'final_void':len(current)-len(current_real),'processed_to_bbox_multiset_matches_intermediate':matches,'footprint_filtered_ids_match_final':expected_ids==actual_ids,'footprint_filtered_record_keys_match_final':collections.Counter(map(key,expected_real))==collections.Counter(map(key,current_real)),'exclusions':excluded,'input_hashes':{str(p):sha(p) for p in [upstream,intermediate]},'raw_collection_to_processed':'UNRESOLVED; processed input is not evidence of original collection completeness','land_filter':'prior rebuild manifest says unavailable; no land-polygon exclusion claimed'}


def run_audit(active,out):
    a=Path(active);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    all_summary={};inputs={};asset_cache={};asset_records=[]
    for platform in ('google_maps','foody'):
        path=a/f'dataset/processed/current_final/master_nodes_{platform}_clean_current.csv';inputs[str(path)]=sha(path)
        raw=read_csv(path);real=[x for x in raw if 'void' not in x.get('Source','').casefold()]
        rows=[]
        for row in real:
            ident=record_identity(platform,row)
            rows.append(dict(ident,entity_id=ident['record_id'],coords=(float(row['Lat']),float(row['Lon'])),raw_label=row.get('Category','')))
        if len({x['record_id'] for x in rows})!=len(rows):raise ValueError('Duplicate record IDs in snapshot')
        native=collections.Counter(x['duplicate_group_key'] for x in rows if x['native_audit_value'] is not None)
        split=None
        if platform=='google_maps':
            train,val=isolated_source_split(rows,42,.15);split={x['entity_id']:'source_train' for x in train};split.update({x['entity_id']:'source_val' for x in val})
            train_keys={x['duplicate_group_key'] for x in train};val_keys={x['duplicate_group_key'] for x in val}
            isolation={'seed':42,'rule':'sorted native-audit groups assigned by Random(42).random()<0.15; all group records travel together; no label or target dependency','source_train_records':len(train),'source_val_records':len(val),'record_overlap':len({x['entity_id'] for x in train}&{x['entity_id'] for x in val}),'duplicate_group_overlap':len(train_keys&val_keys),'input_records':len(rows),'preserved_records':len(train)+len(val),'source_category_counts':{'train':dict(collections.Counter(x['raw_label'] for x in train)),'val':dict(collections.Counter(x['raw_label'] for x in val))}}
            csv_out(out/'source_split_membership.csv',[{'record_id':x['record_id'],'native_audit_value':x['native_audit_value'],'duplicate_group_key':x['duplicate_group_key'],'split':split[x['record_id']]} for x in rows],['record_id','native_audit_value','duplicate_group_key','split'])
        coord=coordinate_audit(rows,split)
        identity={'records':len(rows),'unique_native_values':len(native),'duplicate_native_id_groups':sum(n>1 for n in native.values()),'records_in_duplicate_native_id_groups':sum(n for n in native.values() if n>1),'missing_native_values':sum(x['native_audit_value'] is None for x in rows),'unresolved_place_identity_records':len(rows),'verified_canonical_place_ids':0,'coordinate_audit':coord}
        if split:identity['split_isolation']=isolation
        dump(out/(platform+'_identity_audit.json'),identity)
        text_stats=collections.Counter();text_records=[];counterfactual_failures=[]
        for row,ident in zip(real,rows):
            text,audit=build_model_text(row);match=PATTERN.fullmatch(row.get('LLM_Input_Text',''))
            text_stats[audit['status']]+=1
            text_stats['legacy_explicit_category_segment']+=bool(match)
            text_stats['legacy_segment_equals_Category']+=bool(match and match['discarded_category'].strip()==row.get('Category','').strip())
            safe=counterfactual_separation(row)
            if not safe:counterfactual_failures.append(ident['record_id'])
            audit.update(record_id=ident['record_id'],text_mask=bool(text),counterfactual_invariant=safe,forbidden_marker_in_output=bool(text and forbidden_field_marker(text)))
            text_records.append(audit)
        with (out/(platform+'_text_fields.jsonl')).open('x',encoding='utf-8') as f:
            for x in text_records:f.write(json.dumps(x,ensure_ascii=True)+'\n')
        text_report={'platform':platform,'records':len(rows),'counts':dict(text_stats),'counterfactual_failures':counterfactual_failures,'forbidden_markers_after_reconstruction':sum(x['forbidden_marker_in_output'] for x in text_records),'raw_text_to_model_prohibited':True,'encoder_constructed':False,'allowed_spans':['template.name','template.price','template.rating','template.reviews'],'discarded':['template.category','Category','canonical_label','evaluation_label','Foody_label','taxonomy_mapping','mapping_type'],'upstream_generator_code':'UNRESOLVED; search found readers but no text-construction generator in available Python/notebooks','limitation':'Field separation and metadata mutation invariance are proven for this parser; cannot prove historical name/review text was never generated using labels. Natural category words in names/reviews remain legitimate content pending provenance.'}
        dump(out/(platform+'_text_audit.json'),text_report)
        counts=collections.Counter();per_record=[]
        image_dir=a/('dataset/poi_images_ggmap' if platform=='google_maps' else 'dataset/poi_images_foody');geom_dir=a/f'dataset/building_images_{platform}'
        def decoded(path,modality):
            if path is None:return {'path':None,'usable':False,'reason':'missing','modality':modality}
            key=(str(path),modality)
            if key not in asset_cache:
                pixels,info=load_asset(path,modality);info['asset_sha256']=sha(path) if Path(path).is_file() else None
                asset_cache[key]=info;asset_records.append(info)
            return asset_cache[key]
        for index,(row,ident) in enumerate(zip(real,rows)):
            legacy=image_candidates(image_dir,row.get('RestaurantID'))
            key=row.get('Global_ID') if platform=='google_maps' else row.get('RestaurantID')
            canonical=image_candidates(image_dir,key)
            legacy_info=[decoded(p,'image') for p in legacy];photo_info=[decoded(p,'image') for p in canonical]
            geom_path=geom_dir/(row['Global_ID']+'.png');geom=decoded(geom_path if geom_path.is_file() else None,'geometry')
            usable=[x['path'] if x['usable'] else None for x in photo_info]
            slots=(usable+[None]*5)[:5]
            counts['legacy_filename_matches']+=bool(legacy);counts['legacy_usable_records']+=any(x['usable'] for x in legacy_info)
            counts['canonical_filename_matches']+=bool(canonical);counts['canonical_usable_records']+=any(x is not None for x in slots)
            counts['missing_or_unusable_images']+=not any(x is not None for x in slots);counts['usable_geometry_records']+=geom['usable']
            counts['photo_decode_or_preprocess_failures']+=sum(not x['usable'] for x in photo_info);counts['geometry_decode_or_preprocess_failures']+=not geom['usable']
            per_record.append({'record_id':ident['record_id'],'image_assets':slots,'image_slot_mask':[x is not None for x in slots],'image_mask':any(x is not None for x in slots),'geometry_asset':geom['path'] if geom['usable'] else None,'geometry_mask':geom['usable'],'text_mask':text_records[index]['text_mask']})
            if (index+1)%500==0:print(platform,'decoded/preprocessed',index+1,'records',flush=True)
        with (out/(platform+'_modality_manifest.jsonl')).open('x',encoding='utf-8') as f:
            for x in per_record:f.write(json.dumps(x)+'\n')
        image_report={'platform':platform,'records':len(rows),'counts':dict(counts),'preprocessing_config_sha256':sha(CLIP_SPEC),'photo_preprocessing':'RGB, bicubic resize shortest side 224, center crop 224, cached CLIP normalization','geometry_preprocessing':'white alpha composite, RGB, bilinear resize 224x224, ImageNet normalization','no_synthetic_observations':True,'missing_assets':'null plus false mask; every input record retained','model_forward_calls':0,'pixels_are_not_embeddings':True,'legacy_mean_padding_note':'Legacy placeholder pooling is not reproduced; missing slots are excluded by the revision mask.'}
        dump(out/(platform+'_image_audit.json'),image_report)
        lineage_report=lineage(a,platform,raw);dump(out/(platform+'_lineage_audit.json'),lineage_report)
        label_counts=collections.Counter(row['Category'] for row in real)
        all_summary[platform]={'identity':identity,'text':text_report,'images':image_report,'lineage':{k:v for k,v in lineage_report.items() if k!='exclusions'},'raw_label_counts':dict(label_counts)}
    with (out/'decoded_assets.jsonl').open('x',encoding='utf-8') as f:
        for x in asset_records:f.write(json.dumps(x)+'\n')
    forbidden=[name for name in sys.modules if name=='torch' or name=='transformers' or name.startswith(('revision.pipeline','revision.encoder','revision.metrics','src.encoder','src.models'))]
    if forbidden:raise RuntimeError('Audit imported model/retrieval module: '+repr(forbidden))
    dump(out/'audit_summary.json',{'input_hashes':inputs,'domains':all_summary,'forbidden_modules_loaded':forbidden,'scope':'metadata/leakage/lineage/asset preprocessing only; zero embeddings, retrieval or model metrics'})
    return all_summary
