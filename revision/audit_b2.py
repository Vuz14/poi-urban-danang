"""Phase B.2 metadata-only coordinate triage and conservative text lineage."""
import csv
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from collections import Counter, defaultdict
from pathlib import Path
from revision.grouping import haversine
from revision.identity import record_identity
from revision.text_policy import PATTERN, ALLOWED

BINS = ('exact', '0-5m', '5-10m', '10-25m', '25-50m', '>50m')
DECISIONS = ('verified_duplicate', 'distinct_co_located_business', 'coordinate_assignment_artifact', 'unresolved')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(obj, f, indent=2, ensure_ascii=True, allow_nan=False)

def write_csv(path, rows, fields):
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def distance_bin(d):
    if not math.isfinite(d) or d < 0: raise ValueError('Invalid distance')
    if d == 0: return 'exact'
    for edge, label in ((5, '0-5m'), (10, '5-10m'), (25, '10-25m'), (50, '25-50m')):
        if d <= edge: return label
    return '>50m'

def isolation_proof(membership, decisions=()):
    """Fail closed on cross-split transitive native/verified components. Never move rows.

    A verified link requires an explicit human attestation with evidence, not a
    similarity threshold. Evidence authenticity still requires human review.
    """
    by_id = {r['record_id']: r for r in membership}
    if len(by_id) != len(membership): raise ValueError('Repeated record ID')
    if any(r['split'] not in ('source_train', 'source_val') for r in membership): raise ValueError('Invalid split')
    parent = {k: k for k in by_id}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a,b)] = min(a,b)
    units = {}
    for r in membership:
        k = r['duplicate_group_key']
        if not k: raise ValueError('Missing audit key')
        if k in units: union(r['record_id'], units[k])
        else: units[k] = r['record_id']
    verified = 0
    for r in decisions:
        decision = r.get('reviewer_decision') or 'unresolved'
        if decision not in DECISIONS: raise ValueError('Unknown review decision')
        a, b = r['left_record_id'], r['right_record_id']
        if a not in by_id or b not in by_id or a == b: raise ValueError('Invalid pair IDs')
        if decision != 'unresolved' and not all(str(r.get(k, '')).strip() for k in ('reviewer', 'reviewed_at', 'review_evidence')):
            raise ValueError('Decision lacks human evidence')
        if decision == 'verified_duplicate': union(a,b); verified += 1
    splits = defaultdict(set)
    for k, r in by_id.items(): splits[find(k)].add(r['split'])
    crossing = sorted(k for k,v in splits.items() if len(v) > 1)
    if crossing: raise ValueError('BLOCKED: verified/native component crosses splits: '+','.join(crossing))
    return {'records_preserved': len(by_id), 'components': len(splits), 'verified_duplicate_links': verified,
            'cross_split_components': 0, 'status': 'PASS', 'scope': 'Supplied native groups and human-verified links only; unresolved pairs are NOT certified distinct.'}

def native(row):
    # Exact strings are lineage candidate keys, never assertions of place identity.
    return str(row.get('RestaurantID') or row.get('place_id') or '').strip()

def lineage_key(row, platform):
    value = native(row)
    # Only Foody numeric serialization is normalized, for candidate tracing only.
    if platform == 'foody' and re.fullmatch(r'[0-9]+(?:\.0+)?', value):
        return str(int(Decimal(value)))
    return value


def text_lineage(active, out, inputs):
    summaries = {}
    fields = ['platform','record_id','field','current_span_sha256','stage','stage_path','candidate_rows','exact_span_rows','matching_row_numbers','evidence_status','raw_component_field','raw_component_exact_rows','collection_origin_status']
    with (out/'text_field_lineage.csv').open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for platform, early_name, processed_name in [('google_maps','poi_data_ggmap.csv','poi_processed_gmap.csv'),('foody','poi_data_foody.csv','poi_processed_foody.csv')]:
            stages = [('earliest_available_candidate', active/'dataset/processed'/early_name), ('processed',active/'dataset/processed'/processed_name), ('clean_v2c',active/f'dataset/processed/clean_v2/master_nodes_{platform}_clean_v2_20260726_clean_v2c.csv'), ('current_final',active/f'dataset/processed/current_final/master_nodes_{platform}_clean_current.csv')]
            indexed = []; stats = Counter()
            for stage,p in stages:
                inputs[str(p)] = sha(p); rows = read_csv(p); index = defaultdict(list)
                for n,r in enumerate(rows,2): index[lineage_key(r,platform)].append((n,r))
                indexed.append((stage,p,index,rows))
            current = [r for r in indexed[-1][3] if 'void' not in r.get('Source','').casefold()]
            components = {'name':'name' if platform=='google_maps' else 'Name', 'price':'price_range' if platform=='google_maps' else 'Price', 'rating':'rating' if platform=='google_maps' else 'Rating', 'reviews':'aggregated_reviews', 'discarded_category':'category' if platform=='google_maps' else 'Category'}
            for r in current:
                rid = record_identity(platform,r)['record_id']; match = PATTERN.fullmatch(r.get('LLM_Input_Text',''))
                for field in (*ALLOWED,'discarded_category'):
                    value = match[field].strip() if match else None
                    earliest = None
                    for stage,p,index,_ in indexed:
                        candidates = index.get(lineage_key(r,platform),[]) if native(r) else []
                        # Later Global_ID identity narrows candidates without declaring a place.
                        if stage in ('clean_v2c','current_final'): candidates = [(n,x) for n,x in candidates if x.get('Global_ID') == r['Global_ID']]
                        exact=[]; raw_exact=[]
                        for n,x in candidates:
                            m=PATTERN.fullmatch(x.get('LLM_Input_Text',''))
                            if value is not None and m and m[field].strip()==value: exact.append(n)
                            if value is not None and components[field] in x and x[components[field]].strip()==value: raw_exact.append(n)
                        status = 'no_confirmed_match' if not exact else ('unique_candidate_content_match' if len(candidates)==1 else 'ambiguous_candidate_content_match')
                        if exact and earliest is None: earliest=stage
                        stats[stage+':'+field+':'+status]+=1
                        writer.writerow(dict(platform=platform,record_id=rid,field=field,current_span_sha256=hashlib.sha256(value.encode()).hexdigest() if value is not None else '',stage=stage,stage_path=str(p),candidate_rows=len(candidates),exact_span_rows=len(exact),matching_row_numbers=';'.join(map(str,exact)),evidence_status=status,raw_component_field=components[field],raw_component_exact_rows=len(raw_exact),collection_origin_status='UNVERIFIED'))
                    stats['earliest_content_match:'+field+':'+str(earliest)]+=1
            summaries[platform]={'real_records':len(current),'counts':dict(stats),'stage_paths':[str(p) for _,p in stages], 'interpretation':'Earliest available content match, not verified collection or generation lineage. Native-ID matches are candidate associations only; ambiguous matches remain explicit. No timestamp ordering inferred.'}
    write_json(out/'text_lineage_summary.json',summaries)
    return summaries

def run(active, root, out):
    out.mkdir(parents=True,exist_ok=False); inputs={}
    split_path=root/'research/revision/phase_b1/audit_20260928_b1/source_split_membership.csv'
    inputs[str(split_path)]=sha(split_path); membership=read_csv(split_path)
    source=active/'dataset/processed/current_final/master_nodes_google_maps_clean_current.csv'
    inputs[str(source)]=sha(source); all_rows=read_csv(source)
    rows={record_identity('google_maps',r)['record_id']:r for r in all_rows if 'void' not in r.get('Source','').casefold()}
    assert len(rows)==len(membership) and set(rows)=={r['record_id'] for r in membership}
    proof=isolation_proof(membership)
    train=sorted(r['record_id'] for r in membership if r['split']=='source_train')
    val=sorted(r['record_id'] for r in membership if r['split']=='source_val')
    coords={k:(float(r['Lat']),float(r['Lon'])) for k,r in rows.items()}
    if any(not(-90<=a<=90 and -180<=b<=180) for a,b in coords.values()): raise ValueError('Invalid coordinates')
    write_csv(out/'source_records.csv', [dict(record_id=k,Global_ID=r['Global_ID'],native_audit_value=native(r),Lat=r['Lat'],Lon=r['Lon'],name=(PATTERN.fullmatch(r.get('LLM_Input_Text',''))['name'] if PATTERN.fullmatch(r.get('LLM_Input_Text','')) else ''),split=next(m['split'] for m in membership if m['record_id']==k)) for k,r in sorted(rows.items())], ['record_id','Global_ID','native_audit_value','Lat','Lon','name','split'])
    counts=Counter({b:0 for b in BINS}); candidate_count=0
    qfields=['left_record_id','right_record_id','distance_m','distance_bin','classification','rationale','reviewer_decision','review_evidence','reviewer','reviewed_at']
    with (out/'coordinate_human_review_queue.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=qfields);w.writeheader()
        for a in train:
            for b in val:
                d=haversine(coords[a],coords[b]); label=distance_bin(d);counts[label]+=1
                if d<=50:
                    candidate_count+=1
                    w.writerow(dict(left_record_id=a,right_record_id=b,distance_m=repr(d),distance_bin=label,classification='unresolved',rationale='Proximity alone cannot distinguish duplicate, co-location, or assignment artifact; no signed pair evidence.'))
    assert sum(counts.values())==len(train)*len(val)
    # Current queue is intentionally unreviewed; validate it without inventing decisions.
    proof=isolation_proof(membership,read_csv(out/'coordinate_human_review_queue.csv'))
    write_json(out/'split_isolation_proof.json',proof)
    prior=active/'human_review/coordinate_large_group_review_sheet.csv';inputs[str(prior)]=sha(prior)
    old=read_csv(prior)
    summary={'source_train':len(train),'source_val':len(val),'all_source_rows_including_voids_preserved':len(all_rows),'source_poi_records_preserved':len(rows),'cross_split_pairs':sum(counts.values()),'distance_bins':dict(counts),'bin_rule':'exact=0; otherwise (0,5], (5,10], (10,25], (25,50], (50,infinity), metres; no rounding before binning','candidate_rule':'All cross-split pairs <=50m; no top-k truncation. >50m pairs exhaustively counted, not asserted distinct; reproducible from source_records and saved split.','candidate_classifications':{'verified_duplicate':0,'distinct_co_located_business':0,'coordinate_assignment_artifact':0,'unresolved':candidate_count},'far_pairs_identity_status':'unresolved / not proximity candidates','prior_review_rows':len(old),'prior_signed_review_rows':sum(bool(r.get('reviewer_id') and r.get('reviewed_at') and r.get('group_interpretation')) for r in old),'split_policy':'B.1 assignments unchanged. Native IDs only audit/split-isolation keys; zero human-verified duplicates available. Any future verified cross-split/transitive component fails closed; a reviewed split revision is then required. No row merge/delete/jitter.'}
    write_json(out/'coordinate_triage_summary.json',summary)
    lineage=text_lineage(active,out,inputs)
    raw_text_origins(active,out,inputs)
    assert all(sha(Path(p))==v for p,v in inputs.items())
    write_json(out/'input_hashes.json',inputs)
    return summary,lineage


def raw_text_origins(active,out,inputs):
    """Read local raw Foody metadata, never execute its collector/preprocessor."""
    rest=active/'dataset/raw/restaurant_FINAL.csv'; reviews=active/'dataset/raw/reviews_FINAL.csv'
    inputs[str(rest)]=sha(rest);inputs[str(reviews)]=sha(reviews)
    raw=defaultdict(list);rev=defaultdict(list)
    for n,r in enumerate(read_csv(rest),2):raw[lineage_key(r,'foody')].append((n,r))
    for n,r in enumerate(read_csv(reviews),2):rev[lineage_key(r,'foody')].append((n,r))
    current=read_csv(active/'dataset/processed/current_final/master_nodes_foody_clean_current.csv')
    output=[];counts=Counter()
    for r in current:
        if 'void' in r.get('Source','').casefold():continue
        key=lineage_key(r,'foody');candidates=raw.get(key,[]);comments=rev.get(key,[])
        m=PATTERN.fullmatch(r.get('LLM_Input_Text',''))
        for field,col in [('name','Name'),('price','Price'),('discarded_category','Category'),('rating','Rating'),('reviews','Comment')]:
            span=m[field].strip() if m else None
            exact=[];derived=[]
            if field=='reviews':
                # Mirrors observed preprocessed.py whitespace cleanup and group concatenation.
                # Missing comments map to literal nan in the historical astype(str) path.
                joined=' | '.join(re.sub(r'\s+',' ',x.get('Comment','') or 'nan').strip() for _,x in comments)
                if comments and span==joined:derived=[n for n,_ in comments]
                exact=[n for n,x in comments if span is not None and x.get('Comment','').strip()==span]
            else:
                for n,x in candidates:
                    if span is not None and x.get(col,'').strip()==span:exact.append(n)
                    if field=='rating':
                        try:rating=float(x.get('Rating','').replace(',','.'))
                        except ValueError:rating=0.0
                        if not math.isfinite(rating):rating=0.0
                        expected=str(rating)+'/5 ('+str(sum(bool(v.get('ReviewID')) for _,v in comments))+' l\u01b0\u1ee3t \u0111\u00e1nh gi\u00e1)'
                        if span==expected:derived.append(n)
            status='raw_content_match' if exact else 'documented_transform_content_match' if derived else 'unresolved'
            counts[field+':'+status]+=1
            output.append(dict(record_id=record_identity('foody',r)['record_id'],field=field,raw_path=str(reviews if field=='reviews' else rest),raw_field=col,raw_candidate_rows=len(comments if field=='reviews' else candidates),exact_row_numbers=';'.join(map(str,exact)),transform_row_numbers=';'.join(map(str,derived)),status=status,origin_verified=False))
    write_csv(out/'foody_raw_text_component_lineage.csv',output,list(output[0]))
    scripts=['dataset/processed/preprocessed.py','dataset/processed/prepare_data.py','dataset/processed/fix_coords_ggmap.py','dataset/raw/crawl_danang_ggmap_1.py','dataset/raw/crawler_foody.py']
    evidence=[]
    needles=('LLM_Input_Text','aggregated_reviews','lat_scan','lng_scan','summarization','summary_text','RestaurantID','geocode(')
    for name in scripts:
        p=active/name;inputs[str(p)]=sha(p)
        lines=[{'line':i,'text':line} for i,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if any(k in line for k in needles)]
        evidence.append({'path':str(p),'sha256':inputs[str(p)],'static_excerpts':lines,'executed':False,'historical_execution_proven':False})
    write_json(out/'static_lineage_evidence.json',evidence)
    write_json(out/'raw_text_lineage_summary.json',{'foody_field_counts':dict(counts),'raw_rows':sum(map(len,raw.values())),'raw_reviews':sum(map(len,rev.values())),'normalization':'Foody integer-valued native-ID serialization only (1036.0 -> 1036) for lineage candidates; no source identity/split changes. Exact spans stripped at boundaries, review derivation explicitly whitespace-normalized as in static preprocessed.py.','limitations':['Raw file names do not prove original platform collection integrity, dates or permission.','Static scripts show possible transformations, not execution receipts.','prepare_data.py can summarize the entire category-containing template; no execution evidence proves whether this ran.','Google earliest available text is poi_data_ggmap.csv; prior review aggregation/template generation source not located in inspected dataset scripts.','Google crawler assigns scan lat/lng; linkage of that execution to current rows is unverified. Do not automatically label pairs as coordinate artifacts.']})
