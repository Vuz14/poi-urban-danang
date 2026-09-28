"""Record identity and native-ID audit grouping. Neither asserts canonical places."""
import hashlib
import math
import random
from collections import defaultdict
from urllib.parse import quote


def record_identity(platform, row):
    gid=str(row.get('Global_ID','')).strip()
    if not gid or gid.casefold() in {'nan','none'}:
        raise ValueError('A stable Global_ID record key is required; native IDs are not place IDs')
    record_id=platform+':record:'+quote(gid,safe='')
    native=next((str(row[k]).strip() for k in ('Place_id','RestaurantID') if row.get(k) is not None and str(row[k]).strip().casefold() not in {'','nan','none'}),None)
    key=platform+':native-audit:'+hashlib.sha256(native.encode()).hexdigest() if native else record_id
    return {'record_id':record_id,'native_audit_value':native,'duplicate_group_key':key,'identity_status':'unresolved_place_identity'}


def isolated_source_split(rows, seed=42, fraction=.15):
    if not 0<fraction<1: raise ValueError('Invalid source validation fraction')
    if len({x['entity_id'] for x in rows})!=len(rows): raise ValueError('Duplicate record IDs')
    units=defaultdict(list)
    for row in rows: units[row.get('duplicate_group_key',row['entity_id'])].append(row)
    rng=random.Random(seed); train=[];val=[]
    for key,unit in sorted(units.items()):
        (val if rng.random()<fraction else train).extend(unit)
    # No row moves or entity merges to force class proportions; report actual imbalance.
    return sorted(train,key=lambda x:x['entity_id']),sorted(val,key=lambda x:x['entity_id'])
