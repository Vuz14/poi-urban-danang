"""Metadata eligibility masks; never concatenate labels into model inputs."""
from revision.grouping import label_info

STRATA={'strict':{'strict'},'strict_broad':{'strict','broad'},'all':{'strict','broad','weak','fallback'}}

def supervision_label(row,stratum='strict'):
    return row['label'] if row.get('mapping_type') in STRATA[stratum] and row.get('label') not in {'unmapped','UNRESOLVED',''} else 'UNRESOLVED'

def supervision_group_label(rows,stratum='strict'):
    if any(supervision_label(x,stratum)=='UNRESOLVED' for x in rows):return None
    return label_info([x['label'] for x in rows])[0]

def apply_stratum(groups,lookup,stratum='strict'):
    if stratum not in STRATA:raise ValueError('Unknown preregistered stratum')
    result=[]
    for group in groups:
        item=dict(group)
        if any(lookup[e].get('mapping_type') not in STRATA[stratum] or lookup[e].get('label') in {'unmapped','UNRESOLVED',''} for e in group['member_ids']):
            item['exclusion_reason']=item.get('exclusion_reason') or 'mapping_stratum_exclusion'
        item['mapping_stratum']=stratum
        item['member_mapping_types']=[lookup[e].get('mapping_type') for e in group['member_ids']]
        result.append(item)
    return result
