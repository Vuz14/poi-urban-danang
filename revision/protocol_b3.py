"""Conditional evidence gate; user-authorized limitations are not fabricated approvals."""
import csv,json,hashlib
from pathlib import Path

def conditional_gate(root,gate,registry):
    errors=[]
    if gate.get('status')!='CONDITIONAL_PASS':errors.append('Conditional gate not passed')
    if registry.get('primary_mapping_stratum')!='strict' or registry.get('secondary_mapping_strata')!=['strict+broad']:errors.append('Invalid strata')
    for rel,expected in gate.get('artifact_hashes',{}).items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:errors.append('Artifact mismatch: '+rel)
    for key,n in [('mapping',126),('target_mapping',18)]:
        with (root/registry[key]).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=n or len({x['raw_label'] for x in rows})!=n:errors.append('Incomplete mapping: '+key)
        for x in rows:
            if x['mapping_type'] not in {'strict','broad','weak','fallback'} or not x.get('rationale') or not x.get('evidence'):errors.append('Unauditable mapping')
            if x.get('manually_validated')!='false':errors.append('Unsupported manual validation')
            if x['mapping_type']=='strict' and x['canonical_group'] in ('','unmapped','UNRESOLVED'):errors.append('Unmapped strict label')
    required=['no_raw_data_release','native_only_split_isolation','proximity_unresolved','unverified_provenance_disclosed']
    if not all(gate.get('conditions',{}).get(k) is True for k in required):errors.append('Missing conditional limitations')
    if not gate.get('artifact_hashes'):errors.append('Missing artifact pins')
    return errors
