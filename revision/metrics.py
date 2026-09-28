"""Auditable group retrieval. No data loading and no model imports."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def cosine_distance(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Mismatched or empty embedding")
    if not all(math.isfinite(float(x)) for x in [*a, *b]):
        raise ValueError("Nonfinite embedding")
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
    if not na or not nb:
        raise ValueError("Zero embedding")
    return max(0.0, min(2.0, 1-sum(x*y for x,y in zip(a,b))/(na*nb)))


def evaluate(groups, embeddings, k=5):
    if k != 5 or len({g['group_id'] for g in groups}) != len(groups):
        raise ValueError("Registered k must equal 5; group IDs must be unique")
    valid = []
    records = []
    for g in sorted(groups, key=lambda x: x['group_id']):
        record = dict(g, ranked_candidate_ids=[], ranked_distances=[], candidate_exclusions=[], metric_contribution=None)
        if not record['exclusion_reason']:
            try:
                cosine_distance(embeddings[g['group_id']], embeddings[g['group_id']])
            except (KeyError, ValueError):
                record['exclusion_reason'] = 'invalid_embedding'
        records.append(record)
        if not record['exclusion_reason']:
            valid.append(record)
    support_before = Counter(g['label'] for g in valid)
    # Freeze the candidate pool before query-specific exclusions.
    for q in valid:
        candidates = []
        for c in valid:
            reason = 'self' if c['group_id'] == q['group_id'] else 'shared_member' if set(c['member_ids']) & set(q['member_ids']) else None
            if reason:
                q['candidate_exclusions'].append({'group_id':c['group_id'], 'reason':reason})
            else:
                candidates.append((cosine_distance(embeddings[q['group_id']], embeddings[c['group_id']]), c['group_id'], c['label']))
        candidates.sort(key=lambda c:(c[0],c[1]))
        q['ranked_candidate_ids'] = [c[1] for c in candidates]
        q['ranked_distances'] = [c[0] for c in candidates]
        relevant = sum(c[2] == q['label'] for c in candidates)
        retrieved = sum(c[2] == q['label'] for c in candidates[:k])
        q['eligible_relevant_count'] = relevant
        if relevant == 0:
            q['exclusion_reason'] = 'singleton_class' if support_before[q['label']] == 1 else 'no_relevant_after_overlap_exclusion'
        else:
            q['metric_contribution'] = {'hit_at_5':int(retrieved>0), 'recall_at_5':retrieved/relevant, 'retrieved_relevant':retrieved, 'eligible_relevant':relevant}
    eligible = [q for q in records if q['metric_contribution'] is not None]
    per_class = {}
    for label in sorted({q['label'] for q in eligible}):
        qs = [q['metric_contribution'] for q in eligible if q['label']==label]
        per_class[label] = {'support':len(qs), 'hit_at_5':sum(x['hit_at_5'] for x in qs)/len(qs), 'recall_at_5':sum(x['recall_at_5'] for x in qs)/len(qs)}
    contrib = [q['metric_contribution'] for q in eligible]
    summary = {'k':k, 'total_groups':len(groups), 'eligible_queries':len(eligible), 'excluded_groups':len(groups)-len(eligible), 'exclusion_counts':dict(Counter(q['exclusion_reason'] for q in records if q['exclusion_reason'])), 'per_class_support_before_query_exclusions':dict(support_before), 'per_class':per_class,
      'micro_hit_at_5':sum(x['hit_at_5'] for x in contrib)/len(contrib) if contrib else None,
      'macro_hit_at_5':sum(x['hit_at_5'] for x in per_class.values())/len(per_class) if per_class else None,
      'micro_recall_at_5':sum(x['retrieved_relevant'] for x in contrib)/sum(x['eligible_relevant'] for x in contrib) if contrib else None,
      'macro_recall_at_5':sum(x['recall_at_5'] for x in per_class.values())/len(per_class) if per_class else None,
      'mean_query_recall_at_5':sum(x['recall_at_5'] for x in contrib)/len(contrib) if contrib else None}
    ids = [q['group_id'] for q in eligible]
    labels = [q['label'] for q in eligible]
    summary['silhouette'] = {'value':None, 'metric':'cosine', 'retained_ids':ids, 'reason':'requires 2 <= number of labels < number of retained groups'}
    if 2 <= len(set(labels)) < len(labels):
        from sklearn.metrics import silhouette_score
        summary['silhouette'].update(value=float(silhouette_score([embeddings[x] for x in ids],labels,metric='cosine')), reason=None)
    return {'summary':summary,'queries':records}


def persist(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with (directory/'queries.jsonl').open('x',encoding='utf-8') as f:
        for q in report['queries']:
            f.write(json.dumps(q,ensure_ascii=False,allow_nan=False)+'\n')
    with (directory/'metrics.json').open('x',encoding='utf-8') as f:
        json.dump(report['summary'],f,indent=2,allow_nan=False)
