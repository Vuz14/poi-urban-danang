"""Field-boundary reconstruction; never feed the mixed legacy template to an encoder."""
import hashlib
import re
import unicodedata

# Exact delimiters observed in both snapshots; missing/ambiguous grammar fails closed.
NAME = "T\u00ean \u0111\u1ecba \u0111i\u1ec3m: "
CATEGORY = ". Danh m\u1ee5c: "
PRICE = ". M\u1ee9c gi\u00e1: "
RATING = ". \u0110\u00e1nh gi\u00e1: "
REVIEWS = ". B\u00ecnh lu\u1eadn c\u1ee7a kh\u00e1ch: "
PATTERN = re.compile(r'\A'+re.escape(NAME)+r'(?P<name>.*?)'+re.escape(CATEGORY)+r'(?P<discarded_category>.*?)'+re.escape(PRICE)+r'(?P<price>.*?)'+re.escape(RATING)+r'(?P<rating>.*?)'+re.escape(REVIEWS)+r'(?P<reviews>.*)\Z',re.DOTALL)
ALLOWED = ('name','price','rating','reviews')
FORBIDDEN_FIELDS = ('Category','category','canonical_label','evaluation_label','Foody_label','mapping_type','taxonomy_mapping','label','raw_label')

def normalized(value):
    value=unicodedata.normalize('NFKD',str(value)).casefold().replace('\u0111','d')
    return ''.join(x for x in value if not unicodedata.combining(x))


def forbidden_field_marker(value):
    value=normalized(value)
    return re.search(r'\b(?:danh\s+muc|category|canonical[_\s-]*(?:label|group)|evaluation[_\s-]*label|foody[_\s-]*(?:label|category)|taxonomy(?:[_\s-]*mapping)?|mapping[_\s-]*type|source[_\s-]*category|label)\s*[:=]',value) is not None


def build_model_text(row, excluded_fields=()):
    """Read only template spans; ignore every metadata field, including label values.

    Natural venue/category words in a name/review are not removed. Metadata fields
    are excluded structurally, never by replacing the current ground-truth value.
    """
    raw=row.get('LLM_Input_Text')
    raw='' if raw is None else str(raw)
    audit={'policy':'allowlisted_template_spans_v1','input_field':'LLM_Input_Text','accepted_fields':[], 'discarded_fields':['template.category',*FORBIDDEN_FIELDS], 'raw_sha256':hashlib.sha256(raw.encode()).hexdigest()}
    match=PATTERN.fullmatch(raw)
    if not match or any(raw.count(marker)!=1 for marker in (NAME,CATEGORY,PRICE,RATING,REVIEWS)):
        return None,dict(audit,status='unrecognized_or_ambiguous_template',output_sha256=None)
    if set(excluded_fields)-set(ALLOWED): raise ValueError('Unknown excluded text field')
    fields={k:match[k].strip() for k in ALLOWED if k not in excluded_fields}
    audit['policy_excluded_fields']=list(excluded_fields)
    if any(forbidden_field_marker(value) for value in fields.values()):
        return None,dict(audit,status='metadata_marker_in_allowed_span',output_sha256=None)
    text='\n'.join(k+': '+fields[k] for k in ALLOWED if fields.get(k))
    audit['accepted_fields']=['template.'+k for k in ALLOWED if fields.get(k)]
    audit['discarded_category_sha256']=hashlib.sha256(match['discarded_category'].encode()).hexdigest()
    return text or None,dict(audit,status='reconstructed' if text else 'empty',output_sha256=hashlib.sha256(text.encode()).hexdigest() if text else None)


def counterfactual_separation(row):
    before,audit=build_model_text(row)
    mutated=dict(row)
    for field in FORBIDDEN_FIELDS: mutated[field]='FORBIDDEN_METADATA_SENTINEL'
    match=PATTERN.fullmatch(str(row.get('LLM_Input_Text','')))
    if match:
        raw=row['LLM_Input_Text'];a,b=match.span('discarded_category')
        mutated['LLM_Input_Text']=raw[:a]+'FORBIDDEN_METADATA_SENTINEL'+raw[b:]
    after,_=build_model_text(mutated)
    return before==after and (after is None or 'FORBIDDEN_METADATA_SENTINEL' not in after)
