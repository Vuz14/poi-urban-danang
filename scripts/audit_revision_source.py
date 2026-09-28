"""Source-only evidence regeneration; never reads Foody data."""
import argparse
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from revision.guards import source_only
from revision.data import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'research/revision'): p.error('Output must be in isolated research/revision')
    with source_only():
        registry=json.loads((ROOT/'configs/revision/registry.json').read_text())
        source=Path(registry['source_csv']);base=source.parents[3]
        with source.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        real=[x for x in rows if 'void' not in x.get('Source','').casefold()]
        images={x.name for x in (base/'dataset/poi_images_ggmap').iterdir() if x.is_file()}
        geometry={x.name for x in (base/'dataset/building_images_google_maps').iterdir() if x.is_file()}
        def matched(key): return any(x in images for x in [key+'.jpg',*[key+'_'+str(i)+'.jpg' for i in range(1,6)]])
        native=collections.Counter(x['RestaurantID'] for x in real);coords=collections.Counter((x['Lat'],x['Lon']) for x in real)
        report={'command':sys.argv,'script_sha256':sha256(__file__),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_path':str(source),'source_sha256':sha256(source),'real_pois':len(real),'voids':len(rows)-len(real),'raw_categories':len({x['Category'] for x in real}),'nonempty_text':sum(bool(x['LLM_Input_Text'].strip()) for x in real),'legacy_image_matches':sum(matched(x['RestaurantID'].replace(':','_')) for x in real),'canonical_image_matches':sum(matched(x['Global_ID']) for x in real),'geometry_filename_matches':sum(x['Global_ID']+'.png' in geometry for x in real),'duplicate_native_id_groups':sum(n>1 for n in native.values()),'rows_in_duplicate_native_id_groups':sum(n for n in native.values() if n>1),'unique_native_ids':len(native),'duplicate_coordinate_groups':sum(n>1 for n in coords.values()),'rows_in_duplicate_coordinate_groups':sum(n for n in coords.values() if n>1),'target_accessed':False,'interpretation':'Filename coverage only; duplicate identities block training; no automatic merging.'}
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
        print(json.dumps(report,indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
