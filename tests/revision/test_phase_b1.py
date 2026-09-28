"""Synthetic-only B.1 tests: no actual source/target files, models or retrieval."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from revision.text_policy import build_model_text,counterfactual_separation,NAME,CATEGORY,PRICE,RATING,REVIEWS,FORBIDDEN_FIELDS
from revision.identity import record_identity,isolated_source_split
from revision.assets import load_asset,image_candidates
from revision.data import batch_modalities
from revision.cohorts import apply_stratum,supervision_label,supervision_group_label
from revision.audit_b1 import coordinate_audit

ROOT=Path(__file__).resolve().parents[2]

def template(category='LABEL',review='coffee tastes good'):
    return NAME+'a cafe'+CATEGORY+category+PRICE+'10'+RATING+'4'+REVIEWS+review

class TextSeparationTests(unittest.TestCase):
    def test_all_metadata_mutations_leave_text_unchanged(self):
        row={'LLM_Input_Text':template()};expected,audit=build_model_text(row)
        self.assertIsNotNone(expected);self.assertNotIn('LABEL',expected)
        for field in (*FORBIDDEN_FIELDS,'canonical_group','source_category','target_taxonomy','unlisted_metadata'):
            mutated=dict(row);mutated[field]='FORBIDDEN_SENTINEL'
            self.assertEqual(build_model_text(mutated)[0],expected)
        self.assertTrue(counterfactual_separation(row))
    def test_template_category_mutation_invariant_on_both_platforms(self):
        for platform in ('google_maps','foody'):
            a={'LLM_Input_Text':template('CATEGORY_A'),'Source':platform,'Category':'A'}
            b={'LLM_Input_Text':template('CATEGORY_B'),'Source':platform,'Category':'B'}
            self.assertEqual(build_model_text(a)[0],build_model_text(b)[0])
    def test_unknown_and_ambiguous_templates_are_missing(self):
        self.assertIsNone(build_model_text({'LLM_Input_Text':'raw mixed category text'})[0])
        self.assertIsNone(build_model_text({'LLM_Input_Text':template()+CATEGORY+'second category'})[0])
    def test_forbidden_field_marker_in_review_is_not_passed(self):
        row={'LLM_Input_Text':template(review='canonical_label: SECRET')}
        self.assertIsNone(build_model_text(row)[0])
    def test_natural_venue_words_not_removed_by_ground_truth(self):
        text,_=build_model_text({'LLM_Input_Text':template(category='cafe',review='This cafe serves coffee'),'Category':'cafe'})
        self.assertIn('This cafe serves coffee',text)
    def test_batch_forwards_only_reconstructed_text(self):
        text,_=build_model_text({'LLM_Input_Text':template(),'Category':'SECRET'})
        row={'entity_id':'fixture:1','image_key':None,'geometry_key':None,'text':text,'Category':'SECRET','canonical_label':'SECRET'}
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            args,errors=batch_modalities([row],tmp,tmp,'cpu')
        self.assertEqual(args['texts'],[text]);self.assertNotIn('SECRET',args['texts'][0]);self.assertTrue(args['modality_masks']['text'].item())

class DuplicateControlTests(unittest.TestCase):
    def make_rows(self):
        rows=[]
        for i in range(100):
            raw={'Global_ID':'row'+str(i),'RestaurantID':'shared'+str(i//3)};ident=record_identity('google_maps',raw)
            rows.append(dict(ident,entity_id=ident['record_id'],raw_label='A' if i%2 else 'B',coords=(16,108)))
        return rows
    def test_native_is_audit_key_not_record_or_place_id(self):
        rows=self.make_rows();self.assertNotEqual(rows[0]['record_id'],rows[1]['record_id']);self.assertEqual(rows[0]['duplicate_group_key'],rows[1]['duplicate_group_key'])
        self.assertEqual(rows[0]['identity_status'],'unresolved_place_identity')
        with self.assertRaises(ValueError):record_identity('google_maps',{'RestaurantID':'native_only'})
    def test_groups_never_cross_and_no_rows_lost(self):
        rows=self.make_rows();a,b=isolated_source_split(rows)
        self.assertFalse({x['duplicate_group_key'] for x in a}&{x['duplicate_group_key'] for x in b})
        self.assertEqual(len(a)+len(b),100)
        self.assertEqual({x['record_id'] for x in a+b},{x['record_id'] for x in rows})
    def test_order_and_category_independent_split(self):
        rows=self.make_rows();a,b=isolated_source_split(rows)
        altered=[dict(x,raw_label='FORBIDDEN_SELECTION_LABEL') for x in rows[::-1]];c,d=isolated_source_split(altered)
        self.assertEqual([x['record_id'] for x in a],[x['record_id'] for x in c]);self.assertEqual([x['record_id'] for x in b],[x['record_id'] for x in d])
    def test_near_coordinates_are_separate_audit_not_merge(self):
        rows=[{'entity_id':'a','coords':(16,108)},{'entity_id':'b','coords':(16,108)},{'entity_id':'c','coords':(16.00001,108)}]
        result=coordinate_audit(rows,{'a':'train','b':'val','c':'train'},10)
        self.assertEqual(result['exact_coordinate_groups'],1);self.assertEqual(result['near_duplicate_components'],1)
        self.assertEqual(result['near_duplicate_pairs_including_zero'],3);self.assertEqual(result['nonzero_near_duplicate_pairs'],2);self.assertEqual(len(rows),3)

class ImageMetadataTests(unittest.TestCase):
    def test_missing_and_corrupt_stay_null_masked(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            bad=Path(tmp)/'bad.jpg';bad.write_bytes(b'not image')
            self.assertIsNone(load_asset(None,'image')[0]);self.assertIsNone(load_asset(bad,'image')[0])
            rows=[{'entity_id':'fixture:1','image_key':'bad','geometry_key':None,'text':None}]
            args,errors=batch_modalities(rows,tmp,tmp,'cpu')
            self.assertFalse(args['modality_masks']['image'].item());self.assertEqual(args['modality_masks']['image_assets'],[[None]*5]);self.assertFalse(args['modality_masks']['text'].item());self.assertEqual(len(errors),1)
    def test_decode_preprocessing_finite_and_clip_normalization(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            path=Path(tmp)/'red.png';Image.new('RGB',(19,11),(255,0,0)).save(path)
            pixels,info=load_asset(path,'image');self.assertTrue(info['usable']);self.assertEqual(pixels.shape,(3,224,224));self.assertTrue(np.isfinite(pixels).all())
            spec=json.loads((ROOT/'research/revision/phase_b1/clip_preprocessor_config.json').read_text())
            expected=(np.array([1.,0.,0.])-spec['image_mean'])/spec['image_std']
            np.testing.assert_allclose(pixels[:,0,0],expected,rtol=1e-6)
    def test_no_prefix_asset_aliasing(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            Image.new('RGB',(2,2)).save(Path(tmp)/'id_rogue.jpg')
            self.assertEqual(image_candidates(tmp,'id'),[])
    def test_geometry_alpha_is_composited_not_fake_observation(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            path=Path(tmp)/'transparent.png';Image.new('RGBA',(3,3),(0,0,0,0)).save(path)
            pixels,info=load_asset(path,'geometry');self.assertTrue(info['usable'])
            np.testing.assert_allclose(pixels[:,0,0],(np.ones(3)-[.485,.456,.406])/[.229,.224,.225],rtol=1e-6)

class StrictPrimaryTests(unittest.TestCase):
    def test_weak_fallback_broad_excluded_from_primary(self):
        rows={str(i):{'label':'cafe','mapping_type':t} for i,t in enumerate(['strict','broad','weak','fallback'])}
        groups=[{'group_id':str(i),'member_ids':[str(i)],'exclusion_reason':None} for i in range(4)]
        primary=apply_stratum(groups,rows,'strict');self.assertIsNone(primary[0]['exclusion_reason'])
        self.assertTrue(all(x['exclusion_reason']=='mapping_stratum_exclusion' for x in primary[1:]));self.assertEqual(len(primary),4)
        self.assertEqual(supervision_label(rows['1']),'UNRESOLVED');self.assertEqual(supervision_label(rows['2']),'UNRESOLVED')
    def test_unknown_mapping_remains_unscorable_in_all(self):
        lookup={'x':{'label':'UNRESOLVED','mapping_type':'fallback'}}
        group={'group_id':'g','member_ids':['x'],'exclusion_reason':None}
        self.assertEqual(apply_stratum([group],lookup,'all')[0]['exclusion_reason'],'mapping_stratum_exclusion')

if __name__=='__main__':unittest.main()
