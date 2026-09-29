import unittest
from revision.audit_b2 import distance_bin,isolation_proof,lineage_key

class PhaseB2(unittest.TestCase):
    def rows(self):
        return [dict(record_id='a',duplicate_group_key='native1',split='source_train'),dict(record_id='b',duplicate_group_key='native1',split='source_train'),dict(record_id='c',duplicate_group_key='native2',split='source_val'),dict(record_id='d',duplicate_group_key='native3',split='source_train')]
    def decision(self,a,b,**kw):
        return dict(left_record_id=a,right_record_id=b,reviewer_decision='verified_duplicate',reviewer='synthetic',reviewed_at='2026-09-29',review_evidence='synthetic fixture, not real approval',**kw)
    def test_boundaries(self):
        self.assertEqual([distance_bin(x) for x in (0,.001,5,5.001,10,10.001,25,25.001,50,50.001)],['exact','0-5m','0-5m','5-10m','5-10m','10-25m','10-25m','25-50m','25-50m','>50m'])
    def test_invalid_distances(self):
        for x in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):distance_bin(x)
    def test_preserve_no_verified(self):
        r=self.rows();before=repr(r);p=isolation_proof(r);self.assertEqual(p['records_preserved'],4);self.assertEqual(before,repr(r))
    def test_within_split_verified(self):
        self.assertEqual(isolation_proof(self.rows(),[self.decision('b','d')])['components'],2)
    def test_cross_split_verified_rejected(self):
        with self.assertRaises(ValueError):isolation_proof(self.rows(),[self.decision('b','c')])
    def test_transitive_verified_rejected(self):
        with self.assertRaises(ValueError):isolation_proof(self.rows(),[self.decision('b','d'),self.decision('d','c')])
    def test_native_cross_split_rejected(self):
        r=self.rows();r[1]['split']='source_val'
        with self.assertRaises(ValueError):isolation_proof(r)
    def test_unresolved_does_not_merge(self):
        d=self.decision('a','c');d['reviewer_decision']='unresolved'
        self.assertEqual(isolation_proof(self.rows(),[d])['verified_duplicate_links'],0)
    def test_missing_evidence_rejected(self):
        d=self.decision('a','d');d['review_evidence']=''
        with self.assertRaises(ValueError):isolation_proof(self.rows(),[d])
    def test_unknown_record_rejected(self):
        with self.assertRaises(ValueError):isolation_proof(self.rows(),[self.decision('a','unknown')])
    def test_nonduplicate_decisions_do_not_merge(self):
        for label in ('distinct_co_located_business','coordinate_assignment_artifact'):
            d=self.decision('a','c');d['reviewer_decision']=label
            self.assertEqual(isolation_proof(self.rows(),[d])['components'],3)
    def test_lineage_keys_do_not_change_google_native_ids(self):
        self.assertEqual(lineage_key({'RestaurantID':'1036.0'},'foody'),'1036')
        self.assertEqual(lineage_key({'RestaurantID':'1036.0'},'google_maps'),'1036.0')
        self.assertEqual(lineage_key({'RestaurantID':'0x123:0xabc'},'google_maps'),'0x123:0xabc')

    def test_raw_lineage_matches_are_not_verified_origins(self):
        import csv,json,tempfile
        from pathlib import Path
        from revision.audit_b2 import raw_text_origins
        from revision.text_policy import NAME,CATEGORY,PRICE,RATING,REVIEWS
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'active';o=Path(tmp)/'out';o.mkdir()
            def csvfile(name,rows):
                p=a/name;p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('w',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            csvfile('dataset/raw/restaurant_FINAL.csv',[dict(RestaurantID='1',Name='Cafe',Price='10',Category='food',Rating='4')])
            csvfile('dataset/raw/reviews_FINAL.csv',[dict(RestaurantID='1',ReviewID='x',Comment='hello')])
            txt=NAME+'Cafe'+CATEGORY+'food'+PRICE+'10'+RATING+'4.0/5 (1 l\u01b0\u1ee3t \u0111\u00e1nh gi\u00e1)'+REVIEWS+'untraced change'
            csvfile('dataset/processed/current_final/master_nodes_foody_clean_current.csv',[dict(RestaurantID='1.0',Global_ID='f1',Source='foody',LLM_Input_Text=txt)])
            for name in ['dataset/processed/preprocessed.py','dataset/processed/prepare_data.py','dataset/processed/fix_coords_ggmap.py','dataset/raw/crawl_danang_ggmap_1.py','dataset/raw/crawler_foody.py']:
                p=a/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic inert source')
            raw_text_origins(a,o,{})
            with (o/'foody_raw_text_component_lineage.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertTrue(all(x['origin_verified']=='False' for x in rows))
            self.assertEqual(next(x['status'] for x in rows if x['field']=='name'),'raw_content_match')
            self.assertEqual(next(x['status'] for x in rows if x['field']=='reviews'),'unresolved')
if __name__=='__main__':unittest.main()

