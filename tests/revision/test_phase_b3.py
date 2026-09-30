import unittest,json,tempfile,csv
from pathlib import Path
from revision.text_policy import build_model_text,NAME,CATEGORY,PRICE,RATING,REVIEWS
from revision.data import load_rows,check_data_gate
ROOT=Path(__file__).resolve().parents[2]
class B3Tests(unittest.TestCase):
    def text(self):return NAME+'venue'+CATEGORY+'SECRET_LABEL'+PRICE+'10'+RATING+'4'+REVIEWS+'UNTRACEABLE_REVIEW'
    def test_review_removed_other_fields_retained(self):
        text,audit=build_model_text({'LLM_Input_Text':self.text()},('reviews',))
        self.assertNotIn('UNTRACEABLE_REVIEW',text);self.assertNotIn('SECRET_LABEL',text)
        self.assertIn('venue',text);self.assertEqual(audit['policy_excluded_fields'],['reviews'])
    def test_unaffected_reviews_remain(self):
        text,_=build_model_text({'LLM_Input_Text':self.text()});self.assertIn('UNTRACEABLE_REVIEW',text)
    def test_reader_applies_policy_to_record_not_label(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def csvwrite(p,rows):
                with p.open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            csvwrite(root/'mapping.csv',[dict(raw_label='x',canonical_group='c',mapping_type='strict')])
            csvwrite(root/'target_taxonomy_review_queue.csv',[dict(raw_label='x',canonical_group='c',mapping_type='strict')])
            (root/'text_exclusions.json').write_text(json.dumps({'excluded_review_record_ids':['foody:record:f1']}))
            csvwrite(root/'fixture.csv',[dict(Global_ID='f1',RestaurantID='1',Source='foody',Category='x',Lat='1',Lon='2',LLM_Input_Text=self.text())])
            rows,_=load_rows(root/'fixture.csv','foody',root/'mapping.csv')
            self.assertNotIn('UNTRACEABLE_REVIEW',rows[0]['text'])
    def test_gate_passes_with_documented_limitations(self):self.assertEqual(check_data_gate(ROOT),[])
    def test_exact_seven_exclusions(self):
        x=json.loads((ROOT/'research/revision/phase_b3/text_exclusions.json').read_text())
        self.assertEqual(len(set(x['excluded_review_record_ids'])),7)
    def test_mutated_protocol_fails_gate(self):
        from revision.protocol_b3 import conditional_gate
        gate=json.loads((ROOT/'research/revision/data_gate.json').read_text());reg=json.loads((ROOT/'configs/revision/registry.json').read_text())
        reg['primary_mapping_stratum']='all';self.assertTrue(conditional_gate(ROOT,gate,reg))
if __name__=='__main__':unittest.main()
