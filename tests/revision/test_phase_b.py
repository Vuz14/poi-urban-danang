"""Synthetic-only regression tests. No actual source/target data or model downloads."""
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
import torch

from revision.grouping import entity_id,group_id,label_info,build_groups,haversine,make_group
from revision.metrics import evaluate,persist
from revision.guards import source_only
from revision.data import load_rows,source_split,check_data_gate
from revision.pipeline import select_checkpoint,validate_fixed
from revision.statistics import bootstrap_report,paired_seed_analysis,aggregate_seed_reports

ROOT=Path(__file__).resolve().parents[2]

def group(name,label,members=None):
    ids=members or [entity_id('fixture',name+str(i)) for i in range(4)]
    return {'group_id':group_id(ids),'member_ids':ids,'label':label,'purity':1.,'exclusion_reason':None}

def report_fixture():
    groups=[group('a'+str(i),'a') for i in range(8)]+[group('b'+str(i),'b') for i in range(2)]
    embeddings={g['group_id']:[1.,0.] if g['label']=='a' else [0.,1.] for g in groups}
    return groups,embeddings

class GroupingTests(unittest.TestCase):
    def test_platform_scoped_identity(self):
        self.assertNotEqual(entity_id('google_maps','1'),entity_id('foody','1'))
        self.assertEqual(group_id(['a','b']),group_id(['b','a']))
        with self.assertRaises(ValueError): group_id(['a','a'])
    def test_strict_majority(self):
        self.assertEqual(label_info(['a','a','b','b'])[2],'tie_2_2')
        self.assertEqual(label_info(['a','b','c','d'])[2],'four_label_group')
        self.assertEqual(label_info(['a','a','a','b']),('a',.75,None))
        self.assertEqual(label_info(['a','a','a','Unknown']),('a',.75,None))
        self.assertEqual(label_info(['a','a','Unknown','Unknown'])[2],'no_strict_majority')
    def test_haversine_dateline_and_zero(self):
        self.assertEqual(haversine((1,2),(1,2)),0.)
        self.assertLess(haversine((0,179.9),(0,-179.9)),23000)
        self.assertGreater(haversine((0,179.9),(0,170)),1000000)
    def test_grouping_is_label_and_order_independent(self):
        rows=[{'entity_id':entity_id('fixture',str(i)),'coords':(16.,108.+i*.001),'label':'a'} for i in range(9)]
        a=build_groups(rows); b=build_groups(list(reversed(rows)))
        self.assertEqual(a,b)
        changed=[dict(x,label='b') for x in rows]
        self.assertEqual([g['member_ids'] for g in a],[g['member_ids'] for g in build_groups(changed)])
        self.assertEqual(a[-1]['exclusion_reason'],'incomplete_group')
        self.assertEqual(len({x for g in a for x in g['member_ids']}),9)
    def test_duplicate_entities_fail_without_merge(self):
        row={'entity_id':'fixture:1','coords':(16,108),'label':'a'}
        with self.assertRaises(ValueError): build_groups([row,row])
    def test_duplicate_coordinates_keep_distinct_ids(self):
        rows=[{'entity_id':entity_id('fixture',str(i)),'coords':(16,108),'label':'a'} for i in range(8)]
        self.assertEqual([g['member_ids'] for g in build_groups(rows)],[g['member_ids'] for g in build_groups(rows[::-1])])

class RetrievalTests(unittest.TestCase):
    def test_hit_is_not_recall_and_micro_macro(self):
        gs,es=report_fixture(); report=evaluate(gs,es); s=report['summary']
        self.assertEqual(s['eligible_queries'],10)
        self.assertEqual(s['micro_hit_at_5'],1.)
        self.assertAlmostEqual(s['micro_recall_at_5'],42/58)
        self.assertAlmostEqual(s['macro_recall_at_5'],(5/7+1)/2)
        self.assertEqual(len(s['silhouette']['retained_ids']),10)
    def test_explicit_self_and_overlap_exclusion(self):
        a=group('a','x'); b=group('b','x',[a['member_ids'][0],'b1','b2','b3']); c=group('c','x')
        gs=[a,b,c]; es={g['group_id']:[1.,0.] for g in gs}; r=evaluate(gs,es)
        q=next(x for x in r['queries'] if x['group_id']==a['group_id'])
        self.assertEqual(q['ranked_candidate_ids'],[c['group_id']])
        self.assertEqual({x['reason'] for x in q['candidate_exclusions']},{'self','shared_member'})
        self.assertEqual(q['eligible_relevant_count'],1)
    def test_equal_distances_order_by_id_and_self_not_first_assumption(self):
        gs,es=report_fixture(); r=evaluate(gs[::-1],es)
        for q in r['queries']:
            pairs=list(zip(q['ranked_distances'],q['ranked_candidate_ids']))
            self.assertEqual(pairs,sorted(pairs)); self.assertNotIn(q['group_id'],q['ranked_candidate_ids'])
        self.assertEqual(r,evaluate(gs,es))
    def test_exclusion_counts(self):
        a=group('a','a'); b=group('b','b'); tie=group('t','x'); tie.update(label=None,purity=.5,exclusion_reason='tie_2_2')
        four=group('f','x'); four.update(label=None,purity=.25,exclusion_reason='four_label_group')
        r=evaluate([a,b,tie,four],{a['group_id']:[1.,0.],b['group_id']:[0.,1.]})
        self.assertEqual(r['summary']['exclusion_counts'],{'singleton_class':2,'tie_2_2':1,'four_label_group':1})
        self.assertEqual(r['summary']['eligible_queries'],0)
        self.assertIsNone(r['summary']['micro_recall_at_5'])
    def test_no_relevant_after_overlap(self):
        a=group('a','a'); b=group('b','a',[a['member_ids'][0],'b1','b2','b3'])
        r=evaluate([a,b],{a['group_id']:[1.,0.],b['group_id']:[0.,1.]})
        self.assertEqual(r['summary']['exclusion_counts'],{'no_relevant_after_overlap_exclusion':2})
    def test_invalid_embeddings(self):
        a=group('a','a'); r=evaluate([a],{a['group_id']:[float('nan'),0.]})
        self.assertEqual(r['summary']['exclusion_counts'],{'invalid_embedding':1})
    def test_persist_trace_and_no_overwrite(self):
        gs,es=report_fixture(); r=evaluate(gs,es)
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            out=Path(tmp)/'report'; persist(r,out)
            rows=[json.loads(x) for x in (out/'queries.jsonl').read_text().splitlines()]
            self.assertEqual(rows,r['queries'])
            with self.assertRaises(FileExistsError): persist(r,out)

class BoundaryTests(unittest.TestCase):
    def test_guard_denies_synthetic_target_before_open(self):
        # These paths deliberately do not exist; access is rejected before filesystem I/O.
        fake=ROOT/'tests/revision/never_created_Foody.csv'
        with source_only():
            for opener in (lambda:open(fake),lambda:io.open(fake),lambda:os.open(fake,os.O_RDONLY),lambda:np.fromfile(fake)):
                with self.assertRaises(PermissionError): opener()
        self.assertFalse(fake.exists())
    def test_guard_denies_registered_alias_and_subprocess(self):
        import subprocess
        fake=ROOT/'tests/revision/never_created_target_alias.csv'
        with source_only([fake]):
            with self.assertRaises(PermissionError): fake.open()
            with self.assertRaises(PermissionError): subprocess.run(['python','-V'])
    def test_stage1_guard_is_active_before_data_gate(self):
        from revision.pipeline import stage1
        fake=ROOT/'tests/revision/never_created_Foody.csv'
        with patch('revision.pipeline.check_data_gate',side_effect=lambda root:fake.open()):
            with self.assertRaises(PermissionError): stage1(ROOT,{}, {},101,ROOT,None,None)
    def test_guard_covers_worker_thread(self):
        caught=[]
        def worker():
            try: (ROOT/'tests/revision/never_created_Foody.csv').open()
            except PermissionError: caught.append(True)
        with source_only():
            t=threading.Thread(target=worker); t.start(); t.join()
        self.assertEqual(caught,[True])
    def test_reader_rejects_target_platform_before_file_access(self):
        with self.assertRaises(PermissionError): load_rows('never_created','foody','never_created',source_only=True)
    def test_source_split_disjoint_order_independent(self):
        rows=[{'entity_id':'fixture:'+str(i),'raw_label':'a'} for i in range(20)]
        a,b=source_split(rows); c,d=source_split(rows[::-1])
        self.assertEqual((a,b),(c,d)); self.assertFalse({x['entity_id'] for x in a}&{x['entity_id'] for x in b})
    def test_fixed_validation_restores_rng_and_eval(self):
        a=torch.nn.Dropout(.8); b=torch.nn.Dropout(.8)
        before=torch.random.get_rng_state().clone()
        def f():
            self.assertFalse(a.training); self.assertFalse(b.training)
            return torch.rand(4)+a(torch.ones(4))
        x=validate_fixed(a,b,f); y=validate_fixed(a,b,f)
        self.assertTrue(torch.equal(x,y)); self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertTrue(a.training); self.assertTrue(b.training)
    def test_checkpoint_minimum_earliest_tie(self):
        rows=[{'epoch':2,'source_val_loss':.5},{'epoch':1,'source_val_loss':.5},{'epoch':3,'source_val_loss':.8}]
        self.assertEqual(select_checkpoint(rows)['epoch'],1)
        with self.assertRaises(ValueError): select_checkpoint([{'epoch':1,'source_val_loss':float('nan')}])
    def test_conditional_data_gate_under_source_guard(self):
        with source_only(): failures=check_data_gate(ROOT)
        self.assertEqual(failures,[])

class DataFixtureTests(unittest.TestCase):
    def fixture(self, tmp, duplicate=False):
        mapping=Path(tmp)/'mapping.csv'
        with mapping.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['raw_label','canonical_group','Foody_label','mapping_type']);w.writeheader();w.writerow({'raw_label':'Cafe','canonical_group':'cafe','Foody_label':'Cafe','mapping_type':'broad'})
        source=Path(tmp)/'source.csv'
        with source.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['Source','RestaurantID','Global_ID','Category','Lat','Lon','LLM_Input_Text']);w.writeheader()
            w.writerow({'Source':'google_maps','RestaurantID':'native1','Global_ID':'row1','Category':'Cafe','Lat':'16','Lon':'108','LLM_Input_Text':'fixture'})
            w.writerow({'Source':'google_maps_void','RestaurantID':'void1','Global_ID':'void1','Category':'void','Lat':'16','Lon':'108'})
            if duplicate: w.writerow({'Source':'google_maps','RestaurantID':'native1','Global_ID':'row2','Category':'Cafe','Lat':'16','Lon':'108'})
        return source,mapping
    def test_source_reader_excludes_voids(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            source,mapping=self.fixture(tmp)
            with source_only(): rows,audit=load_rows(source,'google_maps',mapping,source_only=True)
            self.assertEqual(len(rows),1); self.assertEqual(audit['excluded_voids'],1)
            self.assertEqual(rows[0]['entity_id'],'google_maps:record:row1')
    def test_duplicate_native_ids_retained_and_isolated_as_distinct_records(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            source,mapping=self.fixture(tmp,True)
            rows,audit=load_rows(source,'google_maps',mapping,source_only=True)
            self.assertEqual(len(rows),2);self.assertNotEqual(rows[0]['record_id'],rows[1]['record_id'])
            self.assertEqual(rows[0]['duplicate_group_key'],rows[1]['duplicate_group_key'])
            train,val=source_split(rows);self.assertIn(len(train),(0,2));self.assertEqual(len(train)+len(val),2)
    def test_mask_loader_with_synthetic_image_only(self):
        from PIL import Image
        from revision.data import batch_modalities
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            Image.new('RGB',(4,4),'red').save(Path(tmp)/'observed.jpg')
            rows=[{'entity_id':'fixture:1','image_key':'observed','geometry_key':'missing_geom','text':'x'}]
            args,errors=batch_modalities(rows,tmp,tmp,'cpu')
            self.assertEqual(args['modality_masks']['image_slots'].sum().item(),1)
            self.assertFalse(args['modality_masks']['geom_image'].item())
            self.assertTrue(args['modality_masks']['image'].item()); self.assertEqual(errors,[])
    def test_stage2_rejects_changed_synthetic_snapshot_before_model_loading(self):
        from revision.pipeline import stage2
        from revision.data import sha256
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            root=Path(tmp); (root/'configs/revision').mkdir(parents=True)
            (root/'configs/revision/registry.json').write_text('{}')
            (root/'mapping.csv').write_text('fixture')
            (root/'target_mapping.csv').write_text('fixture')
            (root/'selected.pt').write_bytes(b'not a model')
            target=root/'synthetic_target.csv';target.write_text('synthetic only')
            receipt={'stage':'source_only_complete','target_opened':False,'registry_sha256':sha256(root/'configs/revision/registry.json'),'mapping_sha256':sha256(root/'mapping.csv'),'target_mapping_sha256':sha256(root/'target_mapping.csv'),'checkpoint':'selected.pt','checkpoint_sha256':sha256(root/'selected.pt')}
            (root/'selection.json').write_text(json.dumps(receipt))
            registry={'mapping':'mapping.csv','target_mapping':'target_mapping.csv','target_snapshot':{'path':str(target),'sha256':'incorrect'}}
            with patch('revision.pipeline.check_data_gate',return_value=[]),patch('revision.pipeline._models') as models:
                with self.assertRaisesRegex(ValueError,'Target snapshot hash mismatch'): stage2(root,registry,root,target,root,root,output_dir=root/'output')
                models.assert_not_called()
            self.assertFalse((root/'target_report_started.json').exists())
    def test_single_target_report_reservation_without_target_data(self):
        from revision.pipeline import reserve_target_report
        with tempfile.TemporaryDirectory(dir=ROOT/'tests/revision') as tmp:
            reserve_target_report(tmp,'fixture_hash')
            with self.assertRaises(FileExistsError): reserve_target_report(tmp,'fixture_hash')

class MaskTests(unittest.TestCase):
    def model(self):
        from revision.encoder import MaskedMultimodalEncoder
        class IdentityImage(torch.nn.Module):
            def forward(self,x): return x
        class SumFusion(torch.nn.Module):
            def forward(self,x): return x.reshape(-1,3,2).sum(1)
        model=MaskedMultimodalEncoder.__new__(MaskedMultimodalEncoder); torch.nn.Module.__init__(model)
        model.embed_dim=2; model.version=4; model.modality_dropout=0.; model.revision_fusion='gated'
        model.resnet=IdentityImage(); model.gate=torch.nn.Sequential(torch.nn.Linear(6,3),torch.nn.Sigmoid())
        model.modality_prior=torch.nn.Parameter(torch.zeros(3)); model.fusion_proj=SumFusion()
        model._encode_clip_text=lambda texts,device,b:torch.tensor([[1.,2.]]*b,device=device)
        model._encode_clip_image=lambda images,device,b:images
        model._semantic_text_strength=lambda texts,b,device:torch.zeros(b,1,device=device)
        return model.eval()
    def test_masked_placeholders_cannot_change_output(self):
        m=self.model(); masks={'geom_image':torch.tensor([False,True]),'text':torch.tensor([True,False]),'image':torch.tensor([False,True]),'image_slots':torch.tensor([[False]*5,[True,False,False,False,False]])}
        images=torch.ones(2,5,2); geometry=torch.ones(2,2)
        a=m(geometry,images,['a',''],masks)
        images[0]=999; images[1,1:]=999; geometry[0]=999
        b=m(geometry,images,['a',''],masks)
        self.assertTrue(torch.allclose(a,b)); self.assertTrue(torch.allclose(a[0],torch.tensor([1.,2.])))
    def test_all_missing_is_zero_and_mask_required(self):
        m=self.model(); masks={'geom_image':torch.tensor([False]),'text':torch.tensor([False]),'image':torch.tensor([False]),'image_slots':torch.zeros(1,5,dtype=torch.bool)}
        self.assertTrue(torch.equal(m(torch.ones(1,2),torch.ones(1,5,2),[''],masks),torch.zeros(1,2)))
        with self.assertRaises(ValueError): m(torch.ones(1,2),torch.ones(1,5,2),[''])
    def test_only_observed_image_slots_are_pooled(self):
        m=self.model(); masks={'geom_image':torch.tensor([False]),'text':torch.tensor([False]),'image':torch.tensor([True]),'image_slots':torch.tensor([[True,True,False,False,False]])}
        images=torch.tensor([[[2.,4.],[4.,6.],[999.,999.],[999.,999.],[999.,999.]]])
        self.assertTrue(torch.allclose(m(torch.ones(1,2),images,[''],masks),torch.tensor([[3.,5.]])))

class StatisticsTests(unittest.TestCase):
    def test_bootstrap_reproducible(self):
        gs,es=report_fixture(); qs=evaluate(gs,es)['queries']; spec={'bootstrap_seed':42001,'bootstrap_replicates':20,'ci':.95,'method':'fixture'}
        a=bootstrap_report(qs,spec); self.assertEqual(a,bootstrap_report(qs[::-1],spec))
        self.assertEqual(a['intervals']['micro_hit_at_5'],[1.,1.])
        self.assertEqual(len(a['per_class_intervals']),2)
        result=aggregate_seed_reports({s:qs for s in range(101,106)},spec)
        self.assertEqual(result['micro_hit_at_5']['sd'],0.)
    def test_paired_exact_no_seed_selection(self):
        a={s:1. for s in range(101,106)}; b={s:0. for s in range(101,106)}
        result=paired_seed_analysis(a,b)
        self.assertEqual(result['exact_two_sided_p'],2/32)
        with self.assertRaises(ValueError): paired_seed_analysis({101:1.},b)

if __name__=='__main__': unittest.main()
