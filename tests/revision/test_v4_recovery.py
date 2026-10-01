import contextlib,copy,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from revision.encoder import MaskedMultimodalEncoder
from revision import recovery as r
import test_recovery
from test_tee_recovery import runner
ROOT=Path(__file__).resolve().parents[2]
old_namespace={}
exec(compile((ROOT/'research/revision/recovery/v4_fix/encoder_before.py.txt').read_text(),'<pre-fix-encoder>','exec'),old_namespace)
Old=old_namespace['MaskedMultimodalEncoder']

def model(cls,version,device='cpu',fusion='gated',dropout=.15):
    m=cls.__new__(cls);torch.nn.Module.__init__(m)
    m.embed_dim=2;m.version=version;m.modality_dropout=dropout;m.revision_fusion=fusion
    m.resnet=torch.nn.Linear(2,2);m.text_projection=torch.nn.Linear(2,2);m.image_projection=torch.nn.Linear(2,2)
    m.gate=torch.nn.Sequential(torch.nn.Linear(6,3),torch.nn.Sigmoid());m.modality_prior=torch.nn.Parameter(torch.zeros(3))
    m.fusion_proj=torch.nn.Linear(6 if version==4 else 4,2)
    m._encode_clip_text=lambda texts,device,b:m.text_projection(torch.ones(b,2,device=device))
    m._encode_clip_image=lambda images,device,b:m.image_projection(images)
    m._semantic_text_strength=lambda texts,b,device:torch.ones(b,1,device=device)*.3
    return m.to(device)

def run(m,device,draws=(0.,1.),missing=True):
    torch.manual_seed(51)
    geom=torch.randn(24,2,device=device,requires_grad=True);images=torch.randn(24,2,2,device=device,requires_grad=True)
    masks={k:torch.ones(24,dtype=torch.bool,device=device) for k in ('geom_image','text','image')}
    if missing:
        for i,k in enumerate(masks):masks[k][i::4]=False
    masks['image_slots']=masks['image'][:,None].expand(-1,2).clone()
    before={k:v.clone() for k,v in masks.items()}
    with patch('revision.encoder.torch.rand',side_effect=[torch.tensor(x,device=device) for x in draws]) as rng:
        output=m(geom,images,['fixture']*24,masks);output.square().sum().backward()
    assert all(torch.equal(v,before[k]) for k,v in masks.items())
    grads={k:None if p.grad is None else p.grad.detach().clone() for k,p in m.named_parameters()}
    grads.update(input_geom=geom.grad,input_images=images.grad)
    return output.detach(),grads,rng.call_count

class MaskMutationTests(unittest.TestCase):
    def assert_same(self,a,b):
        self.assertTrue(torch.equal(a[0],b[0]));self.assertEqual(a[2],b[2]);self.assertEqual(a[1].keys(),b[1].keys())
        for k,v in a[1].items():
            if v is None:self.assertIsNone(b[1][k],k)
            else:self.assertTrue(torch.equal(v,b[1][k]),k)
    def test_v1_v2_v3_forward_and_all_parameter_input_gradients_exact(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            for version in (1,2,3):
                for training in (True,False):
                    with self.subTest(device=device,version=version,training=training):
                        a=model(Old,version,device);b=model(MaskedMultimodalEncoder,version,device);b.load_state_dict(a.state_dict())
                        a.train(training);b.train(training);self.assert_same(run(a,device),run(b,device))
    def test_old_dropout_fails_fixed_backward_passes_all_branches(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            for fusion in ('gated','fixed_normalized_mean'):
                for draws in ((0.,1.),(1.,0.),(0.,0.)):
                    with self.subTest(device=device,fusion=fusion,draws=draws):
                        with self.assertRaisesRegex(RuntimeError,'modified by an inplace operation'):run(model(Old,4,device,fusion),device,draws)
                        result=run(model(MaskedMultimodalEncoder,4,device,fusion),device,draws)
                        self.assertEqual(result[2],2)
                        self.assertTrue(all(torch.isfinite(v).all() for v in result[1].values() if v is not None))
    def test_v4_no_drop_and_m0_exact(self):
        for dropout in (0.,.15):
            a=model(Old,4,dropout=dropout);b=model(MaskedMultimodalEncoder,4,dropout=dropout);b.load_state_dict(a.state_dict())
            self.assert_same(run(a,'cpu',(1.,1.)),run(b,'cpu',(1.,1.)))

class TeeLifecycleTests(unittest.TestCase):
    def test_cached_colorama_writer_survives_closed_logs_and_stream_restore(self):
        import colorama.initialise as ci
        import sys
        for raises in (False,True):
            console,errors,out,err=[io.StringIO() for _ in range(4)]
            with contextlib.redirect_stdout(console),contextlib.redirect_stderr(errors):
                try:
                    with runner.captured_streams(out,err) as (stdout,stderr):
                        print('captured');print('error',file=sys.stderr)
                        # Same cached orig_stdout used by the actual colorama atexit callback.
                        cached=stdout
                        if raises:raise RuntimeError('fixture')
                except RuntimeError:pass
                self.assertIs(sys.stdout,console);self.assertIs(sys.stderr,errors)
                self.assertEqual(out.getvalue(),'captured\n');self.assertEqual(err.getvalue(),'error\n')
                out.close();err.close()
                with patch.object(ci,'orig_stdout',cached):ci.reset_all()
                cached.write('late exit');stderr.write('late error');cached.flush()
                self.assertIn('late exit',console.getvalue());self.assertIn('late error',errors.getvalue())

class DeviationTests(unittest.TestCase):
    def fixture(self,root):
        plan,reg,cfg=test_recovery.RecoveryTests().fixture(root)
        rel='revision/encoder.py';(root/'revision').mkdir();(root/rel).write_text('old')
        before=r.sha(root/rel);plan['scientific_fingerprint'][rel]=before
        job=plan['jobs'][1];job.update(key='V4_101',config='V4',seed=101,run_dir='results/revision/phase_d_20260930_v1_V4_101')
        (root/r.PLAN).write_text(json.dumps(plan));d=root/job['run_dir'];d.mkdir(parents=True);(d/'stderr').write_text('failed')
        preserved=[{'run_dir':job['run_dir'],'status':'interrupted_requires_new_attempt','artifacts':r.files(d)}]
        r.create(root/'preserved.json',preserved);(root/rel).write_text('new');after=r.sha(root/rel)
        extra={'base_plan_sha256':r.sha(root/r.PLAN),'fingerprint_changes':{rel:{'before':before,'after':after}},'preserved_manifest':'preserved.json','preserved_manifest_sha256':r.sha(root/'preserved.json'),'retry':{'job_key':'V4_101','retry_of':job['run_dir'],'run_dir':job['run_dir']+'_retry-1','initial_epoch':0,'checkpoint_loaded':False}}
        r.create(root/r.V4_DEVIATION,extra)
        return plan,extra,before,after
    def test_exact_transition_retry_and_unknown_hash_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);plan,extra,before,after=self.fixture(root)
            with patch.object(r,'V4_ENCODER_OLD',before),patch.object(r,'V4_ENCODER_NEW',after):
                result=r.effective_plan(root,plan);r.verify_protocol(root,result)
                self.assertEqual(plan['scientific_fingerprint']['revision/encoder.py'],before)
                self.assertTrue(result['jobs'][1]['implementation_deviation_required'])
                self.assertEqual(result['jobs'][1]['initial_epoch'],0);self.assertFalse(result['jobs'][1]['load_old_checkpoint'])
                self.assertFalse((root/result['jobs'][1]['run_dir']).exists())
                (root/'revision/encoder.py').write_text('unknown')
                with self.assertRaises(ValueError):r.effective_plan(root,plan)
                with self.assertRaises(ValueError):r.verify_protocol(root,result)
    def test_new_job_requires_deviation_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);helper=test_recovery.RecoveryTests();plan,reg,cfg=helper.fixture(root)
            job=plan['jobs'][1];job['implementation_deviation_required']=True
            plan['_implementation_deviation_sha256']='approved-exact-digest'
            helper.finish(root,job,reg,cfg)
            with self.assertRaisesRegex(ValueError,'deviation provenance'):r.verify_job(root,job,plan)
            p=root/job['run_dir']/'recovery_provenance.json';v=r.read(p);v['implementation_deviation_sha256']='approved-exact-digest';p.write_text(json.dumps(v))
            self.assertIsNotNone(r.verify_job(root,job,plan))
    def test_failed_artifacts_and_deviation_tampering_rejected(self):
        for change in ('artifact','deviation'):
            with tempfile.TemporaryDirectory() as t:
                root=Path(t);plan,extra,before,after=self.fixture(root)
                with patch.object(r,'V4_ENCODER_OLD',before),patch.object(r,'V4_ENCODER_NEW',after):
                    if change=='artifact':(root/extra['retry']['retry_of']/'stderr').write_text('changed')
                    else:
                        extra['fingerprint_changes']['revision/encoder.py']['before']='unapproved';(root/r.V4_DEVIATION).write_text(json.dumps(extra))
                    with self.assertRaises(ValueError):r.effective_plan(root,plan)
if __name__=='__main__':unittest.main()
