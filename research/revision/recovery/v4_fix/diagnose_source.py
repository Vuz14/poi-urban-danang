"""One source-only diagnostic backward; never constructs or steps an optimizer."""
import os,sys,json,traceback,random
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np,transformers
from revision.guards import source_only
from revision.recovery import read,sha,create
from revision.pipeline import _models
from revision.data import load_rows,batch_modalities
label=sys.argv[1];dest=Path(__file__).parent/(label+'.json')
if dest.exists():raise FileExistsError(dest)
spec=read(ROOT/'research/phase_d_preregistration.yaml');reg=read(ROOT/'configs/revision/registry.json')
with source_only([spec['paths'][x] for x in ('target_csv','target_images','target_geometry')]):
 torch.set_num_threads(4);random.seed(101);np.random.seed(101);torch.manual_seed(101)
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 rows,audit=load_rows(reg['source_csv'],'google_maps',ROOT/reg['mapping'],source_only=True)
 inputs=read(ROOT/'results/revision/phase_d_20260930_v1_V4_101/source_inputs.json')
 groups=list(inputs['train_groups']);random.shuffle(groups)
 ids=[e for g in groups[:6] for e in g['member_ids']];lookup={r['entity_id']:r for r in rows}
 device='cuda' if torch.cuda.is_available() else 'cpu'
 model,group=_models(read(ROOT/'configs/revision/V4.json'),reg,device);model.train()
 assets={};args,errors=batch_modalities([lookup[e] for e in ids],spec['paths']['source_images'],spec['paths']['source_geometry'],device,assets)
 def cls(x):return type(x).__module__+'.'+type(x).__qualname__
 report={'encoder_sha256':sha(ROOT/'revision/encoder.py'),'transformers':transformers.__version__,'torch':torch.__version__,'device':device,'processor':cls(model.clip_processor),'image_processor':cls(model.clip_processor.image_processor),'tokenizer':cls(model.clip_processor.tokenizer),'processor_mode_changed':False,'source_ids':ids,'source_csv_sha256':audit['csv_sha256'],'source_asset_hashes':assets,'asset_errors':errors,'optimizer_steps':0,'target_access':False,'diagnostic':'Registered dropout .15; force its two scalar draws to 0 then 1 to exercise text-drop branch; feature-square sum diagnostic loss, no epoch/training loop','registered_dropout':model.modality_dropout}
 try:
  with torch.autograd.detect_anomaly(),patch('revision.encoder.torch.rand',side_effect=[torch.tensor(0.,device=device),torch.tensor(1.,device=device)]):
   output=model(**args);output.square().sum().backward()
  report['result']='backward_passed';report['finite_gradients']=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
 except RuntimeError as exc:
  report['result']='backward_failed';report['error']=str(exc);traceback.print_exc()
 create(dest,report);print(json.dumps(report,indent=2))
