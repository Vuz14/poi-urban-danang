import os,sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['PYTHONIOENCODING']='utf-8'
import torch
from revision.pipeline import _models
from revision.guards import source_only
reg=json.loads((ROOT/'configs/revision/registry.json').read_text())
torch.set_num_threads(4)
with source_only():
    model,group=_models({'switches':{'version':4}},reg,'cuda')
    model.eval();group.eval()
    mask={k:torch.ones(4,device='cuda',dtype=torch.bool) for k in ['geom_image','text','image']}
    mask['image_slots']=torch.ones(4,1,device='cuda',dtype=torch.bool)
    with torch.no_grad(): y=model(geom_images=torch.zeros(4,3,224,224,device='cuda'),images=torch.zeros(4,1,3,224,224,device='cuda'),texts=['synthetic venue']*4,modality_masks=mask)
    assert y.shape==(4,256) and torch.isfinite(y).all()
print('Synthetic frozen forward PASS; no optimization or target access')
