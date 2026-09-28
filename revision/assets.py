"""Decode/preprocess only; safe for metadata audits, with no model imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
CLIP_SPEC=ROOT/'research/revision/phase_b1/clip_preprocessor_config.json'


def image_candidates(directory,key,max_images=5):
    if key is None or not str(key).strip(): return []
    key=str(key).strip().replace(':','_')
    if any(c in key for c in ('/','\\','..')): raise ValueError('Unsafe asset key')
    root=Path(directory)
    # Only the documented exact key or numeric slots; no prefix-based arbitrary files.
    return [p for p in [root/(key+'.jpg'),root/(key+'.png'),*[root/(key+'_'+str(i)+'.jpg') for i in range(1,max_images+1)]] if p.is_file()][:max_images]


def preprocess_asset(path, modality):
    """Return a finite CHW float32 array or raise; never synthesize an observation."""
    with Image.open(path) as image:
        image.load()
        if image.width<=0 or image.height<=0: raise ValueError('Empty image')
        original={'mode':image.mode,'width':image.width,'height':image.height}
        if modality=='geometry':
            rgba=image.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba)
            rgb=bg.convert('RGB').resize((224,224),resample=Image.Resampling.BILINEAR)
            mean=[.485,.456,.406];std=[.229,.224,.225]
        elif modality=='image':
            spec=json.loads(CLIP_SPEC.read_text())
            rgb=image.convert('RGB');size=int(spec['size']);w,h=rgb.size
            resized=(size,int(size*h/w)) if w<=h else (int(size*w/h),size)
            rgb=rgb.resize(resized,resample=Image.Resampling(spec['resample']))
            crop=int(spec['crop_size']);left=(rgb.width-crop)//2;top=(rgb.height-crop)//2
            rgb=rgb.crop((left,top,left+crop,top+crop))
            mean=spec['image_mean'];std=spec['image_std']
        else: raise ValueError('Unknown modality')
        values=np.asarray(rgb,dtype=np.float32)/np.float32(255.)
        values=(values-np.asarray(mean,dtype=np.float32))/np.asarray(std,dtype=np.float32)
        values=np.ascontiguousarray(values.transpose(2,0,1))
        if values.shape!=(3,224,224) or not np.isfinite(values).all(): raise ValueError('Invalid preprocessed pixels')
        return values,dict(original,preprocessed_shape=list(values.shape),preprocessed_sha256=hashlib.sha256(values.tobytes()).hexdigest())


def load_asset(path, modality):
    if path is None or not Path(path).is_file():
        return None,{'path':None,'usable':False,'reason':'missing','modality':modality}
    try:
        values,info=preprocess_asset(path,modality)
        return values,dict(info,path=str(path),usable=True,reason=None,modality=modality)
    except (OSError,ValueError,Image.DecompressionBombError) as error:
        return None,{'path':str(path),'usable':False,'reason':type(error).__name__+': '+str(error),'modality':modality}
