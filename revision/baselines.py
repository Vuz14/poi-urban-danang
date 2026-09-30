"""Fixed pretrained CLIP controls; no learned projection, geometry or group encoder."""
import torch
import torch.nn.functional as F
from transformers import CLIPModel,CLIPProcessor
from src.encoder.multimodal_encoder import _resolve_clip_source

class FrozenClipBaseline(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        source=_resolve_clip_source()
        self.clip_model=CLIPModel.from_pretrained(source,local_files_only=True)
        self.processor=CLIPProcessor.from_pretrained(source,local_files_only=True)
        self.requires_grad_(False);self.eval()
    def forward(self,geom_images=None,images=None,texts=None,modality_masks=None):
        m=modality_masks;device=images.device;b=len(texts)
        text=torch.zeros(b,512,device=device);photo=torch.zeros_like(text)
        def tensor(x):return x if isinstance(x,torch.Tensor) else x.pooler_output
        with torch.no_grad():
            idx=m['text'].nonzero().flatten().tolist()
            if idx:
                tokens=self.processor(text=[texts[i] for i in idx],padding=True,truncation=True,max_length=77,return_tensors='pt').to(device)
                text[idx]=F.normalize(tensor(self.clip_model.get_text_features(**tokens)),dim=-1)
            if self.kind=='clip_text':return text
            slots=m['image_slots'];owners=slots.nonzero()[:,0]
            if len(owners):
                values=F.normalize(tensor(self.clip_model.get_image_features(pixel_values=images[slots])),dim=-1)
                photo.index_add_(0,owners,values)
                photo=F.normalize(photo/slots.sum(1,keepdim=True).clamp_min(1),dim=-1)
            return F.normalize((text+photo)/(m['text'].float()+m['image'].float()).clamp_min(1)[:,None],dim=-1)
