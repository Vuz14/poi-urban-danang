"""Mask-aware revision encoder; frozen compatibility class is unchanged."""
import torch
import torch.nn.functional as F
from src.encoder.multimodal_encoder import MultimodalEncoder

class MaskedMultimodalEncoder(MultimodalEncoder):
    def __init__(self, embed_dim=256, version=4, modality_dropout=.15, fusion='gated'):
        super().__init__(embed_dim=embed_dim,version=version)
        self.modality_dropout=modality_dropout
        self.revision_fusion=fusion

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self,'clip_model'):
            self.clip_model.eval()
        return self

    def forward(self, geom_images=None, images=None, texts=None, modality_masks=None):
        if modality_masks is None:
            raise ValueError('Revision encoder requires per-node modality masks')
        b,device=self._infer_batch_and_device(geom_images,images,texts)
        masks=modality_masks
        available=torch.stack([masks['geom_image'],masks['text'],masks['image']],dim=1).to(device=device,dtype=torch.bool).clone()
        if self.version==1: available[:,1:]=False
        if self.version==2: available[:,2]=False
        if self.version==3: available[:,1]=False
        parts=[torch.zeros(b,self.embed_dim,device=device) for _ in range(3)]
        if available[:,0].any():
            parts[0][available[:,0]]=self.resnet(geom_images[available[:,0]])
        if available[:,1].any():
            idx=available[:,1].nonzero().flatten().tolist()
            parts[1][available[:,1]]=self._encode_clip_text([texts[i] for i in idx],device,len(idx))
        if available[:,2].any():
            slots=masks['image_slots'].to(device=device,dtype=torch.bool) & available[:,2,None]
            if not torch.equal(slots.any(1),available[:,2]):
                raise ValueError('Per-node image mask disagrees with image-slot mask')
            owners=slots.nonzero()[:,0]
            encoded=self._encode_clip_image(images[slots],device,len(owners))
            parts[2].index_add_(0,owners,encoded)
            parts[2]=parts[2]/slots.sum(1,keepdim=True).clamp_min(1)
        if self.version==4 and self.training and self.modality_dropout:
            # IndexPutBackward retains views of the extraction mask; dropout needs private storage.
            available = available.clone()
            # Preserve the frozen batch-wide independent text/image dropout probabilities.
            for j in (1,2):
                if torch.rand((),device=device)<self.modality_dropout:
                    available[:,j]=False; parts[j]=torch.zeros_like(parts[j])
        if self.version==1:
            output=parts[0]
        elif self.version in (2,3):
            output=self.fusion_proj(torch.cat([parts[0],parts[1 if self.version==2 else 2]],dim=-1))
        elif self.revision_fusion=='fixed_normalized_mean':
            stack=torch.stack([F.normalize(x,dim=-1) for x in parts],dim=1)
            output=(stack*available[:,:,None]).sum(1)/available.sum(1,keepdim=True).clamp_min(1)
        else:
            concat=torch.cat(parts,dim=-1)
            logits=self.gate(concat).clamp_min(1e-4).log()+self.modality_prior.view(1,3)
            logits[:,1:2]=logits[:,1:2]+2.2*self._semantic_text_strength(texts,b,device)*available[:,1:2]
            weights=F.softmax(logits.masked_fill(~available,-1e4),dim=1)*available
            weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-12)
            output=self.fusion_proj(torch.cat([parts[j]*weights[:,j:j+1] for j in range(3)],dim=-1))
        return output*available.any(1,keepdim=True)
