import os, sys, json, hashlib
from pathlib import Path
os.environ.setdefault('HF_HOME',str(Path('.cache/hf').resolve()))
os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/mpl').resolve()))
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(Path('official').resolve()))
import numpy as np
import yaml
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput
from diffusers import EDMDPMSolverMultistepScheduler
from diffusers.models.embeddings import get_1d_sincos_pos_embed_from_grid
from models.unet2DCondition import diffuserUNet2DCondition
from film_ablation import PlainFieldEmbeddings

def settings(path):
    cfg=json.loads(Path(path).read_text())
    assert cfg['precision']=='bf16'
    return cfg,yaml.safe_load(Path(cfg['official']).read_text())

def dataset(cfg):
    x=np.load(cfg['data'],mmap_mode='r')
    if x.shape==(12500,3,64,64):
        x=x.reshape(250,50,3,64,64)
    assert x.shape==(250,50,3,64,64)
    # Trajectory-major indices only. Neither fitting nor sampling touches held-out frames.
    train=x[:200]
    mean=train.mean(axis=(0,1,3,4),dtype=np.float64)
    std=train.std(axis=(0,1,3,4),dtype=np.float64)
    assert np.isfinite(x).all() and np.all(std>0)
    mean=torch.tensor(mean,device='cuda',dtype=torch.float32).view(1,3,1,1)
    std=torch.tensor(std,device='cuda',dtype=torch.float32).view(1,3,1,1)
    fields=torch.tensor(x.reshape(-1,3,64,64),device='cuda',dtype=torch.float32)
    return (fields-mean)/std*0.5, mean, std

class Sensors(nn.Module):
    """Same CLIP layers as the official encoder, with position and measurement as a 5-vector."""
    def __init__(self,original,position=False):
        super().__init__()
        self.config=original.config
        self.vision_model=original.vision_model
        projection=nn.Linear(5,self.config.hidden_size)
        nn.init.normal_(projection.weight,std=self.config.initializer_range)
        nn.init.zeros_(projection.bias)
        self.vision_model.embeddings=projection
        # D adds a fixed sensor-position encoding with the same frequency
        # convention as the official grid encoder. The index unit is one cell.
        if position:
            axis=get_1d_sincos_pos_embed_from_grid(self.config.hidden_size//2,np.arange(64))
            self.register_buffer('axis_pe',torch.from_numpy(axis).float(),persistent=False)
        else:
            self.axis_pe=None

    def embed_tokens(self,tokens,valid):
        h=self.vision_model.embeddings(tokens)
        if self.axis_pe is None:
            return h
        # Recover the integer x,y of each sensor, regardless of token order.
        coords=((tokens[...,:2]+1)*31.5).round().long().masked_fill(~valid[...,None],0)
        pe=self.axis_pe[coords].flatten(-2)
        return (h+pe.to(h.dtype)).masked_fill(~valid[...,None],0)


    def forward(self,pair):
        tokens,valid=pair
        v=self.vision_model
        h=v.pre_layrnorm(self.embed_tokens(tokens,valid))
        length=h.shape[1]
        bias=(~valid[:,None,None,:]).to(h.dtype)*-10000.
        out=v.encoder(inputs_embeds=h,attention_mask=bias.expand(-1,1,length,-1),return_dict=True)
        return BaseModelOutput(last_hidden_state=out.last_hidden_state.masked_fill(~valid[:,:,None],0))

def build(group,seed,official):
    torch.manual_seed(seed)
    official["unet"]["norm_eps"]=float(official["unet"]["norm_eps"])
    model=diffuserUNet2DCondition.from_config(official['unet'])
    if group in ('C','D'):
        model.field_encoder=Sensors(model.field_encoder,position=group=='D')
    if group in ('E','F'):
        v=model.field_encoder.vision_model
        v.embeddings=PlainFieldEmbeddings(v.embeddings,include_mask=group=='E')
    assert group in ('A','B','C','D','E','F')
    return model

def digest(items):
    key=hashlib.sha256()
    for name,t in items:
        key.update(name.encode())
        key.update(t.detach().contiguous().cpu().numpy().tobytes())
    return key.hexdigest()

def rng(seed,step,stream):
    # Disjoint streams for sample order, sensor counts/locations, sigma, diffusion and observations.
    return torch.Generator(device='cuda').manual_seed(seed*10**9+step*100+stream)

def xy(index):
    return torch.stack((index%64,index//64),dim=-1).float()

def observe(field,counts,gen,capacity):
    b=len(field)
    # Draw without replacement. Sorting by row, then column reproduces the official tie break.
    idx=torch.rand(b,4096,device=field.device,generator=gen).argsort(stable=True)[:,:capacity]
    idx=idx.masked_fill(torch.arange(capacity,device=field.device)[None]>=counts[:,None],4096).sort().values
    valid=idx!=4096
    mask=field.new_zeros(b,4097).scatter_(1,idx,1.)[:,:4096].reshape(b,1,64,64)
    idx=idx.clamp_max(4095)
    return idx,valid,mask

def condition(group,field,idx,valid,mask):
    if group=='B':
        return torch.cat((field*mask,mask),dim=1),None
    vals=field.flatten(2).gather(2,idx[:,None].expand(-1,3,-1))
    pts=xy(idx)
    if group in ('C','D'):
        tok=torch.cat((pts/31.5-1.,vals.roll(1,dims=1).transpose(1,2)),dim=-1)
        return (tok.masked_fill(~valid[:,:,None],0),valid),valid
    # Same Euclidean nearest point for all channels. Small integer coordinates keep squared distances exact.
    grid=xy(torch.arange(4096,device=field.device))
    dist=torch.cdist(grid.expand(len(field),-1,-1),pts,compute_mode='use_mm_for_euclid_dist')
    nearest=dist.masked_fill_(~valid[:,None,:],torch.inf).argmin(-1)
    vt=vals.gather(2,nearest[:,None].expand(-1,3,-1)).reshape_as(field)
    if group=='F':
        return vt,None
    return torch.cat((vt,mask),dim=1),None

def predict(model,scheduler,x,sigma,cond):
    value,valid=cond
    scaled=scheduler.precondition_inputs(x,sigma).float()
    t=scheduler.precondition_noise(sigma).reshape(-1).float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=model(scaled,t,value,encoder_attention_mask=valid).sample
    return scheduler.precondition_outputs(x,y.to(x.dtype),sigma)
