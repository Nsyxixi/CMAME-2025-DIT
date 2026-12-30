"""Backbone swap. Run from exerciseCMAME2025."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import *
from torch.nn import functional as F
from diffusers.models.embeddings import get_2d_sincos_pos_embed
from types import SimpleNamespace
root=Path('backbone')
cfg,base=settings('config.json')

class Attention(nn.Module):
    def __init__(self,d,context=None):
        super().__init__()
        self.q=nn.Linear(d,d,bias=False)
        self.kv=nn.Linear(context or d,2*d,bias=False)
        self.out=nn.Linear(d,d)
    def forward(self,x,context=None):
        def split(z):
            return z.reshape(len(x),-1,8,x.size(-1)//8).transpose(1,2)
        q=split(self.q(x))
        k,v=self.kv(x if context is None else context).chunk(2,-1)
        y=F.scaled_dot_product_attention(q,split(k),split(v))
        return self.out(y.transpose(1,2).reshape_as(x))

class Block(nn.Module):
    def __init__(self,d,cross):
        super().__init__()
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(512,6*d))
        nn.init.zeros_(self.mod[1].weight)
        nn.init.zeros_(self.mod[1].bias)
        self.norm=nn.LayerNorm(d,elementwise_affine=False)
        self.attn=Attention(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
        self.cross=Attention(d,384) if cross else None
        if cross:
            self.qnorm=nn.LayerNorm(d)
    def forward(self,x,t,context):
        a,b,g,c,d,h=self.mod(t)[:,None].chunk(6,-1)
        x=x+g*self.attn(self.norm(x)*(1+b)+a)
        if self.cross is not None:
            x=x+self.cross(self.qnorm(x),context)
        return x+h*self.ff(self.norm(x)*(1+d)+c)

class DiT(nn.Module):
    def __init__(self,ref,widths,depths):
        super().__init__()
        self.field_encoder=ref.field_encoder
        self.time_proj=ref.time_proj
        self.time_embedding=ref.time_embedding
        w=widths[0]
        self.patch=nn.Conv2d(3,w,4,4)
        self.register_buffer('pe',torch.as_tensor(get_2d_sincos_pos_embed(w,16,base_size=16)).float())
        self.stages=nn.ModuleList()
        self.merge=nn.ModuleList()
        self.expand=nn.ModuleList()
        self.fuse=nn.ModuleList()
        self.sites=np.linspace(0,sum(depths)-1,11).round().astype(int).tolist()
        offset=0
        for i,(d,n) in enumerate(zip(widths,depths)):
            if i<len(widths)//2:
                self.merge.append(nn.Sequential(nn.LayerNorm(4*d),nn.Linear(4*d,widths[i+1])))
            if i>len(widths)//2:
                self.expand.append(nn.Linear(widths[i-1],4*d))
                self.fuse.append(nn.Linear(2*d,d))
            self.stages.append(nn.ModuleList([Block(d,j+offset in self.sites) for j in range(n)]))
            offset+=n
        self.last=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,48))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)
    def forward(self,x,t,conditioning_tensors,encoder_attention_mask=None):
        assert encoder_attention_mask is None
        context=self.field_encoder(conditioning_tensors).last_hidden_state
        t=self.time_embedding(self.time_proj(t.expand(len(x))))
        x=self.patch(x).flatten(2).transpose(1,2)
        x=x+self.pe.to(x.dtype)
        mid=len(self.stages)//2
        skips=[]
        b,r=len(x),16
        for i,stage in enumerate(self.stages):
            if i>mid:
                j=i-mid-1
                x=self.expand[j](x).reshape(b,r,r,2,2,-1).permute(0,1,3,2,4,5)
                r*=2
                x=self.fuse[j](torch.cat([x.reshape(b,r*r,-1),skips.pop()],-1))
            for block in stage:
                x=block(x,t,context)
            if i<mid:
                skips.append(x)
                r//=2
                x=x.reshape(b,r,2,r,2,-1).permute(0,1,3,2,4,5)
                x=self.merge[i](x.reshape(b,r*r,-1))
        x=self.last(x).reshape(b,16,16,4,4,3).permute(0,5,1,3,2,4).reshape(b,3,64,64)
        return SimpleNamespace(sample=x)

def model(name,seed):
    ref=build('A',seed,base)
    if name=='A':
        return ref
    spec=json.loads((root/'architectures.json').read_text())[name]
    return DiT(ref,spec['widths'],spec['depths'])

def size(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def profile(net):
    counts=[]
    sites=[]
    def hook(layer,inputs,kwargs,y):
        if isinstance(layer,nn.Linear):
            counts.append(y.numel()*layer.in_features)
        elif isinstance(layer,nn.Conv2d):
            counts.append(y.numel()*layer.weight[0].numel())
        else:
            q=inputs[0] if inputs else kwargs['hidden_states']
            ctx=inputs[1] if len(inputs)>1 else kwargs.get('encoder_hidden_states')
            if ctx is not None:
                sites.append(q.size(1))
            counts.append(2*q.numel()*(ctx if ctx is not None else q).size(1))
    handles=[m.register_forward_hook(hook,with_kwargs=True) for m in net.modules()
             if isinstance(m,(nn.Linear,nn.Conv2d)) or type(m).__name__.endswith('Attention')]
    with torch.no_grad():
        net.eval()(torch.zeros(1,3,64,64),torch.ones(1),torch.zeros(1,4,64,64))
    for h in handles:
        h.remove()
    assert len(sites)==11,sites
    return dict(cross_tokens=sites,GFLOPs=sum(counts)*2/1e9)

if __name__=='__main__':
    ref=build('A',42,base)
    budget=size(ref)
    specs={'A':dict(depths=[2,2,2,2,3,3,3],widths=[128,256,256,256,256,256,128],
                    params=budget,**profile(ref))}
    for family in 'BC':
        for kind,layout in zip(['wide','balanced','deep'],[[2,2,3,2,2],[3,3,5,3,3],[5,5,5,5,5]]):
            depths=layout if family=='C' else [sum(layout)]
            # Enumerate multiples of 16. Instantiate shortlisted models on CPU to count compute.
            choices=[]
            for d in range(128,513,16):
                widths=[d,round(d*1.5/16)*16,2*d,round(d*1.5/16)*16,d] if family=='C' else [d]
                with torch.device('meta'):
                    n=size(DiT(ref,widths,depths))
                choices.append((abs(n-budget),n,widths))
            error,n,widths=min(choices)
            assert error<.1*budget
            net=DiT(ref,widths,depths)
            assert size(net)==n
            specs[family+'_'+kind]=dict(depths=depths,widths=widths,params=n,**profile(net))
    print(json.dumps(specs))
    (root/'architectures.json').write_text(json.dumps(specs,indent=2))
