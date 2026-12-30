from net import *
import time,copy,csv,argparse
from sampler import sample
from noise_schedulers.noise_sampler import Karras_sigmas_lognormal
p=json.loads((root/'protocol.json').read_text())
def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))

def dataset(test=False):
    x=np.load(cfg['data'],mmap_mode='r').reshape(250,50,3,64,64)
    assert p['split']==[180,20,50]
    z=x[:180]
    mu=z.mean(axis=(0,1,3,4),dtype=np.float64)
    std=z.std(axis=(0,1,3,4),dtype=np.float64)
    def arr(z):
        return torch.tensor(z,device='cuda',dtype=torch.float32)
    mu,std=arr(mu).view(1,3,1,1),arr(std).view(1,3,1,1)
    fields=arr(x[200:] if test else x[:200]).flatten(0,1)
    return (fields-mu)/std*.5,mu,std

def inputs(y,layout,k,start,seed):
    if layout=='grid40':
        idx=torch.tensor([64*i+j for i in [6,19,32,45,58] for j in range(4,64,8)],device='cuda').expand(len(y),-1)
        v=torch.ones_like(idx,dtype=torch.bool)
        m=y.new_zeros(len(y),4096).scatter_(1,idx,1.).reshape(-1,1,64,64)
    else:
        n=int(layout)
        idx,v,m=observe(y,torch.full((len(y),),n,device='cuda'),rng(seed,start,10),n)
    z=torch.randn(len(y)*k,3,64,64,device='cuda',generator=rng(seed,start,11))
    return idx,v,m,z

def draw(net,sch,y,items,k):
    idx,v,m,z=items
    cond=condition('A',y,idx,v,m)[0]
    def rep(a):
        return a.repeat_interleave(k,dim=0)
    return sample(net,sch,z,rep(y),rep(m),(rep(cond),None),p['reverse_steps']).reshape(len(y),k,3,64,64).float()

@torch.no_grad()
def validate(net,y,mu,std,pilot):
    sch=EDMDPMSolverMultistepScheduler(**base['noise_scheduler']['params'])
    out={}
    k=p['val_ensemble']
    if pilot:
        y=y[:4]
    for n in p['sensors']:
        items=inputs(y,n,k,0,2026)
        torch.cuda.synchronize()
        start=time.perf_counter()
        pred=draw(net,sch,y,items,k)
        torch.cuda.synchronize()
        cost=time.perf_counter()-start
        mask=items[2]
        torch.testing.assert_close((pred-y[:,None])*mask[:,None],torch.zeros_like(pred),atol=1e-6,rtol=0)
        diff=(pred.mean(1)-y)*2*std*(1-mask)
        target=(y*2*std+mu)*(1-mask)
        rel=(diff.square().sum((-2,-1))/target.square().sum((-2,-1))).sqrt().mean()
        out[str(n)]=dict(nRMSE=rel.item(),seconds=cost,paired=digest(zip('ivmz',items)))
    return out

def train(phase,group,seed):
    b=p['batch']
    stages=p[phase]
    output=root/phase/f'{group}_{seed}'
    output.mkdir(parents=True,exist_ok=False)
    net=model(group,seed)
    spec=json.loads((root/'architectures.json').read_text())[group]
    assert size(net)==spec['params']
    meta=dict(group=group,phase=phase,seed=seed,protocol=p,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              device=os.environ.get('CUDA_VISIBLE_DEVICES'),architecture=spec,encoder=size(net.field_encoder),
              common=digest((k,v) for k,v in sorted(net.named_parameters()) if k.startswith(('field_encoder.','time_embedding.'))),
              initial=digest(net.named_parameters()))
    net=net.cuda().to(memory_format=torch.channels_last).train()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    fields,mean,std=dataset()
    ids=9000+torch.arange(p['val_n'],device='cuda')*50+(torch.arange(p['val_n'],device='cuda')*17+7)%50
    val=fields[ids]
    meta.update(mean=mean.flatten().tolist(),std=std.flatten().tolist(),val_ids=ids.tolist())
    scheduler=EDMDPMSolverMultistepScheduler(**base['noise_scheduler']['params'])
    sigmas=scheduler.sigmas.cuda()
    sampler=Karras_sigmas_lognormal(sigmas,P_mean=1.2,P_std=1.7)
    optcfg=base['optimizer']
    params=list(net.parameters())
    opt=torch.optim.AdamW(params,lr=float(optcfg['lr']),betas=tuple(optcfg['betas']),eps=float(optcfg['eps']),
                          weight_decay=float(optcfg['weight_decay']),fused=True)
    ema=list(avg.parameters())
    order=torch.cat([torch.randperm(9000,device='cuda',generator=rng(seed,i,0))
                     for i in range((stages[-1]*b+8999)//9000)])[:stages[-1]*b].view(-1,b)
    meta['order']=digest([('order',order)])
    def batch(i):
        clean=fields[order[i]]
        count=(4096*(torch.rand(b,device='cuda',generator=rng(seed,i,1))*.1).clamp_min(.001)).long()
        idx,valid,mask=observe(clean,count,rng(seed,i,2),416)
        sigma=sigmas[sampler(b,generator=rng(seed,i,3),device='cuda')].view(b,1,1,1)
        noise=torch.randn(clean.shape,device='cuda',generator=rng(seed,i,4))
        return clean,idx,valid,mask,sigma,noise
    static=batch(0)
    meta['first']=digest(zip(['clean','idx','valid','mask','sigma','noise'],static))
    (output/'start.json').write_text(json.dumps(meta,indent=2))
    def backward():
        opt.zero_grad(set_to_none=True)
        clean,idx,valid,mask,sigma,noise=static
        cond=condition('A',clean,idx,valid,mask)
        x=clean+noise*sigma*(1-mask)
        y=predict(net,scheduler,x,sigma,cond)
        loss=((sigma.square()+.25)/(.5*sigma).square()*(y-clean).square()).mean()
        loss.backward()
        norm=nn.utils.clip_grad_norm_(params,1.,foreach=True)
        return loss.detach(),norm
    # Capture only stateless forward/backward. No warm-up optimizer updates.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            warm,_=backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss,norm=backward()
    graph.replay()
    torch.testing.assert_close(loss,warm,atol=1e-5,rtol=1e-4)
    print('warmup ok',group,spec['params'],meta['encoder'],warm.item(),flush=True)
    torch.cuda.synchronize()
    elapsed=gpu_s=0.
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    log=(output/'train.csv').open('w',buffering=1)
    writer=csv.writer(log)
    writer.writerow(['step','loss','grad_norm','seconds','gpu_s','ema_decay','tokens_mean'])
    records=[]
    history=[]
    peak=reserved=active=0
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    events[0].record()
    for i in range(stages[-1]):
        step=i+1
        for dst,src in zip(static,batch(i)):
            dst.copy_(src)
        graph.replay()
        opt.step()
        decay=min(p['ema_cap'],1-step**(-base['ema']['ema_power']))
        with torch.no_grad():
            torch._foreach_lerp_(ema,params,1-decay)
        records.append(torch.stack((loss,norm,static[2].float().sum()/b)))
        if step%50==0 or step in stages:
            events[1].record()
            vals=torch.stack(records).cpu().numpy()
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            gpu_s+=events[0].elapsed_time(events[1])/1000
            assert np.isfinite(vals).all(),step
            for j,(l,n,tok) in enumerate(vals,step-len(vals)+1):
                writer.writerow([j,l,n,elapsed,gpu_s,min(p['ema_cap'],1-j**(-base['ema']['ema_power'])),tok])
            records=[]
            print(group,step,'loss',vals[:,0].mean(),'s',round(elapsed,2),flush=True)
            if step in stages:
                peak=max(peak,torch.cuda.max_memory_allocated())
                if not history:
                    reserved=torch.cuda.max_memory_reserved()
                active=max(active,torch.cuda.memory_stats()['active_bytes.all.peak'])
                results=validate(avg,val,mean,std,phase=='pilot')
                score=float(np.mean([a['nRMSE'] for a in results.values()]))
                row=dict(step=step,seconds=elapsed,gpu_s=gpu_s,peak_bytes=peak,first_interval_reserved=reserved,active_peak=active,val=results,nRMSE=score)
                history.append(row)
                print('validation',step,score,flush=True)
                write(output/'history.json',history)
                if phase=='final' or (phase=='search' and step==stages[-1]):
                    torch.save(avg.state_dict(),output/f'ema_{step}.pt')
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            events[0].record()
    log.close()
    write(output/'done.json',history[-1])

if __name__=='__main__':
    phase,name,seed=sys.argv[1:]
    if phase=='final' and name!='A':
        assert name in json.loads((root/'locked.json').read_text())['models']
    train(phase,name,int(seed))
