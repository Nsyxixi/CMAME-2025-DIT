"""Paired tests across complete held-out trajectories. No data assimilation."""
import argparse, time
from sampler import sample
from experiment import *
from losses.metric import metric_func_2D
from utils.inverse_utils import edm_sampler_cond

def selection(n):
    # Uniform coverage over 50 trajectories and 50 physical times, without frame reuse.
    assert n%50==0 and 50<=n<=2500
    k=n//50
    return np.array([10000+50*tr+(17*tr+j*50//k)%50 for tr in range(50) for j in range(k)])

def batch_inputs(x,ratio,level,start,ensemble):
    b=len(x)
    count=int(4096*ratio)
    idx,valid,mask=observe(x,torch.full((b,),count,device='cuda'),rng(2025,start,10),count)
    obs=x+level*torch.randn(x.shape,device='cuda',generator=rng(2025,start,11))*x
    z=torch.randn((b*ensemble,*x.shape[1:]),device='cuda',generator=rng(2025,start,12))
    return obs,idx,valid,mask,z

def reconstruct(group,model,sch,inputs,steps,ensemble):
    obs,idx,valid,mask,z=inputs
    value,pad=condition(group,obs,idx,valid,mask)
    def expand(a):
        return a.repeat_interleave(ensemble,dim=0)
    if pad is not None:
        value=(expand(value[0]),expand(pad))
        pad=value[1]
    else:
        value=expand(value)
    samples=sample(model,sch,z,expand(obs),expand(mask),(value,pad),steps)
    return samples.reshape(len(obs),ensemble,3,64,64).mean(1).float()

@torch.no_grad()
def validate_sampler(net):
    x=torch.randn((2,3,64,64),device='cuda')
    obs,idx,valid,mask,_=batch_inputs(x,.01,0,0,1)
    a=condition('A',obs,idx,valid,mask)
    sch=EDMDPMSolverMultistepScheduler()
    eps=torch.randn(x.shape,generator=rng(43,10,0),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        baseline=edm_sampler_cond(net,sch,batch_size=2,num_inference_steps=4,mask=mask.expand_as(x),
                                 known_latents=a[0][:,:3],known_channels=[0,1,2],
                                 generator=rng(43,10,0),device='cuda')
    ours=sample(net,sch,eps,x,mask,a,4)
    torch.testing.assert_close(ours,baseline,atol=1.e-6,rtol=1.e-6)
    print('PASS official predictor-corrector',float((ours-baseline).abs().max()))

@torch.no_grad()
def evaluate(group,root,cfg,base,step,tag,resume=False):
    folder=Path(root)/str(cfg['seed'])/group
    info=json.loads((folder/f'meta_{step}.json').read_text())
    assert info['config']['data']==cfg['data']
    model=build(group,cfg['seed'],base)
    model.load_state_dict(torch.load(folder/f'ema_{step}.pt',map_location='cpu',weights_only=True))
    model=model.cuda().to(memory_format=torch.channels_last).eval()
    scheduler=EDMDPMSolverMultistepScheduler(**base['noise_scheduler']['params'])
    if group=='A':
        validate_sampler(model)
    fields,mean,std=dataset(cfg)
    assert mean.flatten().tolist()==info['mean'] and std.flatten().tolist()==info['std']
    ids=selection(cfg['eval_n'])
    clean=fields[torch.as_tensor(ids,device='cuda')]
    truth=clean/.5*std+mean
    b=cfg['eval_batch']
    ens=cfg['ensemble']
    assert len(clean)%b==0
    out=folder/f'{tag}_{step}'
    out.mkdir(exist_ok=True)
    rows=[]
    if resume:
        assert json.loads((out/'settings.json').read_text())==cfg
        rows=json.loads((out/'metrics.json').read_text())
        for row in rows:
            assert (row['group'],row['step'],row['seed'])==(group,step,cfg['seed'])
            path=out/f"r{round(row['ratio']*1000)}_noise{round(row['level']*100)}.npz"
            with np.load(path) as d:
                assert np.array_equal(d['ids'],ids) and np.isfinite(d['pred']).all()
    else:
        (out/'settings.json').write_text(json.dumps(cfg,indent=2))
    for level in cfg['noise']:
        for ratio in cfg['ratios']:
            if any(row['level']==level and row['ratio']==ratio for row in rows):
                continue
            masks,preds,inputs_hash=[],[],[]
            elapsed=0
            for start in range(0,len(clean),b):
                inputs=batch_inputs(clean[start:start+b],ratio,level,start,ens)
                obs,idx,valid,mask,z=inputs
                inputs_hash.append(digest([('mask',mask),('observed',obs*mask),('latents',z)]))
                if start==0:
                    reconstruct(group,model,scheduler,inputs,2,ens)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                begin=time.perf_counter()
                y=reconstruct(group,model,scheduler,inputs,cfg['reverse_steps'],ens)
                torch.cuda.synchronize()
                elapsed+=time.perf_counter()-begin
                torch.testing.assert_close(y*mask,obs*mask,atol=1e-6,rtol=1e-6)
                masks.append(mask)
                preds.append(y/.5*std+mean)
            peak=torch.cuda.max_memory_allocated()
            mask=torch.cat(masks)
            prediction=torch.cat(preds)
            # Calculate the conserved-quantity RMS across all selected samples at once.
            channels=metric_func_2D(prediction.double(),truth.double(),mask=mask,channel_mean=False)
            scores=[float(m.mean()) for m in channels]
            assert np.isfinite(scores).all()
            errors=(prediction-truth).double()*(1-mask)
            per_frame=(errors.square().sum((-2,-1))/((1-mask).sum((-2,-1)))).sqrt()
            norms=((truth.double().square()*(1-mask)).sum((-2,-1))/(1-mask).sum((-2,-1))).sqrt()
            frame_nr=(per_frame/norms).mean(1)
            assert abs(float(frame_nr.mean())-scores[1])<1e-8
            row=dict(group=group,seed=cfg['seed'],step=step,ratio=ratio,level=level,
                     sensors=int(ratio*4096),RMSE=scores[0],nRMSE=scores[1],cRMSE=scores[2],
                     channels=[v.tolist() for v in channels],seconds=elapsed,seconds_per_frame=elapsed/len(ids),
                     peak=peak,paired=inputs_hash)
            rows.append(row)
            name=f'r{round(ratio*1000)}_noise{round(level*100)}'
            np.savez(out/f'{name}.npz',ids=ids,pred=prediction.cpu().numpy(),truth=truth.cpu().numpy(),
                     mask=mask.bool().cpu().numpy(),nrmse=frame_nr.cpu().numpy())
            (out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print(group,step,level,ratio,scores,elapsed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['A','B','C','D','E','F'])
    p.add_argument('--root',default='runs/main')
    p.add_argument('--config',default='config.json')
    p.add_argument('--seed',type=int)
    p.add_argument('--step',type=int)
    p.add_argument('--tag',default='eval')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--clean',action='store_true')
    p.add_argument('--budget',type=float)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg,base=settings(a.config)
    if a.seed is not None: cfg['seed']=a.seed
    if a.quick:
        cfg.update(eval_n=50,ensemble=1,noise=[0])
    if a.clean: cfg.update(noise=[0])
    step=a.step or cfg['steps']
    if a.budget:
        metas=[json.loads(f.read_text()) for f in (Path(a.root)/str(cfg['seed'])/a.group).glob('meta_*.json')]
        step=max(m['step'] for m in metas if m['gpu_s']<=a.budget)
    evaluate(a.group,a.root,cfg,base,step,a.tag,a.resume)
