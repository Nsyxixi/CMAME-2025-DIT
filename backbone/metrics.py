"""Evaluate saved physical-unit ensembles. No GPU needed."""
from check import *
import pandas as pd
import torch
from net import base
from losses.metric import metric_func_2D
from scipy.fft import fft2
from itertools import combinations

axes=(-2,-1)
freq=np.fft.fftfreq(64)*64
radius=np.hypot(freq[:,None],freq)
bins=np.floor(radius).astype(int)
def spectrum(x):
    f=fft2(x-x.mean(axes,keepdims=True),norm='ortho')
    spec=np.stack([np.bincount(bins.ravel(),weights=a.ravel()) for a in (abs(f)**2).sum(1)])
    return f,spec[:,1:]

def grad(z):
    return np.sqrt(sum(((np.roll(z,1,axis)-z)**2).sum((1,2,3)) for axis in axes))

def norm(z):
    return np.sqrt((abs(z)**2).reshape(len(z),-1).sum(1))

def metrics(truth,samples,mask,std):
    t=truth.astype(float)
    s=samples.astype(float)
    y=s.mean(1)
    obs=mask.astype(float)
    m=1-obs
    k=s.shape[1]
    count=m.sum(axes)
    def avg(z):
        return ((z*m).sum(axes)/count).mean(1)
    err=y-t
    e=err*m
    rmse=np.sqrt((e**2).sum(axes)/count)
    rel=rmse/np.sqrt(((t*m)**2).sum(axes)/count)
    ref=metric_func_2D(torch.from_numpy(y),torch.from_numpy(t),torch.from_numpy(obs),channel_mean=False)
    np.testing.assert_allclose(rmse.mean(0),ref[0].numpy(),rtol=1e-6)
    np.testing.assert_allclose(rel.mean(0),ref[1].numpy(),rtol=1e-6)
    # Evaluate full periodic fields using one fixed train scale per variable.
    ft,pt=spectrum(t/std)
    fy,py=spectrum(y/std)
    high=radius>=16
    f_err=norm(np.sqrt(py)-np.sqrt(pt))/norm(np.sqrt(pt))
    hf_err=norm((fy-ft)[:,:,high])/norm(ft[:,:,high])
    hfp=py[:,15:].sum(1)/pt[:,15:].sum(1)
    member_power=np.mean([spectrum(s[:,j]/std)[1] for j in range(k)],axis=0)
    member_ratio=member_power[:,15:].sum(1)/pt[:,15:].sum(1)
    member_rmse=np.mean([np.sqrt((((s[:,j]-t)*m)**2).sum(axes)/count).mean(1) for j in range(k)],axis=0)
    mu=(y*m).sum(axes)/count
    target=(t*m).sum(axes)/count
    crps=avg(abs(s-t[:,None]).mean(1))
    for i,j in combinations(range(k),2):
        crps-=avg(abs(s[:,i]-s[:,j]))/k**2
    spread=np.sqrt(avg(s.var(1,ddof=1)))
    expected=spread*np.sqrt(1+1/k)
    coverage=avg((t>=s.min(1))&(t<=s.max(1)))
    sensor=np.sqrt(((err*obs)**2).sum((1,2,3))/(3*obs.sum((1,2,3))))
    assert not sensor.any()
    out=dict(member_HF_ratio=member_ratio,member_RMSE=member_rmse,RMSE=rmse.mean(1),MAE=avg(abs(err)),nRMSE=rel.mean(1),relative_L2=norm(e)/norm(t*m),
             grad_rel=grad(e/std)/grad(t/std),spectrum_rel=f_err,HF_rel=hf_err,HF_power_ratio=hfp,
             complexity=pt[:,15:].sum(1)/pt.sum(1),sensor_RMSE=sensor,
             mean_bias_abs=abs(mu-target).mean(1),spatial_sd_MAE=abs(y.std(axes)-t.std(axes)).mean(1),
             ens_spread=spread,spread_gap_abs=abs(expected-np.sqrt(avg(err**2))),CRPS=crps,
             coverage=coverage,**{f'RMSE_{c}':rmse[:,i] for i,c in enumerate('uvh')},
             **{f'nRMSE_{c}':rel[:,i] for i,c in enumerate('uvh')})
    extra=dict(cRMSE=float(ref[2].mean()),coverage_gap=abs(coverage.mean()-(k-1)/(k+1)))
    return pd.DataFrame(out),extra,pt.mean(0),py.mean(0),member_power.mean(0)

def main():
    names=read(root/'locked.json')['models']
    frames,rows,costs,spectra=[],[],[],[]
    paired={}
    for name in names:
        for seed in p['final_seeds']:
            folder=root/'test'/f'{name}_{seed}'
            src=root/'final'/folder.name
            info=read(src/'start.json')
            h=read(src/'done.json')
            meta=read(folder/'done.json')
            spec=arch[name]
            assert meta['gpu']==info['gpu']
            std=np.array(info['std'])[None,:,None,None]
            costs.append(dict(model=name[0],seed=seed,params=spec['params'],GFLOPs=spec['GFLOPs'],
                              PC20_GFLOPs=39*spec['GFLOPs'],train_s=h['gpu_s'],wall_s=h['seconds'],
                              train_GiB=h['peak_bytes']/2**30,active_GiB=h['active_peak']/2**30,
                              reserved_GiB=h['first_interval_reserved']/2**30,
                              one_ms=1000*np.median(meta['latency_1']),four_ms=1000*np.median(meta['latency_4']),
                              infer_GiB=meta['peak_1']/2**30,throughput_ms=meta['40']['seconds']*1000/p['test_n']))
            for layout in p['test_layouts']:
                with np.load(folder/f'{layout}.npz') as d:
                    ids,t,m,s=(d[i] for i in ['ids','truth','mask','draws'])
                assert len(np.unique(ids))==p['test_n'] and len(np.unique(ids//50))==50 and ids.min()>=10000
                assert (m.sum((1,2,3))==int(layout.replace('grid',''))).all()
                assert s.shape==(len(ids),p['test_ensemble'],3,64,64)
                if layout not in paired:
                    paired[layout]=(ids,t,m,meta[layout]['paired'])
                for a,b in zip((ids,t,m),paired[layout]):
                    np.testing.assert_array_equal(a,b)
                assert meta[layout]['paired']==paired[layout][-1]
                metrics_frame,extra,gt,gen,member=metrics(t,s,m,std)
                assert np.isfinite(metrics_frame.values).all()
                key=dict(model=name[0],seed=seed,layout=layout)
                spectra.append(pd.DataFrame(dict(**key,k=np.arange(1,len(gt)+1),truth=gt,reconstruction=gen,member=member)))
                rows.append(dict(**key,**metrics_frame.mean().to_dict(),**extra,
                                 total_s=meta[layout]['seconds'],batch_peak_GiB=meta[layout]['peak']/2**30))
                frames.append(metrics_frame.assign(**key,frame=ids))
                print(name,seed,layout,rows[-1]['nRMSE'],flush=True)
    assert (paired['12'][2]<=paired['40'][2]).all() and (paired['40'][2]<=paired['122'][2]).all()
    df=pd.concat(frames)
    df['band']=np.where(df.complexity>=df.complexity.median(),'high','low')
    df.to_csv(root/'frames.csv',index=False)
    pd.concat(spectra).to_csv(root/'spectra.csv',index=False)
    split=df.groupby(['model','seed','layout','band'],as_index=False)[['nRMSE','RMSE','HF_rel','grad_rel','complexity']].mean()
    results=pd.DataFrame(rows)
    random=results[results.layout!='grid40'].groupby(['model','seed'],as_index=False).mean(numeric_only=True)
    results=pd.concat([results,random.assign(layout='macro')])
    for tag,table,keys in [('metrics',results,['model','layout']),('costs',pd.DataFrame(costs),['model']),
                           ('complexity',split,['model','layout','band'])]:
        table.to_csv(root/f'{tag}_seeds.csv',index=False)
        agg=table.drop(columns='seed').groupby(keys).agg(['mean','std'])
        agg.columns=['_'.join(c) for c in agg.columns]
        agg.to_csv(root/f'{tag}.csv')
    diff=[]
    for a,b in ['BA','CB','CA']:
        vals=['RMSE','nRMSE','HF_rel','grad_rel','spectrum_rel','CRPS']
        def block(letter):
            return results[results.model==letter].set_index(['layout','seed'])[vals]
        delta=block(a)-block(b)
        diff.append(delta.reset_index().assign(pair=a+'-'+b))
    pd.concat(diff).to_csv(root/'paired.csv',index=False)

if __name__=='__main__':
    main()
