import json,sys,csv
import numpy as np
from pathlib import Path
root=Path('backbone')
def read(path):
    return json.loads(path.read_text())
p=read(root/'protocol.json')
arch=read(root/'architectures.json')
def check(phase,seed,names):
    rows=[]
    for name in names:
        folder=root/phase/f'{name}_{seed}'
        info=read(folder/'start.json')
        assert info['architecture']==arch[name] and info['protocol']==p
        hist=read(folder/'history.json')
        assert read(folder/'done.json')==hist[-1]
        assert [h['step'] for h in hist]==p[phase]
        log=np.loadtxt(folder/'train.csv',delimiter=',',skiprows=1)
        assert np.isfinite(log).all() and len(log)==p[phase][-1]
        pair=[info[k] for k in ['common','first','order','mean','std','val_ids','gpu']]
        pair+=[[i['paired'] for i in h['val'].values()] for h in hist]
        if not rows:
            ref=pair
            tokens=log[:,-1]
        assert pair==ref and np.array_equal(tokens,log[:,-1])
        spec=arch[name]
        for h in hist:
            n=h['step']
            row=dict(model=name,seed=seed,step=n,depths='/'.join(map(str,spec['depths'])),
                     widths='/'.join(map(str,spec['widths'])),params=spec['params'],GFLOPs=spec['GFLOPs'],
                     loss_first50=log[:50,1].mean(),loss_last50=log[n-50:n,1].mean(),
                     train_s=h['gpu_s'],peak_GiB=h['peak_bytes']/2**30,nRMSE=h['nRMSE'],
                     **{'val_'+k:v['nRMSE'] for k,v in h['val'].items()},
                     val_s=sum(i['seconds'] for i in h['val'].values()))
            rows.append(row)
        print(name,seed,'loss',round(row['loss_first50'],4),round(row['loss_last50'],4),'nRMSE',round(row['nRMSE'],5),'s',round(row['train_s'],2))
    return rows
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='final':
        names=read(root/'locked.json')['models']
        rows=sum([check(phase,s,names) for s in p['final_seeds']],[])
    else:
        rows=check(phase,p[phase+'_seed'],arch)
    with (root/f'{phase}.csv').open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if phase=='search':
        selected=['A']
        for family in 'BC':
            pool=[r for r in rows if r['step']==p[phase][-1] and r['model'][0]==family]
            threshold=min(r['nRMSE'] for r in pool)*(1+p['tolerance'])
            selected.append(min((r for r in pool if r['nRMSE']<=threshold),key=lambda r:r['val_s'])['model'])
        print(selected)
        with (root/'locked.json').open('x') as f:
            json.dump(dict(models=selected,selection=p['selection'],results=rows),f,indent=2)
