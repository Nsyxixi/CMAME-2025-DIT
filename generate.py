"""Regenerate the CMAME geometry with Cheng et al.'s unchanged periodic FTCS solver."""
from pathlib import Path
import hashlib
import json
import numpy as np
from shallow_water import shallow

def generate():
    n, frames, stride, seed = 64, 50, 200, 2025
    # Map the reference 50-cell grid to the same physical length on 64 cells.
    kw=dict(N=n, px=n//2, py=n//2, R=(4*n/50)**2, Hp=0.1,
            h_ini=1., g=1., b=0., dx=0.01*50/n, dt=0.0001, L=0.5)
    state=shallow(**kw)
    assert not (state.u.any() or state.v.any())
    mass=state.h.sum()
    fields=[]
    for _ in range(frames):
        for _ in range(stride):
            state.evolve()
        np.testing.assert_allclose(state.h.sum(), mass, rtol=1e-12)
        fields.append(np.stack((state.u,state.v,state.h)))
    base=np.stack(fields)
    assert np.isfinite(base).all() and base[:,2].min()>0
    # Translations commute exactly with the periodic stencil, including at the seam.
    centers=np.random.default_rng(seed).choice(n*n,250,replace=False)
    shifts=[(int(k//n)-n//2,int(k%n)-n//2) for k in centers]
    check=shallow(**dict(kw,px=kw['px']+shifts[0][0],py=kw['py']+shifts[0][1]))
    for j in range(frames):
        for _ in range(stride):
            check.evolve()
        np.testing.assert_array_equal(np.roll(base[j],shifts[0],axis=(-2,-1)),np.stack((check.u,check.v,check.h)))
    path=Path('data/regenerated.npy')
    path.parent.mkdir(exist_ok=True)
    out=np.lib.format.open_memmap(path,'w+',dtype=np.float32,shape=(250,*base.shape))
    for i,shift in enumerate(shifts):
        out[i]=np.roll(base,shift,axis=(-2,-1))
    out.flush()
    meta=dict(source='DL-WG/VIVID@d72b980ad4c13fe538de29e1587ba941457b42bf',params=kw,seed=seed,
              step_stride=stride,first_step=stride,shape=out.shape,channels=['u','v','h'],
              train=[0,200],test=[200,250],center_row_col=[divmod(int(k),n) for k in centers],
              mean=base.mean(axis=(0,2,3)).tolist(),std=base.std(axis=(0,2,3)).tolist(),
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(meta['mean'],meta['std'],meta['sha256'])

if __name__=='__main__':
    generate()
