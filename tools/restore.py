"""Recover an immutable experiment. Never replace a file with different contents."""
import argparse, hashlib, json, os, sys, tempfile, urllib.request, zipfile
from pathlib import Path
from pack import sha,root
release='https://github.com/Nsyxixi/CMAME-2025-DIT/releases/download/backbone-10k-v1/'
manifest=json.loads((root/'ASSETS.json').read_text())

def verify(path, digest):
    if not path.is_file() or sha(path)!=digest:
        raise SystemExit(f'Missing or incorrect SHA-256: {path}')

def install(f,path,digest):
    if path.exists():
        verify(path,digest)
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        tmp=Path(temp.name)
        try:
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(4194304),b''):
                temp.write(chunk)
                h.update(chunk)
            temp.close()
            if h.hexdigest()!=digest:
                raise SystemExit(f'Failed SHA-256 verification: {path}')
            if path.exists():
                verify(path,digest)
            else:
                os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)

def data():
    import numpy as np
    meta=json.loads((root/'data/regenerated.json').read_text())
    out=root/'data/regenerated.npy'
    if not out.exists():
        x=np.load(root/'data/trajectory0.npz',allow_pickle=False)['fields']
        coords=np.array(meta['center_row_col'])
        with tempfile.TemporaryDirectory(dir=out.parent) as d:
            tmp=Path(d)/out.name
            dest=np.lib.format.open_memmap(tmp,'w+',dtype='<f4',shape=tuple(meta['shape']))
            for i,pos in enumerate(coords):
                dest[i]=np.roll(x,pos-coords[0],axis=(-2,-1))
            dest.flush()
            del dest
            verify(tmp,meta['sha256'])
            if not out.exists():
                os.replace(tmp,out)
    verify(out,meta['sha256'])
    print('Verified data/regenerated.npy',flush=True)

def recover(name,info,args):
    path=args.assets/name
    if not path.exists() and args.download:
        print('Downloading',name,flush=True)
        with urllib.request.urlopen(release+name,timeout=180) as f:
            install(f,path,info['sha256'])
    verify(path,info['sha256'])
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist())!=sorted(info['files']):
            raise SystemExit('Archive file list mismatch: '+name)
        for key,digest in info['files'].items():
            target=(root/key).resolve()
            if not target.is_relative_to(root/'backbone'):
                raise SystemExit(f'Invalid destination: {key}')
            with z.open(key) as f:
                install(f,target,digest)
    print('Verified and restored',name,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets',type=Path,default=root/'assets')
    ap.add_argument('--download',action='store_true',help='Get missing archives from the tagged GitHub release')
    ap.add_argument('--scope',choices=['report','data','test','final','current','all'],default='report')
    args=ap.parse_args()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,key=line.split('  ',1)
        verify(root/key,digest)
    print('Verified repository snapshot',flush=True)
    if args.scope in {'data','current','all','final'}:
        data()
    for name,info in manifest.items():
        if (args.scope in {'all',info['category']} or
             (args.scope=='current' and info['category'] in {'final','test'})):
            recover(name,info,args)
    print('Verified scope:',args.scope)
if __name__=='__main__':
    main()
