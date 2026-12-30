"""Make immutable, size-bounded, lossless release assets from an experiment tree."""
from pathlib import Path
import hashlib,json,sys,zipfile
root=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):
            h.update(b)
    return h.hexdigest()

def pack(source,directory):
    directory.mkdir(exist_ok=True,parents=True)
    manifest={}
    def archive(name,category,paths):
        output=directory/(name+'.zip')
        assert paths
        info={'category':category,'files':{}}
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_STORED) as z:
            for path in sorted(paths):
                key=path.relative_to(source).as_posix()
                info['files'][key]=sha(path)
                z.write(path,key)
        info.update(sha256=sha(output),bytes=output.stat().st_size)
        assert info['bytes']<2_000_000_000
        manifest[output.name]=info
        print(output.name,info['bytes'],flush=True)
    b=source/'backbone'
    archive('predictions','test',list((b/'test').glob('*/*.npz')))
    for family in ('A','B_balanced','C_wide'):
        archive('final-'+family,'final',list((b/'final').glob(family+'_*/ema_10000.pt')))
    for model in sorted((b/'final').iterdir()):
        if model.is_dir():
            archive('earlier-'+model.name,'earlier',[f for f in model.glob('ema_*.pt') if f.name!='ema_10000.pt'])
    archive('search','search',list((b/'search').glob('*/ema_3000.pt')))
    assert sum(len(i['files']) for i in manifest.values())==99
    (root/'ASSETS.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    pack(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
