"""Recalculate metrics in a scratch directory so archived results remain unchanged."""
from pathlib import Path
import csv,math,sys,subprocess,tempfile
from pack import root

def compare(a,b):
    with a.open(newline='') as x,b.open(newline='') as y:
        left,right=csv.reader(x),csv.reader(y)
        assert next(left)==next(right),a.name
        for n,(r,s) in enumerate(zip(left,right,strict=True),2):
            for v,w in zip(r,s,strict=True):
                if v!=w:
                    assert math.isclose(float(v),float(w),rel_tol=1.e-6,abs_tol=1.e-10),(a.name,n,v,w)
    print('OK',a.name,flush=True)

with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    (tmp/'backbone').mkdir()
    for name in ['config.json','official','backbone/test','backbone/final','backbone/locked.json','backbone/architectures.json','backbone/protocol.json']:
        (tmp/name).symlink_to(root/name,target_is_directory=(root/name).is_dir())
    for args in [['check.py','final'],['metrics.py']]:
        subprocess.run([sys.executable,str(root/'backbone'/args[0]),*args[1:]],cwd=tmp,check=True)
    for f in sorted((tmp/'backbone').glob('*.csv')):
        compare(root/'backbone'/f.name,f)
