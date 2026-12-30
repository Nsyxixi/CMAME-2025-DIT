"""Strictly load all nine final EMA models on CPU, then test their forward passes."""
from pathlib import Path
import sys,os,json
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'backbone'))
from net import model,size,torch
torch.set_num_threads(2)
b=root/'backbone'
cfg=json.loads((b/'protocol.json').read_text())
with torch.inference_mode():
    for name in json.loads((b/'locked.json').read_text())['models']:
        for seed in cfg['final_seeds']:
            run=b/'final'/f'{name}_{seed}'
            net=model(name,seed).eval()
            n=size(net)
            assert n==json.loads((run/'start.json').read_text())['architecture']['params']
            net.load_state_dict(torch.load(run/'ema_10000.pt',map_location='cpu',weights_only=True),strict=True)
            y=net(torch.zeros(1,3,64,64),torch.ones(1),torch.zeros(1,4,64,64)).sample
            assert y.shape==(1,3,64,64) and torch.isfinite(y).all()
            print(run.name,n,'OK',flush=True)
