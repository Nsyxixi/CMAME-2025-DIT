"""Locked final evaluation only. One run per architecture/seed."""
from run import *
# Local evaluation helpers share their filename with official/evaluate.py.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import selection,validate_sampler

@torch.no_grad()
def evaluate(name,seed):
    assert name in json.loads((root/'locked.json').read_text())['models']
    assert seed in p['final_seeds']
    src=root/'final'/f'{name}_{seed}'
    info=json.loads((src/'start.json').read_text())
    assert json.loads((src/'done.json').read_text())['step']==p['final'][-1]
    assert info['protocol']==p and info['gpu']==torch.cuda.get_device_name()
    net=model(name,seed)
    net.load_state_dict(torch.load(src/f"ema_{p['final'][-1]}.pt",map_location='cpu',weights_only=True))
    net=net.eval().cuda().to(memory_format=torch.channels_last)
    if name=='A':
        validate_sampler(net)
    sch=EDMDPMSolverMultistepScheduler(**base['noise_scheduler']['params'])
    fields,mu,std=dataset(True)
    assert info['mean']==mu.flatten().tolist() and info['std']==std.flatten().tolist()
    ids=selection(p['test_n'])
    y=fields[torch.as_tensor(ids-10000,device='cuda')]
    del fields
    out=root/'test'/f'{name}_{seed}'
    out.mkdir(parents=True,exist_ok=False)
    k,b=p['test_ensemble'],p['test_batch']
    assert len(ids)%b==0
    meta=dict(model=name,seed=seed,gpu=torch.cuda.get_device_name(),device=os.environ.get('CUDA_VISIBLE_DEVICES'))
    # Standalone one-field latency. Random draws prepared outside timed region.
    for members in [1,k]:
        args=inputs(y[:1],40,members,0,2027)
        for _ in range(2):
            draw(net,sch,y[:1],args,members)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(7):
            start=time.perf_counter()
            draw(net,sch,y[:1],args,members)
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
        meta[f'latency_{members}']=times
        meta[f'peak_{members}']=torch.cuda.max_memory_allocated()
    print('latency',np.median(meta['latency_1']),flush=True)
    write(out/'times.json',meta)
    for layout in p['test_layouts']:
        masks,values,hashes=[],[],[]
        elapsed=0.
        for start in range(0,len(y),b):
            part=y[start:start+b]
            items=inputs(part,layout,k,start,2027)
            hashes.append(digest(zip(['idx','valid','mask','latent','obs'],(*items,part*items[2]))))
            torch.cuda.synchronize()
            if start==0:
                torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            gen=draw(net,sch,part,items,k)
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-begin
            assert torch.isfinite(gen).all()
            assert ((gen-part[:,None])*items[2][:,None]).abs().max().item()<1.e-6
            values.append((gen*2*std+mu).cpu().numpy())
            masks.append(items[2].bool().cpu().numpy())
            del gen
        np.savez(out/f'{layout}.npz',ids=ids,truth=(y*2*std+mu).cpu().numpy(),
                 draws=np.concatenate(values),mask=np.concatenate(masks))
        meta[layout]=dict(seconds=elapsed,peak=torch.cuda.max_memory_allocated(),paired=hashes)
        print(layout,elapsed,flush=True)
        write(out/'times.json',meta)
    write(out/'done.json',meta)

if __name__=='__main__':
    _,name,seed=sys.argv[1:]
    evaluate(name,int(seed))
