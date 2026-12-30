"""Deterministic EDM predictor-corrector from official/utils/inverse_utils.py:86-187.
The observation clamp and the encoder input are passed independently for A/B/C.
"""
from experiment import *

@torch.no_grad()
def sample(model,scheduler,latents,observations,mask,cond,steps):
    scheduler.set_timesteps(steps,device=latents.device)
    sigmas=scheduler.sigmas.to(latents.device)
    unknown=1-mask
    x=latents.double()*sigmas[0]*unknown+observations*mask
    for i,(s,t) in enumerate(zip(sigmas[:-1],sigmas[1:])):
        d=(x-predict(model,scheduler,x,s,cond))/s
        trial=x+(t-s)*d*unknown
        if i+1<steps:
            dp=(trial-predict(model,scheduler,trial,t,cond))/t
            trial=x+(t-s)*(.5*d+.5*dp)*unknown
        x=trial
    return x
