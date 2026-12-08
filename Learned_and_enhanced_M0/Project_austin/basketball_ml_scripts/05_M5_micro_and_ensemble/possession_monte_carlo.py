"""MC-A: empirical league-wide alternating-possession simulation."""
import numpy as np
import pandas as pd

def simulate_margins(templates, times, simulations=20000, seed=42):
    """Shared simulated future margins for each clock, starting with home ball."""
    p=templates.points.to_numpy(dtype=int); d=templates.duration.to_numpy(dtype=int)
    counts=templates['count'].to_numpy(dtype=float)
    if (d<0).any() or (p<0).any() or (counts<=0).any() or not (d>0).any(): raise ValueError('Invalid templates')
    rng=np.random.default_rng(seed); cdf=np.cumsum(counts)/counts.sum()
    times=np.unique(np.asarray(times,dtype=int)); maximum=int(times.max())
    if times.min()<1 or simulations<1: raise ValueError('Invalid simulation settings')
    # Generate a common set of trajectories; record margin after all completed
    # possessions at each requested clock. Zero-duration events are allowed.
    result=np.empty((len(times),simulations),dtype=np.int32)
    elapsed=np.zeros(simulations,dtype=int); margin=np.zeros(simulations,dtype=int); side=np.ones(simulations,dtype=int)
    nxt=np.searchsorted(cdf,rng.random(simulations),side='right'); cdf[-1]=1
    for i,t in enumerate(times):
        steps=0
        while True:
            ix=np.flatnonzero(elapsed+d[nxt]<=t)
            if not len(ix): break
            elapsed[ix]+=d[nxt[ix]]; margin[ix]+=side[ix]*p[nxt[ix]]; side[ix]*=-1
            nxt[ix]=np.searchsorted(cdf,rng.random(len(ix)),side='right')
            steps+=1
            if steps>10000: raise RuntimeError('Simulation step limit exceeded')
        result[i]=np.sort(margin)
    return dict(zip(times,result))

def probability(margins, score, owner):
    # Away-first distribution is the reflection of home-first distribution.
    def win(a):
        l=np.searchsorted(a,-score,'left'); r=np.searchsorted(a,-score,'right')
        return (len(a)-(l+r)/2)/len(a)
    if owner==1: return win(margins)
    if owner==-1: return win(-margins[::-1])
    return (win(margins)+win(-margins[::-1]))/2
