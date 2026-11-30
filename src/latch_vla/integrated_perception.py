"""RGB-only cube separation; no requested count, target or simulator geometry."""

import numpy as np
from scipy.ndimage import label

def cubes(frame):
    a=np.asarray(frame,np.float32);result=[]
    for channel,color in enumerate(['red','green','blue']):
        mask=(a[...,channel]>80)&(a[...,channel]>(1.8 if channel==0 else 1.5)*(a.sum(-1)-a[...,channel]));labs,n=label(mask)
        for j in range(1,n+1):
            part=labs==j;yy,xx=np.nonzero(part)
            if not 10<=len(yy)<=1000:continue
            # The160 threshold joined moderately lit side faces of neighboring
            # blue cubes.180 separates their bright top faces in the same RGB.
            seeds,ns=label(part&(a[...,channel]>=180));centers=[]
            for k in range(1,ns+1):
                y,x=np.nonzero(seeds==k)
                if len(y)>=6:centers.append([float(x.mean()),float(y.mean())])
            if len(centers)>1:
                cost=np.linalg.norm(np.stack([xx,yy],1)[:,None]-np.asarray(centers)[None],axis=2);ix=cost.argmin(1);groups=[(yy[ix==i],xx[ix==i]) for i in range(len(centers))]
            else:groups=[(yy,xx)]
            for y,x in groups:
                if not 10<=len(y)<=500:continue
                result.append(dict(kind='cube',color=color,center=[float(x.mean()),float(y.mean())],area=len(y),bbox=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1],split_from_component=len(centers)>1,seed_count=len(centers)))
    return sorted(result,key=lambda c:(['red','green','blue'].index(c['color']),c['center'][1],c['center'][0]))


def install():
    import perception,local_identity
    if getattr(perception,'integrated_cubes_installed',False):return
    original=perception.components
    local_identity.cube_components=cubes
    perception.components=lambda rgb,kind:cubes(rgb) if kind=='cube' else original(rgb,kind)
    perception.integrated_cubes_installed=True

