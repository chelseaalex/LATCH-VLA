"""Small supervised RGB-geometry selector for the pick-up object in VideoPlace tasks."""

import numpy as np
import torch
from settings import calibration


def features(pool):
    out=[]
    for c in pool:
        x,y=np.asarray(c['center'])/128.-1;box=c['bbox'];w=(box[2]-box[0])/32.;h=(box[3]-box[1])/32.
        near=min((np.linalg.norm(np.asarray(c['center'])-d['center']) for d in pool if d is not c),default=64)/64.
        out.append([x,y,x*x,y*y,x*y,w,h,c['area']/256.,near,1.])
    return torch.tensor(out,dtype=torch.float32)



def choose(task,pool):
    if len(pool)==1:return 0,1.
    if not pool:return None,0.
    model=calibration('pickup_selector')['models'][task]
    if not model['enabled']:return None,0.
    with torch.no_grad():
        probability=(features(pool)@torch.tensor(model['weights'])).softmax(-1);confidence,index=probability.max(0)
    return (int(index) if confidence>=model['threshold'] else None),float(confidence)

