"""Temporal event recognizer: causal per-object lift/release GRU over RGB, proprioception and tracker features."""

import cv2
import numpy as np
from torch import nn


class TemporalEvent(nn.Module):
    def __init__(self,dim):
        super().__init__();self.input=nn.Sequential(nn.Linear(dim,64),nn.SiLU());self.temporal=nn.GRU(64,48,batch_first=True);self.output=nn.Linear(48,3)
    def forward(self,x):
        y,_=self.temporal(self.input(x));return self.output(y)


def features(component,last,origin,front,wrist,state,previous,reference):
    c=component or last or origin;p=np.asarray(c['center']);q=np.asarray(last['center']);o=np.asarray(origin['center']);channel=['red','green','blue'].index(origin['color'])
    f=front.astype(np.int16);w=wrist.astype(np.int16);delta=np.max(np.abs(f-reference.astype(np.int16)),axis=-1)>30
    colored=(f[...,channel]>80)&(f[...,channel]>1.5*(f.sum(-1)-f[...,channel]));neutral=np.ptp(f,axis=-1)<45
    wc=(w[...,channel]>80)&(w[...,channel]>1.5*(w.sum(-1)-w[...,channel]));wn=np.ptp(w,axis=-1)<45
    cx,cy=np.round(p).astype(int);x0,x1=max(0,cx-20),min(256,cx+21);y0,y1=max(0,cy-20),min(256,cy+21)
    patch=np.stack([colored,neutral&delta],-1)[y0:y1,x0:x1].astype(np.float32)
    local=cv2.resize(patch,(6,6),interpolation=cv2.INTER_AREA).reshape(-1) if patch.size else np.zeros(72,np.float32)
    wristmaps=cv2.resize(np.stack([wc,wn],-1).astype(np.float32),(4,4),interpolation=cv2.INTER_AREA).reshape(-1)
    value=np.r_[float(component is not None),np.clip((p-o)/32,-4,4),np.clip((p-q)/8,-4,4),np.log1p(c['area'])-np.log1p(origin['area']),state[-1]/.04,(state[-1]-previous[-1])/.04,np.clip((state[:7]-previous[:7])*10,-3,3),local,wristmaps].astype(np.float32)
    assert value.shape==(119,) and np.isfinite(value).all();return value
