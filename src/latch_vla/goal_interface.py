"""Numeric object/event tokens; native actions remain bit-exact without a goal."""

import numpy as np
import torch
from torch import nn
import local_identity as local
import stage_probe as stage

GOAL_DIM=24

PROGRESS_DIM=18


def goal_vector(component,origin,components,probabilities,k,completed,width,elapsed,identity_valid=True):
    c=np.asarray(component['center'],float);o=np.asarray(origin['center'],float);box=np.asarray(component['bbox'],float)
    color=np.eye(3)[['red','green','blue'].index(component['color'])]
    distances=[np.linalg.norm(c-np.asarray(x['center'])) for x in components if x is not component and x['color']==component['color'] and np.linalg.norm(c-np.asarray(x['center']))>1.]
    result=np.r_[box/128.-1.,c/128.-1.,np.log1p(component['area'])/7.,color,o/128.-1.,np.clip((c-o)/64.,-2,2),
        probabilities,float(k)/3.,float(completed)/3.,width/.04,min(max(elapsed,0)/1200.,1.),1.,min(distances,default=64.)/64.,float(identity_valid)]
    assert result.shape==(GOAL_DIM,) and np.isfinite(result).all()
    return result.astype(np.float32)


def progress_vector(component,last_component,origin,wrist,width,previous_width,age,elapsed):
    visible=component is not None;c=component or last_component or origin
    center=np.asarray(c['center'],float);o=np.asarray(origin['center'],float);channel=['red','green','blue'].index(origin['color'])
    im=wrist.astype(float);mask=(im[...,channel]>80)&(im[...,channel]>(1.8 if channel==0 else 1.5)*(im.sum(-1)-im[...,channel]))
    areas=[float(mask[ys,xs].mean()) for ys,xs in [(slice(0,128),slice(0,128)),(slice(0,128),slice(128,None)),(slice(128,None),slice(0,128)),(slice(128,None),slice(128,None))]]
    color=np.eye(3)[channel]
    result=np.r_[float(visible),center/128.-1.,np.clip((center-o)/64.,-2,2),min(c['area']/origin['area'],4.)/4.,width/.04,(width-previous_width)/.04,
        areas,color,min(age/50.,1.),o[1]/128.-1.,min(max(elapsed,0)/1200.,1.)]
    assert result.shape==(PROGRESS_DIM,) and np.isfinite(result).all()
    return result.astype(np.float32)


class ProgressNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(PROGRESS_DIM,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):return self.net(x.float()).squeeze(-1)


class GoalMemory:
    def __init__(self,components,positives,probabilities,progress,threshold,anchor=128):
        self.components=components;self.positives=list(positives);self.probabilities=probabilities;self.progress=progress;self.threshold=threshold
        self.tracker=local.Tracker(components,step=anchor);self.last=anchor;self.anchor=anchor
        self.active=None;self.completed=set();self.pending_release=False;self.streak=0;self.open_streak=0;self.width=.04;self.events=[];self.active_since=anchor
    def advance(self,episode):
        pairs={}
        for f in episode.history:
            if f.step>self.last:pairs.setdefault(f.step,{})[f.camera]=f.rgb
        for step,pair in sorted(pairs.items()):
            if 'front' not in pair:continue
            detected=local.cube_components(pair['front']);self.tracker.update(detected,step);self.last=step
            previous=self.width;self.width=float(episode.client.states[step][-1]);self.open_streak=self.open_streak+1 if self.width>.035 else 0
            if self.active is None:continue
            i=self.active
            if self.pending_release:
                if self.open_streak>=3:
                    self.events.append(dict(step=step,event='release_confirmed',id=i));self.active=None;self.pending_release=False;self.streak=0
                continue
            current=detected[self.tracker.visible[i]] if i in self.tracker.visible else None
            if 'wrist' not in pair:continue
            feature=progress_vector(current,self.tracker.items[i],self.components[i],pair['wrist'],self.width,previous,step-self.tracker.items[i]['last_seen'],step-self.anchor)
            with torch.no_grad():score=float(torch.sigmoid(self.progress(torch.from_numpy(feature)[None]))[0])
            # Uncertain identity cannot establish which object was successfully lifted.
            self.streak=self.streak+1 if current is not None and score>=self.threshold else 0
            if self.streak>=3:
                self.completed.add(i);self.pending_release=True;self.events.append(dict(step=step,event='learned_lift_confirmed',id=i,score=score))
    def decide(self,native,episode):
        self.advance(episode);step=episode.steps;self.width=float(episode.client.states[-1][-1])
        if self.pending_release:return None,'place the cube onto the table','learned completion; wait for observed release'
        phase=stage.pickup_phase(native)
        if phase is None and native.strip().lower().startswith('pick up'):phase=(None,None)
        if phase is None:return None,native,'native non-pickup phase'
        remaining=[i for i in self.positives if i not in self.completed]
        if not remaining:return None,native,'no remaining event targets'
        avoid=None
        if self.active is not None and step-self.active_since>=240:
            alternatives=[i for i in remaining if i!=self.active and i in self.tracker.visible]
            if alternatives:
                avoid=self.active;self.events.append(dict(step=step,event='retry_rotation_not_completion',id=self.active));self.active=None
        if self.active is None:
            choices=[i for i in remaining if i in self.tracker.visible and i!=avoid]
            if not choices:return None,native,'event target not currently tracked'
            preferred=[i for i in choices if self.components[i]['color']==phase[1]] or choices
            self.active=min(preferred,key=lambda i:(self.tracker.items[i]['center'][0],i));self.active_since=step
            self.events.append(dict(step=step,event='bind_target',id=self.active))
        i=self.active
        if i not in self.tracker.visible:return None,native,'bound target identity uncertain'
        current=self.tracker.components[self.tracker.visible[i]]
        feature=goal_vector(current,self.components[i],self.tracker.components,self.probabilities[i],len(self.positives),len(self.completed),self.width,step-self.anchor)
        return feature,native,'numeric object/event tokens; original RGB unchanged'

