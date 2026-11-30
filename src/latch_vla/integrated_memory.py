"""Event memory: per-object ledger of verified lift/release events for repeated pick-up stages."""

from collections import deque
import re
import numpy as np
import torch
from action_memory import ActionMemory
from action_model import goal_vector
from event_audit import TemporalEvent, features
from settings import calibration, weight


def repeats(instruction):
    words={'one':1,'two':2,'three':3,'1':1,'2':2,'3':3}
    matches=re.findall(r'\bfor\s+(one|two|three|[123])\s+times?\b',instruction.lower())
    if matches:return words[matches[-1]]
    if 'pick up the same block that was previously picked up again' in instruction.lower():return 1
    return None


class OnlineCounter:
    def __init__(self,origin,front,saved,threshold):
        self.origin=dict(origin);self.last=dict(origin);self.reference=front;self.model=TemporalEvent(119);self.model.load_state_dict(saved['state']);self.model.eval();self.mean=np.asarray(saved['mean'],np.float32);self.scale=np.asarray(saved['scale'],np.float32);self.threshold=threshold;self.window=deque(maxlen=32);self.previous=None;self.completed=0;self.holding=False;self.up=0;self.down=0;self.events=[]
    def observe(self,component,front,wrist,state,step):
        x=features(component,self.last,self.origin,front,wrist,state,self.previous if self.previous is not None else state,self.reference);self.window.append((x-self.mean)/self.scale);window=np.zeros((32,119),np.float32);window[-len(self.window):]=np.asarray(self.window)
        with torch.no_grad():p=self.model(torch.from_numpy(window)[None])[:,-1].softmax(-1)[0].numpy()
        visible=x[0]>.5;supported=visible or (x[87::2].max()>.1 and x[16:87:2].mean()>.08)
        if not self.holding:
            self.up=self.up+1 if supported and p[1]>=self.threshold and x[6]<.9 else 0
            if self.up>=2:self.holding=True;self.down=0;self.events.append(dict(event='target_lift_confirmed',step=step,probability=float(p[1])))
        else:
            self.down=self.down+1 if visible and p[0]>=.5 and x[6]>.85 else 0
            if self.down>=2:self.completed+=1;self.holding=False;self.up=0;self.down=0;self.events.append(dict(event='target_lift_release_committed',step=step,completed=self.completed))
        if component is not None:self.last=dict(component)
        self.previous=np.asarray(state).copy()


class EventMemory(ActionMemory):
    def __init__(self,root,row,judge):
        super().__init__(root,row,judge);self.counter=None;self.offset=None;self.required=None;self.last_sample=-1
    def decide(self,native,episode):
        if self.row['task']!='VideoRepick':return super().decide(native,episode)
        if self.plan is None:
            self.required=repeats(episode.evidence.instruction)
            if self.required is None:raise ValueError('Unrecognized public repetition instruction')
            if not self.refresh(episode):return None,native,'No reliable JEV physical identity; ledger not armed'
            selected=calibration('event');saved=torch.load(weight(selected['path']),map_location='cpu',weights_only=False);index=self.plan['targets'].get('event')
            if index is None:return None,native,'No unique accepted JEV identity'
            self.offset=episode.evidence.current[0].step-episode.steps
            initial={f.camera:f.rgb for f in episode.evidence.current};self.counter=OnlineCounter(self.plan['pool'][index],initial['front'],saved,selected['threshold']);self.counter.observe(self.plan['pool'][index],initial['front'],initial['wrist'],np.asarray(episode.client.states[-1]),episode.steps);self.last_sample=episode.steps
        index=self.plan['targets']['event'];pairs={}
        for f in episode.history:
            if f.step>self.last:pairs.setdefault(f.step,{})[f.camera]=f.rgb
        for clock,pair in sorted(pairs.items()):
            if 'front' not in pair or 'wrist' not in pair:continue
            self.tracker.update(pair['front']);self.last=clock;step=clock-self.offset
            if step%2 or step<=self.last_sample:continue
            assert 0<=step<len(episode.client.states),'Image/state clocks differ'
            component=self.tracker.components[self.tracker.visible[index]] if index in self.tracker.visible else None;n=len(self.counter.events);self.counter.observe(component,pair['front'],pair['wrist'],np.asarray(episode.client.states[step]),step);self.events.extend(self.counter.events[n:]);self.last_sample=step
        self.active=index
        if self.counter.completed>=self.required:text='press the button to finish';goal=None
        elif self.counter.holding:text='put it down';goal=None
        else:
            text=f'pick up the correct cube for the {["first","second","third"][self.counter.completed]} time'
            component=self.tracker.components[self.tracker.visible[index]] if index in self.tracker.visible else None
            goal=goal_vector(component,'cube',self.tracker.components,width=float(episode.client.states[-1][-1])) if component is not None else None
        if native!=text:self.events.append(dict(event='language_phase_reconciled',step=episode.steps,native=native,conditioned=text,completed=self.counter.completed,required=self.required,holding=self.counter.holding))
        return goal,text,'JEV identity plus verified target lift-release ledger'

