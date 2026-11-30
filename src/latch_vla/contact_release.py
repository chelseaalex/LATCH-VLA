"""Contact-aware release evidence from public Panda proprioception only."""

import numpy as np
from collections import deque

class ContactRelease:
    def __init__(self,geometry,goal_xy,plane_height,others=()):
        self.geometry=geometry;self.goal_xy=np.asarray(goal_xy);self.plane=plane_height;self.others=np.asarray(others).reshape(-1,2);self.near=None;self.low=None;self.opened=0;self.armed=False;self.height=None;self.last_contact=None;self.wrong_contact=False;self.contact_distances=None;self.widths=deque(maxlen=3)
    def pose(self,state,step,holding):
        self.position(self.geometry.pose(state[:7])[:3,3],float(state[-1]),step,holding)
    def position(self,tcp,width,step,holding):
        self.height=float(tcp[2])
        self.widths.append(width)
        if width<.03 and tcp[2]<self.plane+.05 and np.linalg.norm(tcp[:2]-self.goal_xy)<.025:self.near=step
        if width<.03 and tcp[2]<self.plane+.05:self.last_contact=(step,tcp[:2].copy())
        if holding and width<.03 and tcp[2]<self.plane+.025:self.low=step
        self.opened=self.opened+1 if holding and width>.036 else 0
    def lifted(self,step):
        self.armed=self.near is not None and 0<=step-self.near<=20;self.low=None;self.opened=0;self.wrong_contact=False
        if self.last_contact is not None and step-self.last_contact[0]<=20 and len(self.others):
            point=self.last_contact[1];target=float(np.linalg.norm(point-self.goal_xy));other=float(np.linalg.norm(self.others-point,axis=1).min());self.contact_distances=dict(target=target,other=other);self.wrong_contact=target>.025 and other<.018 and target-other>.02
    def released(self,step):return self.armed and self.low is not None and 0<=step-self.low<=20 and self.opened>=3
    def certified_lift(self,step,commands,wrist_support):
        # Public executed commands distinguish an obstructed fully closed hand
        # from an empty hand intentionally commanded to an intermediate width.
        if self.near is None or not 0<=step-self.near<=20 or len(self.widths)<3:return False
        if commands is None or step<6 or len(commands)<step:return False
        recent=np.asarray(commands[step-6:step])
        return bool(recent.shape==(6,8) and np.all(recent[:,-1]<-.8) and min(self.widths)>.008 and max(self.widths)<.03 and np.ptp(self.widths)<.003 and self.height>=self.plane+.06 and wrist_support>.1)
    def reset(self):
        self.armed=False;self.low=None;self.opened=0;self.near=None;self.last_contact=None;self.widths.clear();self.wrong_contact=False;self.contact_distances=None

