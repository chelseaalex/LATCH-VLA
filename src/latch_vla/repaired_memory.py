"""Release commit from the event recognizer's table probability plus a sustained open gripper."""

import numpy as np
import torch
import integrated_memory as original
from settings import calibration

class ReleaseCounter(original.OnlineCounter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.hidden_down=0
        self.release_options=calibration('release')
    def observe(self,component,front,wrist,state,step):
        before=self.holding
        super().observe(component,front,wrist,state,step)
        if not self.release_options or not before or not self.holding:self.hidden_down=0;return
        with torch.no_grad():p=self.model(torch.from_numpy(np.asarray(self.window)[None]))[:,-1].softmax(-1)[0].numpy() if len(self.window)==32 else None
        # Match the zero-left-padding of the original online/offline recognizer.
        if p is None:
            window=np.zeros((32,119),np.float32);window[-len(self.window):]=np.asarray(self.window)
            with torch.no_grad():p=self.model(torch.from_numpy(window)[None])[:,-1].softmax(-1)[0].numpy()
        opened=float(state[-1])/.04>.9
        self.hidden_down=self.hidden_down+1 if opened and p[0]>=self.release_options['table_probability'] else 0
        if self.hidden_down>=self.release_options['open_samples']:
            self.completed+=1;self.holding=False;self.up=self.down=self.hidden_down=0
            self.events.append(dict(event='target_lift_release_committed',step=step,completed=self.completed,release_evidence='temporal table probability plus sustained open gripper after confirmed target lift',table_probability=float(p[0]),visible=component is not None))


original.OnlineCounter=ReleaseCounter

EventMemory=original.EventMemory

