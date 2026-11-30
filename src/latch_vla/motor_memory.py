"""ContactCounter: the learned event recognizer gated by contact-verified lift and release evidence."""

import integrated_memory as original
from settings import calibration
from repaired_memory import ReleaseCounter
from motor_geometry import PandaGeometry, image_points, table_xy
from contact_release import ContactRelease

class ContactCounter(ReleaseCounter):
    commands=None
    def __init__(self,origin,front,*args,**kwargs):
        super().__init__(origin,front,*args,**kwargs);cal=calibration('geometry');geometry=PandaGeometry(cal['tool_offset']);point=table_xy(cal['homography'],image_points(origin,front)[cal['pixel_mode']])
        import perception
        import numpy as np
        pool=perception.components(front,'cube');selected=min(range(len(pool)),key=lambda i:np.linalg.norm(np.asarray(pool[i]['center'])-origin['center']));others=[table_xy(cal['homography'],image_points(c,front)[cal['pixel_mode']]) for i,c in enumerate(pool) if i!=selected];self.contact=ContactRelease(geometry,point,cal['plane_height'],others)
    def observe(self,component,front,wrist,state,step):
        before=self.holding;count=self.completed;self.contact.pose(state,step,before);super().observe(component,front,wrist,state,step)
        if self.completed!=count:self.contact.reset();return
        if not before and self.holding:
            # The GRU window still contains the preceding cycle after release.
            # Its next positive must describe a raised,nonempty current hand,
            # rather than a new close motion at table height.
            if self.contact.height<self.contact.plane+.06 or float(state[-1])<=.008:
                self.holding=False;self.up=self.down=self.hidden_down=0;self.events[-1].update(event='unverified_lift_rejected',reason='Neural lift lacks a raised nonempty gripper',tcp_height=self.contact.height,width=float(state[-1]));return
            self.contact.lifted(step)
            if self.contact.wrong_contact:
                self.holding=False;self.up=self.down=self.hidden_down=0;self.events[-1].update(event='unbound_lift_rejected',reason='Recent low contact is near another RGB object and far from the selected identity',contact_distances=self.contact.contact_distances)
        elif not before and not self.holding:
            x=self.window[-1]*self.scale+self.mean
            if self.contact.certified_lift(step,self.commands,float(x[87::2].max())):
                self.contact.lifted(step)
                if not self.contact.wrong_contact:
                    self.holding=True;self.up=self.down=self.hidden_down=0
                    self.events.append(dict(event='target_lift_confirmed',step=step,evidence='Selected RGB contact,6 executed fully-close commands,3 stable nonempty finger widths,FK lift and wrist color',widths=list(self.contact.widths),tcp_height=self.contact.height,contact_step=self.contact.near,wrist_color=float(x[87::2].max())))
        elif before and self.holding and self.contact.released(step):
            low=self.contact.low;self.completed+=1;self.holding=False;self.up=self.down=self.hidden_down=0;self.contact.reset();self.events.append(dict(event='target_lift_release_committed',step=step,completed=self.completed,release_evidence='Confirmed target lift,prelift contact at selected RGB target,low placement pose,and sustained open gripper',placement_step=low,tcp_height=self.contact.height,visible=component is not None))


original.OnlineCounter=ContactCounter

class EventMemory(original.EventMemory):
    def decide(self,native,episode):
        ContactCounter.commands=episode.client.commands
        return super().decide(native,episode)

