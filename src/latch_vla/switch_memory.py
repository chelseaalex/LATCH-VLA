"""Grasp/release evidence and phase synchronization; provisional retirement is not gold success."""

import numpy as np
from goal_interface import GoalMemory
from stage_probe import pickup_phase


class GraspReleaseCycle:
    def __init__(self,ident,color,bound_step,ordinal):
        self.ident=ident;self.color=color;self.bound_step=bound_step;self.ordinal=ordinal
        self.contact_streak=0;self.hold_at=None;self.hold_q=None;self.max_joint_motion=0.
        self.place_at=None;self.release_streak=0;self.release_at=None;self.evidence=[]

    def observe(self,step,state,command,wrist,last_seen):
        width=float(state[-1]);channel=['red','green','blue'].index(self.color)
        a=np.asarray(wrist,dtype=np.float32);roi=a[a.shape[0]//2:]
        colored=(roi[...,channel]>80)&(roi[...,channel]>(1.8 if channel==0 else 1.5)*(roi.sum(-1)-roi[...,channel]))
        fraction=float(colored.mean())
        contact=float(command[-1])<0 and .006<width<.03 and fraction>=.08
        self.contact_streak=self.contact_streak+1 if contact else 0
        if self.hold_at is None and self.contact_streak>=3 and step-last_seen<=32:
            self.hold_at=step;self.hold_q=np.asarray(state[:7],float).copy()
            self.evidence.append(dict(event='observed_contact_and_wrist_color',step=step,width=width,
                                      wrist_fraction=fraction,identity_gap_frames=step-last_seen))
        if self.hold_at is not None and contact:
            self.max_joint_motion=max(self.max_joint_motion,float(np.linalg.norm(np.asarray(state[:7])-self.hold_q)))
        releasing=self.hold_at is not None and self.place_at is not None and width>.035 and float(command[-1])>0
        self.release_streak=self.release_streak+1 if releasing else 0
        if self.release_at is None and self.release_streak>=3 and self.max_joint_motion>=.03:
            self.release_at=step
            self.evidence.append(dict(event='observed_release_after_place',step=step,width=width,
                                      max_joint_motion=self.max_joint_motion))

    def see_native(self,text,step):
        if text.strip().lower().startswith('place') and self.hold_at is not None and self.place_at is None:
            self.place_at=step;self.evidence.append(dict(event='native_place_intent',step=step))

    def permits_retirement(self,phase):
        return self.release_at is not None and phase is not None and phase[0]>self.ordinal



class SwitchingMemory(GoalMemory):
    def __init__(self,*args,mode='cycle_sync',**kwargs):
        super().__init__(*args,**kwargs)
        if mode not in ['conflict_yield','cycle_sync','cycle_handoff']:raise ValueError(mode)
        self.mode=mode;self.bound_phase=None;self.highest_ordinal=0;self.retired=set();self.cycles={}
        self.native_handoff=False

    def advance(self,episode):
        # Observe the currently bound object's cycle before the legacy classifier may clear active.
        ident=self.active;cycle=self.cycles.get(ident)
        if ident is not None and cycle is not None:
            frames={}
            for f in episode.history:
                if f.step>self.last:frames.setdefault(f.step,{})[f.camera]=f.rgb
            last_seen=self.tracker.items[ident]['last_seen']
            for step,pair in sorted(frames.items()):
                if 'wrist' not in pair or step>=len(episode.client.states):continue
                cycle.observe(step,episode.client.states[step],episode.client.commands[step-1],pair['wrist'],last_seen)
        super().advance(episode)

    def decide(self,native,episode):
        self.advance(episode);phase=pickup_phase(native);step=episode.steps
        if self.native_handoff:
            return None,native,'uncertain identity after completed cycle; native controller retains task control'
        if self.active is not None and self.active in self.cycles:self.cycles[self.active].see_native(native,step)
        if self.pending_release:
            return super().decide(native,episode)
        if phase is not None:
            if phase[0]<self.highest_ordinal:
                return None,native,'native ordinal regressed; preserve native actions'
            self.highest_ordinal=max(self.highest_ordinal,phase[0])
            if self.active is not None and self.bound_phase is not None:
                ident=self.active;cycle=self.cycles.get(ident)
                advanced=phase[0]>self.bound_phase[0]
                conflict=self.components[ident]['color']!=phase[1]
                if advanced or conflict:
                    if self.mode in ['cycle_sync','cycle_handoff'] and advanced and cycle is not None and cycle.permits_retirement(phase):
                        self.retired.add(ident)
                        self.events.append(dict(step=step,event='provisional_retirement_after_observed_cycle',id=ident,
                            old_phase=self.bound_phase,new_phase=phase,evidence=cycle.evidence,
                            confirmed_by_official_object_truth=False))
                        self.active=None;self.pending_release=False;self.streak=0
                    else:
                        return None,native,'native target changed; disable conflicting stale goal'
            if self.active is None:
                compatible=[i for i in self.positives if i not in self.completed|self.retired and
                            self.components[i]['color']==phase[1] and i in self.tracker.visible]
                if not compatible:
                    if self.mode=='cycle_handoff' and self.retired:
                        # A same-color detection returning later does not establish identity.
                        # Keep the native task controller in charge for this episode rather
                        # than silently trusting the pre-occlusion association again.
                        self.native_handoff=True
                        self.events.append(dict(step=step,event='native_handoff_identity_unresolved',
                                                requested_phase=phase,retired=sorted(self.retired)))
                    return None,native,'compatible next event target occluded; wait without binding another color'
        # Keep the original K and probability tokens. Provisional retirement affects selection,
        # and the expert-phase counter, but never masquerades as the legacy lift confirmation.
        strong=self.completed;self.completed=strong|self.retired
        before=self.active
        try:goal,text,reason=super().decide(native,episode)
        finally:self.completed=strong
        if self.active is not None and (before!=self.active or self.active not in self.cycles):
            self.bound_phase=phase
            self.cycles[self.active]=GraspReleaseCycle(self.active,self.components[self.active]['color'],step,phase[0] if phase else 1)
        if goal is not None and phase is not None and self.components[self.active]['color']!=phase[1]:
            return None,native,'no event target compatible with native color; preserve native actions'
        if goal is not None and phase is not None:
            # This is the expert phase counter,not a claim of per-object physical success.
            # An occluded intermediate grasp must not reset the next phase's conditioning.
            goal=goal.copy();goal[18]=max(float(goal[18]),float(phase[0]-1)/3.)
        return goal,text,reason

