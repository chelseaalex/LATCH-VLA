"""MotorGuard: bounded geometric refinement toward the verified target before a wrong-object lift."""

import numpy as np
from motor_geometry import PandaGeometry, image_points, table_xy
from settings import calibration

class MotorGuard:
    def __init__(self):
        self.calibration=calibration('geometry');self.geometry=PandaGeometry(self.calibration['tool_offset']);self.goal=None;self.pixel=None;self.stage=None;self.start=0;self.stage_start=0;self.completed=0;self.rotation=None;self.last_target=None;self.attempts=0;self.audit=[];self.failed_budget=False
        self.empty_samples=0;self.retry_bound=False;self.rebind_pending=False;self.trusted_goal=None;self.reacquire_anchor=None;self.synced_cycle=-1
    def reacquire(self,episode,state,reason):
        self.attempts+=1;self.empty_samples=0
        if self.attempts>2:
            self.failed_budget=True;self.stage=None;self.audit.append(dict(event='empty_grasp_retry_limit',step=episode.steps,attempts=self.attempts));return False
        self.stage='reacquire';self.stage_start=episode.steps;self.retry_bound=True;self.rebind_pending=True;self.reacquire_anchor=(self.trusted_goal if self.trusted_goal is not None else self.goal).copy()
        self.audit.append(dict(event='empty_grasp_reacquire',step=episode.steps,reason=reason,width=float(state[-1]),attempt=self.attempts,old_goal_xy=self.goal.tolist()))
        return True
    def apply(self,actions,memory,episode):
        actions=np.asarray(actions).copy();counter=getattr(memory,'counter',None)
        if counter is None or memory.active is None:return actions,16
        if counter.completed!=self.completed or counter.holding:
            if self.stage:self.audit.append(dict(step=episode.steps,event='motor_handoff_to_verified_ledger',completed=counter.completed,holding=counter.holding))
            self.stage=None;self.attempts=0;self.failed_budget=False;self.completed=counter.completed;self.empty_samples=0;self.retry_bound=False;self.rebind_pending=False
            if counter.holding:return actions,16
        if counter.completed>=memory.required or self.failed_budget:return actions,16
        state=np.asarray(episode.client.states[-1]);width=float(state[-1])
        index=memory.active;component=memory.tracker.components[memory.tracker.visible[index]] if index in memory.tracker.visible else None
        # A lifted cube no longer lies on the calibrated table plane. Lock the
        # pre-contact location during descent/closing/lift instead of chasing
        # an occluded or rising colored patch through a planar projection.
        if component is not None and (self.goal is None or self.stage in [None,'clearance','approach','reacquire'] and width>.032):
            front=next(f.rgb for f in episode.evidence.current if f.camera=='front');self.pixel=image_points(component,front)[self.calibration['pixel_mode']];point=table_xy(self.calibration['homography'],self.pixel)
            anchor=self.trusted_goal if self.retry_bound and self.trusted_goal is not None else self.goal
            if anchor is None or np.linalg.norm(point-anchor)<.08:
                self.goal=point;self.trusted_goal=point.copy();self.last_target=episode.steps
                if counter.completed>0 and width>.032 and hasattr(counter,'contact'):
                    counter.contact.goal_xy=point.copy()
                    if self.synced_cycle!=counter.completed:
                        self.synced_cycle=counter.completed;self.audit.append(dict(event='cycle_contact_identity_refreshed',step=episode.steps,completed=counter.completed,goal_world_xy=point.tolist()))
                if self.retry_bound and width>.032 and hasattr(counter,'contact'):
                    counter.contact.goal_xy=point.copy()
                    if self.rebind_pending:
                        counter.contact.near=counter.contact.last_contact=None;counter.contact.widths.clear();self.rebind_pending=False
                        self.audit.append(dict(event='retry_contact_identity_rebound',step=episode.steps,goal_world_xy=point.tolist()))
        if self.goal is None:return actions,16
        q=state[:7];pose=self.geometry.pose(q);position=pose[:3,3];distance=float(np.linalg.norm(position[:2]-self.goal));tolerance=self.calibration['xy_guard_tolerance'];reason=None
        if self.stage is None:
            predicted=[self.geometry.pose(a[:7])[:3,3] for a in actions[:16]]
            risk=any(a[-1]<0 and p[2]<.12 and np.linalg.norm(p[:2]-self.goal)>tolerance for a,p in zip(actions[:16],predicted))
            opening=any(a[-1]>.2 for a in actions[:8])
            contact=.008<width<.03 and position[2]<.07 and distance<min(tolerance,.018)
            if contact and opening:
                self.stage='lift';reason='contact_at_selected_target_but_base_proposes_release'
            elif risk and position[2]<.22:
                self.stage='clearance' if position[2]<.07 or width<.025 else 'approach';reason='proposed_close_or_lift_is_spatially_bound_to_another_location'
            if self.stage:
                self.start=self.stage_start=episode.steps;self.rotation=pose[:3,:3].copy();self.attempts=0
                self.audit.append(dict(step=episode.steps,event='motor_guard_engaged',reason=reason,selected_identity=index,goal_world_xy=self.goal.tolist(),tcp_world=position.tolist(),width=width,proposed_first_action=actions[0].tolist()))
            else:return actions,16
        if episode.steps-self.start>self.calibration['control']['max_intervention_steps']:
            self.audit.append(dict(step=episode.steps,event='motor_guard_budget_exhausted',stage=self.stage));self.stage=None;self.failed_budget=True;return actions,16
        if self.stage=='lift':
            commands=np.asarray(episode.client.commands[-4:]);closed=commands.shape==(4,8) and bool(np.all(commands[:,-1]<-.8))
            self.empty_samples=self.empty_samples+1 if width<.007 and closed else 0
            if self.empty_samples>=2 and not self.reacquire(episode,state,'Two consecutive empty widths during commanded closed lift'):return actions,16
        else:self.empty_samples=0
        stage=self.stage;desired=np.r_[self.goal,.09];grip=1.
        if stage=='reacquire':
            # Retreat toward the fixed robot base and above the target to clear
            # the camera ray. Never descend to a stale location while identity
            # is invisible;require a new RGB binding before the next attempt.
            desired=np.r_[self.reacquire_anchor+[-.10,0.],.18]
            if component is not None and not self.rebind_pending and width>.035 and position[2]>.12:self.stage='approach';self.stage_start=episode.steps
        elif stage=='clearance':
            desired=np.r_[position[:2],.10]
            if position[2]>.085 and width>.035:self.stage='approach';self.stage_start=episode.steps
        elif stage=='approach':
            if distance<.009 and abs(position[2]-.09)<.018:self.stage='descend';self.stage_start=episode.steps
        elif stage=='descend':
            desired=np.r_[self.goal,self.calibration['plane_height']]
            if distance<.009 and position[2]<.032:self.stage='close';self.stage_start=episode.steps
        elif stage=='close':
            desired=np.r_[self.goal,self.calibration['plane_height']];grip=-1.
            if episode.steps-self.stage_start>=8:
                if width>.007:self.stage='lift';self.stage_start=episode.steps
                elif episode.steps-self.stage_start>=16:
                    if not self.reacquire(episode,state,'Fully closed fingers remained empty at pickup pose'):return actions,16
        elif stage=='lift':desired=np.r_[self.goal,.14];grip=-1.
        # Preserve orientation,apply the robot's exact joint constraints,and
        # refresh RGB/proprio after four commands while correcting a grasp.
        solved=self.geometry.solve(q,desired,self.rotation);limit=self.calibration['control']['max_joint_step'];result=actions.copy()
        for i in range(len(result)):
            result[i,:7]=q+np.clip(solved-q,-limit*(i+1),limit*(i+1));result[i,:7]=np.clip(result[i,:7],self.geometry.lower+.002,self.geometry.upper-.002);result[i,7]=grip
        self.audit.append(dict(step=episode.steps,event='motor_target_correction',stage=stage,next_stage=self.stage,goal_world_xy=self.goal.tolist(),target_pixel=self.pixel.tolist(),tcp_world=position.tolist(),desired_tcp_world=desired.tolist(),command_tcp_world=self.geometry.pose(result[0,:7])[:3,3].tolist(),width=width,completed=counter.completed,required=memory.required))
        return result,4

