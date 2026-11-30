"""Object ledger: binds reader targets to tracked RGB candidates and emits goal vectors."""

from contextlib import contextmanager
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from action_model import goal_vector
from action_readers import read_targets
import perception


class Tracker:
    def __init__(self,components,kind):
        self.items=[dict(c) for c in components];self.kind=kind;self.gaps=np.zeros(len(components),int);self.visible={i:i for i in range(len(components))};self.components=components
    def update(self,rgb):
        if self.kind=='cover':
            import unmask_binding
            found=unmask_binding.covers(rgb)
        else:found=perception.components(rgb,self.kind)
        self.components=found;self.visible={}
        if not self.items or not found:
            self.gaps+=1;return
        cost=np.linalg.norm(np.asarray([c['center'] for c in self.items])[:,None]-np.asarray([c['center'] for c in found])[None],axis=-1)
        for i,c in enumerate(self.items):
            for j,d in enumerate(found):
                if c.get('color')!=d.get('color'):cost[i,j]=1e5
        rr,cc=linear_sum_assignment(cost)
        for i,j in zip(rr,cc):
            limit=8. if self.kind=='pad' else 12.+min(8.,self.gaps[i])
            if cost[i,j]>limit:continue
            alternatives=np.sort(cost[i]);margin=alternatives[1]-alternatives[0] if len(alternatives)>1 else 100.
            if self.gaps[i]>8 and margin<4:continue
            self.items[i]=dict(found[j]);self.gaps[i]=0;self.visible[int(i)]=int(j)
        for i in range(len(self.items)):
            if i not in self.visible:self.gaps[i]+=1



class ActionMemory:
    def __init__(self,root,row,judge):
        self.root=root;self.row=row;self.judge=judge;self.plan=None;self.tracker=None;self.last=-1;self.last_attempt=-1000
        self.pick=None;self.events=[];self.active=None;self.last_native='';self.completed=set()
    def observed(self,episode):
        frames={f.step:f.rgb for f in episode.archive+episode.history if f.camera=='front'}
        return sorted(frames),frames
    def refresh(self,episode):
        steps,frames=self.observed(episode)
        plan=read_targets(self.root,self.row,np.stack([frames[k] for k in steps]),episode.evidence.instruction,self.judge,
                          f'{self.row["id"]}_{episode.steps}')
        self.last_attempt=episode.steps
        if not plan['pool'] or not plan['targets']:
            self.events.append(dict(step=episode.steps,event='no_reliable_goal',evidence=plan['audit_path']));return False
        self.plan=plan;self.tracker=Tracker(plan['pool'],plan['kind']);self.last=steps[-1]
        self.events.append(dict(step=episode.steps,event='jev_plan_bound',targets=plan['targets'],evidence=plan['audit_path']))
        if self.row['task']=='PickHighlight':
            from goal_interface import ProgressNet
            import torch
            from settings import weight
            from switch_memory import SwitchingMemory
            checkpoint=torch.load(weight('progress.pt'),map_location='cpu',weights_only=False);progress=ProgressNet();progress.load_state_dict(checkpoint['state']);progress.eval()
            probabilities=[a['probabilities'] for a in plan['result']['answers']]
            self.pick=SwitchingMemory(plan['pool'],list(plan['targets'].values()),probabilities,progress,checkpoint['threshold'],anchor=episode.steps,mode='cycle_handoff')
        return True
    def decide(self,native,episode):
        task=self.row['task'];text=native.lower().strip()
        needed=(text.startswith('pick up') and 'Unmask' in task) or (text.startswith('pick up') and task in ['PickHighlight','VideoRepick']) or (task.startswith('VideoPlace') and 'target' in text and any(w in text for w in ['place','drop','move']))
        if not needed:return None,native,'native non-memory manipulation'
        if task=='PickHighlight' and episode.steps<128:return None,native,'collect initial cue with native actions'
        if self.plan is None:
            if episode.steps-self.last_attempt<64:return None,native,'reader retry interval'
            if not self.refresh(episode):return None,native,'no accepted JEV target'
        if self.pick is not None:
            old,conditioned,reason=self.pick.decide(native,episode)
            self.events=self.pick.events
            if old is None:return None,conditioned,reason
            i=self.pick.active
            if i not in self.pick.tracker.visible:return None,native,'Pick identity currently uncertain'
            component=self.pick.tracker.components[self.pick.tracker.visible[i]];self.active=i
            return goal_vector(component,'cube',self.pick.tracker.components,width=float(episode.client.states[-1][-1])),conditioned,reason
        steps,frames=self.observed(episode)
        for k in steps:
            if k>self.last:self.tracker.update(frames[k]);self.last=k
        if 'Unmask' in task:
            color=re.findall(r'\b(red|green|blue)\b',text)
            if len(set(color))!=1:return None,native,'native target color is ambiguous'
            index=self.plan['targets'].get(color[0])
        else:index=self.plan['targets'].get('event')
        self.active=index
        if index is None:return None,native,'JEV did not accept requested target'
        if index not in self.tracker.visible:
            if self.plan['kind']=='pad':component=self.tracker.items[index]
            else:return None,native,'bound object currently occluded or ambiguous'
        else:component=self.tracker.components[self.tracker.visible[index]]
        return goal_vector(component,self.plan['kind'],self.tracker.components,width=float(episode.client.states[-1][-1])),native,'accepted JEV target with current RGB geometry'



@contextmanager
def condition(executor,episode,memory,audit):
    import torch
    from evidence_vla.semantic_candidates import temporary_method
    generate=executor.vla.generate_subtask;head=executor.vla.action_head
    def generated(*args,**kwargs):
        result=generate(*args,**kwargs);n=kwargs['input_ids'].shape[1]
        native=executor.processor.tokenizer.decode(result[0,n:],skip_special_tokens=True).strip()
        goal,text,reason=memory.decide(native,episode);head.current_goal=goal
        audit.append(dict(step=episode.steps,native=native,conditioned=text,goal=None if goal is None else goal.tolist(),
                          target=memory.active,reason=reason,observed_frame=episode.evidence.current[0].step))
        if text==native:return result
        tokens=executor.processor.tokenizer.encode(text,add_special_tokens=False)+[executor.policy.im_end_id]
        return torch.cat([kwargs['input_ids'],torch.tensor([tokens],device=result.device,dtype=result.dtype)],1)
    try:
        with temporary_method(executor.vla,'generate_subtask',generated):yield
    finally:head.current_goal=None

