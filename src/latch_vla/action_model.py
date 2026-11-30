"""Task-independent object goal tokens and an exact native fallback."""

import numpy as np
import torch
from torch import nn

KINDS=['cube','cover','pad']



def goal_vector(component,kind,components,phase=0,total=1,width=.04,elapsed=0):
    center=np.asarray(component['center'],float);box=np.asarray(component['bbox'],float)
    nearby=[np.linalg.norm(center-np.asarray(c['center'])) for c in components if np.linalg.norm(center-np.asarray(c['center']))>1]
    # The reader's soft probabilities determine whether to use a goal upstream.
    # Action training consumes its accepted-target contract, not simulated GT
    # probabilities masquerading as JEV predictions. The same contract is used
    # at deployment after actual JEV selection.
    value=np.r_[box/128.-1.,center/128.-1.,np.log1p(component['area'])/7.,np.eye(3)[KINDS.index(kind)],
                center/128.-1.,[0.,0.],[1.,0.,0.],0.,0.,width/.04,
                0.,1.,min(nearby,default=64.)/64.,1.]
    assert value.shape==(24,) and np.isfinite(value).all()
    return value.astype(np.float32)



class GoalTokens(nn.Module):
    def __init__(self,hidden=2560):
        super().__init__();self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(24,128),nn.SiLU(),nn.Linear(128,2*hidden))
        nn.init.normal_(self.net[-1].weight,std=.001);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        # Stage counters and elapsed time belong to the public task-state
        # manager. They are deliberately not learned from future expert
        # trajectory length or from task-dependent subtask naming conventions.
        # Masking also canonicalizes already cached raw annotation vectors.
        x=x.float().clone();x[:,[17,18,20]]=0
        return self.net(x).reshape(-1,2,self.hidden)



def inject_goal(args,encoder,goals):
    args=dict(args);condition=args['condition_hidden_states'];tokens=encoder(goals).to(condition.dtype)
    mask=args['condition_attention_mask'];pos=args['condition_position_ids']
    start=pos.masked_fill(~mask.bool().unsqueeze(0),-1).amax(dim=(0,2))+1
    gp=(start[None,:,None]+torch.arange(2,device=condition.device)[None,None,:]).expand(3,-1,-1)
    args['condition_hidden_states']=torch.cat([condition,tokens],1)
    if args.get('condition_token_embeds') is not None:
        args['condition_token_embeds']=torch.cat([args['condition_token_embeds'],torch.zeros_like(tokens)],1)
    args['condition_attention_mask']=torch.cat([mask,torch.ones((condition.shape[0],2),dtype=mask.dtype,device=mask.device)],1)
    args['condition_position_ids']=torch.cat([pos,gp],2)
    return args

