"""Bind numeric target identity through both DiT condition input streams."""

import inspect
import torch
from torch import nn
from action_model import GoalTokens, inject_goal as legacy_inject


class BindingEncoder(nn.Module):
    def __init__(self,hidden=2560):
        super().__init__();self.base=GoalTokens(hidden)
        self.content=nn.Sequential(nn.Linear(24,128),nn.SiLU(),nn.Linear(128,2*hidden))
        nn.init.zeros_(self.content[-1].weight);nn.init.zeros_(self.content[-1].bias)
        self.hidden=hidden
    def forward(self,goals):return self.base(goals)
    def content_tokens(self,goals):
        goals=goals.float().clone();goals[:,[17,18,20]]=0
        return self.content(goals).reshape(-1,2,self.hidden)



def inject(args,encoder,goals):
    out=legacy_inject(args,encoder,goals)
    if out.get('condition_token_embeds') is not None:
        # The old interface put exact zeros here. Preserve exact old behavior
        # at initialization, then learn a direct target-content representation.
        out['condition_token_embeds']=torch.cat([args['condition_token_embeds'],encoder.content_tokens(goals).to(args['condition_token_embeds'].dtype)],1)
    return out



class BindingRoutedHead(nn.Module):
    def __init__(self,native,conditioned,encoder):
        super().__init__();self.native=native;self.conditioned=conditioned;self.encoder=encoder;self.current_goal=None
        self.action_dim=native.action_dim;self.action_horizon=native.action_horizon
    @torch.no_grad()
    def sample(self,*args,**kwargs):
        if self.current_goal is None:return self.native.sample(*args,**kwargs)
        bound=inspect.signature(self.conditioned.sample).bind(*args,**kwargs);bound.apply_defaults();inputs=dict(bound.arguments)
        goal=torch.as_tensor(self.current_goal,device=inputs['condition_hidden_states'].device,dtype=torch.float32)[None]
        return self.conditioned.sample(**inject(inputs,self.encoder,goal))

