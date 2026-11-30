"""Frozen SimpleMemVLA executor with the goal-conditioned LoRA head; reused across episodes."""

import copy
from pathlib import Path
import torch
from settings import CHECKPOINT

SESSIONS={}


def native_executor():
    from evidence_vla.adapter import Executor
    if None not in SESSIONS:SESSIONS[None]=Executor(str(CHECKPOINT),input_mode='native')
    return SESSIONS[None]


def session(model):
    """Goal tokens reach only the LoRA branch; without a goal the frozen native head acts."""
    from evidence_vla.adapter import Executor
    from evidence_vla.memory_consistency import attach_lora,load_adapter
    from binding_model import BindingEncoder,BindingRoutedHead
    key=str(Path(model).resolve())
    if key in SESSIONS:
        result=SESSIONS[key];assert result[0].vla.action_head.current_goal is None;return result
    executor=Executor(str(CHECKPOINT),input_mode='native');published=executor.vla.action_head
    head=attach_lora(copy.deepcopy(published));saved=torch.load(model,map_location='cpu',weights_only=False);load_adapter(head,saved['state']);head.eval();encoder=BindingEncoder().cuda()
    if saved['goal_schema']=='geometry_kind24_v2_stage_masked':encoder.base.load_state_dict(saved['encoder'])
    else:
        assert saved['goal_schema']=='dual_stream_geometry24_v1';encoder.load_state_dict(saved['encoder'])
    encoder.eval();executor.vla.action_head=BindingRoutedHead(published,head,encoder).eval()
    result=(executor,saved);SESSIONS[key]=result;return result
