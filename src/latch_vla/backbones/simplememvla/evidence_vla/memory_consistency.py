"""LoRA wrappers and SimpleMemVLA loading for action-supervised adaptation."""

import json
import math
from pathlib import Path
import torch
from torch import nn

from settings import CHECKPOINT, DATA




class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device,
                              dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device,
                            dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    @property
    def weight(self):
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        value = self.base(x)
        return value + self.up(self.down(x.float())).to(value.dtype) if self.enabled else value



def attach_lora(head, rank=8):
    head.requires_grad_(False)
    for name, child in list(head.named_children()):
        if isinstance(child, nn.Linear):
            setattr(head, name, LoRALinear(child, rank))
        else:
            attach_lora(child, rank)
    return head



def adapter_state(head):
    return {n: p.detach().cpu() for n, p in head.named_parameters() if p.requires_grad}



def load_adapter(head, state):
    params = dict(head.named_parameters())
    expected = {n for n, p in params.items() if p.requires_grad}
    if set(state) != expected:
        raise ValueError('adapter parameter mismatch')
    with torch.no_grad():
        for n, p in state.items():
            params[n].copy_(p)



def load_head():
    from safetensors import safe_open
    from simplememvla.model.dit_action_head import DiTActionHead
    cfg = json.loads((CHECKPOINT/'config.json').read_text())
    head = DiTActionHead(vlm_hidden_size=cfg['hidden_size'], action_dim=cfg['action_dim'],
        action_horizon=cfg['action_horizon'], hidden_size=cfg['dit_hidden_size'],
        depth=cfg['dit_depth'], num_heads=cfg['dit_num_heads'], mlp_ratio=cfg['dit_mlp_ratio'],
        rope_theta=cfg['dit_rope_theta'], mrope_section=cfg['dit_mrope_section'],
        partial_rotary_factor=cfg['dit_partial_rotary_factor'], use_proprio=cfg['use_proprio'],
        state_dim=cfg['state_dim']).to(dtype=torch.bfloat16)
    state = {}
    for path in sorted(CHECKPOINT.glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.startswith('action_head.'):
                    state[key.removeprefix('action_head.')] = f.get_tensor(key)
    head.load_state_dict(state, strict=True)
    return head.cuda()



def batchify(rows, view):
    pad = torch.nn.utils.rnn.pad_sequence
    cond = [r[view] for r in rows]
    return dict(condition_hidden_states=pad([x[0] for x in cond], batch_first=True).cuda(),
        condition_token_embeds=pad([x[1] for x in cond], batch_first=True).cuda(),
        condition_attention_mask=pad([x[2] for x in cond], batch_first=True).cuda(),
        condition_position_ids=pad([x[3].T for x in cond], batch_first=True).permute(2,0,1).cuda(),
        state=torch.stack([r['state'] for r in rows]).cuda().to(torch.bfloat16))



def per_sample_mse(pred, target, mask):
    mask = mask.float()
    return ((pred.float()-target.float()).square()*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)

