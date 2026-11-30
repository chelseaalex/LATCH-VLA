"""Observation-only reader data; official labels never enter the inference process.

Oracle camera projections are an explicitly privileged diagnostic view. RGB views
use the existing fallible tracker. Neither view receives target bits or names.
"""

import json
import os
from pathlib import Path
import time

def read(p): return json.loads(Path(p).read_text())

def atomic(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    q.write_text(json.dumps(d,ensure_ascii=False,indent=2)); q.replace(p)

def array(x):
    import numpy as np
    return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)


def pool(env,task):
    if task=='PickHighlight': return list(env.all_cubes)
    if task=='VideoRepick': return list(env.spawned_cubes)
    if 'Place' in task: return list(env.targets)
    return list(env.spawned_bins)


def truth(env,task):
    actors=pool(env,task)
    if task=='PickHighlight':
        names=set(env.target_cube_names)
        return [dict(positive=o.name in names,attribute='yes' if o.name in names else 'no') for o in actors]
    if task=='VideoRepick':
        return [dict(positive=o is env.target_cube_1,attribute='grasped' if o is env.target_cube_1 else 'not_grasped') for o in actors]
    if 'Place' in task:
        demo=[t for t in env.task_list if t.get('demonstration')]
        placements=[t['segment'] for t in demo if t.get('name')=='drop the cube onto target']
        press=next((i for i,t in enumerate(demo) if t.get('name')=='press the button'),None)
        before=[t['segment'] for t in demo[:press] if t.get('name')=='drop the cube onto target'] if press is not None else []
        after=[t['segment'] for t in demo[press+1:] if t.get('name')=='drop the cube onto target'] if press is not None else []
        out=[]
        for o in actors:
            ordinal=next((i+1 for i,p in enumerate(placements) if p is o),0)
            role=('last_before' if before and o is before[-1] else 'last_after' if after and o is after[-1] else 'other' if ordinal else 'never')
            out.append(dict(positive=o is env.target_target,attribute=ordinal if task=='VideoPlaceOrder' else role,
                            ordinal=ordinal,button_role=role))
        return out
    mapping=getattr(env,'bin_to_color',None)
    if mapping: colors={int(i):c for i,c in mapping.items()}
    else: colors={i:c for i,c in enumerate(env.color_names)}
    return [dict(attribute=colors.get(i,'empty'),color=colors.get(i,'empty')) for i in range(len(actors))]

if __name__=='__main__':main()

