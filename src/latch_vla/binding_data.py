"""Use qualified expert target annotations from the original TRAIN split only."""

import collections
import numpy as np
import torch
from reader_data import read
from action_model import goal_vector


def alternatives(row):
    binding=row['source'].get('goal_binding')
    if not binding:return []
    target=binding['component'];pool=binding['components'];kind=binding['kind'];goal=row['goal']
    eligible=[c for c in pool if np.linalg.norm(np.array(c['center'])-target['center'])>12]
    same=[c for c in eligible if c.get('color')==target.get('color')]
    selected=same or eligible
    result=[]
    for component in selected:
        value=goal_vector(component,kind,pool,width=float(goal[19])*.04)
        result.append(torch.from_numpy(value))
    return result



def load(root):
    index=read(root/'data/features.json');rows=[]
    for item in index:
        row=torch.load(item['path'],map_location='cpu',weights_only=False)
        if row['goal'] is None:continue
        row['alternatives']=alternatives(row);rows.append(row)
    train=[r for r in rows if r['row']['split']=='train'];val=[r for r in rows if r['row']['split']=='val']
    assert not {(r['row']['task'],r['row']['episode']) for r in train}&{(r['row']['task'],r['row']['episode']) for r in val}
    return train,val



def probabilities(rows):
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[(r['row']['task'],r['row']['episode'],r['source']['native_subtask'])].append(i)
    tasks={g[0] for g in groups};episodes={t:{g[1] for g in groups if g[0]==t} for t in tasks};out=np.zeros(len(rows))
    for (task,ep,phase),ids in groups.items():
        phases=sum(g[:2]==(task,ep) for g in groups)
        out[ids]=1/len(tasks)/len(episodes[task])/phases/len(ids)
    assert np.isclose(out.sum(),1);return out

