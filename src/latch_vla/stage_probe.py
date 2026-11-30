"""Spatial cube names and pick-up phase parsing for subtask text."""

import re
import numpy as np


def candidate_names(components):
    """One common axis per color; ordinal names avoid duplicate middle names."""
    names=[None]*len(components)
    for color in ['red','green','blue']:
        ids=[i for i,c in enumerate(components) if c['color']==color]
        if len(ids)==1:names[ids[0]]=color+' cube';continue
        if not ids:continue
        points=np.asarray([components[i]['center'] for i in ids])
        axes=[a for a in (0,1) if np.min(np.diff(np.sort(points[:,a])))>=6]
        if not axes:continue
        axis=max(axes,key=lambda a:np.ptp(points[:,a]))
        order=np.argsort(points[:,axis])
        for rank,j in enumerate(order):
            if rank==0:phrase='leftmost' if axis==0 else 'upper'
            elif rank==len(ids)-1:phrase='rightmost' if axis==0 else 'lower'
            else:phrase=['first','second','third','fourth','fifth','sixth'][rank]
            name=phrase+' '+color+' cube'
            if 0<rank<len(ids)-1:name+=' from the '+('left' if axis==0 else 'top')
            names[ids[j]]=name
    return names




def pickup_phase(text):
    if not text.strip().lower().startswith('pick up'):return None
    match=re.search(r'\b(first|second|third)\b',text.lower())
    ordinal={'first':1,'second':2,'third':3}[match[1]] if match else 1
    colors=set(re.findall(r'\b(red|green|blue)\b',text.lower()))
    return (ordinal,next(iter(colors))) if len(colors)==1 else None
