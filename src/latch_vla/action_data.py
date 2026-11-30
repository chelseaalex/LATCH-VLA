"""RoboMME expert demonstrations aligned with RGB history and next actions."""

from pathlib import Path
import re
import numpy as np

from settings import DATA

OFFSETS={'PickHighlight':600,'VideoRepick':1300,'VideoPlaceButton':1100,'VideoPlaceOrder':1200,
         'VideoUnmask':1400,'ButtonUnmask':100,'VideoUnmaskSwap':1500,'ButtonUnmaskSwap':200}



def expert_goal(frame,grounded,kind):
    import perception
    match=re.search(r'at\s*<\s*(-?\d+)\s*,\s*(-?\d+)\s*>',grounded)
    if match is None or kind is None:return None
    point=np.asarray([float(match[2]),float(match[1])])
    candidates=perception.components(frame,kind)
    order=sorted((float(np.linalg.norm(np.asarray(c['center'])-point)),i) for i,c in enumerate(candidates))
    if not order or order[0][0]>14 or (len(order)>1 and order[1][0]-order[0][0]<3):return None
    return dict(component=candidates[order[0][1]],components=candidates,kind=kind,label_xy=point.tolist(),distance=order[0][0])

