"""RGB-only repairs: recover visible-cue footprints and separate event phases."""

import numpy as np


def demo_prefix(tracks,length):
    # A single grasped cube can move. Simultaneous confident displacement of
    # at least two cubes proposes the beginning of passive exchanges.
    moving=np.zeros(length,int)
    for tr in tracks:
        path=tr['path'];conf=tr['confidence']
        for k in range(4,length):
            if path[k] is None or path[k-4] is None or min(conf[k],conf[k-4])<.6:continue
            if np.linalg.norm(np.asarray(path[k]['center'])-path[k-4]['center'])>=3.:moving[k]+=1
    for k in range(20,length-7):
        if np.sum(moving[k:k+8]>=2)>=6:return max(20,k-4),dict(cut=max(20,k-4),reason='RGB multi-object exchange onset')
    return length,dict(cut=length,reason='No unambiguous exchange onset; preserve full history')

