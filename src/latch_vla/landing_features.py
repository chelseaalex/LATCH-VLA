"""Temporal coincidence of visible upward motion and nearby robot fingers."""

import copy
import numpy as np
from contact_features import extract


def augment(frames,features):
    result=copy.deepcopy(features)
    reference=np.median(frames[:min(12,len(frames))],axis=0).astype(np.int16)
    end=result['phase']['cut']
    for c in result['candidates']:
        run=0;longest=0;peak=0.;first=None
        for k,p in enumerate(c.get('positions',[])[:end]):
            rise=c['anchor'][1]-p[1] if c['anchor'] is not None and p is not None else 0.
            contact=False
            if rise>=8.:
                a=frames[k].astype(np.int16);mask=(np.ptp(a,axis=-1)<45)&(np.max(np.abs(a-reference),axis=-1)>30)
                x,y=map(lambda z:int(round(z)),p)
                contact=bool(mask[max(0,y-12):min(a.shape[0],y+13),max(0,x-12):min(a.shape[1],x+13)].sum()>=20)
            run=run+1 if contact else 0;longest=max(longest,run)
            if run>=3 and first is None:first=k-2
            if contact:peak=max(peak,rise)
        c['hand_lift_run']=longest;c['hand_lift_peak']=float(peak);c['hand_lift_first']=first
    result['temporal_contact_evidence']=True
    result['lift_segment_schema']=2
    return result



def prepare_features(frames,existing=None):
    return augment(frames,extract(frames,{}) if existing is None else existing)

