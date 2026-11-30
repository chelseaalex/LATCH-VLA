"""Public RGB/track features only. Never reads labels or simulator arrays."""

import numpy as np
from focus_views import demo_prefix
import reacquire


def lift_evidence(frames,positions,anchor,end):
    if anchor is None:return dict(lift_run=0,hand_contact_fraction=0.,lift_samples=0)
    reference=np.median(frames[:min(12,len(frames))],axis=0).astype(np.int16)
    run=0;longest=0;contact=[]
    for k,p in enumerate(positions[:end]):
        above=p is not None and anchor[1]-p[1]>=8.
        run=run+1 if above else 0;longest=max(longest,run)
        if not above:continue
        a=frames[k].astype(np.int16);neutral=np.ptp(a,axis=-1)<45
        changed=np.max(np.abs(a-reference),axis=-1)>30
        x,y=map(lambda x:int(round(x)),p);region=(neutral&changed)[max(0,y-12):min(a.shape[0],y+13),max(0,x-12):min(a.shape[1],x+13)]
        contact.append(bool(region.sum()>=20))
    return dict(lift_run=longest,hand_contact_fraction=float(np.mean(contact)) if contact else 0.,lift_samples=len(contact))



def robot_window(frames):
    counts=[]
    for k,frame in enumerate(frames):
        reference=frames[max(0,k-2)].astype(np.int16)
        a=frame.astype(np.int16)
        neutral=(np.ptp(a,axis=-1)<45) | (np.ptp(reference,axis=-1)<45)
        changed=np.max(np.abs(a-reference),axis=-1)>20
        mask=neutral & changed
        mask[:30]=False
        counts.append(int(mask.sum()))
    active=np.asarray(counts)>=80
    # Remove a single isolated flash. No simulator phase or clock is read.
    sustained=np.convolve(active.astype(int),np.ones(5,int),'same')>=3
    idx=np.flatnonzero(sustained)
    end=min(len(frames),int(idx[-1])+9) if len(idx) else len(frames)
    return end,dict(cut=end,first=int(idx[0]) if len(idx) else None,
        last=int(idx[-1]) if len(idx) else None,threshold=80,
        reason='Moving neutral robot foreground in table RGB; lag2; include8 trailing frames',counts=counts)



def extract(frames, inputs):
    tracks, detections = reacquire.joint_tracks(frames, 'cube')
    end, phase = robot_window(frames)
    exchange,exchange_info=demo_prefix(tracks,len(frames))
    quiet=(exchange<len(frames) and float(np.median(phase['counts'][exchange:min(len(frames),exchange+12)]))<80)
    phase['robot_cut']=end;phase['exchange_proposal']=exchange_info
    phase['exchange_accepted_only_without_robot_motion']=quiet
    if quiet:end=min(end,exchange)
    phase['cut']=end
    result = []
    for tr in tracks:
        pos = np.asarray([c['center'] if c else [np.nan,np.nan] for c in tr['path']],float)
        early = [k for k in range(min(32,end)) if np.isfinite(pos[k]).all()]
        anchor = np.median(pos[early[:12]],axis=0) if len(early)>=4 else None
        if anchor is None:
            result.append(dict(index=tr['index'],current_center=tr['candidate']['center'],anchor=None,visible=0.0,end=end));continue
        dist = np.linalg.norm(pos[:end]-anchor,axis=1)
        known = np.isfinite(dist)
        disp = dist[known]
        v = dict(index=tr['index'],current_center=tr['candidate']['center'],anchor=anchor.tolist(),end=end,
            visible=float(known.mean()),stationary_fraction=float(np.mean(known & (dist<=3))),
            max_motion=float(disp.max()) if len(disp) else None,
            q95_motion=float(np.quantile(disp,.95)) if len(disp) else None,
            moving_fraction=float(np.mean(known & (dist>=6))),
            up=float(np.nanmax(anchor[1]-pos[:end,1])),
            first_moving=next((k for k in range(end) if known[k] and dist[k]>=6),None))
        # Record non-synthetic trajectories for event-window preparation.
        v['positions']=[p.tolist() if np.isfinite(p).all() else None for p in pos]
        v.update(lift_evidence(frames,v['positions'],v['anchor'],end))
        result.append(v)
    return dict(candidates=result,phase=phase,frames=len(frames),public_only=True)

