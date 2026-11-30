"""RGB-only button contact support and motion-specific pad identity transfer."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from perception import components


def button_contact(frames,button):
    if button is None:return dict(core_change=[0.]*len(frames),available=False)
    x,y=np.round(button['center']).astype(int);box=button['bbox']
    radius=max(3,int(min(box[2]-box[0],box[3]-box[1])*.18))
    crops=frames[:,max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].astype(float)
    reference=np.median(crops[:min(5,len(crops))],axis=0)
    delta=np.mean(np.abs(crops-reference),axis=(1,2,3))
    smooth=np.convolve(np.pad(delta,(2,2),mode='edge'),np.ones(5)/5,mode='valid')
    # A gray gripper can resemble the gray cap. Check the circular cap edge
    # instead of requiring a large change at its uniformly gray center.
    x0,y0,x1,y1=map(int,box);initial=cv2.cvtColor(frames[0],cv2.COLOR_RGB2GRAY).astype('float32')
    gx=cv2.Sobel(initial,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(initial,cv2.CV_32F,0,1,ksize=3)
    yy,xx=np.indices(initial.shape);roi=((xx-x)**2+(yy-y)**2<(.45*min(x1-x0,y1-y0))**2)
    edge=(np.hypot(gx,gy)>90)&roi;visibility=[]
    for f in frames:
        gray=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype('float32')
        mag=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))
        present=cv2.dilate((mag>70).astype('uint8'),np.ones((3,3),np.uint8))
        visibility.append(float(present[edge].mean()) if edge.any() else 1.)
    return dict(core_change=smooth.tolist(),available=True,center=button['center'],radius=radius,
                cap_occlusion=(1-np.asarray(visibility)).tolist(),
                definition='Mean RGB change at the button cap core relative to the first five frames. No labels.')



def _runs(flags,gap=10):
    ix=np.flatnonzero(flags)
    if not len(ix):return []
    out=[];a=b=int(ix[0]);count=1
    for k in ix[1:]:
        if k-b>gap:
            if count>=3:out.append((a,b))
            a=int(k);count=0
        b=int(k);count+=1
    if count>=3:out.append((a,b))
    return out



def pad_identities(frames):
    detections=[components(f,'pad') for f in frames]
    initial=detections[0];current=detections[-1];n=len(initial);length=len(frames)
    if not n:return dict(initial=[],current=current,positions=[],segments=[],final_mapping=[],resolved=False)
    anchors=np.asarray([c['center'] for c in initial],float);area=float(np.median([c['area'] for c in initial]))
    off=[]
    for ds in detections:
        strong=[d for d in ds if d['area']>=.65*area]
        centers=np.asarray([d['center'] for d in strong],float).reshape(-1,2)
        distance=np.linalg.norm(centers[:,None]-anchors[None],axis=-1)
        off.append(int(np.sum(distance.min(1)>5)) if len(centers) else 0)
    intervals=_runs(np.asarray(off)>=2)
    intervals=[(max(0,a-12),min(length-1,b+12)) for a,b in intervals]
    # Overlapping circles can temporarily reduce the detector count. Keep
    # following the motion until the visible layout settles, or history ends.
    extended=[]
    for a,b in intervals:
        quiet=0;end=b
        for k in range(max(a+1,b-12),length):
            left,right=detections[k-1],detections[k]
            if len(left)==n and len(right)==n:
                dd=np.linalg.norm(np.asarray([d['center'] for d in left])[:,None]-np.asarray([d['center'] for d in right])[None],axis=-1)
                rr,cc=linear_sum_assignment(dd);quiet=quiet+1 if max(dd[rr,cc])<.65 else 0
            else:quiet=0
            end=k
            if k>=b and quiet>=8:break
        extended.append((a,end))
    intervals=extended
    timeline=np.repeat(anchors[None],length,axis=0);stable=anchors.copy();cursor=0;segments=[];unresolved=set()
    for a,b in intervals:
        if a<cursor:a=cursor
        if a>=b:continue
        timeline[cursor:a]=stable
        # Only the exchanged pair should move. Rank anchor departure using
        # RGB detections; keep other landmarks fixed so a moving circle
        # cannot steal a nearby stationary circle's identity during overlap.
        departures=[]
        for k in range(a,b+1):
            if detections[k]:
                cc0=np.asarray([d['center'] for d in detections[k]])
                departures.append(np.linalg.norm(stable[:,None]-cc0[None],axis=-1).min(1))
        motion_scores=np.median(departures,axis=0) if departures else np.zeros(n)
        moving=set(np.argsort(-motion_scores)[:min(2,n)].tolist())
        stationary=set(range(n))-moving
        position=stable.copy();velocity=np.zeros((n,2));gap=np.zeros(n,int);path=[];known=0
        for k in range(a,b+1):
            ds=[d for d in detections[k] if d['area']>=.20*area]
            prediction=position+velocity;assigned=set()
            if ds:
                centers=np.asarray([d['center'] for d in ds],float)
                reserved=set()
                for i in stationary:
                    distances=np.linalg.norm(centers-stable[i],axis=1);j=int(np.argmin(distances))
                    if distances[j]<6:reserved.add(j)
                active=sorted(moving);available=[j for j in range(len(ds)) if j not in reserved]
                costs=np.linalg.norm(prediction[active,None]-centers[None,available],axis=-1)
                costs+=np.asarray([abs(np.log(max(1,ds[j]['area'])/area)) for j in available])[None]*.7
                rr,cc=linear_sum_assignment(costs)
                for ai,bj in zip(rr,cc):
                    i=active[ai];j=available[bj]
                    if costs[ai,bj]>12+min(10,int(gap[i])):continue
                    delta=(centers[j]-position[i])/(gap[i]+1)
                    velocity[i]=.55*velocity[i]+.45*delta
                    if np.linalg.norm(velocity[i])<.15:velocity[i]*=0
                    position[i]=centers[j];gap[i]=0;assigned.add(int(i));known+=1
            for i in range(n):
                if i in stationary:
                    position[i]=stable[i];velocity[i]*=0;continue
                if i not in assigned:
                    position[i]=prediction[i];velocity[i]*=.85;gap[i]+=1
            path.append(position.copy())
        # The observation can stop in the middle of a swap. Its endpoint is
        # the actually visible detections, not the original set of slots.
        endpoint=detections[b]
        targets=np.asarray([d['center'] for d in endpoint],float).reshape(-1,2)
        distance=np.linalg.norm(position[:,None]-targets[None],axis=-1)
        rr,cc=linear_sum_assignment(distance)
        endpoint_error=float(max(distance[rr,cc])) if len(rr) else 1e5
        end=position.copy()
        for i,j in zip(rr,cc):end[i]=targets[j]
        moved=np.linalg.norm(end-stable,axis=1)>8
        valid=len(rr)==n and endpoint_error<7 and int(moved.sum())>=2
        transfer='continuous_motion'
        continuous_error=endpoint_error
        # Two circles may hide each other for most of a crossing. A complete
        # pair exchange is still identifiable from: both anchors visibly
        # departed, all other anchors stayed, and the visible layout returned
        # to the same slots. Transfer the pair identities as a discrete event.
        # This branch never assumes an unfinished exchange is complete.
        if len(targets)==n and len(moving)==2:
            layout=np.linalg.norm(stable[:,None]-targets[None],axis=-1)
            lr,lc=linear_sum_assignment(layout);layout_error=float(max(layout[lr,lc]))
            pair=sorted(moving)
            separated=np.linalg.norm(stable[pair[0]]-stable[pair[1]])>15
            confirmed=min(float(motion_scores[i]) for i in pair)>5
            other_still=all(float(motion_scores[i])<5 for i in stationary)
            if layout_error<4 and separated and confirmed and other_still:
                end=stable.copy();end[pair[0]]=stable[pair[1]];end[pair[1]]=stable[pair[0]]
                valid=True;transfer='rgb_confirmed_complete_pair_exchange';endpoint_error=layout_error
        if valid:
            timeline[a:b+1]=np.asarray(path);stable=end
        else:
            timeline[a:b+1]=stable
            if endpoint_error>=7 or len(rr)<n:
                unresolved.update(np.flatnonzero(np.max(np.linalg.norm(np.asarray(path)-stable[None],axis=-1),axis=0)>8).tolist())
        segments.append(dict(start=a,end=b,accepted=bool(valid),endpoint_error=float(endpoint_error),
            transfer=transfer,continuous_endpoint_error=continuous_error,
            moving_track_hypothesis=sorted(moving),anchor_motion_scores=motion_scores.tolist(),
            moved_track_indices=np.flatnonzero(moved).tolist(),visible_assignments=known,
            endpoint_detection_indices=cc.tolist()))
        cursor=b+1
    timeline[cursor:]=stable
    final_mapping=[None]*n
    if current:
        centers=np.asarray([c['center'] for c in current]);distance=np.linalg.norm(stable[:,None]-centers[None],axis=-1)
        rr,cc=linear_sum_assignment(distance)
        for i,j in zip(rr,cc):
            if distance[i,j]<8 and int(i) not in unresolved:final_mapping[int(i)]=int(j)
    return dict(initial=initial,current=current,positions=timeline.tolist(),segments=segments,
        final_mapping=final_mapping,resolved=len(current)==n and all(i is not None for i in final_mapping),
        unresolved_tracks=sorted(unresolved),method='Static anchors outside RGB-detected motion; joint velocity assignment during motion only.')



def bind_event(identity,center,time):
    if not identity['positions']:return None
    k=int(np.clip(round(time*20),0,len(identity['positions'])-1))
    positions=np.asarray(identity['positions'][k]);distance=np.linalg.norm(positions-np.asarray(center),axis=1);rr=np.argsort(distance)
    if distance[rr[0]]>12 or (len(rr)>1 and distance[rr[1]]-distance[rr[0]]<3):return None
    return identity['final_mapping'][int(rr[0])]

