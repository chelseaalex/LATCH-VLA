"""RGB cover/object reacquisition helpers used by contact feature extraction."""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, binary_fill_holes
from scipy.optimize import linear_sum_assignment
import object_evidence as old

def covers(rgb):
    a=np.asarray(rgb,dtype=float)
    mask=((np.ptp(a,axis=-1)<27)&(a.mean(-1)>125)&(a.mean(-1)<250)).astype(np.uint8)
    n,labs,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    output=[]
    def accept(part,split=False):
        yy,xx=np.nonzero(part)
        if len(xx)<65:return
        x0,x1,y0,y1=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1
        w,h=x1-x0,y1-y0;fill=len(xx)/(w*h)
        # Buttons are short; the robot entering from the upper border is not
        # a cover. The old y0>65 rule incorrectly removed high table objects.
        if not(13<=w<=44 and 18<=h<=42 and .17<=fill<=.98 and y0>=30 and x0>7 and x1<249):return
        output.append(dict(kind='cover',color='gray',center=[float(xx.mean()),float(yy.mean())],
            bbox=[x0,y0,x1,y1],area=int(len(xx)),fill=float(fill),split_component=split))
    for lab in range(1,n):
        x,y,w,h,area=map(int,stats[lab])
        if area<65 or y<30:continue
        component=labs==lab
        if w<=44 and h<=42:accept(component);continue
        if w>95 or h>95 or area>3000:continue
        # A joined silhouette has one broad distance peak per cover. Use
        # peak separation rather than the (unknown) number of real objects.
        dist=cv2.distanceTransform(component.astype('uint8'),cv2.DIST_L2,5)
        maxima=(dist>=maximum_filter(dist,size=13))&(dist>=4.)
        yy,xx=np.nonzero(maxima);peaks=[]
        for j in np.argsort(-dist[yy,xx]):
            p=np.array([xx[j],yy[j]])
            if all(np.linalg.norm(p-np.array(k))>=13 for k in peaks):peaks.append(p.tolist())
        if len(peaks)<2:continue
        # Watershed along the narrow bridge preserves the visible silhouette.
        markers=np.zeros(mask.shape,np.int32);markers[~component]=1
        for j,(px,py) in enumerate(peaks):cv2.circle(markers,(px,py),2,j+2,-1)
        energy=np.clip(255-dist*20,0,255).astype('uint8')
        cv2.watershed(cv2.cvtColor(energy,cv2.COLOR_GRAY2BGR),markers)
        for j in range(len(peaks)):accept(component&(markers==j+2),True)
    return sorted(output,key=lambda c:(c['center'][1],c['center'][0]))


def pads(rgb):
    a=np.asarray(rgb,dtype=float)
    mask=((a[...,0]>65)&(a[...,2]>85)&(a[...,1]<.65*np.minimum(a[...,0],a[...,2]))).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    mask=binary_fill_holes(mask).astype('uint8')
    n,labs,stats,centers=cv2.connectedComponentsWithStats(mask,8);out=[]
    def accept(part,split=False):
        yy,xx=np.nonzero(part)
        if len(xx)<55:return
        x0,x1,y0,y1=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1
        w,h=x1-x0,y1-y0
        if not(10<=w<=40 and 7<=h<=34 and y0>=30 and len(xx)<=1100):return
        out.append(dict(kind='pad',color='purple',center=[float(xx.mean()),float(yy.mean())],
                        bbox=[x0,y0,x1,y1],area=len(xx),fill=len(xx)/(w*h),split_component=split))
    for lab in range(1,n):
        x,y,w,h,area=stats[lab];part=labs==lab
        if area<55 or y<30:continue
        dist=cv2.distanceTransform(part.astype('uint8'),cv2.DIST_L2,5)
        yy,xx=np.nonzero((dist>=maximum_filter(dist,size=9))&(dist>=5.))
        peaks=[]
        for j in np.argsort(-dist[yy,xx]):
            p=np.array([xx[j],yy[j]])
            if all(np.linalg.norm(p-np.asarray(k))>=11 for k in peaks):peaks.append(p.tolist())
        if len(peaks)<=1:accept(part);continue
        markers=np.zeros(mask.shape,np.int32);markers[~part]=1
        for j,(px,py) in enumerate(peaks):cv2.circle(markers,(px,py),2,j+2,-1)
        energy=np.clip(255-dist*20,0,255).astype('uint8')
        cv2.watershed(cv2.cvtColor(energy,cv2.COLOR_GRAY2BGR),markers)
        for j in range(len(peaks)):accept(part&(markers==j+2),True)
    return sorted(out,key=lambda c:(c['center'][1],c['center'][0]))


def components(rgb,kind):
    return covers(rgb) if kind=='cover' else pads(rgb) if kind=='pad' else old.components(rgb,kind)


def joint_tracks(frames,kind,detections=None):
    """Backward one-to-one assignment with motion and bounded gap recovery.

    Every physical detection can serve only one track in a frame. An occlusion
    is reported as uncertain rather than permanently deleting the entire past.
    """
    detections=detections or [components(f,kind) for f in frames]
    candidates=detections[-1];n=len(candidates);t=len(frames)
    paths=[[None]*t for _ in candidates];confidence=[[0.]*t for _ in candidates]
    position=np.asarray([c['center'] for c in candidates],float).reshape(n,2)
    velocity=np.zeros((n,2));gaps=np.zeros(n,int)
    for i,c in enumerate(candidates):paths[i][-1]=c;confidence[i][-1]=1.
    for k in range(t-2,-1,-1):
        ds=detections[k];pred=position+velocity
        # Pads can be hidden by a cube/gripper for many seconds. Keep their
        # last location until they visibly reappear. Covers get a bounded
        # recovery horizon and require a clear match after a long occlusion.
        active=list(range(n))
        assigned=set()
        if active and ds:
            centers=np.asarray([c['center'] for c in ds]);cost=np.linalg.norm(pred[active,None]-centers[None],axis=-1)
            for ii,i in enumerate(active):
                for j,d in enumerate(ds):
                    if d['color']!=candidates[i]['color']:cost[ii,j]=1e5
            rr,cc=linear_sum_assignment(cost)
            for a,b in zip(rr,cc):
                i=active[a];distance=float(cost[a,b]);bound=12.+min(20.,gaps[i]*.8)
                if distance>bound:continue
                # Assignment is global, so neighbors cannot silently share a
                # detection. Keep confidence low when identity is ambiguous.
                alternatives=sorted(cost[a].tolist());margin=alternatives[1]-alternatives[0] if len(alternatives)>1 else 20.
                if gaps[i]>20 and kind!='pad' and margin<4:continue
                new=centers[b];displacement=(new-position[i])/(gaps[i]+1)
                area_ratio=ds[b].get('area',1)/max(1,candidates[i].get('area',1))
                if kind=='pad' and area_ratio<.55:continue
                velocity[i]=np.zeros(2) if gaps[i]>8 else .55*velocity[i]+.45*displacement
                if kind=='pad' and (area_ratio<.8 or np.linalg.norm(velocity[i])<.4):velocity[i]*=0
                position[i]=new;gaps[i]=0;assigned.add(i)
                paths[i][k]=ds[b];confidence[i][k]=min(1.,max(.15,margin/6.))*max(.2,1-distance/bound)
        for i in active:
            if i not in assigned:
                gaps[i]+=1
                # Do not output a synthetic detection to the model. Velocity
                # is used only to reconnect after a short missing interval.
                if kind=='pad' and gaps[i]<=40 and np.linalg.norm(velocity[i])>.4:position[i]=pred[i]
                elif gaps[i]<=8:position[i]=pred[i];velocity[i]*=.85
    return [dict(index=i,candidate=c,path=paths[i],confidence=confidence[i]) for i,c in enumerate(candidates)],detections

