"""RGB cube candidates and identity tracking used by the object ledger."""

import numpy as np
import stage_probe as stage


def cube_components(frame):
    """Split connected same-color regions using independent bright top-face seeds.

    Uses only current RGB; no cue color, expected count, episode or target label.
    Fixed color rules for RGB candidate labeling in the simulator.
    """
    from scipy.ndimage import label
    a=np.asarray(frame,np.float32);result=[]
    for channel,color in enumerate(['red','green','blue']):
        mask=(a[...,channel]>80)&(a[...,channel]>(1.8 if channel==0 else 1.5)*(a.sum(-1)-a[...,channel]))
        labels,n=label(mask)
        for j in range(1,n+1):
            part=labels==j;yy,xx=np.nonzero(part)
            if not 10<=len(yy)<=1000:continue
            seeds,ns=label(part&(a[...,channel]>=160));centers=[]
            for s in range(1,ns+1):
                sy,sx=np.nonzero(seeds==s)
                if len(sy)>=6:centers.append([float(sx.mean()),float(sy.mean())])
            if len(centers)>1:
                cost=np.linalg.norm(np.stack([xx,yy],axis=1)[:,None]-np.asarray(centers)[None],axis=2)
                assignment=cost.argmin(1)
                groups=[(yy[assignment==i],xx[assignment==i]) for i in range(len(centers))]
            else:groups=[(yy,xx)]
            for y,x in groups:
                if not 10<=len(y)<=500:continue
                result.append(dict(color=color,center=[float(x.mean()),float(y.mean())],area=len(y),
                    bbox=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1],
                    split_from_component=len(centers)>1,seed_count=len(centers)))
    return sorted(result,key=lambda c:(['red','green','blue'].index(c['color']),c['center'][1],c['center'][0]))



def candidate_names(components):
    names=stage.candidate_names(components)
    for color in ['red','green','blue']:
        ids=[i for i,c in enumerate(components) if c['color']==color]
        if not ids or all(names[i] for i in ids):continue
        pts=np.asarray([components[i]['center'] for i in ids]);found=False
        # Two spatial groups, each of at most two cubes: e.g. upper/lower left/right.
        for axis in sorted([0,1],key=lambda a:np.ptp(pts[:,a]),reverse=True):
            order=np.argsort(pts[:,axis]);gaps=np.diff(pts[order,axis]);cut=int(np.argmax(gaps))+1
            groups=[order[:cut],order[cut:]]
            if gaps[cut-1]<8 or max(map(len,groups))>2:continue
            if any(len(g)==2 and abs(pts[g[0],1-axis]-pts[g[1],1-axis])<6 for g in groups):continue
            for side,g in enumerate(groups):
                outer=(['left','right'] if axis==0 else ['upper','lower'])[side]
                for rank,k in enumerate(sorted(g,key=lambda k:pts[k,1-axis])):
                    inner='' if len(g)==1 else ((['upper','lower'] if axis==0 else ['left','right'])[rank]+' ')
                    names[ids[k]]=inner+outer+' '+color+' cube'
            found=True;break
        if not found:
            # Fixed ordinal convention when a complete one-axis ordering exists.
            axes=[axis for axis in [0,1] if np.min(np.diff(np.sort(pts[:,axis])))>=4]
            if axes:
                axis=max(axes,key=lambda a:np.ptp(pts[:,a]))
                for rank,j in enumerate(np.argsort(pts[:,axis])):
                    word=['first','second','third','fourth','fifth','sixth'][rank]
                    names[ids[j]]=f'{word} {color} cube from the '+('left' if axis==0 else 'top')
    return names



def match_components(items,detected,max_distance=12.,margin=4.):
    from scipy.optimize import linear_sum_assignment
    result={}
    for color in ['red','green','blue']:
        left=[i for i,c in enumerate(items) if c['color']==color]
        right=[j for j,c in enumerate(detected) if c['color']==color]
        if not left or not right:continue
        cost=np.asarray([[np.linalg.norm(np.asarray(items[i]['center'])-detected[j]['center']) for j in right] for i in left])
        rr,cc=linear_sum_assignment(cost)
        for r,c in zip(rr,cc):
            alt=np.r_[np.delete(cost[r],c),np.delete(cost[:,c],r)]
            if cost[r,c]<=max_distance and (not len(alt) or alt.min()-cost[r,c]>=margin):result[left[r]]=right[c]
    return result



def history_tracks(clip,components):
    positions=np.repeat(np.asarray([c['center'] for c in components])[None],len(clip),axis=0)
    valid=np.zeros((len(clip),len(components)),bool);valid[-1]=True
    active=list(range(len(components)));items=[dict(c) for c in components]
    for fi in range(len(clip)-2,-1,-1):
        det=cube_components(clip[fi]);mapped=match_components([items[i] for i in active],det)
        new=[]
        for local,j in mapped.items():
            ident=active[local];positions[fi,ident]=det[j]['center'];valid[fi,ident]=True
            items[ident]=det[j];new.append(ident)
        # Do not reacquire across an uncertain gap under an assumed identity.
        active=new
    return positions,valid



def crop_at(frame,point,size=24):
    x,y=np.rint(point).astype(int);h,w=frame.shape[:2]
    x=int(np.clip(x,size//2,w-size//2));y=int(np.clip(y,size//2,h-size//2))
    return frame[y-size//2:y+size//2,x-size//2:x+size//2]



class Tracker:
    def __init__(self,components,step=128):
        self.items=[dict(c,center=np.asarray(c['center'],float),last_seen=step) for c in components]
        self.step=step;self.visible={i:i for i in range(len(components))};self.components=components;self.audit=[]
    def update(self,components,step):
        if step<=self.step:raise ValueError('Nonmonotone tracking')
        self.step=step;self.components=components;self.visible=match_components(self.items,components)
        for i,j in self.visible.items():self.items[i].update(center=np.asarray(components[j]['center'],float),last_seen=step)
        self.audit.append(dict(step=step,detections=len(components),matched_ids=sorted(self.visible),unmatched_ids=sorted(set(range(len(self.items)))-set(self.visible))))
    def name(self,ident):
        return candidate_names(self.components)[self.visible[ident]] if ident in self.visible else None
