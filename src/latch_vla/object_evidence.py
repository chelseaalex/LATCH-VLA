"""RGB-only object questions. No simulator identities or target coordinates."""

import numpy as np
from scipy.ndimage import label

TASKS=['PickHighlight','VideoRepick','VideoPlaceButton','VideoPlaceOrder','VideoUnmask','ButtonUnmask','VideoUnmaskSwap','ButtonUnmaskSwap']

OPTIONS=['Yes, the observed event belongs to this candidate object.',
         'No, the observed evidence rules out this candidate object.',
         'Cannot determine: event, object identity, or temporal correspondence is not visible.']

COMMON=('Use only the observed RGB video. LEFT is the full front camera; RIGHT is a magnified '
 'candidate crop. The cyan rectangle is an added annotation, NOT a physical cue or an event. '
 'The rectangle in the FINAL frame identifies the candidate being asked about. Earlier rectangles '
 'are fallible RGB tracking proposals; an absent rectangle means the tracker lost identity. '
 'Follow the same physical object, not its old location or another same-color object. '
 'Answer cannot determine if the required event or identity continuity is not observable. ')



def components(rgb,kind):
    from local_identity import cube_components
    if kind=='cube':return [dict(c,kind='cube') for c in cube_components(rgb)]
    a=np.asarray(rgb,dtype=np.float32)
    if kind=='pad':mask=(a[...,0]>65)&(a[...,2]>85)&(a[...,1]<.65*np.minimum(a[...,0],a[...,2]))
    else:mask=(np.ptp(a,axis=-1)<27)&(a.mean(-1)>125)&(a.mean(-1)<250)
    labs,n=label(mask);out=[]
    for i in range(1,n+1):
        yy,xx=np.nonzero(labs==i)
        if len(yy)<8:continue
        x0,x1=int(xx.min()),int(xx.max())+1;y0,y1=int(yy.min()),int(yy.max())+1
        w,h=x1-x0,y1-y0;fill=len(yy)/(w*h)
        if kind=='pad':ok=8<=w<=37 and 5<=h<=32 and len(yy)<=550
        else:ok=14<=w<=42 and 20<=h<=40 and .16<=fill<=.96 and y0>65 and x0>8 and x1<248
        if ok:out.append(dict(kind=kind,color='purple' if kind=='pad' else 'gray',center=[float(xx.mean()),float(yy.mean())],bbox=[x0,y0,x1,y1],area=len(yy),fill=fill))
    if kind=='pad':
        # Concentric purple rings can be disconnected regions of the SAME disk.
        merged=[]
        for c in out:
            other=next((x for x in merged if np.linalg.norm(np.array(c['center'])-x['center'])<8),None)
            if other is None:merged.append(c);continue
            box=np.array([other['bbox'],c['bbox']]);other['bbox']=[int(box[:,0].min()),int(box[:,1].min()),int(box[:,2].max()),int(box[:,3].max())]
            total=other['area']+c['area'];other['center']=((np.array(other['center'])*other['area']+np.array(c['center'])*c['area'])/total).tolist();other['area']=total
        out=merged
    return sorted(out,key=lambda c:(c['center'][1],c['center'][0]))

