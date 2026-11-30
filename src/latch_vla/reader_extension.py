"""Inference-only extension. No labels, evaluation state, or simulator input.

Other task families return their supplied frozen-reader output untouched.
"""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from reader_questions import colors
from repair_decode import button_prediction, decode as native
from binding import bind_event
from guard_views import pad_scores


def visibility(frames,inputs,scores):
    color=colors(inputs['instruction'])[0];ci={'red':0,'green':1,'blue':2}[color];other=[j for j in range(3) if j!=ci]
    times=np.arange(0,len(frames),4);signals={};h,w=frames.shape[1:3]
    for j,c in enumerate(inputs['candidates']):
        x,y=np.rint(c['center']).astype(int);a,b=max(0,x-20),max(0,y-20);e,f=min(w,x+21),min(h,y+21)
        yy0,yy1=max(0,y-7),min(h,y+8);xx0,xx1=max(0,x-7),min(w,x+8)
        ref=frames[0,yy0:yy1,xx0:xx1].astype(float)
        purple=(ref[...,0]>90)&(ref[...,2]>90)&(ref[...,0]>ref[...,1]*1.4)&(ref[...,2]>ref[...,1]*1.4)
        white=(ref.min(-1)>190)&(np.ptp(ref,axis=-1)<30);mask=purple|white;valid=bool(purple.sum()>=6 and mask.sum()>=12)
        cube=[];empty=[];nearest=[]
        for k in times:
            crop=frames[k,b:f,a:e].astype(float);m=((crop[...,ci]>45)&(crop[...,ci]>np.max(crop[...,other],axis=-1)*1.45+12)).astype('uint8')
            n,_,stats,centers=cv2.connectedComponentsWithStats(m,8);ds=[]
            for q in range(1,n):
                sx,sy,sw,sh,area=stats[q]
                if area<16 or sw<3 or sh<3 or sw>30 or sh>30:continue
                ds.append(float(np.linalg.norm(centers[q]+[a,b]-c['center'])))
            near=min(ds) if ds else 100.;nearest.append(near);cube.append(near<=9.)
            now=frames[k,yy0:yy1,xx0:xx1].astype(float)
            match=float((np.max(np.abs(now-ref),axis=-1)[mask]<25).mean()) if valid else 0.
            empty.append(match>=.70)
        signals[j]=dict(cube=cube,empty=empty,nearest=nearest,reference_valid=valid,reference_purple_pixels=int(purple.sum()))
    windows={}
    for v in scores:
        s=signals[v['candidate']];ix=(times>=max(0,v['start']-10))&(times<min(len(frames),v['end']+20));cube=np.asarray(s['cube'])[ix];empty=np.asarray(s['empty'])[ix]
        windows[v['view']]=dict(cube_frames=int(cube.sum()),empty_frames=int(empty.sum()),sampled_frames=int(ix.sum()),
             reference_valid=s['reference_valid'],no_visible_cube=not bool(cube.any()),visible_empty=bool(empty.sum()>=4),
             nearest_colored_component=float(np.asarray(s['nearest'])[ix].min()) if ix.any() else None)
    return dict(windows=windows,pad_signals=signals,sample_times=times.tolist())



def directed_windows(scores,ev,support):
    cache=ev.setdefault('_state_cache',{})
    if support in cache:return cache[support]
    times=np.asarray(ev['sample_times']);arrivals={}
    for key,z in ev['pad_signals'].items():
        state='empty' if z['reference_valid'] else 'unknown';pending=[];empty_run=0;events=[]
        for k,(cube,empty) in enumerate(zip(z['cube'],z['empty'])):
            if empty and not cube:
                empty_run+=1;pending=[]
                if empty_run>=2:state='empty'
            elif cube:
                empty_run=0
                if state!='occupied':
                    if pending and k-pending[0]>6:pending=[]
                    pending.append(k)
                    if len(pending)>=support:
                        if state=='empty':events.append(int(times[pending[0]]))
                        state='occupied';pending=[]
            # Occlusion is unknown and cannot reset an occupied object to empty.
        arrivals[int(key)]=events
    windows={}
    for v in scores:
        z=ev['windows'][v['view']];a=max(0,v['start']-10);b=v['end']+20
        inside=[t for t in arrivals[v['candidate']] if a<=t<b]
        windows[v['view']]=dict(z,arrival_frames=arrivals[v['candidate']],arrivals_in_bin=inside,
            no_new_arrival=not bool(inside),enough_visibility=z['empty_frames']>=4 or z['cube_frames']>=support)
    cache[support]=windows;return windows




def guard_records(inputs,records,ev,features,cap,state_support):
    scores=pad_scores(inputs,records);windows=directed_windows(scores,ev,state_support)
    filtered=dict(records);vetoes=[];accepted=[]
    for v in scores:
        e=windows[v['view']]
        veto=v['yes'] and .5<=v['score']<cap and e['reference_valid'] and e['visible_empty'] and e['cube_frames']<5
        if veto:vetoes.append(dict(view=v['view'],score=v['score'],evidence=e,reason='empty_or_transient'))
        elif v['yes'] and v['score']>=.5:accepted.append(v)
    groups={}
    for v in accepted:
        current=bind_event(features['identity'],v['center'],v['time'])
        if current is not None:groups.setdefault(current,[]).append(v)
    for current,views in groups.items():
        supported=[v for v in views if windows[v['view']]['arrivals_in_bin']]
        if supported:
            for v in views:
                if not windows[v['view']]['arrivals_in_bin']:
                    vetoes.append(dict(view=v['view'],score=v['score'],evidence=windows[v['view']],reason='prefer_new_arrival_over_occupancy_or_removal'))
    for v in vetoes:
        raw=records[v['view']];rows=[]
        for q in raw['records']:
            rows.append(dict(q,orders=[[0.,1.,0.],[0.,1.,0.]]) if q['id'].endswith('_transition') else q)
        filtered[v['view']]=dict(raw,records=rows)
    return filtered,vetoes



def appearance(frames,center,indices):
    x,y=center;hog=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9);out=[]
    for k in indices:
        im=Image.fromarray(frames[int(np.clip(k,0,len(frames)-1))])
        crop=np.asarray(im.crop((round(x-28),round(y-28),round(x+28),round(y+28))).resize((64,64)))
        h=hog.compute(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)).ravel();h/=np.linalg.norm(h)+1e-6;out.append(h)
    return np.asarray(out,np.float32)



class EvidenceGuard:
    def __init__(self,folder):
        self.root=Path(folder)
        load=lambda p:json.loads(p.read_text())
        self.button_cfg=load(self.root/'baseline_selection.json')['button']['config']
        self.pad=load(self.root/'pad_state/selection.json')['selected']
        self.button=load(self.root/'button_probe/selection.json')
        model=self.root/'button_probe/verifier.xml'
        assert hashlib.sha256(model.read_bytes()).hexdigest()==self.button['model_sha256']
        self.model=cv2.ml.SVM_load(str(model))

    def __call__(self,task,frames,inputs,records,public_features,previous_output=None):
        if task not in ['VideoPlaceButton','VideoPlaceOrder']:
            assert previous_output is not None,'Supply the unchanged reader result for other task families'
            return previous_output
        windows=visibility(frames,inputs,pad_scores(inputs,records))
        filtered,vetoes=guard_records(inputs,records,windows,public_features,self.pad['cap'],self.pad['min_support'])
        result=native(inputs,filtered,public_features,self.button_cfg,True)
        result['empty_pad_vetoes']=vetoes
        # Preserve the temporal decoder that participates in Button target
        # selection. Order auxiliary timestamps cannot change ordinal targets.
        if task=='VideoPlaceOrder' and self.button['active']:
            old=button_prediction(inputs,records,public_features,self.button_cfg);opts=[]
            for p in sorted(old['options'],key=lambda p:-p['score']):
                if all(abs(p['time']-x['time'])>.6 for x in opts):opts.append(p)
            if opts:
                indices=[round((p['time']+self.button_cfg['offset']+dt)*20) for p in opts for dt in [-.2,-.1,0.,.1,.2]]
                X=appearance(frames,inputs['button']['center'],indices)
                z=self.model.predict(X,flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()*self.button['sign']
                score=np.median(z.reshape(-1,5),axis=1)+self.button['selected']['prior']*np.asarray([p['score'] for p in opts])
                j=int(score.argmax());result['button']=dict(time=opts[j]['time']+self.button_cfg['offset'],selected=opts[j],
                    appearance_score=float(score[j]),verifier='TRAIN-fitted HOG/SVM; frozen JEV proposals')
        return result

