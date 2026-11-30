"""Prediction helpers use public features only; labels belong in repair_score."""

import numpy as np
from binding import bind_event
from reader_questions import requested_ordinal


def prob(record):
    orders=np.asarray(record['orders']);p=orders.mean(0)
    return float(p[0]),int(p.argmax()),bool(orders[0].argmax()==orders[1].argmax())



def event_time(record,mode='peak'):
    p=record['prediction']
    if mode=='peak':return float(record['video_record']['score_times'][int(np.argmax(p['probabilities']))])
    interval=p.get('interval')
    if interval is None:return None
    return float(interval[0] if mode=='onset' else sum(interval)/2)



def button_prediction(inputs,records,features,cfg):
    if cfg.get('source')=='global':
        raw=features.get('baseline_button_record')
        if raw is None:
            raw=next((x for x in records.get('button_panel',{}).get('records',[]) if x['id']=='button_time'),None)
        if raw is None:return dict(time=None,selected=None,options=[])
        return dict(time=event_time(raw,cfg.get('time_mode','peak')),selected=None,options=[])
    options=[];contact=features['contact'];signal=contact.get('cap_occlusion',contact['core_change'])
    for v in inputs['views']:
        if v['kind']!='button' or v['crop_pixels']!=48 or v['full_history'] or v['static_negative']:continue
        raw={x['id']:x for x in records[v['view']]['records']};p,answer,agree=prob(raw[v['view']+'_press'])
        if answer!=0 or p<cfg['threshold'] or (cfg['agreement'] and not agree):continue
        t=event_time(raw[v['view']+'_time'],cfg['time_mode'])
        if t is None:continue
        t+=v['start']/20;k=int(np.clip(round(t*20),0,len(signal)-1))
        a,b=max(0,k-10),min(len(signal),k+11)
        occlusion=max(signal[a:b]) if a<b else 0.
        support=(1-cfg['contact_weight'])+cfg['contact_weight']*occlusion
        options.append(dict(time=t,score=p*support,yes=p,contact_support=occlusion,view=v['view']))
    if not options:return dict(time=None,selected=None,options=[])
    best=max(options,key=lambda x:x['score'])
    if cfg.get('cluster',False):
        nearby=[x for x in options if abs(x['time']-best['time'])<=1.]
        times=sorted(nearby,key=lambda x:x['time']);weights=np.cumsum([x['score'] for x in times]);ix=int(np.searchsorted(weights,weights[-1]/2));t=times[ix]['time']
    else:t=best['time']
    return dict(time=t+cfg.get('offset',0.),selected=best,options=options)



def decode(inputs,records,features,button_cfg,use_identity=True):
    events=[];unbound=[]
    for v in inputs['views']:
        if v['kind']!='pad' or v['crop_pixels']!=32 or v['static_negative']:continue
        raw={x['id']:x for x in records[v['view']]['records']};ps=[prob(raw[v['view']+'_'+q]) for q in ['transition','rest']]
        score=min(p[0] for p in ps)
        if score<.5 or any(p[1]!=0 for p in ps):continue
        time=event_time(raw[v['view']+'_time'])+v['start']/20
        current=bind_event(features['identity'],v['center'],time) if use_identity else v['candidate']
        event=dict(time=time,score=score,current_candidate=current,spatial_candidate=v['candidate'],
            center=v['center'],start=v['start'],end=v['end'],view=v['view'])
        if current is None:unbound.append(event)
        else:events.append(event)
    best={}
    for e in events:
        i=e['current_candidate']
        if i not in best or e['score']>best[i]['score']:best[i]=e
    events=sorted(best.values(),key=lambda e:e['time']);button=button_prediction(inputs,records,features,button_cfg)
    selected=None;instruction=inputs['instruction']
    if inputs['row']['task']=='VideoPlaceOrder':
        ordinal=requested_ordinal(instruction)
        if ordinal and len(events)>=ordinal:selected=events[ordinal-1]['current_candidate']
    elif button['time'] is not None:
        after='after' in instruction.lower();eligible=[e for e in events if (e['time']>button['time'] if after else e['time']<button['time'])]
        if eligible:selected=eligible[-1]['current_candidate']
    return dict(selected_candidate=selected,events=events,unbound_events=unbound,button=button,
                identity_resolved=features['identity']['resolved'])

