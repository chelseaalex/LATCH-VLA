"""Frozen VideoJev reading of observed RGB history into object-level target evidence."""

import hashlib
import json
from pathlib import Path
import socket
import sys
import numpy as np
from reader_data import read, atomic
from reader_questions import bank, colors
from reader_views import make_images, write_video
import perception
from settings import READERS

FAMILY=READERS/'unmask'
VIDEO=READERS/'unmask_swap'
REPICK=READERS/'repick'
PLACE=READERS/'place'



class JudgeClient:
    def __init__(self,root,socket_path):
        self.root=Path(root);self.socket=socket_path
        (self.root/'judge_cache').mkdir(exist_ok=True)
    def ask(self,request):
        hashes={v:hashlib.sha256(Path(p).read_bytes()).hexdigest() for v,p in request['videos'].items()}
        signature={k:v for k,v in request.items() if k!='videos'}
        key=hashlib.sha256(json.dumps(dict(videos=hashes,request=signature),sort_keys=True).encode()).hexdigest()
        path=self.root/'judge_cache'/f'{key}.json'
        if path.exists():return read(path)['response']
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
            client.settimeout(1800);client.connect(self.socket)
            with client.makefile('rwb') as stream:
                stream.write((json.dumps(request)+'\n').encode());stream.flush();response=json.loads(stream.readline())
        if not response['ok']:raise RuntimeError('reader failure: '+response.get('error','unknown'))
        atomic(path,dict(video_hashes=hashes,request=signature,response=response))
        return response



def requests(inputs,judge,kind='native'):
    records={}
    for view in inputs['views']:
        v=view['view'];questions=[q for q in inputs['questions'] if q['view']==v]
        if kind=='place':
            old=view['kind']=='baseline_button';full=view['full_history']
            fps=4. if old or full else 8.;context=4096 if old else 2048;packed=True
        else:
            old=kind=='native';fps=4. if old else 8.;context=2048;packed=old
        records[v]=judge.ask(dict(videos={v:inputs['videos'][v]},questions=questions,packed=packed,baseline=old,fps=fps,context=context))
    return records



def nearest(center,pool,bound=6.):
    if center is None or not pool:return None
    ds=np.linalg.norm(np.asarray([c['center'] for c in pool])-center,axis=1);order=np.argsort(ds)
    if ds[order[0]]>bound or (len(order)>1 and ds[order[1]]-ds[order[0]]<2):return None
    return int(order[0])



def legacy_inputs(folder,row,frames,instruction):
    tracks,_=perception.joint_tracks(frames,'cube');views=[];queries=[];videos={}
    for track in tracks:
        view=f'baseline_local28_{track["index"]}';positions=[p['center'] if p else None for p in track['path']]
        path=folder/'clips'/f'{view}.mp4';write_video(path,make_images(frames,positions,28,False))
        qs=bank(row['task'],instruction,False)
        for q in qs:q.update(view=view,id=view+'_'+q['name']+'_phase'+str(q.get('phase',0)))
        views.append(dict(view=view,arm='baseline',index=track['index'],current_center=track['candidate']['center'],positions=positions))
        videos[view]=str(path);queries+=qs
    return dict(row=row,instruction=instruction,views=views,questions=queries,videos=videos),tracks



def read_targets(root,row,frames,instruction,judge,tag):
    folder=Path(root)/'evidence'/tag
    for directory in ['clips','inputs','data']:(folder/directory).mkdir(parents=True,exist_ok=True)
    task=row['task'];result={};targets={};pool=[]
    if 'Unmask' in task:
        sys.path.extend([str(FAMILY/'inference_extension'),str(VIDEO/'inference_extension')])
        if task=='VideoUnmaskSwap':
            from verified_unmask_swap_reader import VerifiedUnmaskSwapReader
            reader=VerifiedUnmaskSwapReader(VIDEO)
        else:
            from unmask_family_reader import UnmaskFamilyReader
            reader=UnmaskFamilyReader(FAMILY)
        inputs=reader.prepare(task,frames,instruction,folder/'clips',tag)
        records={}
        for request in reader.requests(task,inputs):
            v=next(iter(request['videos']));records[v]=judge.ask(request)
        result=reader(task,inputs,records)
        import unmask_binding
        pool=unmask_binding.covers(frames[-1])
        for item in result['targets']:
            index=nearest(item['current_center'],pool)
            if index is not None and item['positive_evidence']:targets[colors(instruction)[item['phase']]]=index
        kind='cover'
    elif task in ['PickHighlight','VideoRepick']:
        inputs,tracks=legacy_inputs(folder,row,frames,instruction);records=requests(inputs,judge)
        pool=[t['candidate'] for t in tracks];kind='cube'
        if task=='VideoRepick':
            from verified_repick_reader import VerifiedRepickReader
            result=VerifiedRepickReader(REPICK)(task,inputs,records,frames=frames)
            index=nearest(result.get('current_center'),pool)
            if index is not None and result['positive_evidence']:targets['event']=index
        else:
            answers=[]
            for v in inputs['views']:
                q=next(q for q in inputs['questions'] if q['view']==v['view'] and q['name']=='legacy')
                raw=next(r for r in records[v['view']]['records'] if r['id']==q['id']);orders=np.asarray(raw['orders']);p=orders.mean(0);answer=int(p.argmax())
                answers.append(dict(index=v['index'],answer=answer==0,score=float(p[0]),probabilities=p.tolist(),agree=bool(orders[0].argmax()==orders[1].argmax())))
                if answer==0:targets[str(v['index'])]=v['index']
            result=dict(answers=answers,targets=targets)
    else:
        atomic(folder/'data'/f'{row["id"]}.public.json',dict(instruction=instruction))
        import repair_views
        inputs=repair_views.prepare(folder,row,frames);records=requests(inputs,judge,'place')
        from binding import pad_identities,button_contact
        features=dict(identity=pad_identities(frames),contact=button_contact(frames,inputs['button']),public_only=True)
        if 'button_panel' in records:
            features['baseline_button_record']=next(r for r in records['button_panel']['records'] if r['id']=='button_time')
        from reader_extension import EvidenceGuard
        result=EvidenceGuard(PLACE)(task,frames,inputs,records,features)
        pool=perception.components(frames[-1],'pad');index=result['selected_candidate']
        if index is not None and 0<=index<len(pool):targets['event']=int(index)
        kind='pad'
    audit=dict(task=task,frames=len(frames),rgb_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
               instruction=instruction,inputs=inputs,records=records,result=result,targets=targets,
               candidate_pool=pool,kind=kind,privileged_inputs=False)
    atomic(folder/'reader.json',audit)
    return dict(pool=pool,targets=targets,kind=kind,result=result,audit_path=str(folder/'reader.json'))

