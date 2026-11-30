"""Frozen VideoJev reader served over a unix socket; answers multiple-choice video questions."""

import argparse
import importlib
import json
import os
from pathlib import Path
import socketserver
import time
import traceback
from settings import READER


def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',type=Path,required=True);p.add_argument('--ready',type=Path,required=True);a=p.parse_args()
    import torch
    from transformers import AutoModel,AutoProcessor
    torch.set_num_threads(2)
    processor=AutoProcessor.from_pretrained(READER,trust_remote_code=True,local_files_only=True)
    model=AutoModel.from_pretrained(READER,trust_remote_code=True,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').prepare_for_inference()
    native=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.processing_videojev')
    socketpath=a.socket;socketpath.unlink(missing_ok=True)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request=json.loads(self.rfile.readline());start=time.time();records=[]
                with torch.inference_mode():
                    for view,video in request['videos'].items():
                        questions=[q for q in request['questions'] if q['view']==view]
                        if not questions:continue
                        old=request.get('baseline',False)
                        pixels,vr=native.prepare_video(processor,video,
                            fps=request.get('fps',4. if old or request.get('full_history') else 8.),max_frames=128,
                            context=request.get('context',4096 if old and 'panel' in view else 2048))
                        features=model.encode_video(pixels,torch.tensor([vr['grid_thw']]))
                        rows=[];mapping={}
                        for q in questions:
                            if q['task']=='grounding':rows.append(dict(id=q['id'],task='grounding',query=q['query']))
                            else:
                                for reverse in [False,True]:
                                    order=list(range(len(q['options'])))
                                    if reverse:order.reverse()
                                    rid=q['id']+('_reverse' if reverse else '_forward')
                                    rows.append(dict(id=rid,task='choice',query=q['query'],options=[q['options'][i] for i in order]))
                                    mapping[rid]=(q['id'],order)
                        def run_rows(rows):
                            return model.predict_features(processor,features,vr,rows,context=8192)
                        def assign(pred,table):
                            for x in pred:
                                if x['task']=='grounding':table[x['id']]['prediction']=x
                                else:
                                    qid,order=mapping[x['id']];probs=[0.]*len(order)
                                    for j,i in enumerate(order):probs[i]=x['probabilities'][j]
                                    table[qid]['orders'].append(probs)
                        byid={q['id']:dict(id=q['id'],orders=[],video_record=vr) for q in questions}
                        if request.get('packed',True):
                            assign(run_rows(rows),byid)
                            for q in questions:
                                if q['task']!='choice' or q.get('name') not in ['legacy','short']:continue
                                extra=dict(id=q['id']+'__isolated',orders=[],video_record=vr)
                                for reverse in [False,True]:
                                    order=list(range(len(q['options'])))
                                    if reverse:order.reverse()
                                    pred=run_rows([dict(id='single',task='choice',query=q['query'],options=[q['options'][j] for j in order])])[0]
                                    probs=[0.]*len(order)
                                    for j,i in enumerate(order):probs[i]=pred['probabilities'][j]
                                    extra['orders'].append(probs)
                                byid[extra['id']]=extra
                        else:
                            # Independent forward/reverse queries: questions and
                            # requested color phases cannot leak context between calls.
                            for row in rows:assign(run_rows([row]),byid)
                        records.extend(byid.values());del pixels,features
                response=dict(ok=True,records=records,wall_seconds=time.time()-start)
            except Exception:
                response=dict(ok=False,error=traceback.format_exc());print(response['error'],flush=True);torch.cuda.empty_cache()
            self.wfile.write((json.dumps(response)+'\n').encode());self.wfile.flush()
    with socketserver.UnixStreamServer(str(socketpath),Handler) as server:
        os.chmod(socketpath,0o600)
        a.ready.write_text(json.dumps(dict(pid=os.getpid(),socket=str(socketpath))))
        print('Reader ready',flush=True);server.serve_forever()


if __name__=='__main__':main()

