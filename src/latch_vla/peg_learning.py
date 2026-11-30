"""InsertPeg recovery head: corrective LoRA on expert and learner-state correction data."""

import copy, json
from pathlib import Path
import numpy as np
import torch
import settings
from settings import CHECKPOINT
from reader_data import read, atomic
import evidence_vla.memory_consistency as memory

def error(pred,target,mask):
    weight=mask.float().clone();weight[:,:16]*=4.;weight[:,16:]*=.25
    return ((pred.float()-target.float()).square()*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1)


def objective(head,teacher,rows,noise,t):
    args=memory.batchify(rows,'native');actions=torch.stack([r['actions'] for r in rows]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in rows]).cuda();kw=dict(noisy_actions=(1-t[:,None,None])*actions+t[:,None,None]*noise,timesteps=t)
    with torch.no_grad():reference=teacher(**args,**kw)
    pred=head(**args,**kw);expert=error(pred,noise-actions,mask);preserve=error(pred,reference,mask)
    strength=torch.tensor([.05 if r['source'].get('recovery') else .2 for r in rows],device='cuda')
    loss=expert.mean()+(strength*preserve).mean()
    return loss,dict(expert=float(expert.mean().detach()),preservation=float(preserve.mean().detach()))


@torch.no_grad()
def validate(head,rows):
    head.eval();groups={}
    for lo in range(0,len(rows),16):
        part=rows[lo:lo+16];torch.manual_seed(20261106+lo);prediction=head.sample(**memory.batchify(part,'native'),num_steps=10);target=torch.stack([r['actions'] for r in part]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in part]).cuda();mask[:,16:]=False;errors=memory.per_sample_mse(prediction,target,mask)
        for i,r in enumerate(part):groups.setdefault((bool(r['source'].get('recovery')),r['row']['world_seed']),[]).append(float(errors[i]))
    domains={}
    for (recovery,world),values in groups.items():domains.setdefault('correction' if recovery else 'expert',[]).append(float(np.mean(values)))
    scores={k:float(np.mean(v)) for k,v in domains.items()};head.train();return dict(selection_score=float(np.mean(list(scores.values()))),by_domain=scores,worlds=len(groups),samples=len(rows))


def probabilities(rows):
    domains={}
    for i,r in enumerate(rows):domains.setdefault(bool(r['source'].get('recovery')),{}).setdefault(r['row']['world_seed'],[]).append(i)
    p=np.zeros(len(rows))
    for worlds in domains.values():
        for ids in worlds.values():p[ids]=1/len(domains)/len(worlds)/len(ids)
    assert np.isclose(p.sum(),1);return p


def train(root):
    torch.set_num_threads(4);torch.manual_seed(20261106);data=[torch.load(x['path'],map_location='cpu',weights_only=False) for x in read(root/'feature_shards/all.json')];rows=[r for r in data if r['row']['split']=='train'];val=[r for r in data if r['row']['split']=='val']
    assert not {r['row']['world_seed'] for r in rows}&{r['row']['world_seed'] for r in val}
    assert any(r['source'].get('recovery') for r in rows) and any(r['source'].get('recovery') for r in val)
    memory.CHECKPOINT=CHECKPOINT;head=memory.attach_lora(memory.load_head());teacher=copy.deepcopy(head).eval().requires_grad_(False);params=[p for p in head.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4)
    effective=512;longest=max(rows+val,key=lambda r:r['native'][0].shape[0]);trials=[];micro=1
    def probe(n):
        head.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            noise=torch.randn(n,30,8,device='cuda',dtype=torch.bfloat16);t=torch.full((n,),.8,device='cuda',dtype=torch.bfloat16);loss,_=objective(head,teacher,[longest]*n,noise,t);loss.backward();torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()/2**20;trials.append(dict(batch=n,peak_mib=peak));del loss,noise,t
            return peak<44500
        except torch.cuda.OutOfMemoryError:return False
        finally:head.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    for n in [1,32,64,96,128,160,192,256,320,384,512]:
        if len(trials)>1:
            a,b=trials[-2:];slope=(b['peak_mib']-a['peak_mib'])/(b['batch']-a['batch']);estimate=b['peak_mib']+slope*(n-b['batch'])
            if estimate>44000:
                refined=min(effective,int((44000-b['peak_mib'])/max(slope,.01)+b['batch'])//8*8)
                if refined>micro and probe(refined):micro=refined
                break
        if not probe(n):break
        micro=n
    out=root/'jobs/insertpeg';out.mkdir(parents=True,exist_ok=True);(root/'models').mkdir(exist_ok=True)
    atomic(out/'batch_profile.json',dict(selected=micro,effective_batch=effective,trials=trials,real_gradient_computation=True))
    rng=np.random.default_rng(20261106);generator=torch.Generator(device='cuda').manual_seed(20261107);prob=probabilities(rows);best=validate(head,val);best_step=0;best_state={k:v.clone() for k,v in memory.adapter_state(head).items()};atomic(out/'validation_step0.json',best)
    def save(step):
        p=root/'models'/f'peg_step{step}.pt';torch.save(dict(state=memory.adapter_state(head),method='insertpeg_corrective_lora',selected_step=step,schema='native_insertion_correction_v1'),p)
    save(0)
    with (out/'metrics.jsonl').open('a') as log:
        for step in range(1,301):
            batch=[rows[i] for i in rng.choice(len(rows),size=effective,p=prob)];noise=torch.randn(effective,30,8,device='cuda',dtype=torch.bfloat16,generator=generator);t=torch.rand(effective,device='cuda',generator=generator).pow(2/3).bfloat16();optimizer.zero_grad(set_to_none=True);total=0.;terms=dict(expert=0.,preservation=0.)
            for lo in range(0,effective,micro):
                hi=min(effective,lo+micro);loss,parts=objective(head,teacher,batch[lo:hi],noise[lo:hi],t[lo:hi]);assert torch.isfinite(loss);fraction=(hi-lo)/effective;(loss*fraction).backward();total+=float(loss.detach())*fraction
                for key,value in parts.items():terms[key]+=value*fraction
                del loss
            norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step()
            if step in [50,150,300]:
                score=validate(head,val);atomic(out/f'validation_step{step}.json',score);save(step)
                if score['selection_score']<best['selection_score']:best=score;best_step=step;best_state={k:v.clone() for k,v in memory.adapter_state(head).items()}
            if step==1 or step%10==0:
                row=dict(step=step,planned_steps=300,loss=total,**terms,best_step=best_step,microbatch=micro,effective_batch=effective,peak_mib=torch.cuda.max_memory_allocated()/2**20,gradient_worlds=len({r['row']['world_seed'] for r in rows}),validation_worlds=len({r['row']['world_seed'] for r in val}));log.write(json.dumps(row)+'\n');log.flush();print('TRAIN_CORRECTIVE',row,flush=True)
    p=root/'models/peg_selected.pt';torch.save(dict(state=best_state,method='insertpeg_corrective_lora',selected_step=best_step,schema='native_insertion_correction_v1'),p)
    atomic(p.with_suffix('.json'),dict(selected_step=best_step,validation=best))


def scale_delta(source,scale,output):
    """Shrink the LoRA update (up projection) of a trained recovery head."""
    saved=torch.load(source,map_location='cpu',weights_only=False)
    saved['state']={k:(v*scale if k.endswith('up.weight') else v) for k,v in saved['state'].items()};saved['adapter_delta']=scale
    torch.save(saved,output)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,default=settings.WORK/'insertpeg')
    p.add_argument('--scale',type=float,help='only rescale --source into --output, e.g. 0.5 for the deployed head')
    p.add_argument('--source',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.scale is None:train(a.work)
    else:scale_delta(a.source,a.scale,a.output)

