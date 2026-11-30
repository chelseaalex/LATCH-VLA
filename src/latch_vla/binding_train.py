"""Dual-stream goal binding with LoRA, preservation, and target-contrastive ranking."""

from pathlib import Path
import copy, json
import numpy as np
import torch
import torch.nn.functional as F
import settings
from settings import CHECKPOINT
from reader_data import read, atomic
import evidence_vla.memory_consistency as memory
from binding_data import load, probabilities
from binding_model import BindingEncoder, inject


def error(pred,target,mask):
    weight=mask.float().clone();weight[:,:16]*=4;weight[:,16:]*=.25
    return ((pred.float()-target.float()).square()*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1)



def models(init):
    memory.CHECKPOINT=CHECKPOINT;head=memory.attach_lora(memory.load_head());teacher=copy.deepcopy(head).eval().requires_grad_(False)
    saved=torch.load(init,map_location='cpu',weights_only=False);memory.load_adapter(head,saved['state'])
    encoder=BindingEncoder().cuda();encoder.base.load_state_dict(saved['encoder']);return head,teacher,encoder



def targets(rows,rng):
    good=torch.stack([r['goal'] for r in rows]).cuda();bad=[];valid=[]
    for r in rows:
        choices=r['alternatives'];bad.append(choices[int(rng.integers(len(choices)))] if choices else r['goal']);valid.append(bool(choices))
    return good,torch.stack(bad).cuda(),torch.tensor(valid,device='cuda')



def objective(head,teacher,encoder,rows,noise,t,goals,wrong,valid,rank):
    args=memory.batchify(rows,'native');action=torch.stack([r['actions'] for r in rows]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in rows]).cuda()
    kw=dict(noisy_actions=(1-t[:,None,None])*action+t[:,None,None]*noise,timesteps=t)
    with torch.no_grad():reference=teacher(**args,**kw)
    native=head(**args,**kw);positive=head(**inject(args,encoder,goals),**kw)
    target=noise-action;good=error(positive,target,mask);preserve=error(native,reference,mask).mean()
    ranking=good.mean()*0
    if rank:
        negative=head(**inject(args,encoder,wrong),**kw);bad=error(negative,target,mask)
        # Only high-noise samples, where the expert future cannot be copied from x_t.
        eligible=valid&(t.float()>=.5)
        gap=.0005
        ranking=(F.relu(gap+good-bad)*eligible).sum()/eligible.sum().clamp_min(1)
    loss=good.mean()+.2*preserve+rank*ranking
    return loss,dict(expert=float(good.mean().detach()),native_preservation=float(preserve.detach()),target_ranking=float(ranking.detach()))



@torch.no_grad()
def validate(head,encoder,rows,replicates=2):
    head.eval();encoder.eval();stats={};rng=np.random.default_rng(20261102)
    for seed in range(replicates):
        for lo in range(0,len(rows),32):
            part=rows[lo:lo+32];args=memory.batchify(part,'native');good,bad,valid=targets(part,rng)
            torch.manual_seed(20261102+seed*10000+lo);a=head.sample(**inject(args,encoder,good),num_steps=10)
            torch.manual_seed(20261102+seed*10000+lo);b=head.sample(**inject(args,encoder,bad),num_steps=10)
            expert=torch.stack([r['actions'] for r in part]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in part]).cuda();mask[:,16:]=False
            eg=memory.per_sample_mse(a,expert,mask);eb=memory.per_sample_mse(b,expert,mask);delta=memory.per_sample_mse(a,b,mask)
            for i,r in enumerate(part):
                s=stats.setdefault(r['row']['task'],dict(expert_mse=[],wrong_goal_mse=[],goal_change_mse=[],correct_beats_wrong=[]))
                s['expert_mse'].append(float(eg[i]))
                if valid[i]:s['wrong_goal_mse'].append(float(eb[i]));s['goal_change_mse'].append(float(delta[i]));s['correct_beats_wrong'].append(float(eg[i]<eb[i]))
    result={task:{k:float(np.mean(v)) if v else None for k,v in values.items()} for task,values in stats.items()}
    head.train();encoder.train();return dict(selection_score=float(np.mean([s['expert_mse'] for s in result.values()])),by_task=result,samples=len(rows),replicates=replicates)



def save(root,name,step,head,encoder,score):
    path=root/'models'/f'{name}_step{step}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state=memory.adapter_state(head),encoder={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()},method=name,selected_step=step,goal_schema='dual_stream_geometry24_v1'),path)
    atomic(path.with_suffix('.json'),dict(name=name,step=step,validation=score))



def train(root,name,init,rank_weight=.5):
    torch.set_num_threads(4);seed=20261102;torch.manual_seed(seed);rows,val=load(root);head,teacher,encoder=models(init)
    rank=float(rank_weight)
    params=[p for p in head.parameters() if p.requires_grad]+list(encoder.parameters())
    optimizer=torch.optim.AdamW([dict(params=[p for p in head.parameters() if p.requires_grad],lr=1e-5),dict(params=list(encoder.parameters()),lr=2e-4)],weight_decay=1e-4)
    out=root/'jobs'/name;out.mkdir(parents=True,exist_ok=True);effective=512;profile=out/'batch_profile.json';rng=np.random.default_rng(seed);generator=torch.Generator(device='cuda').manual_seed(seed+1)
    longest=max(rows,key=lambda r:r['native'][0].shape[0]);micro=1;trials=[]
    if profile.exists():micro=read(profile)['selected']
    else:
        for n in [1,64,128,192,256,288,320,384,448,512]:
            if len(trials)>=2:
                a,b=trials[-2:];estimate=b['peak_mib']+max(0,(b['peak_mib']-a['peak_mib'])/(b['batch']-a['batch']))*(n-b['batch'])
                if estimate>44500:break
            head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                batch=[longest]*n;good,bad,valid=targets(batch,rng);noise=torch.randn(n,30,8,device='cuda',dtype=torch.bfloat16);t=torch.ones(n,device='cuda',dtype=torch.bfloat16)*.8
                loss,_=objective(head,teacher,encoder,batch,noise,t,good,bad,valid,rank);loss.backward();torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()/2**20
                trials.append(dict(batch=n,peak_mib=peak));del loss,noise,t,good,bad,valid
                if peak>44500:break
                micro=n
            except torch.cuda.OutOfMemoryError:head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
        atomic(profile,dict(selected=micro,effective_batch=effective,trials=trials,real_computation_only=True))
    head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    rng=np.random.default_rng(seed);generator.manual_seed(seed+1);prob=probabilities(rows);start=0;resume=out/'resume.pt'
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=False);memory.load_adapter(head,s['state']);encoder.load_state_dict(s['encoder']);optimizer.load_state_dict(s['optimizer']);rng.bit_generator.state=s['rng'];generator.set_state(s['noise_rng']);start=s['step']
    with (out/'metrics.jsonl').open('a') as log:
        for step in range(start+1,301):
            ids=rng.choice(len(rows),size=effective,p=prob);batch=[rows[i] for i in ids];good,bad,valid=targets(batch,rng)
            noise=torch.randn(effective,30,8,device='cuda',dtype=torch.bfloat16,generator=generator);t=torch.rand(effective,device='cuda',generator=generator).pow(2/3).bfloat16()
            optimizer.zero_grad(set_to_none=True);total=0.;terms=dict(expert=0.,native_preservation=0.,target_ranking=0.)
            for lo in range(0,effective,micro):
                hi=min(effective,lo+micro);loss,components=objective(head,teacher,encoder,batch[lo:hi],noise[lo:hi],t[lo:hi],good[lo:hi],bad[lo:hi],valid[lo:hi],rank)
                assert torch.isfinite(loss);frac=(hi-lo)/effective;(loss*frac).backward();total+=float(loss.detach())*frac
                for k,v in components.items():terms[k]+=v*frac
                del loss
            norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step()
            if step in [150,300]:
                score=validate(head,encoder,val);atomic(out/f'validation_step{step}.json',score);save(root,name,step,head,encoder,score)
            if step==1 or step%10==0:
                record=dict(name=name,step=step,planned_steps=300,loss=total,**terms,grad_norm=float(norm),microbatch=micro,effective_batch=effective,peak_mib=torch.cuda.max_memory_allocated()/2**20,train_goal_samples=len(rows))
                log.write(json.dumps(record)+'\n');log.flush();print(record,flush=True)
                tmp=resume.with_suffix('.tmp');torch.save(dict(step=step,state=memory.adapter_state(head),encoder=encoder.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,noise_rng=generator.get_state()),tmp);tmp.replace(resume)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=settings.WORK/'training')
    p.add_argument('--name',default='dual_stream',help='checkpoint tag')
    p.add_argument('--rank-weight',type=float,default=.5,help='lambda_r for target ranking')
    p.add_argument('--init',type=Path,help='stage-1 checkpoint (default: <work>/models/jev.pt)')
    a=p.parse_args();train(a.work,a.name,a.init or a.work/'models/jev.pt',a.rank_weight)

