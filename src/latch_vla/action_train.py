"""Optional warm-start: goal-token LoRA training on expert demonstrations with native-output retention."""

import copy
import json
from pathlib import Path
import numpy as np
import torch
import settings
from settings import CHECKPOINT
from reader_data import read, atomic
from object_evidence import TASKS
import evidence_vla.memory_consistency as memory
from action_model import GoalTokens, inject_goal


def mse(pred,target,mask):
    weights=mask.float();weights[:,:4]*=4.;weights[:,16:]*=.5
    return ((pred.float()-target.float()).square()*weights).sum((1,2))/weights.sum((1,2)).clamp_min(1)



def objective(head,teacher,encoder,rows,noise,t):
    args=memory.batchify(rows,'native');actions=torch.stack([r['actions'] for r in rows]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in rows]).cuda()
    kw=dict(noisy_actions=(1-t[:,None,None])*actions+t[:,None,None]*noise,timesteps=t)
    with torch.no_grad():reference=teacher(**args,**kw)
    raw=head(**args,**kw);per=mse(raw,noise-actions,mask)
    ids=[i for i,r in enumerate(rows) if r['goal'] is not None]
    if ids:
        subset=[rows[i] for i in ids];ix=torch.tensor(ids,device='cuda')
        goals=torch.stack([r['goal'] for r in subset]).cuda()
        goal_args=inject_goal(memory.batchify(subset,'native'),encoder,goals)
        conditioned=head(**goal_args,noisy_actions=kw['noisy_actions'][ix],timesteps=t[ix])
        per=per.clone();per[ix]=mse(conditioned,noise[ix]-actions[ix],mask[ix])
    expert=per.mean()
    # Retention is measured without goal tokens so a correct target may still change the output.
    retention=mse(raw,reference,mask).mean()
    return expert+retention,expert.detach(),retention.detach()



@torch.no_grad()
def validate(head,encoder,rows):
    head.eval();encoder.eval();groups={}
    for lo in range(0,len(rows),24):
        part=rows[lo:lo+24]
        for valid in [False,True]:
            group=[r for r in part if (r['goal'] is not None)==valid]
            if not group:continue
            args=memory.batchify(group,'native')
            if valid:args=inject_goal(args,encoder,torch.stack([r['goal'] for r in group]).cuda())
            torch.manual_seed(20261030+lo+int(valid));prediction=head.sample(**args,num_steps=10)
            actions=torch.stack([r['actions'] for r in group]).cuda().bfloat16();mask=torch.stack([r['action_mask'] for r in group]).cuda()
            values=[]
            for horizon in [4,16]:
                keep=mask.clone();keep[:,horizon:]=False
                values.append(memory.per_sample_mse(prediction,actions,keep).cpu().numpy())
            for i,r in enumerate(group):groups.setdefault(r['row']['task'],[]).append(float((values[0][i]+values[1][i])*.5))
    head.train();encoder.train()
    per_task={t:float(np.mean(v)) for t,v in groups.items()}
    return dict(selection_score=float(np.mean(list(per_task.values()))),per_task=per_task,samples=sum(map(len,groups.values())))



def weights(rows):
    groups={}
    for i,r in enumerate(rows):groups.setdefault((r['row']['task'],r['row']['episode'],r['source']['native_subtask']),[]).append(i)
    tasks={x[0] for x in groups};episodes={t:{x[1] for x in groups if x[0]==t} for t in tasks};out=np.zeros(len(rows))
    for (task,ep,phase),ids in groups.items():
        phases=sum(g[0]==task and g[1]==ep for g in groups)
        out[ids]=1./len(tasks)/len(episodes[task])/phases/len(ids)
    assert np.isclose(out.sum(),1.)
    return out



def train(root,warm=False):
    torch.set_num_threads(4);seed=20261030;torch.manual_seed(seed);method='jev';name=('warm_' if warm else '')+method
    paths=['cache_pilot'] if warm else ['cache_full_0','cache_full_1']
    index={x['path']:x for name in paths for x in read(root/'feature_shards'/f'{name}.json')}
    data=[torch.load(path,map_location='cpu',weights_only=False) for path in index]
    rows=[r for r in data if r['row']['split']=='train'];val=[r for r in data if r['row']['split']=='val']
    assert {r['row']['task'] for r in rows}==set(TASKS) and {r['row']['task'] for r in val}==set(TASKS)
    assert all(any(r['goal'] is not None and r['row']['task']==task for r in rows) for task in TASKS), 'Missing goal training coverage'
    memory.CHECKPOINT=CHECKPOINT;head=memory.attach_lora(memory.load_head());teacher=copy.deepcopy(head).eval().requires_grad_(False)
    encoder=GoalTokens().cuda()
    if not warm:
        previous=torch.load(root/'models'/f'warm_{method}.pt',map_location='cpu',weights_only=False)
        memory.load_adapter(head,previous['state']);encoder.load_state_dict(previous['encoder'])
    params=[p for p in head.parameters() if p.requires_grad]
    groups=[dict(params=list(params),lr=1e-5)]
    groups.append(dict(params=list(encoder.parameters()),lr=5e-4));params+=list(encoder.parameters())
    optimizer=torch.optim.AdamW(groups,weight_decay=1e-4);effective=1024
    probes=[r for r in rows+val if r['goal'] is not None]
    longest=max(probes,key=lambda r:r['native'][0].shape[0])
    out=root/'jobs'/name;out.mkdir(parents=True,exist_ok=True);profile=out/'batch_profile.json';trials=[];micro=1
    if profile.exists():micro=read(profile)['selected']
    else:
        for n in [1,64,128,256,384,512,768,1024]:
            if len(trials)>=2:
                a,b=trials[-2:];estimate=b['peak_mib']+max(0,(b['peak_mib']-a['peak_mib'])/(b['batch']-a['batch']))*(n-b['batch'])
                if estimate>45000:break
            head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                noise=torch.randn(n,30,8,device='cuda',dtype=torch.bfloat16);t=torch.full((n,),.5,device='cuda',dtype=torch.bfloat16)
                value,*_=objective(head,teacher,encoder,[longest]*n,noise,t);value.backward();torch.cuda.synchronize()
                peak=torch.cuda.max_memory_allocated()/2**20;trials.append(dict(batch=n,peak_mib=peak));del value,noise,t
                if peak>45000:break
                micro=n
            except torch.cuda.OutOfMemoryError:
                head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
        atomic(profile,dict(selected=micro,effective_batch=effective,trials=trials,real_forward_backward_only=True))
    head.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    rng=np.random.default_rng(seed);generator=torch.Generator(device='cuda').manual_seed(seed+1);probability=weights(rows)
    score=validate(head,encoder,val);best=score['selection_score'];best_step=0
    best_state={k:v.clone() for k,v in memory.adapter_state(head).items()};best_encoder={k:v.cpu().clone() for k,v in encoder.state_dict().items()}
    atomic(out/'validation_step0.json',score);steps=32 if warm else 300;start=0
    resume=out/'resume.pt'
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False);memory.load_adapter(head,saved['state']);encoder.load_state_dict(saved['encoder']);optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state=saved['rng'];generator.set_state(saved['noise_rng']);start=saved['step'];best=saved['best'];best_step=saved['best_step'];best_state=saved['best_state'];best_encoder=saved['best_encoder']
    with (out/'metrics.jsonl').open('a') as log:
        for step in range(start+1,steps+1):
            batch=[rows[i] for i in rng.choice(len(rows),size=effective,p=probability)]
            noise=torch.randn(effective,30,8,device='cuda',dtype=torch.bfloat16,generator=generator);t=torch.rand(effective,device='cuda',generator=generator).pow(2/3).bfloat16()
            optimizer.zero_grad(set_to_none=True);total=expert_total=preserve_total=0.
            for lo in range(0,effective,micro):
                hi=min(effective,lo+micro);loss,expert,preserve=objective(head,teacher,encoder,batch[lo:hi],noise[lo:hi],t[lo:hi])
                assert torch.isfinite(loss);fraction=(hi-lo)/effective;(loss*fraction).backward()
                total+=float(loss)*fraction;expert_total+=float(expert)*fraction;preserve_total+=float(preserve)*fraction;del loss,expert,preserve
            norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step()
            if step in ([16,32] if warm else [25,75,150,225,300]):
                checked=validate(head,encoder,val);atomic(out/f'validation_step{step}.json',checked)
                if checked['selection_score']<best:
                    best=checked['selection_score'];best_step=step;best_state={k:v.clone() for k,v in memory.adapter_state(head).items()};best_encoder={k:v.cpu().clone() for k,v in encoder.state_dict().items()}
            if step==1 or step%10==0 or step==steps:
                record=dict(step=step,planned_steps=steps,warm=warm,loss=total,expert_loss=expert_total,native_preservation_loss=preserve_total,
                    grad_norm=float(norm),microbatch=micro,effective_batch=effective,peak_mib=torch.cuda.max_memory_allocated()/2**20,best_step=best_step,
                    train_samples=len(rows),val_samples=len(val))
                log.write(json.dumps(record)+'\n');log.flush();print(record,flush=True)
                tmp=resume.with_suffix('.tmp');torch.save(dict(step=step,state=memory.adapter_state(head),encoder=encoder.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,
                    noise_rng=generator.get_state(),best=best,best_step=best_step,best_state=best_state,best_encoder=best_encoder),tmp);tmp.replace(resume)
    path=root/'models'/f'{name}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state=best_state,encoder=best_encoder,method=method,selected_step=best_step,goal_schema='geometry_kind24_v2_stage_masked'),path)
    atomic(path.with_suffix('.json'),dict(selected_step=best_step,selection_score=best,train_samples=len(rows),val_samples=len(val)))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,default=settings.WORK/'training');p.add_argument('--warm',action='store_true');a=p.parse_args()
    train(a.work,a.warm)

