"""Timestamp-preserving inputs; upstream subtask and action generation unchanged."""

import time
import types
import numpy as np
from .contracts import Clip


def visual_spec(evidence):
    content=[]; videos=[]; metas=[]; images=[]
    clips=evidence.clips
    if not clips:
        front=next(f for f in evidence.current if f.camera=='front')
        clips=(Clip('current-front',(front,front)),)
    for clip in clips:
        frames=list(clip.frames)
        if len(frames)%2: frames.append(frames[-1])
        origin=frames[0].step
        indices=[f.step-origin for f in frames]
        content.extend([{'type':'text','text':
            f'{frames[0].camera} evidence clip, absolute start {origin/20:.3f} seconds; '
            f'absolute end {frames[-1].step/20:.3f} seconds. Video timestamps are relative to this start:'},
            {'type':'video'}])
        videos.append(np.stack([f.rgb for f in frames]))
        metas.append({'total_num_frames':max(indices)+1,'fps':20.,'frames_indices':indices,
                      'duration':(max(indices)+1)/20.,'video_backend':'evidence'})
    for frame in evidence.current:
        content.extend([{'type':'text','text':f'Current {frame.camera} camera at {frame.time_s:.3f} seconds:'},
                        {'type':'image'}])
        images.append(frame.rgb)
    return content,videos,metas,images



def set_native_history_frames(policy,frames):
    if policy.variable_history or not isinstance(frames,int) or frames<2 or frames%2 or frames>policy.n_frames:
        raise ValueError('fixed native history needs an even frame count within the checkpoint window')
    policy.n_frames=frames
    for key in policy.history_image_keys:
        policy._buffer_caps[key]=(frames-1)*policy.stride+1



def compatible_input(evidence,policy):
    """Keep the trained live-camera layout; append only explicitly read evidence.

    Live video retains upstream's padded relative timeline. Supplementary clips
    use absolute simulator timestamps and never come from the unread archive.
    """
    from transformers.video_utils import VideoMetadata
    from simplememvla.data.messages import build_simplememvla_messages
    from robomme_sim.policy import CAMERA_LABELS
    messages=build_simplememvla_messages(policy.camera_tags,evidence.instruction,
        policy.robot_tag,policy.control_frequency_hz,policy.action_horizon,
        CAMERA_LABELS,history_camera_tags=policy.history_camera_tags)
    videos,metas,images=policy._visual_inputs()
    by_camera={}
    now=max(f.step for f in evidence.current)
    for clip in evidence.clips:
        for frame in clip.frames:
            if frame.step>now: raise ValueError('evidence cannot contain future frames')
            frames=by_camera.setdefault(frame.camera,{})
            if frame.step in frames and not np.array_equal(frames[frame.step].rgb,frame.rgb):
                raise ValueError('conflicting evidence at one camera timestamp')
            frames[frame.step]=frame
    supplementary=[]
    if by_camera:
        supplementary.append({'type':'text','text':
            f'Current observation absolute time: {now/20:.3f} seconds. '
            'The first live video uses the original relative, left-padded timeline, '
            'not absolute simulator time; its last source frame is the current observation. '
            'The additional recordings below use absolute simulator timestamps.'})
    for camera in policy.camera_tags:
        if camera not in by_camera: continue
        frames=[by_camera[camera][t] for t in sorted(by_camera[camera])]
        if len(frames)%2: frames.append(frames[-1])
        steps=[f.step for f in frames]
        supplementary.extend([{'type':'text','text':
            f'Additional recorded {CAMERA_LABELS[camera]} evidence (absolute timestamps in seconds):'},
            {'type':'video'}])
        videos.append(np.stack([f.rgb for f in frames]))
        metas.append(VideoMetadata(total_num_frames=steps[-1]+1,fps=20.,
            frames_indices=steps,duration=(steps[-1]+1)/20.,video_backend='evidence'))
    # Keep the native live views first and the task instruction last. Clips are
    # extra recordings, not extra physical cameras in the embodiment prompt.
    messages[0]['content'][-1:-1]=supplementary
    return messages,videos,metas,images



class Executor:
    def __init__(self,checkpoint,denoising_steps=10,input_mode='evidence',native_history_frames=None):
        if input_mode not in ('evidence','legacy_evidence','native','native_with_evidence'):
            raise ValueError('unknown executor input mode')
        if native_history_frames is not None and input_mode!='native':
            raise ValueError('history override applies only to native gate diagnostics')
        import torch
        from robomme_sim._compat import apply_fla_torch_compat
        apply_fla_torch_compat()
        from robomme_sim.policy import RoboMMEPolicy,get_vla
        from transformers import AutoProcessor
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for the VLA pilot')
        self.torch=torch
        self.vla,unnorm,norm=get_vla(checkpoint,attn_implementation='sdpa')
        self.processor=AutoProcessor.from_pretrained(checkpoint,trust_remote_code=True,padding_side='right')
        self.policy=RoboMMEPolicy(self.vla,self.processor,unnorm,norm,
                                  num_denoising_steps=denoising_steps,max_subtask_tokens=64)
        if native_history_frames is not None: set_native_history_frames(self.policy,native_history_frames)
        self.input_mode=input_mode; self.last_observed_step=-1
        self.original_process=self.policy._process
        if input_mode in ('evidence','legacy_evidence','native_with_evidence'):
            self.policy._process=types.MethodType(lambda policy,prompt,add_generation_prompt:
                self._process(add_generation_prompt),self.policy)
        self.evidence=None
        self.config={'checkpoint':checkpoint,'dtype':'bfloat16','attention':'sdpa',
                     'denoising_steps':denoising_steps,'action_horizon':self.vla.config.action_horizon,
                     'action_dim':self.vla.config.action_dim,'control_hz':20,'cache':'full_recompute',
                     'camera_input':input_mode,'input_mode':input_mode}
        if input_mode in ('evidence','native','native_with_evidence'): self.config['history_frames']=self.policy.n_frames
        if input_mode=='evidence':
            self.config.update(input_version='native_live_plus_explicit_evidence_v1',
                live_history='post-decision observations only; reset per branch',
                supplemental_history='explicit clips only; deduplicated per camera and timestamp')

    def begin_episode(self,evidence,history=None):
        self.policy.reset(); self.last_observed_step=-1
        self.evidence=evidence
        if self.input_mode in ('native','native_with_evidence'):
            by_step={}
            for frame in history or ():
                by_step.setdefault(frame.step,{})[frame.camera]=frame.rgb
            for step,frames in sorted(by_step.items()):
                self._observe_native(frames); self.last_observed_step=step
        self.observe(evidence)

    def _observe_native(self,frames):
        self.policy.observe({key:frames[key.rsplit('.',1)[-1]] for key in self.policy.image_keys})

    def observe(self,evidence):
        if self.input_mode not in ('native','evidence','native_with_evidence'): return
        if len({f.step for f in evidence.current})!=1:
            raise ValueError('current camera timestamps must match')
        if evidence.current[0].step<self.last_observed_step:
            raise ValueError('observation moved backwards; begin_episode before restoring a branch')
        if evidence.current[0].step>self.last_observed_step:
            self._observe_native({f.camera:f.rgb for f in evidence.current})
            self.last_observed_step=evidence.current[0].step

    def _process(self,add_generation_prompt=True):
        if self.input_mode=='native':
            return self.original_process(self.evidence.instruction,add_generation_prompt)
        from transformers.video_utils import VideoMetadata
        from simplememvla.data.messages import build_embodiment_prompt
        if self.input_mode in ('evidence','native_with_evidence'):
            messages,videos,metas,images=compatible_input(self.evidence,self.policy)
        else:
            content,videos,metas,images=visual_spec(self.evidence)
            content.append({'type':'text','text':build_embodiment_prompt(self.evidence.instruction,
                self.policy.robot_tag,20,self.vla.config.action_horizon,
                num_cameras=len(videos),num_current_cameras=len(images))})
            messages=[{'role':'user','content':content}]
            metas=[VideoMetadata(**m) for m in metas]
        text=self.processor.apply_chat_template(messages,tokenize=False,
                    add_generation_prompt=add_generation_prompt,enable_thinking=False)
        if not isinstance(text,str): text=text[0]
        enc=self.processor(text=[text],images=images or None,videos=videos,
            video_metadata=metas,do_sample_frames=False,return_tensors='pt')
        return {k:v.to('cuda:0') if isinstance(v,self.torch.Tensor) else v for k,v in enc.items()}

    def predict(self,evidence):
        self.evidence=evidence
        self.observe(evidence)
        self.torch.cuda.synchronize(); start=time.perf_counter()
        event0=self.torch.cuda.Event(enable_timing=True); event1=self.torch.cuda.Event(enable_timing=True)
        event0.record()
        with self.torch.inference_mode():
            actions,subtask=self.policy.predict(evidence.instruction,state=evidence.proprio)
        event1.record(); self.torch.cuda.synchronize()
        return np.asarray(actions),subtask,{'wall_seconds':time.perf_counter()-start,
            'gpu_seconds':event0.elapsed_time(event1)/1000.,
            'gpu_timing_definition':'CUDA event elapsed interval (includes host launch gaps)',
            'peak_gpu_mib':self.torch.cuda.max_memory_allocated()/2**20,
            'current_observation_step':evidence.current[0].step,
            'live_observations_seen':dict(self.policy._frames_seen),
            'supplemental_clip_ids':[c.clip_id for c in evidence.clips]}

    def encode(self,evidence,history=None):
        # Selector encoding is a fresh decision, never the previous rollout's
        # rolling buffer. Only its explicitly provided evidence is available.
        self.begin_episode(evidence,history=history)
        self.torch.cuda.synchronize(); start=time.perf_counter()
        event0=self.torch.cuda.Event(enable_timing=True); event1=self.torch.cuda.Event(enable_timing=True)
        event0.record()
        with self.torch.inference_mode():
            enc=self._process(); hidden,_=self.vla._backbone_forward(**enc)
            feature=hidden[:,-1].float().cpu().numpy()[0]
        event1.record(); self.torch.cuda.synchronize()
        return feature,{'gpu_seconds':event0.elapsed_time(event1)/1000.,'wall_seconds':time.perf_counter()-start}

    def seed(self,seed):
        self.torch.manual_seed(seed); self.torch.cuda.manual_seed_all(seed)

