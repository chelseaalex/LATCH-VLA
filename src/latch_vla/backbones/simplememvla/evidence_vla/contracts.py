from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import numpy as np

KINDS = ('act', 'recall', 'wait', 'look_left', 'look_right', 'look_near', 'stop')

CONTROL_HZ = 20



@dataclass(frozen=True)
class Budget:
    env_steps: int
    gpu_seconds: float
    info_calls: int = 1

    def __post_init__(self):
        if not np.isfinite(self.gpu_seconds):
            raise ValueError('finite GPU budget required')

    @property
    def exhausted(self):
        return self.env_steps <= 0 or self.gpu_seconds <= 0

    def spend(self, env_steps=0, gpu_seconds=0., info_calls=0):
        if min(env_steps, gpu_seconds, info_calls) < 0:
            raise ValueError('cannot refund budget')
        return Budget(self.env_steps-env_steps, self.gpu_seconds-gpu_seconds,
                      self.info_calls-info_calls)



@dataclass(frozen=True)
class Frame:
    camera: str
    step: int
    rgb: np.ndarray

    def __post_init__(self):
        if self.camera not in ('front', 'wrist') or self.step < 0:
            raise ValueError('invalid camera or timestamp')
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[-1] != 3:
            raise ValueError('RGB must be HWC uint8')

    @property
    def time_s(self):
        return self.step / CONTROL_HZ



@dataclass(frozen=True)
class Clip:
    clip_id: str
    frames: tuple[Frame, ...]

    def __post_init__(self):
        if not self.frames:
            raise ValueError('empty clip')
        if len({f.camera for f in self.frames}) != 1:
            raise ValueError('a clip contains one camera')
        if any(b.step < a.step for a,b in zip(self.frames,self.frames[1:])):
            raise ValueError('clip timestamps must be ordered')



@dataclass(frozen=True)
class Evidence:
    instruction: str
    current: tuple[Frame, ...]
    clips: tuple[Clip, ...]
    proprio: np.ndarray
    budget: Budget

    @classmethod
    def from_observation(cls, observation, instruction, budget):
        return cls(instruction, tuple(observation['current']), (),
                   np.asarray(observation['proprio'], np.float32).copy(), budget)

    def with_observation(self, observation):
        return replace(self, current=tuple(observation['current']),
                       proprio=np.asarray(observation['proprio'], np.float32).copy())

    def with_clip(self, clip):
        if clip.clip_id in {c.clip_id for c in self.clips}:
            return self
        return replace(self, clips=self.clips + (clip,))

    def to_payload(self):
        return {k: getattr(self,k) for k in ('instruction','current','clips','proprio','budget')}

    def fingerprint(self):
        h=hashlib.sha256(self.instruction.encode())
        for f in (*self.current, *(f for c in self.clips for f in c.frames)):
            h.update(f.camera.encode()); h.update(str(f.step).encode()); h.update(f.rgb.tobytes())
        h.update(self.proprio.tobytes())
        return h.hexdigest()

