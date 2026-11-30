"""Observable-state-only information actions and actual-outcome supervision."""

from dataclasses import replace
import hashlib
import numpy as np
from .contracts import Budget, Clip, Evidence, Frame

ARMS = ('act', 'recall', 'look_left', 'look_right', 'inspect_left', 'inspect_right')

PHYSICAL = ARMS[2:]

FAILURE_COST = .25

READ_COST = .02

STEP_COST = .1 / 1300



def frames_from_reset(reset):
    frames = [Frame(camera, i, np.asarray(rgb, dtype=np.uint8))
              for i, pair in enumerate(reset['frames']) for camera, rgb in pair.items()]
    if not frames or len(reset['states']) != len(reset['frames']):
        raise ValueError('unaligned official observation history')
    now = len(reset['frames']) - 1
    observation = {'current': tuple(f for f in frames if f.step == now),
                   'proprio': np.asarray(reset['states'][-1], np.float32)}
    return frames, observation



def reset_identity(reset):
    h = hashlib.sha256(reset['instruction'].encode())
    for pair, state in zip(reset['frames'], reset['states']):
        for camera in ('front', 'wrist'):
            h.update(np.asarray(pair[camera]).tobytes())
        h.update(np.asarray(state, np.float32).tobytes())
    return h.hexdigest()



def view_actions(proprio, kind):
    """90 real controls, including return; no camera teleport or object poses."""
    q = np.asarray(proprio, np.float32)
    if q.shape != (8,) or not np.isfinite(q).all():
        raise ValueError('finite 8D proprio required')
    if kind not in ('look_left', 'look_right'):
        raise ValueError(kind)
    if q[7] < .03:
        raise ValueError('fixed observation sweep requires open empty gripper')
    target = q[:7].copy()
    target[0] += .40 if kind == 'look_left' else -.40
    target[1] += .12
    # Panda physical joint limits; reject instead of silently clipping a sweep.
    lower = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
    upper = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
    if (target < lower).any() or (target > upper).any():
        raise ValueError('observation sweep violates joint limits')
    return np.asarray([np.r_[a + (b-a)*t, 1.]
                       for a, b, n in ((q[:7], target, 30), (target, target, 10),
                                       (target, q[:7], 30), (q[:7], q[:7], 20))
                       for t in np.linspace(1/n, 1, n)], np.float32)



def inspection_instruction(kind):
    if kind not in ('inspect_left', 'inspect_right'):
        raise ValueError(kind)
    side = 'leftmost' if kind == 'inspect_left' else 'rightmost'
    return (f'Lift the {side} grey bin cover visible in the front camera just enough '
            'to see the object underneath. Hold the cover steady for observation.')



class Episode:
    """Official scoring, native-layout executor, live observations at every step."""
    def __init__(self, client, executor, reset, max_steps=1300):
        self.client, self.executor = client, executor
        self.archive, observation = frames_from_reset(reset)
        self.evidence = Evidence.from_observation(observation, reset['instruction'], Budget(max_steps, 1800., 2))
        self.history = list(observation['current'])
        self.steps = 0
        self.gpu_seconds = 0.
        self.status = 'ongoing'
        self.done = False
        self.actions = []
        self.trace = []
        self.observed = []

    def begin(self):
        self.executor.begin_episode(self.evidence, history=self.history)

    def advance(self, actions, observe=True):
        actions = np.asarray(actions, np.float32)[:self.evidence.budget.env_steps]
        if not len(actions) or self.done:
            return
        out = self.client.call('step', actions)
        if out.get('error_message') or out.get('status') == 'error':
            raise RuntimeError(out.get('error_message') or 'official environment error')
        if len(out['frames']) != len(out['states']) or len(out['frames']) != out['consumed']:
            raise ValueError('joint-angle steps must return one frame pair per consumed action')
        for pair, state in zip(out['frames'], out['states']):
            step = self.evidence.current[0].step+1
            current = tuple(Frame(cam, step, np.asarray(pair[cam], np.uint8)) for cam in ('front', 'wrist'))
            self.evidence = self.evidence.with_observation({'current': current, 'proprio': state})
            self.evidence = replace(self.evidence, budget=self.evidence.budget.spend(env_steps=1))
            self.steps += 1
            self.observed.extend(current)
            if observe:
                self.history.extend(current)
                self.executor.observe(self.evidence)
        self.actions.extend(actions[:out['consumed']].tolist())
        self.status = out['status']
        self.done = out['done'] or self.evidence.budget.exhausted

    def predict(self):
        actions, subtask, timing = self.executor.predict(self.evidence)
        self.gpu_seconds += timing['gpu_seconds']
        self.evidence = replace(self.evidence, budget=self.evidence.budget.spend(gpu_seconds=timing['gpu_seconds']))
        self.trace.append({'step': self.steps, 'subtask': subtask, **timing})
        if self.evidence.budget.exhausted:
            raise RuntimeError('inference budget exhausted: censored, not a failure label')
        return actions

    def acquire(self, kind, replay=None, retain=True):
        start = self.steps
        observation_start = len(self.observed)
        old_instruction = self.evidence.instruction
        self.begin()
        if kind == 'recall':
            by_key = {(f.camera, f.step): f for f in (*self.archive, *self.history)}
            self.history = sorted(by_key.values(), key=lambda f: (f.step, f.camera))
        elif kind in PHYSICAL:
            if replay is not None:
                # The exact same physical actions, without intermediate images.
                for i in range(0, len(replay), 10):
                    self.advance(replay[i:i+10], observe=retain)
                    if self.done:
                        break
            elif kind.startswith('look'):
                actions = view_actions(self.evidence.proprio, kind)
                for i in range(0, len(actions), 10):
                    self.advance(actions[i:i+10])
                    if self.done:
                        break
            else:
                self.evidence = replace(self.evidence, instruction=inspection_instruction(kind))
                self.begin()
                # Lift by the frozen VLA using observed images; no oracle planner.
                while self.steps-start < 160 and not self.done:
                    self.advance(self.predict()[:min(16, 160-(self.steps-start))])
            if not retain:
                # Final camera view/proprio are identical in the matched control.
                self.history.extend(self.evidence.current)
            else:
                # The native model retains only the current wrist image.
                # Explicit acquired wrist recordings must survive returning to
                # the original pose, or LOOK would discard its useful evidence.
                wrist = [f for f in self.observed[observation_start:] if f.camera == 'wrist']
                if wrist:
                    indices = np.unique(np.linspace(0, len(wrist)-1, min(8, len(wrist))).astype(int))
                    self.evidence = self.evidence.with_clip(Clip(
                        f'acquired-{kind}-{self.steps}', tuple(wrist[i] for i in indices)))
        elif kind != 'act':
            raise ValueError(kind)
        self.evidence = replace(self.evidence, instruction=old_instruction)
        self.begin()
        return self.steps-start

    def finish(self):
        self.begin()
        while not self.done and self.evidence.budget.env_steps > 0:
            self.advance(self.predict()[:16])
            if len(self.trace) % 10 == 0:
                print({'steps': self.steps, 'status': self.status}, flush=True)
        if self.status == 'ongoing':
            self.status = 'timeout'
        if self.status not in ('success', 'fail', 'timeout'):
            raise RuntimeError('nonterminal official result: '+self.status)
        return {'success': self.status == 'success', 'failure': self.status == 'fail',
                'status': self.status, 'steps': self.steps, 'gpu_seconds': self.gpu_seconds,
                'trace': self.trace}

