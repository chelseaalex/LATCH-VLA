"""RoboMME simulator process: reset/step over stdin/stdout, observations only."""

import contextlib
import random
import sys
import traceback
import numpy as np
import torch
import settings
from evidence_vla.sim.client import read_packet, write_packet


def ready(env):
    phase=str(getattr(env,'current_task_name','unknown'));demo=bool(getattr(env,'current_task_demonstration',True))
    return not demo and phase=='pick up the correct cube for the first time'


def service_class():
    from robomme_sim.robomme_env import SimEnvService

    class Service(SimEnvService):
        def reset(self,payload):
            if payload['task']!='VideoRepick':return super().reset(payload)
            # The VideoRepick demonstration occasionally ends before the first
            # execution pick-up; the same world is reset again in that case.
            for attempt in range(3):
                result=super().reset(payload)
                if result.get('ok') and ready(self.env.env.unwrapped):return result
                print(f'VideoRepick reset retry {attempt+1} for episode {payload["episode"]}',file=sys.stderr,flush=True)
                self.close()
            return dict(ok=False,reason='demonstration did not reach first execution pick-up')
    return Service


def main():
    protocol=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        from simplememvla.sapien_runtime import prepare_sapien_runtime
        prepare_sapien_runtime()
        Service=service_class();service=None
        while True:
            try:command,payload=read_packet(sys.stdin.buffer,timeout=3600)
            except EOFError:break
            try:
                if command=='reset':
                    if service is not None:service.close()
                    seed=int(payload['reset_seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                    service=Service(dataset_split=payload['dataset_split'],max_steps=payload['max_steps'],reset_retries=0)
                    result=service.reset(payload);assert result['ok'],result
                elif command=='step':result=service.step(dict(action_chunk=payload))
                elif command=='close':
                    if service is not None:service.close()
                    write_packet(protocol,dict(result=None));return
                else:raise ValueError(command)
                write_packet(protocol,dict(result=result))
            except Exception:
                error=traceback.format_exc();print(error,file=sys.stderr);write_packet(protocol,dict(error=error))
        if service is not None:service.close()


if __name__=='__main__':main()
