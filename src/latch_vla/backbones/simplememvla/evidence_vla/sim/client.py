from __future__ import annotations
import os
import pickle
import select
import struct
import time


def read_packet(stream, timeout=180):
    def exact(n):
        chunks=[]; remaining=n; deadline=time.monotonic()+timeout
        while remaining:
            if not select.select([stream],[],[],max(0,deadline-time.monotonic()))[0]:
                raise TimeoutError('simulation RPC timed out')
            part=os.read(stream.fileno(),remaining)
            if not part: raise EOFError('simulation worker exited; see stderr log')
            chunks.append(part); remaining-=len(part)
        return b''.join(chunks)
    size=struct.unpack('!Q',exact(8))[0]
    if size > 512*1024*1024: raise ValueError('oversized local RPC packet')
    return pickle.loads(exact(size))



def write_packet(stream,value):
    data=pickle.dumps(value,protocol=4)
    stream.write(struct.pack('!Q',len(data))+data); stream.flush()

