"""Prepare candidate videos without using any target label or event answer."""

import os
import numpy as np
from PIL import Image, ImageDraw

def write_video(path,frames):
    import av
    pending=path.with_name(path.stem+'.'+str(os.getpid())+'.pending.mp4')
    with av.open(str(pending),'w') as out:
        s=out.add_stream('libx264rgb',rate=20);s.width=frames[0].shape[1];s.height=frames[0].shape[0];s.pix_fmt='rgb24'
        s.options={'crf':'0','preset':'fast','threads':'2'}
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f,format='rgb24')):out.mux(p)
        for p in s.encode():out.mux(p)
    pending.replace(path)


def make_images(frames,positions,size,panel=False):
    images=[]
    for f,pos in zip(frames,positions):
        im=Image.fromarray(f)
        if pos is None:crop=Image.new('RGB',(128,128),'#303030')
        else:
            x,y=map(float,pos); box=(round(x-size/2),round(y-size/2),round(x+size/2),round(y+size/2))
            crop=im.crop(box).resize((128,128))
            if panel:ImageDraw.Draw(im).rectangle(box,outline='#00ffff',width=2)
        if panel:
            out=Image.new('RGB',(512,256));out.paste(im,(0,0));out.paste(crop.resize((256,256)),(256,0));images.append(np.asarray(out))
        else: images.append(np.asarray(crop))
    return images

