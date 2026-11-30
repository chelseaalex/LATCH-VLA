"""Keep the previous pad QA group fixed; change button decoding and identity."""

import hashlib
from event_views import windows, button_rgb, pad_questions, button_questions
from reader_views import make_images, write_video
from reader_questions import colors
from reader_data import atomic
from perception import components


def prepare(root,row,frames):
    from reader_data import read
    instruction=read(root/'data'/f'{row["id"]}.public.json')['instruction'];color=colors(instruction)[0]
    videos={};qs=[];meta=[];candidates=components(frames[-1],'pad')
    def add(view,positions,size,a,b,kind,candidate=None):
        path=root/'clips'/f'{row["id"]}_{view}.mp4';panel=kind=='baseline_button'
        if not path.exists():write_video(path,make_images(frames[a:b],positions[a:b],size,panel))
        videos[view]=str(path)
        if kind=='pad':questions=pad_questions(view,color)
        elif kind=='button':questions=button_questions(view)
        else:questions=[dict(id='button_presence',name='button_presence',view=view,task='choice',
            query='The right panel shows the push button marked by the cyan box. Does the robot press this push button down in the video?',
            options=['Yes, the robot pushes a button down.','No button press occurs.','The press is not visible enough to decide.']),
            dict(id='button_time',name='button_time',view=view,task='grounding',query='The right panel shows the push button marked by the cyan box. The robot pushes this button down with its hand.')]
        qs.extend(questions);meta.append(dict(view=view,kind=kind,candidate=candidate,crop_pixels=size,start=a,end=b,
            static_negative=False,full_history=a==0 and b==len(frames),center=positions[0],video_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for i,c in enumerate(candidates):
        positions=[c['center']]*len(frames)
        for j,(a,b) in enumerate(windows(len(frames))):add(f'pad{i}_crop32_bin{j}',positions,32,a,b,'pad',i)
    button=button_rgb(frames[0])
    if button:
        positions=[button['center']]*len(frames)
        for j,(a,b) in enumerate(windows(len(frames),stride=40,width=80)):add(f'button_crop48_bin{j}',positions,48,a,b,'button')
        add('button_panel',positions,48,0,len(frames),'baseline_button')
    result=dict(case=row['id'],row=row,questions=qs,videos=videos,views=meta,instruction=instruction,
        candidates=candidates,button=button,frames=len(frames),nominal_hz=20,
        inference_inputs='RGB/public instruction only; historical locations and current object IDs are distinct.')
    atomic(root/'inputs'/f'{row["id"]}.json',result);return result

