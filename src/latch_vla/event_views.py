"""Public RGB-only event views. No labels, simulator state, or event times."""

import numpy as np
import cv2


def button_rgb(frame):
    a=frame.astype(float)
    mask=((np.ptp(a,axis=-1)<27)&(a.mean(-1)>125)&(a.mean(-1)<250)).astype('uint8')
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    choices=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        if 14<=w<=38 and 12<=h<=32 and 200<=area<=850 and y>=30:
            choices.append(dict(center=centers[i].tolist(),bbox=[x,y,x+w,y+h],area=area))
    return max(choices,key=lambda x:x['area']) if choices else None



def windows(length, stride=60, width=100):
    # Include both boundaries. Early time bins can never be truncated by a
    # later occupancy proposal, and every frame belongs to at least one bin.
    if length<=width:return [(0,length)]
    starts=list(range(0,length-width+1,stride))
    if starts[-1]!=length-width:starts.append(length-width)
    return [(a,a+width) for a in starts]



def pad_questions(view,color):
    context='This video is cropped around ONE purple circular pad at its center. '
    return [dict(id=view+'_release',name='release',view=view,task='choice',query=context+
        f'Does the robot release the {color} cube ONTO this central pad during this clip?',
        options=[f'Yes, the {color} cube is put down and released on this pad.',
                 f'No, no {color} cube is released onto this pad.',
                 'The event is not visible enough to decide.']),
        dict(id=view+'_transition',name='transition',view=view,task='choice',query=context+
        f'Which change happens to the {color} cube at THIS pad during the clip? '
        'Only count a new placement here. A cube already resting here at the start is not a new placement.',
        options=[f'The hand brings the {color} cube to this pad, lets go, and moves away leaving the cube here.',
                 'No new placement occurs here: the hand only passes above, works on another pad, or the cube is already here.',
                 'The contact and release are hidden, so the change cannot be verified.']),
        dict(id=view+'_rest',name='rest',view=view,task='choice',query=context+
        f'After the hand has moved away in this clip, is a {color} cube visibly resting directly ON the central pad?',
        options=[f'Yes, a {color} cube remains on this pad after the hand moves away.',
                 'No, the pad is empty, the cube is elsewhere, or the hand is still holding it.',
                 'The pad or cube is hidden and cannot be checked.']),
        dict(id=view+'_time',name='time',view=view,task='grounding',query=context+
             f'The robot releases the {color} cube onto the central pad and withdraws its hand.')]



def button_questions(view):
    context='The gray push button is at the CENTER of this cropped video. '
    return [dict(id=view+'_press',name='press',view=view,task='choice',query=context+
        'Does a robot fingertip actually push this button down during this clip?',
        options=['Yes, the fingertip contacts the button cap and pushes it down.',
                 'No, the robot does not press the central button in this clip.',
                 'The contact or downward movement is hidden and cannot be verified.']),
        dict(id=view+'_contrast',name='contrast',view=view,task='choice',query=context+
        'Which event occurs at this button? Do not count nearby cube manipulation or a hand merely passing over it.',
        options=['The robot fingertip touches the central button cap and depresses it.',
                 'There is no visible press of this button; movement is nearby, above it, or absent.',
                 'The button is too occluded to determine whether it is pressed.']),
        dict(id=view+'_time',name='time',view=view,task='grounding',query=context+
             'The robot fingertip contacts and pushes down the gray button cap.')]

