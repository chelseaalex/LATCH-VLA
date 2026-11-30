"""Bind a visually verified grasp through its stable landing footprint.

VideoRepick demonstrates grasp/lift/put-back of one cube before passive swaps.
Return-to-footprint is a task-specific assumption, not a general pick/place rule.
No unique landing match means no change to native JEV answers.
"""

import numpy as np


def native_answers(inputs,records):
    answers=[]
    for v in inputs['views']:
        if v.get('arm')!='baseline' and not ('arm' not in v and v.get('pipeline')=='joint'):continue
        q=next(q for q in inputs['questions'] if q['view']==v['view'] and q['name']=='legacy')
        rr=next(r for r in records[v['view']]['records'] if r['id']==q['id'])
        z=np.asarray(rr['orders']);p=z.mean(0);ix=int(p.argmax());yes=q.get('yes_index',0)
        answers.append(dict(index=v['index'],current_center=v['current_center'],
            raw_answer=None if ix==q.get('unknown_index') else ix==yes,
            rank_score=float(p[yes]),raw_option_agree=bool(z[0].argmax()==z[1].argmax())))
    return answers



def landing_position(candidate,end):
    positions=candidate.get('positions',[])
    points=[p for p in positions[max(0,end-12):end] if p is not None]
    if len(points)<4:return None
    points=np.asarray(points);center=np.median(points,axis=0)
    if np.quantile(np.linalg.norm(points-center,axis=1),.9)>4.:return None
    return center



class ContactReaderV2:
    def __init__(self,selection):self.selection=selection

    def __call__(self,task,inputs=None,records=None,features=None,previous_output=None):
        if task!='VideoRepick':return previous_output
        answers=native_answers(inputs,records);byindex={v['index']:v for v in answers};s=self.selection
        ranked=sorted([c for c in features['candidates'] if c['anchor'] is not None],key=lambda c:c['hand_lift_peak'],reverse=True)
        binding=None
        if ranked:
            lift=ranked[0];margin=lift['hand_lift_peak']-(ranked[1]['hand_lift_peak'] if len(ranked)>1 else 0.)
            if (lift['hand_lift_peak']>=s['minimum_lift_pixels'] and margin>=s['minimum_lift_margin_pixels']
                and lift.get('hand_lift_run',0)>=s['minimum_lift_run_frames']):
                matches=[]
                for c in features['candidates']:
                    p=landing_position(c,features['phase']['cut'])
                    if p is not None:matches.append((float(np.linalg.norm(p-lift['anchor'])),c['index'],p.tolist()))
                matches.sort()
                if (matches and matches[0][0]<=s['maximum_landing_distance_pixels']
                    and (len(matches)<2 or matches[1][0]-matches[0][0]>=s['minimum_landing_margin_pixels'])):
                    distance,index,position=matches[0];owner=byindex.get(index)
                    if owner is not None and owner['raw_answer'] is True:
                        binding=dict(index=index,lift_track_index=lift['index'],rebound=index!=lift['index'],
                            lift_pixels=lift['hand_lift_peak'],motion_margin_pixels=margin,consecutive_lift_frames=lift['hand_lift_run'],
                            hand_contact_fraction=lift['hand_contact_fraction'],initial_footprint=lift['anchor'],
                            landing_position=position,landing_distance_pixels=distance)
        for a in answers:
            a['answer']=a['index']==binding['index'] if binding else a['raw_answer']
        pool=[a for a in answers if a['answer'] is True]
        target=max(pool,key=lambda a:a['rank_score']) if pool else None
        result=dict(previous_output) if previous_output is not None else {}
        result.update(event_answers=answers,verified_lift_binding=binding,
            ranked_candidate=target['index'] if target else None,current_center=target['current_center'] if target else None,
            positive_evidence=target is not None,unchanged_native_answers_if_unverified=binding is None,
            task_execution_tested=False,head_used=False)
        return result

