"""Resolve split lift tracks through the first verified departure and landing."""

import numpy as np
from contact_reader_v2 import ContactReaderV2, landing_position


class ContactReaderV3(ContactReaderV2):
    def __call__(self,task,inputs=None,records=None,features=None,previous_output=None):
        out=super().__call__(task,inputs,records,features,previous_output)
        if task!='VideoRepick':return out
        out['fragment_onset_binding']=False
        # The first verified departure identifies the object's original
        # footprint. Later fragments can have a larger apparent displacement
        # after an identity switch, so onset takes priority when unambiguous.
        s=self.selection
        candidates=sorted([c for c in features['candidates'] if c['anchor'] is not None
            and c.get('hand_lift_first') is not None and c['hand_lift_peak']>=s['minimum_lift_pixels']
            and c['hand_lift_run']>=s['minimum_lift_run_frames']],key=lambda c:c['hand_lift_first'])
        if len(candidates)<2:return out
        first=candidates[0];lead=candidates[1]['hand_lift_first']-first['hand_lift_first']
        if lead<s['minimum_fragment_onset_lead_frames']:return out
        matches=[]
        for c in features['candidates']:
            p=landing_position(c,features['phase']['cut'])
            if p is not None:matches.append((float(np.linalg.norm(p-first['anchor'])),c['index'],p.tolist()))
        matches.sort()
        if not matches or matches[0][0]>s['maximum_landing_distance_pixels']:return out
        if len(matches)>1 and matches[1][0]-matches[0][0]<s['minimum_landing_margin_pixels']:return out
        distance,index,position=matches[0];owner=next((a for a in out['event_answers'] if a['index']==index),None)
        if owner is None or owner['raw_answer'] is not True:return out
        for a in out['event_answers']:a['answer']=a['index']==index
        out.update(ranked_candidate=index,current_center=owner['current_center'],positive_evidence=True,
            unchanged_native_answers_if_unverified=False,fragment_onset_binding=True,
            verified_lift_binding=dict(index=index,lift_track_index=first['index'],rebound=index!=first['index'],
                lift_pixels=first['hand_lift_peak'],consecutive_lift_frames=first['hand_lift_run'],
                hand_contact_fraction=first['hand_contact_fraction'],initial_footprint=first['anchor'],
                landing_position=position,landing_distance_pixels=distance,
                first_verified_departure_frame=first['hand_lift_first'],onset_lead_frames=lead,
                method='Earliest verified lift fragment anchors the event; later fragments cannot replace its initial footprint.'))
        return out

