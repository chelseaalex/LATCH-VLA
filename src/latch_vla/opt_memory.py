"""Resolve a color contradiction only with one visible remaining evidenced target."""

import re
from action_memory import ActionMemory
from stage_probe import pickup_phase


def reconcile_text(native,episode,pick,plan):
    phase=pickup_phase(native)
    if phase is None or pick.pending_release or pick.native_handoff:return native,None
    released={e['id'] for e in pick.events if e.get('event')=='release_confirmed'}
    # Provisional retirement alone does not prove completion.
    finished=set(pick.completed)&released
    remaining=[i for i in pick.positives if i not in finished]
    if len(remaining)!=1 or phase[0]!=len(finished)+1:return native,None
    ident=remaining[0]
    if pick.active not in [None,ident] or ident not in pick.tracker.visible:return native,None
    component=pick.tracker.components[pick.tracker.visible[ident]]
    color=pick.components[ident]['color']
    if component.get('color')!=color or phase[1]==color:return native,None
    answers={a['index']:a for a in plan['result']['answers']};answer=answers.get(ident,{})
    if not answer.get('answer') or not answer.get('agree') or answer.get('score',0)<.75:return native,None
    corrected=re.sub(r'\b(red|green|blue)\b',color,native,flags=re.IGNORECASE)
    return corrected,dict(event='unique_remaining_evidence_reconciles_native_color',step=episode.steps,
        native=native,corrected=corrected,id=ident,observed_released_ids=sorted(finished),
        jev_score=answer['score'],identity_visible=True,official_object_truth_used=False)



class ReconciledMemory(ActionMemory):
    def decide(self,native,episode):
        text=native;event=None
        if self.row['task']=='PickHighlight' and self.pick is not None:
            self.pick.advance(episode)
            text,event=reconcile_text(native,episode,self.pick,self.plan)
            if event:self.pick.events.append(event)
        goal,conditioned,reason=super().decide(text,episode)
        if event:reason='Unique remaining JEV target,observed prior release,and visible identity reconcile native color. '+reason
        return goal,conditioned,reason

