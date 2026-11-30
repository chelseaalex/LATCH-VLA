"""Guide the current manipulandum before consulting the historical destination."""

import perception
from action_model import goal_vector
from opt_memory import ReconciledMemory


class PhaseMemory(ReconciledMemory):
    def decide(self,native,episode):
        if self.row['task'] in ['VideoPlaceButton','VideoPlaceOrder'] and native.lower().strip()=='pick up the cube':
            steps,frames=self.observed(episode);pool=perception.components(frames[steps[-1]],'cube')
            from pickup_selector import choose
            index,confidence=choose(self.row['task'],pool)
            if index is not None:
                self.active='current_rgb_cube'
                self.events.append(dict(event='rgb_manipulandum_bound_before_jev_destination',step=episode.steps,center=pool[index]['center'],confidence=confidence,official_truth_used=False))
                goal=goal_vector(pool[index],'cube',pool,width=float(episode.client.states[-1][-1]))
                return goal,native,'Current RGB manipulandum selector qualified on held-out TRAIN:guide pickup;historical JEV destination remains a separate later phase.'
            self.active=None
            return None,native,'Pickup RGB cube missing or ambiguous;retain original action model.'
        return super().decide(native,episode)

