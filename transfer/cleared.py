"""When can the regular delayed account displace a recurring local one?

Each observer learns on its own experience, including when its advice
was not used. No timeout, external cue, supplied boundary or reset.
"""
from transfer.retarget import Retarget
from transfer.settlements import Settlements


class Cleared(Retarget):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.dates=Settlements(self.horizon)

    def paid_terms(self,address):
        return (*self.links,*self.loans)

    def prefer_long(self):
        return self.dates.earned()

    def step(self,x):
        action=super().step(x)
        _,signed,address,mean=self.pending
        self.dates.issue(self.paid_terms(address),address,signed,mean)
        return action

    def learn(self,y):
        super().learn(y)
        self.dates.settle(y[self.v])

class Persuaded(Cleared):
    """Change price direction but keep the local certainty on a non-tie."""
    def confidence(self,prior_active,scale):
        return .96 if prior_active else scale


class Uncertain(Cleared):
    """Keep the local direction and change only the confidence."""
    def prefer_long(self):
        return False

    def confidence(self,prior_active,scale):
        return self.bonus if prior_active and self.dates.earned() else scale
