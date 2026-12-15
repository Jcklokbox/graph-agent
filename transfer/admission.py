"""Let the same recent evidence support model choice as well as action.

No input roles. The candidate set is expanded only by fully identified
nonconstant affine predictions. All nominees count in the search charge.
"""
from transfer.joint import describe
from transfer.nearmap import NearMap
from transfer.overlay import consider
from transfer.pruning import PLAN as BEFORE
from transfer.reassign import Search
from transfer.visible import preview


PLAN=dict(BEFORE,namespace="opportunity:open:admission-1")


def nominated(model):
    if model is None or len(model.basis)!=model.d+2:
        return ()
    affected=0
    for i in range(model.d+1):  # exclude the intercept
        r,v=model.reduce(1<<i)
        if r:
            raise ValueError("Wrong rank")
        affected|=v
    affected&=~model.failed
    return tuple(j for j in range(model.d) if (affected>>j)&1)


class AdmitSearch(Search):
    recent=None

    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        ports=set(preview(self.mapping,action=True))|set(nominated(self.recent))
        return consider(describe(self.rows,self.horizon),pair,self.width,True,ports)


class Admit(NearMap):
    bank=AdmitSearch

    def learn(self,y):
        # Both maps predate this settlement, like the ordinary shortlist.
        self.ledger.recent=self.short
        super().learn(y)
