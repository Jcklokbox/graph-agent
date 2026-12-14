"""When does the payment of an action end?

Use one more *physical* step for valuing a recorded transaction, not
one more visit to the same address. No information about where the
purchase occurred or whether collection is needed enters this rule.
"""
from itertools import combinations

from transfer.weave import Weave


class TwoBills(Weave):
    """Simple sum on the same scale. A pending bill earns no credit."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.outstanding=None

    def settle(self,key,a,pay,signs):
        if self.outstanding is not None:
            q,b,x,s=self.outstanding
            self.account(q).observe(s,b,(x+pay)/2,self.connected)
        self.outstanding=key,a,pay,signs
        # Observation recency advances at the actual tick. No access
        # to the second outcome until the next purchase is complete.
        self.last[key]=self.tick
        self.tick+=1

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing command")
        key,a,signs=self.pending
        self.pending=None
        pay=y[self.v]
        self.settle(key,a,pay,signs)
        if self.prefix is not None:
            self.prefix.append((key,a,pay))
            if self.tick==128:
                alphabet=tuple(self.pages)[:16]
                self.pairs=tuple(combinations(alphabet,2))
                self.tick,self.last,self.pages,self.outstanding=0,{},{},None
                for key,a,pay in self.prefix:
                    self.settle(key,a,pay,self.signs(key))
                self.prefix=None


class TwoImmediate(TwoBills):
    """No additional visit forecast."""
    forecast=False
