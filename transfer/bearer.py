"""If the price arrives elsewhere, can a local instruction travel too?"""
from math import sqrt
from random import Random

from graph_agent.revisit import _ties
from transfer.current import Current,Extension,Paired


class Accounts(Extension):
    """Only export the comparison that actually prices this departure."""
    def donors(self,key):
        for loc in self.prices:
            if loc!=key:
                page=self.pages[loc]
                yield Paired(self.k,page.ledger[page.origin].trial)


class Bearer(Current):
    guide_type=Accounts


class Carrier(Bearer):
    """No Context, site graph, motion inference or path planning.

    Keep the same order, price alignment, two-visit quote and loan,
    but the fallback is just a tab of command → next two bills.
    Restrict it neither to arrivals nor to any supplied event.
    """
    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.pending=None
        self.index=value_index
        self.rng=Random(seed)
        self.setup(n_inputs,n_actions,value_index,seed)

    def local(self,x):
        if self.pending is not None:
            raise RuntimeError("Already purchased")
        g=self.guide
        key=(*x[:self.index],*x[self.index+1:])
        q=g.prices.get(key)
        if q is None:
            options=list(range(g.k))
        else:
            prices,ages,_=q.tab()
            options=_ties([v+.04*sqrt(t) for v,t in zip(prices,ages,strict=True)])
        command=options[0] if len(options)==1 else self.rng.choice(options)
        self.pending=key,command,None
        return command

    def motion(self,key):
        return None,True

    def settle(self,y):
        self.pending=None
