"""Track competing interpretations of an *active* delayed price.

Alternatives use only former winners' signal names in the same role.
The ordinary long search still decides when the role is present, its
magnitude, the memory date, context and delay. Its physical planning
and all local records stay intact. No outside event or phase input.
"""
from collections import deque
from dataclasses import replace
from math import exp

from transfer.retarget import Retarget


class Ballot:
    """Share a little support with alternatives and pay only on settlement."""
    def __init__(self):
        self.weights={}

    def admit(self,columns,hazard):
        keys=[(c,s) for c in sorted(columns) for s in (-1,1)]
        mass=sum(self.weights.get(key,0.) for key in keys)
        if not mass:
            self.weights=dict.fromkeys(keys,1/len(keys))
            return
        self.weights={k:(1-hazard)*(self.weights.get(k,0.)/mass)+hazard/len(keys) for k in keys}

    def settle(self,contract,bill):
        # A removed option cannot re-enter through a past bill.
        values={k:w*exp(4*(bill-.5)*contract.get(k,0.)) for k,w in self.weights.items()}
        total=sum(values.values())
        self.weights={k:v/total for k,v in values.items()}

    def recommendation(self,old):
        (col,sign),weight=max(self.weights.items(),key=lambda pair:pair[1])
        # A round-off tie after losing an option must not reverse a price.
        return replace(old,column=col,price=sign*abs(old.price)) if weight>.5+1.e-12 else old


class Debate(Retarget):
    """Current role only. No new vote for an absent payment."""
    centered=False
    randomized=True
    move=True

    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.votes={}
        self.due=deque([] for _ in range(self.horizon))

    def role(self,q):
        return q.lag,q.column//self.d,q.gate,q.polarity

    def rivals(self):
        return self.ports() if self.move else ()

    def prepare(self):
        retained={}
        for q in self.links:
            if not q.lag:
                continue
            key=self.role(q)
            ballot=self.votes.get(key) or Ballot()
            ports=self.rivals()
            base=q.column-q.column%self.d
            ballot.admit({q.column,*(base+i for i in ports)},1/self.window)
            retained[key]=ballot
        self.votes=retained

    def contract(self,q,address):
        if q.lag:
            alt=self.votes[self.role(q)].recommendation(q)
            if q.quote(address)*alt.quote(address)<0:
                return alt
        return q

    def paid_terms(self,address):
        return (*(self.contract(q,address) for q in self.links),*self.loans)

    def deferred(self,address):
        total=super().deferred(address)
        for q in self.links:
            if q.lag:
                other=self.contract(q,address)
                if other is not q:
                    total+=other.quote(address)-q.quote(address)
        return total

    def step(self,x):
        self.prepare()
        action=super().step(x)
        _,signed,address,mean=self.pending
        innovation=signed-mean if self.randomized else signed
        for q in self.links:
            if not q.lag or not q.quote(address):
                continue
            item=self.votes[self.role(q)]
            size=min(.5,abs(q.price))
            values={(c,s):innovation*s*size*address[c] for c,s in item.weights}
            self.due[q.lag].append((item,values))
        return action

    def learn(self,y):
        base=self.book.ordinary.rate(0) if self.centered else .5
        super().learn(y)
        for ballot,values in self.due.popleft():
            ballot.settle(values,y[self.v]+(.5-base))
        self.due.append([])


class Nominal(Debate):
    """Treat an ordinary chosen command like a randomized surprise."""
    randomized=False


class Opinion(Debate):
    """It might have changed value but never change address."""
    move=False


class Centered(Nominal):
    """Use the running ordinary price of a bill, not a propensity correction."""
    centered=True


class CenteredDebate(Debate):
    centered=True
