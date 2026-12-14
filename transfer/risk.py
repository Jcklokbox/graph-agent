"""Spending fewer random commands is useful only if later evidence survives."""
from collections import deque
from math import log,sqrt

from transfer.circuit import Reconciled
from transfer.lagbook import Account


class Greedy(Reconciled):
    """No deliberate errors on a non-tie. May starve the centered estimator."""
    bonus=1.


class Frugal(Reconciled):
    """A fixed 1/40 exploration cost instead of 1/8 on non-ties."""
    bonus=.95


class Margin(Reconciled):
    """The same random draw can be more expensive on a large quoted spread."""
    def command_mean(self,q):
        return q/(abs(q)+.5/sqrt(self.history))


def surprisal(p,value):
    p=min(.99,max(.01,p))
    return -value*log(p)-(1-value)*log(1-p)


class Alarm(Margin):
    """Watch promises made before acting, not retrospective quotes.

    A recent run of bills better explained by reversing one signed term
    can retire its estimate. It does NOT install the opposite sign.
    This is a screen, not calibrated changepoint inference. In particular
    it assumes binary payments, and correlated promises may interfere.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.arriving=deque([] for _ in range(self.horizon))
        self.waiting=deque()
        self.doubt=[0.]*self.horizon
        self.epoch=[0]*self.horizon
        self.limit=log(self.history*self.horizon)
        self.intercept=.5
        self.repairs=[]

    def step(self,x):
        action=super().step(x)
        bits=self.pending[0]
        for quote in self.links:
            amount=(2*action-1)*quote.quote(bits)
            d=quote.lag
            if amount:
                self.arriving[d].append((d,self.epoch[d],amount))
        return action

    def learn(self,y):
        super().learn(y)
        self.waiting.append((self.arriving.popleft(),y[self.v]))
        self.arriving.append([])
        if len(self.waiting)>=self.horizon:
            self.check(*self.waiting.popleft())

    def check(self,promises,value):
        estimate=self.intercept+sum(v for _,_,v in promises)
        self.intercept+=(value-estimate)/self.history
        changed=False
        for d,generation,c in promises:
            if generation!=self.epoch[d]:
                continue
            change=surprisal(estimate,value)-surprisal(estimate-2*c,value)
            self.doubt[d]=max(0.,self.doubt[d]+change)
            if self.doubt[d]>self.limit:
                self.doubt[d]=0.
                self.epoch[d]+=1
                self.payments[d]=Account(self.d,self.pairs)
                self.repairs.append((self.steps,d))
                changed=True
        if changed:
            self.read()
