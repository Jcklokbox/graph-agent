"""Retain questions, fit different answers when their gates coincide.

Evaluate the current nominee and one prior two-term address using
recent chosen command histories. Keep at most one such menu across
ordinary price updates. No memory of old sample payoffs outside the
regular window. The ordinary innovation-based screen still generates
all new addresses. Re-estimation on chosen exposures assumes no omitted
contributors correlated with them; it is not an identification proof.
"""
from dataclasses import dataclass
from math import log

from transfer.lagbook import Link
from transfer.prospect import Pocket
from transfer.station import Station


@dataclass(frozen=True)
class Term(Link):
    partner:int
    sign:int
    together:float

    def quote(self,x):
        if self.polarity and x[self.gate]!=self.polarity:
            return 0.
        price=self.together if self.sign and x[self.partner]==self.sign else self.price
        return price*x[self.column]


def describe(rows,horizon):
    import numpy as np
    offset=horizon-1
    n=len(rows)-2*offset
    addresses,u,_,cash=zip(*rows)
    x=np.frombuffer(b"".join(addresses[:n]),np.uint8).reshape(n,-1).astype(float)-1
    act=np.sign(u[:n])
    if not np.all(act):
        raise ValueError("Command sign required")
    return x,act,np.asarray(cash[offset:n],float)


def exposure(x,act,n,links):
    """Align each command with a paid receipt and gates *when issued*."""
    import numpy as np
    columns=[]
    for q in links:
        v=x[:,q.column]*act
        if q.polarity:
            v*=x[:,q.gate]==q.polarity
        columns.append(v[len(x)-n-q.lag:len(x)-q.lag])
    joint=(len(links)==2 and all(q.polarity for q in links)
           and links[0].gate!=links[1].gate)
    if joint:
        for j,other in enumerate(reversed(links)):
            on=x[:,other.gate]==other.polarity
            lag=links[j].lag
            columns.append(columns[j]*on[len(x)-n-lag:len(x)-lag])
    return np.stack(columns,axis=1)


def least(a,y):
    """Ridge with free constant, unit price penalty and a per-column fee."""
    import numpy as np
    x=a-a.mean(axis=0)
    rhs=x.T@(y-y.mean())
    prices=np.linalg.solve(x.T@x+np.eye(x.shape[1]),rhs)
    value=2*float(prices@rhs)-.5*log(max(2,len(y)))*len(prices)
    return value,prices


def propose(data,links,separate):
    x,a,y=data
    n=len(links)
    if not n:
        return 0.,()
    f=exposure(x,a,len(y),links)
    top,prices=least(f[:,:n],y)
    if separate and f.shape[1]>n:
        trial,split=least(f,y)
        if trial>top:
            top,prices=trial,split
    terms=[]
    for j,q in enumerate(links):
        other=links[n-1-j]
        priced=float(prices[j])
        both=priced+float(prices[n+j]) if len(prices)>n else priced
        terms.append(Term(q.strength,priced,q.lag,q.column,q.gate,q.polarity,
                          other.gate,other.polarity,both))
    return top,tuple(terms)


class Menu(Station):
    keep=True
    separate=True

    def __init__(self,*args):
        super().__init__(*args)
        self.previous=()

    def fit(self):
        current=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return current
        data=describe(self.rows,self.horizon)
        best,chosen=propose(data,current,self.separate)
        if self.keep and self.previous:
            old,alternative=propose(data,self.previous,self.separate)
            if old>max(0,best):
                best,chosen=old,alternative
        self.previous=chosen if len(chosen)==2 and best>0 else ()
        return chosen


class Fresh(Menu):
    keep=False


class Linear(Menu):
    separate=False


class Joint(Pocket):
    bank=Menu


class JointFresh(Pocket):
    bank=Fresh


class JointLinear(Pocket):
    bank=Linear
