"""Compare competing quotes against their joint arrival, not in isolation.

Retain the randomized screen, delays, selected signs, and decision rule
of Postal. Fit amplitudes on actual chosen actions, not counterfactual
rewards. This can remove noise from a second contributor to a bill.
It is NOT robust to omitted sources, passive confounds, misselection
or nonstationarity. A constant fit is absorbed by centering the data;
only differences between the two actions enter the policy.
"""
from dataclasses import replace

from transfer.postal import Postal,Projection
from transfer.station import Station,Fixed


def exposures(rows,horizon,links):
    """Return overlapping observed settlements and their signed exposures."""
    import numpy as np
    h=horizon-1
    n=len(rows)-2*h
    encoded,u,_,cash=zip(*rows)
    x=np.frombuffer(b"".join(encoded[:n]),np.uint8).reshape(n,-1).astype(float)-1
    u=np.asarray(u[:n])
    if not np.all((np.abs(u)>0)&(np.abs(u)<2)):
        raise ValueError("Both commands need support")
    # Both commands retain positive probability, hence the innovation
    # has the sign of the chosen command. Do not guess an unchosen bill.
    action=np.sign(u)
    columns=[]
    for link in links:
        charge=action*x[:,link.column]
        if link.polarity:
            charge*=x[:,link.gate]==link.polarity
        columns.append(charge[h-link.lag:n-link.lag])
    return np.stack(columns,axis=1),np.asarray(cash[h:n],dtype=float)


def fit(exposure,cash,mode):
    import numpy as np
    a=exposure-exposure.mean(axis=0)
    b=cash-cash.mean()
    cost=a.T@a+np.eye(a.shape[1])
    rhs=a.T@b
    if mode=="separate":
        return rhs/cost.diagonal()
    return np.linalg.solve(cost,rhs)


class Aligned(Station):
    mode="joint"

    def fit(self):
        links=super().fit()
        if not links or len(self.rows)<=3*(self.horizon-1):
            return links
        x,y=exposures(self.rows,self.horizon,links)
        values=fit(x,y,self.mode)
        return tuple(replace(link,price=float(price)) for price,link in zip(values,links,strict=True))


class Separate(Aligned):
    mode="separate"


class Clerk(Postal):
    bank=Aligned

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.ledger=self.bank(self.d,self.window,self.horizon)


class Pocket(Projection,Clerk):
    """No substitute credits, archives of nominees, local quotes or notices."""


class Alone(Clerk):
    bank=Separate


class Counter(Clerk):
    planning=False


class Timer(Clerk):
    memory=Fixed
