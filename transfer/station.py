"""Price present and remembered signals against later one-number payments.

Every stored decision carries the exploration innovation u = command
minus its conditional mean, and its conditional variance w. At a fixed
past and display, E[u] = 0 and E[u * command] = w. With conditional
randomization, a signal-price score cannot be recovered by simply
correlating a passive sensor and its average payout. Nor does a large
score identify a physical mechanism: the command can change later
readings, decisions and prices.
"""
from collections import deque
from dataclasses import dataclass
from math import log


@dataclass(frozen=True)
class Link:
    strength:float
    price:float
    lag:int
    column:int
    gate:int
    polarity:int

    def quote(self,x):
        return self.price*x[self.column] if not self.polarity or x[self.gate]==self.polarity else 0.


def port(i,v):
    return i+int(i>=v)


def source(column,width,value_index):
    frame,i=divmod(column,width)
    if frame<2:
        time=("now","previous")[frame]
    else:
        q,b=divmod(frame-2,2)
        time=f"last prior sensor[{port(q,value_index)}]={b} (16 frames)"
    return f"sensor[{port(i,value_index)}] at {time}"


class Archive:
    """Read the preceding frame and the last frame matching each literal.

    A sign is -1/+1. The value zero marks a missing memory. Unlike the
    physical model these features neither see payments nor use actions.
    """
    mode="event"

    def __init__(self,width,horizon):
        self.width=width
        self.empty=(0,)*width
        self.past=deque([self.empty]*horizon,maxlen=horizon)

    def address(self,x):
        if self.mode=="current":
            return x
        if self.mode=="fixed":
            return x+sum(self.past,())
        out=[*x,*self.past[0]]
        for j in range(self.width):
            for bit in (-1,1):
                out.extend(next((p for p in self.past if p[j]==bit),self.empty))
        return tuple(out)


class Fixed(Archive):
    mode="fixed"


class Raw(Archive):
    mode="current"


def moments(x,u,w,cash,width,horizon):
    """One delayed settlement per column; condition on either value of any gate.

    x, u and w describe the earlier commands, cash runs horizon-1
    frames further. The numerator multiplies by the remembered sign;
    the denominator also deletes positions where it is missing.
    """
    import numpy as np
    n=len(x)
    steps=np.lib.stride_tricks.sliding_window_view(cash-.5,horizon)
    gates=np.ones((n,1+2*width))
    gates[:,1::2]=x[:,:width]<0
    gates[:,2::2]=x[:,:width]>0
    targets=(u[:,None]*steps)[:,:,None]*gates[:,None,:]
    numerator=(x.T@targets.reshape(n,-1)).reshape(x.shape[1],horizon,-1)
    support=(x*x).T@(w[:,None]*gates)
    return numerator,support


class Station:
    """One best contributor per delay and two in total, like LagBook.

    A rectangular fit; discount nothing inside the window. Do not
    update prices during the first horizon after any bill, so that a
    short payment from an action cannot immediately train the policy
    used to estimate longer effects of the same action. This delay
    applies only to prices, not to learning about physical dynamics.
    """
    limit=2

    def __init__(self,width,window,horizon):
        self.width=width
        self.horizon=horizon
        self.rows=deque(maxlen=window+2*(horizon-1))

    def remember(self,signals,u,w,bill):
        self.rows.append((bytes(1+x for x in signals),u,w,bill))

    def fit(self):
        import numpy as np
        h=self.horizon
        n=len(self.rows)-2*(h-1)
        if n<=0:
            return ()
        raw,u,w,cash=zip(*self.rows)
        marks=np.frombuffer(b"".join(raw[:n]),np.uint8).reshape(n,-1).astype(float)-1
        num,mass=moments(marks,np.asarray(u[:n]),np.asarray(w[:n]),
                         np.asarray(cash[:n+h-1]),self.width,h)
        strength=2*num*num/(1+mass[:,None,:])
        fee=log(strength.size)
        winners=[]
        for lag in range(h):
            i,g=map(int,np.unravel_index(strength[:,lag,:].argmax(),mass.shape))
            score=float(strength[i,lag,g])
            if score<=fee:
                continue
            price=float(num[i,lag,g]/(1+mass[i,g]))
            gate,polarity=((g-1)//2,1-2*(g%2)) if g else (0,0)
            winners.append(Link(score,price,lag,i,gate,polarity))
        return tuple(sorted(winners,key=lambda a:-a.strength)[:self.limit])
