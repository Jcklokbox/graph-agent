"""Sparse estimates of many possible contributors to the same payment.

Two-command experimental notebook. Each observation proposes its own
candidate regularities. A contrast is a raw sign, optionally active only
on one reading of another sensor. A bill updates every eligible delay.
No supplied delay, relevant coordinate, sign, gate, law or time of change.
"""
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from math import exp,log
from random import Random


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


class Account:
    """Exponential moments of the centered command and the observed payment."""
    def __init__(self,width,pairs):
        self.width=width
        self.pairs=pairs
        self.signed=[0.]*(width+len(pairs))
        self.weight=[0.]*(width+1)
        self.squared=self.weight.copy()

    def add(self,features,u,w,z):
        self.signed=[x+u*z*b for x,b in zip(self.signed,features,strict=True)]
        for a in (self.weight,self.squared):
            a[-1]+=w
            for i in range(self.width):
                a[i]+=w*features[i]

    def decay(self,rate):
        self.signed=[v*rate for v in self.signed]
        self.weight=[v*rate for v in self.weight]
        self.squared=[v*rate*rate for v in self.squared]

    def bids(self,lag):
        def proposal(i,j,sign,cost):
            if not sign:
                num=self.signed[i]
                mass,var=self.weight[-1],self.squared[-1]
            else:
                num=(self.signed[i]+sign*self.signed[cost])/2
                mass=(self.weight[-1]+sign*self.weight[j])/2
                var=(self.squared[-1]+sign*self.squared[j])/2
            # Max Bernoulli variance is 1/4. Search penalty and uncertainty
            # are screening rules, not calibrated posterior probabilities.
            power=2*num*num/(1+var)
            return Link(power,num/(1+mass),lag,i,j,sign)

        for i in range(self.width):
            yield proposal(i,0,0,None)
        for k,(i,j) in enumerate(self.pairs,self.width):
            for sign in (-1,1):
                yield proposal(i,j,sign,k)
                yield proposal(j,i,sign,k)


class LagBook:
    horizon=16
    max_bids=2
    block=32
    history=800
    bonus=.75

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        if n_actions!=2:
            raise ValueError("Binary notebook")
        self.v=value_index
        self.d=n_inputs-1
        self.pairs=tuple(combinations(range(self.d),2))
        self.payments=[Account(self.d,self.pairs) for _ in range(self.horizon)]
        self.fee=log(self.horizon*(self.d+4*len(self.pairs)))
        self.rng=Random(seed)
        self.log=deque(maxlen=self.horizon)
        self.quiet=deque()
        self.links=()
        self.pending=None
        self.steps=0
        self.mass=1.
        self.gross=.5

    def read(self):
        out=[]
        for j,p in enumerate(self.payments):
            top=max(p.bids(j),key=lambda z:z.strength)
            if top.strength>self.fee:
                out.append(top)
        self.links=tuple(sorted(out,key=lambda z:-z.strength)[:self.max_bids])

    def bid(self,bits):
        return sum(h.quote(bits) for h in self.links)

    def command_mean(self,q):
        return self.bonus*((q>0)-(q<0))

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Missing payment")
        bits=tuple(2*z-1 for z in (*x[:self.v],*x[self.v+1:]))
        q=self.bid(bits)
        mean=self.command_mean(q)
        a=int(2*self.rng.random()<1+mean)
        features=(*bits,*(bits[i]*bits[j] for i,j in self.pairs))
        # Randomized command innovation. For a fixed history and x, E[u]=0,
        # E[u*(2a-1)]=w. z uses an action-blind reference fixed before a.
        self.pending=features,2*a-1-mean,1-mean*mean,self.gross/self.mass
        return a

    def learn(self,y):
        if self.pending is None:
            raise ValueError("Missing action")
        # Keep a decision's coin out of future bids for the entire lag
        # search. Even a shorter effect of command t must not change
        # commands t+1 through t+15 via newly fitted parameters.
        self.quiet.append((self.pending,y[self.v]))
        self.pending=None
        if len(self.quiet)<self.horizon:
            return
        request,value=self.quiet.popleft()
        self.log.appendleft(request)
        for cell,(features,u,w,base) in zip(self.payments,self.log):
            cell.add(features,u,w,value-base)
        self.gross+=value
        self.mass+=1
        self.steps+=1
        if self.steps%self.block==0:
            self.read()
            rate=exp(-self.block/self.history)
            for cell in self.payments:
                cell.decay(rate)
            self.gross*=rate
            self.mass*=rate


class OneLag(LagBook):
    max_bids=1
