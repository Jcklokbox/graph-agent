"""One live history. Extend Context's ledger by two questions:

* Does the order of two seen events predict a bill better than a
  pooled act or an action-free comparison?
* If a command affects where we arrive, has a *different* departure
  already established which command to try for a new order here?

Use actual commands and receipts. No time of switch, landmark,
meter family, test identity or other policy's outcomes.
"""
from collections import deque
from dataclasses import dataclass
from math import log,sqrt
from random import Random

from graph_agent.revisit import _ties
from graph_agent.routes import ContextAgent
from transfer.crown import RoleAccount
from transfer.induct import Offers,highest
from transfer.stamp import Stamp
from transfer.weave import Account


class Paired(Offers):
    """Reference the existing immediate comparison. Do not fit it twice."""
    def __init__(self,k,test):
        self.k,self.test=k,test
        self.paid=deque(maxlen=128)


class Extension(Stamp):
    """No separate action proposal. Reuse the payment alignment ledger."""
    factory=RoleAccount

    def reset(self):
        super().reset()
        self.prices={}
        self.previous=None

    def record(self,key,a,x,signs):
        if self.previous is not None:
            loc,b,pay,mask=self.previous
            self.prices[loc].paid.append((mask,b,pay+x))
        if key not in self.prices:
            self.prices[key]=Paired(self.k,self.pages[key].ledger[None].trial)
        packed=sum(int(bit)<<i for i,bit in enumerate(signs))
        self.previous=key,a,x,packed
        super().record(key,a,x,signs)

    def donors(self,key):
        for loc,site in self.prices.items():
            if loc!=key:
                yield site

    def borrow(self,key,bits):
        here=self.prices.get(key)
        if here is None or here.test.best is not None:
            return None
        bids=[x for site in self.donors(key) if (x:=site.proposal())]
        if not bids:
            return None
        _,j,arms=max(bids,key=lambda r:r[0])
        current=bits[j]
        sides=here.test.rows[j]
        older=sides[1].total>sides[0].total
        if current==older:
            return None
        prices,_,counts=here.tab(j,older)
        best,gap=highest(prices)
        if best!=arms[older] or gap<=0 or min(counts)<1:
            return None
        return j,arms,prices,here.tab(j,current),sides[current].total==1


@dataclass(frozen=True)
class Resolution:
    action:int
    otherwise:int
    basis:str
    marker:tuple|None
    bill:tuple|None
    receipt_odds:float|None
    quote:tuple


class Current(ContextAgent):
    """No exogenous suggestions. Learn even rejected proposals on the one real path."""
    factory=RoleAccount
    import_order=True
    transfer=True
    scope="common"
    guide_type=Extension

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        super().__init__(n_inputs,n_actions,value_index,seed)
        self.setup(n_inputs,n_actions,value_index,seed)

    def setup(self,n_inputs,n_actions,value_index,seed):
        self.guide=self.guide_type(n_inputs,n_actions,value_index,seed)
        self.guide.factory=self.factory
        self.lottery=Random(seed)
        self.replies={}
        self.owed=None

    def address(self,key,j,arms):
        return (j,arms,None if self.scope=="common" else key)

    def balance(self,key,j,arms):
        if self.scope!="neighbor":
            return self.replies.get(self.address(key,j,arms),0.)
        def edges(location):
            return set().union(*(set(h) for h in self.sites[location].exits))
        here=edges(key)
        return sum(x for (i,p,z),x in self.replies.items() if i==j and p==arms and (key==z or here & edges(z)))

    def local(self,x):
        return super().step(x)

    def motion(self,key):
        odds=self.sites[key].log_odds
        return odds,odds>log(9)

    def settle(self,y):
        super().learn(y)

    def resolve_order(self,key,entry,signs):
        return entry.trial.best,tuple(entry.quote(signs,True,True))

    def step(self,x):
        self.alias=None
        original=self.local(x)
        key,_,readings=self.pending
        g=self.guide
        page,bits=g.open(key)
        live=page.ledger[page.origin]
        idx=live.trial.best
        self.billing=page.origin
        self.role_active=getattr(live,"mapping",None) is not None
        odds,allowed=self.motion(key)
        self.ask=None
        a,basis,price=original,"ordinary",()
        if idx is not None:
            basis="order"
            idx,price=self.resolve_order(key,live,bits)
        elif self.import_order and allowed:
            link=g.borrow(key,bits)
            if link:
                idx,arms,old,(values,ages,counts),new=link
                proposal=arms[bits[idx]]
                if self.transfer and new:
                    self.ask=self.address(key,idx,arms),proposal,arms[not bits[idx]],sum(old[u] for u in arms)/2
                if self.balance(key,idx,arms)<0:
                    basis="retracted"
                elif not counts[proposal]:
                    a,basis=proposal,"borrow"
                else:
                    basis="paid"
                    price=tuple(v+.04*sqrt(t) for v,t in zip(values,ages,strict=True))
        if price:
            options=_ties(price)
            a=options[0] if len(options)==1 else self.lottery.choice(options)
        self.comparison=None if idx is None else ("first" if idx>=len(g.pairs) else "last")
        self.selected=None if idx is None else g.pairs[idx%len(g.pairs)]
        self.resolution=Resolution(a,original,basis,self.selected,self.billing,odds,price)
        # Context keeps the original, pre-purchase alternatives. Both
        # ledgers settle only the command actually returned here.
        self.pending=key,a,readings
        g.pending=key,a,bits
        return a

    def learn(self,y):
        if self.pending is None or self.pending[:2]!=self.guide.pending[:2]:
            raise RuntimeError("No common purchase")
        _,chosen,_=self.pending
        self.settle(y)
        self.guide.learn(y)
        bill=y[self.index]
        if self.owed is not None:
            key,signed,first=self.owed
            vote=signed*(first+bill)
            if abs(vote)>1e-12:
                self.replies[key]=vote
        self.owed=None
        if self.ask is not None:
            key,rare,old,midpoint=self.ask
            if chosen in (rare,old):
                self.owed=key,(1 if chosen==rare else -1),bill-midpoint


class Resident(Current):
    import_order=False


class PersistentLoan(Current):
    transfer=False


class Adjacent(Current):
    scope="neighbor"


class CurrentRaw(Current):
    factory=Account
