"""One short-and-long price comparison over the same chosen actions.

A research actor, not the default Agent. The same remembered reading can
affect an offer as soon as the next bill arrives, or a later settlement.
No evaluator names or task boundaries enter. All observations except the
bounded reward are binary. The action set is still binary.
"""
from dataclasses import dataclass
from math import log

from graph_agent.revisit import _evidence
from transfer.lagbook import Link
from transfer.quotes import Clerk
from transfer.rekey import SerialBook
from transfer.returnbook import Quote


def notices(rows,d,full_charge=False):
    """Screen immediate complementary-pay hypotheses in a single pass.

    A sign z (+/-1, absent 0) predicts the signed paid action a*r.
    Compare with payment independent of action, action bias or payment
    driven by z alone. All comparisons restrict to the SAME gate and
    observed sign. This is a search fee, not a confidence level.
    """
    import numpy as np
    if not rows:
        return ()
    encoded,u,_,cash=zip(*rows)
    x=np.frombuffer(b"".join(encoded),np.uint8).reshape(len(rows),-1).astype(float)-1
    seen=x*x
    a=np.sign(u)
    r=2*np.asarray(cash)-1
    gates=np.ones((len(rows),1+2*d))
    gates[:,1::2]=x[:,:d]<0
    gates[:,2::2]=x[:,:d]>0
    counts=seen.T@gates
    paid=gates*r[:,None]
    picked=paid*a[:,None]
    value=x.T@picked
    cost=np.maximum.reduce([(seen.T@paid)**2,(seen.T@picked)**2,(x.T@paid)**2])
    fee=log(value.size if full_charge else x.shape[1])
    merit=(value**2-cost)/(2*(counts+1))-fee
    offers=[]
    for c,g in zip(*np.nonzero(merit>0),strict=True):
        i,j=int(c),int(g)
        gate,polarity=((j-1)//2,1-2*(j%2)) if j else (0,0)
        price=float(value[i,j]/(2*(counts[i,j]+1)))
        offers.append(Link(float(merit[i,j]),price,0,i,gate,polarity))
    return tuple(sorted(offers,key=lambda q:-q.strength))


def advantage(bid,scale):
    return scale*((bid>0)-(bid<0))


@dataclass(frozen=True,slots=True)
class Decision:
    action:int
    basis:str
    current:float
    delayed:float
    access:float
    mean:float
    credibility:float
    address:tuple|None
    notice:Link|None

    @property
    def total(self):
        return self.current+self.delayed+self.access

    def explain(self):
        # Half contrasts; counts and disagreement bonuses can enter.
        return (f"Command {self.action}; P(1)={(1+self.mean)/2:.3f}. "
                f"{self.basis} {self.current:+.5f}; later {self.delayed:+.5f}; "
                f"access {self.access:+.5f}; sum {self.total:+.5f}.")


class Freight(Clerk):
    """Reuse archive, cash table and physical forecasts, with a short account.

    A supported fast quote replaces the zero-lag term; do not book a
    second copy of the same payment. A genuine later term is still added.
    Its estimate can now include responses mediated by fast adaptation.
    """
    book_type=SerialBook
    guard=True
    include=True
    full_charge=False
    interval=8
    priority=None

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        if n_inputs<2 or not 0<=value_index<n_inputs:
            raise ValueError("Need a reading and a payment port")
        super().__init__(n_inputs,n_actions,value_index,seed)
        self.book=self.book_type(self.d,n_actions)
        self.offers=()
        self.credit_log=0.
        self.last_decision=None

    def confidence(self,prior_active,scale):
        return scale

    def prefer_long(self):
        return False

    def deferred(self,address):
        return sum(q.quote(address) for q in self.links if q.lag)

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Missing feedback")
        bits=self.signals(x)
        if len(x)!=self.d+1 or len(bits)!=self.d or any(i not in (-1,1) for i in bits):
            raise ValueError("Malformed observation")
        bits=tuple(map(int,bits))
        address=self.history.address(bits)
        self.history.past.appendleft(bits)
        self.quote=self.book.quote(bits)
        was_active=self.quote.active
        self.test=None
        proposal=None
        for h in self.offers:
            change=h.quote(address)
            if change:
                prices=(.5-change,.5+change)
                proposal=h
                self.test=prices
                if not self.guard or h.strength+self.credit_log>0:
                    self.quote=Quote(prices,"letter",h.strength,True)
                break
        prior_active=was_active
        if was_active and self.prefer_long():
            # Only the action changes. Old local prices, their passive
            # comparisons and the delayed forecasts still update.
            was_active=False
            self.quote=Quote(self.quote.prices,self.quote.basis,self.quote.strength,False)
        local=self.quote.diff if self.quote.active else 0.
        present=sum(q.quote(address) for q in self.links if not q.lag)
        delayed=self.deferred(address)
        access=self.gain(bits)
        self.slow_mean=advantage(present+delayed+access,self.bonus)
        self.fast_mean=advantage(local,.96)
        if self.priority=="any" and self.quote.active or self.priority=="repeated" and was_active:
            # Unmodified slow estimate is still logged above. Neither
            # stale evidence nor its training examples are deleted.
            delayed=access=0.
        now=local if self.quote.active else present
        scale=self.confidence(prior_active,.96 if self.quote.active else self.bonus)
        self.used=advantage(now+delayed+access,scale)
        a=int(2*self.rng.random()<1+self.used)
        self.pending=bits,2*a-1,address,self.used
        self.last_decision=Decision(a,self.quote.basis if self.quote.active else "long",
                                    now,delayed,access,self.used,self.credit_log,self.book.subset,
                                    proposal)
        return a

    def learn(self,y):
        if self.pending is None:
            raise ValueError("Missing action")
        if len(y)!=self.d+1 or not 0<=y[self.v]<=1 or any(i not in (-1,1) for i in self.signals(y)):
            raise ValueError("Malformed feedback")
        y=tuple(v if i==self.v else int(v) for i,v in enumerate(y))
        r=y[self.v]
        a=int(self.pending[1]>0)
        # Only on offered comparisons; both predictions are prior to
        # settlement, including when we did not follow the notice.
        self.credit_log*=.98
        if self.test:
            ordinary=self.book.pending[-1][a]
            self.credit_log+=log(_evidence(self.test[a],r)/_evidence(ordinary,r))
        self.book.pay(a,r)
        super().learn(y)
        if self.include and not self.steps%self.interval:
            self.offers=notices(tuple(self.ledger.rows)[-128:],self.d,self.full_charge)


class Plain(Freight):
    include=False


class Unchecked(Freight):
    guard=False


class Toll(Freight):
    full_charge=True


class Express(Freight):
    """Give any active immediate quote the whole decision."""
    priority="any"


class Recurrent(Freight):
    """Only give priority when the local account was already active."""
    priority="repeated"
