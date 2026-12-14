"""Keep a second clock: when did this offer itself become available again?

Only paid observations. Direct forecasts compete over pooled, single
sensor and exact readings. On a return, ask whether the last intervening
bill, a prior sign's presence, or the previous command here explains the
remaining differences. A local rule must earn attention at that reading.
Both the number of remembered sites and the look-back are bounded.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass
from math import log, sqrt

from graph_agent.revisit import _Claim, _evidence, _revise
from graph_agent.routes import log_marginal, split


@dataclass(frozen=True,slots=True)
class Quote:
    prices:tuple
    basis:str
    strength:float
    active:bool

    @property
    def diff(self):
        a,b=self.prices
        return (b-a)/2


class Local:
    def __init__(self,n):
        self.direct=_Claim(n)
        self.tail=_Claim(n)
        self.past=deque(maxlen=64)
        self.last=None


def counts(events,n):
    sums=[0.]*n
    trials=[0]*n
    for a,r in events:
        sums[a]+=r
        trials[a]+=1
    return sums,trials


def comparison(parts,prior,age,forward):
    # How much does separating the SAME command improve prediction?
    # Count only visits with known context. A missing predecessor isn't
    # evidence that a particular marker used to be absent.
    actions=range(len(prior))
    groups=[counts(((a,r) for label,a,r in parts if label==x),len(prior)) for x in actions]
    base=counts(((a,r) for _,a,r in parts),len(prior))
    score=sum(log_marginal(s[a],t[a]) for s,t in groups for a in actions)
    score-=sum(log_marginal(base[0][a],base[1][a]) for a in actions)
    if score<=0:
        return score,()
    def prices(pair):
        w,n=pair
        return tuple((w[a]+2*prior[a])/(n[a]+2) for a in actions)
    def missed(label,a):
        n=0
        for b,cmd,r in reversed(parts):
            if b==label:
                if a==cmd:
                    break
                n+=1
        return n
    views=tuple(prices(g) for g in groups)
    bids=tuple(tuple(v+age*sqrt(missed(j,a))+(0.9*max(views[a]) if forward else 0.)
                     for a,v in enumerate(row)) for j,row in enumerate(views))
    return score,bids


class ReturnBook:
    span=16
    sites=32
    age=.04
    retention=.95
    history=True
    endpoint=True
    future=True

    def __init__(self,d,n):
        if d<1 or n!=2:
            raise ValueError("Use a binary command and at least one sign")
        self.n=n
        self.root=_Claim(n)
        self.ordinary=_Claim(1)
        self.singles=[(_Claim(n),_Claim(n)) for _ in range(d)]
        self.cache=OrderedDict()
        self.recent=deque(maxlen=self.span)
        self.prior=[.4,.2]+[.4/d]*d
        self.weights=self.prior
        self.evidence=0.
        self.pending=None

    def settle(self,word):
        if word in self.cache:
            self.cache.move_to_end(word)
        else:
            if len(self.cache)>=self.sites:
                self.cache.popitem(last=False)
            self.cache[word]=Local(self.n)
        loc=self.cache[word]
        # We know the intervening readings only upon this return.
        markers=set()
        visits=0
        for key,bill in reversed(self.recent):
            if key==word:
                visits+=1
            if not visits:
                markers.add(key)
        if not visits or loc.last is None:
            return loc,None,None,visits
        a,r,previous,seen=loc.last
        tail=self.recent[-1][1]
        loc.past.append((a,r,previous,seen,tail))
        loc.tail.visit(a,tail,self.retention)
        return loc,a,frozenset(markers),visits

    def ordinary_bid(self):
        values=[]
        for a in range(self.n):
            guesses=[row.rate(a) for row in self.rows]
            p=sum(w*v for w,v in zip(self.weights,guesses,strict=True))
            disagreement=sum(w*(v-p)**2 for w,v in zip(self.weights,guesses,strict=True))
            missed=sum(w*row.missed[a] for w,row in zip(self.weights,self.rows,strict=True))
            values.append((p,sqrt(disagreement+self.age**2*missed)))
        return tuple(x[0] for x in values),tuple(sum(x) for x in values)

    def identity(self,word):
        return word

    def views(self,site,word):
        return (self.root,site.direct,
                *(r[int(x>0)] for x,r in zip(word,self.singles,strict=True)))

    def quote(self,word):
        if self.pending is not None:
            raise ValueError("Pay for the previous offer")
        key=self.identity(word)
        site,prev,marks,n=self.settle(key)
        self.rows=self.views(site,word)
        rates,regular=self.ordinary_bid()
        self.pending=(site,key,prev,marks,rates)
        # Even two prior opportunities can support an early recheck.
        # Do not transfer across new words without a paid advantage
        # over a command-blind forecast.
        active=n>=2 or self.evidence>log(16)
        best=Quote(regular,"ordinary",0.,active)
        days=site.past
        if prev is None or not active or len(days)<4:
            return best

        def compete(bids,strength,kind):
            nonlocal best
            if strength>best.strength:
                best=Quote(bids,kind,strength,active)
        if self.endpoint:
            def support(slot):
                return split(*counts(((row[0],row[slot]) for row in days),self.n))
            gain=support(4)-max(0.,support(1))-log(2)
            tip=site.tail
            compete(tuple(tip.rate(a)+self.age*sqrt(tip.missed[a]) for a in range(self.n)),gain,"return")
        past=[(p,a,r) for a,r,p,old,t in days if p is not None]
        if self.history and past:
            score,views=comparison(past,rates,self.age,self.future)
            if score>0:
                compete(views[prev],score,"command")
            keys={m for a,r,p,old,t in days if old for m in old}
            # Old raw addresses and revised groups may both occur
            # in one history. Preserve each internal ordering.
            for m in sorted(keys,key=lambda x:(bool(x) and isinstance(x[0],tuple),x)):
                rows=[(int(m in old),a,r) for a,r,p,old,t in days if old is not None]
                score,views=comparison(rows,rates,self.age,False)
                if score>0:
                    compete(views[int(m in marks)],score-log(len(keys)),"marker")
        return best

    def pay(self,a,r):
        if self.pending is None:
            raise ValueError("Missing offer")
        site,word,prev,marks,rates=self.pending
        self.pending=None
        gain=log(_evidence(rates[a],r)/_evidence(self.ordinary.rate(0),r))
        self.evidence=.98*self.evidence+gain
        self.ordinary.visit(0,r,self.retention)
        self.weights=_revise(self.weights,self.prior,(row.rate(a) for row in self.rows),r)
        for row in self.rows:
            row.visit(a,r,self.retention)
        site.last=a,r,prev,marks
        self.recent.append((word,r))
