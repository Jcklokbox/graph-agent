"""Remember small questions, not answers to a list of worlds.

An old contributor to a payment can disappear from the current screen.
Keep its address and delay as a candidate. Each new *actual* randomized
command and only its chosen return can support the same question again,
possibly with the opposite sign. No boundary, lookup by phase or external
clock. Forgotten queries never override a current estimate at that lag.
"""
from collections import OrderedDict,deque
from dataclasses import replace
from math import log

from transfer.freight import Recurrent


def signature(link):
    return link.lag,link.column,link.gate,link.polarity


class Tab:
    def __init__(self,q,start,span):
        self.start=start
        self.last=q
        self.days=deque(maxlen=span)

    def observe(self,rows,steps,grace):
        q=self.last
        if steps-1-grace-q.lag<self.start:
            return
        raw,u,w,_=rows[-1-grace-q.lag]
        paid=rows[-1-grace][-1]
        z=raw[q.column]-1
        if q.polarity and raw[q.gate]-1!=q.polarity:
            z=0
        self.days.append((u*z*(paid-.5),z*z*w))

    def offer(self,fee):
        total=sum(a for a,m in self.days)
        mass=sum(m for a,m in self.days)
        strength=2*total*total/(1+mass)
        if strength<=fee:
            return None
        return replace(self.last,strength=strength,price=total/(1+mass))


class Reserve(Recurrent):
    capacity=8
    span=128
    always=False
    locked=False  # intervention only: close nominations, not observations

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.saved=OrderedDict()
        self.loans=()

    def price(self):
        occupied={a.lag for a in self.links}
        choices=[]
        for item in self.saved.values():
            if item.last.lag in occupied:
                continue
            value=item.last if self.always else item.offer(log(2*self.capacity))
            if value is not None:
                choices.append(value)
        return self.select(choices,occupied)

    def select(self,choices,occupied):
        accepted=[]
        for q in sorted(choices,key=lambda t:-t.strength):
            if len(occupied)>=self.ledger.limit:
                break
            if q.lag not in occupied:
                accepted.append(q)
                occupied.add(q.lag)
        return tuple(accepted)

    def deferred(self,address):
        # Only a direct delayed quote. No future option value assigned
        # to a borrowed term until the ordinary forecast selects it too.
        return super().deferred(address)+sum(q.quote(address) for q in self.loans)

    def learn(self,y):
        super().learn(y)
        self.remember()

    def remember(self):
        for item in self.saved.values():
            item.observe(self.ledger.rows,self.steps,self.horizon-1)
        if not self.locked and self.steps%self.refresh==0:
            for q in self.links:
                if q.lag:
                    key=signature(q)
                    if key not in self.saved:
                        self.saved[key]=Tab(q,self.steps,self.span)
                    else:
                        self.saved[key].last=q
                        self.saved.move_to_end(key)
            while len(self.saved)>self.capacity:
                self.saved.popitem(last=False)
        if not self.steps%self.interval:
            self.loans=self.price()


class Yesterday(Reserve):
    """A strong, cheaper rival if old terms can be trusted literally."""
    always=True
