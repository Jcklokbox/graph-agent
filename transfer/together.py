"""One signed price comparison, one randomization and one real bill.

Add short-return bids to AllRows. A supported immediate account replaces
a sparse zero-lag guess instead of counting both. Delayed contributions
still enter the same score; they can now include feedback via the rapidly
updated offers. Do not interpret them as isolated causal coefficients.
"""
from random import Random

from transfer.closure import AllRows
from transfer.returnbook import ReturnBook


class ShortBook:
    """Matched small rival without the slow accounts."""
    book_type=ReturnBook

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.book=self.book_type(n_inputs-1,n_actions)
        self.v=value_index
        self.rng=Random(seed)
        self.pending=None

    def step(self,x):
        self.quote=self.book.quote(tuple(2*z-1 for z in (*x[:self.v],*x[self.v+1:])))
        p=self.quote.diff if self.quote.active else 0.
        self.pending=int(2*self.rng.random()<1+.96*((p>0)-(p<0)))
        return self.pending

    def learn(self,y):
        self.book.pay(self.pending,y[self.v])
        self.pending=None


class Together(AllRows):
    fast_history=True
    future=True
    endpoint=True
    local_bonus=.96

    book_type=ReturnBook

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        super().__init__(n_inputs,n_actions,value_index,seed)
        self.book=self.book_type(self.d,n_actions)
        self.book.history=self.fast_history
        self.book.future=self.future
        self.book.endpoint=self.endpoint

    def bid(self,bits):
        self.quote=self.book.quote(bits)
        slow=super().bid(bits)
        self.slow_mean=super().command_mean(slow)
        q=self.quote.diff if self.quote.active else 0.
        self.fast_mean=self.local_bonus*((q>0)-(q<0))
        if not self.quote.active:
            return slow
        now=sum(h.quote(bits) for h in self.links if not h.lag)
        return slow-now+q

    def command_mean(self,q):
        if self.quote.active:
            self.used=self.local_bonus*((q>0)-(q<0))
        else:
            self.used=super().command_mean(q)
        return self.used

    def learn(self,y):
        self.book.pay(int(self.prev[1]>0),y[self.v])
        super().learn(y)


class JustNow(Together):
    fast_history=False
    endpoint=False


class NoNext(Together):
    future=False


class OldCoin(Together):
    local_bonus=.75
