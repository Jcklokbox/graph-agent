"""Test a short book at the edge of a longer forecast.

One controller updates both accounts from the same actions. No reset,
input switch, external clock or indication of which use is relevant.
Compare two priorities, not a pool of independently trained actors.
"""
from math import log

from transfer.rekey import SerialBook
from transfer.visible import Preview


class Priority(Preview):
    """A short bid gets first refusal whenever its ordinary support exists."""
    insist=False

    def __init__(self,*args):
        super().__init__(*args)
        self.book=SerialBook(self.d,2)

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Unpaid command")
        bits=self.signals(x)
        address=self.history.address(bits)
        self.history.past.appendleft(bits)
        offer=self.book.quote(bits)
        bid=sum(q.quote(address) for q in self.links)+self.gain(bits)
        scale=self.bonus
        if offer.active and (not self.insist or not bid or self.book.evidence>log(16)):
            bid=offer.diff
            scale=.96
        mean=scale*((bid>0)-(bid<0))
        action=int(2*self.rng.random()<1+mean)
        self.pending=bits,2*action-1,address,mean
        return action

    def learn(self,y):
        if self.pending is None:
            raise ValueError("Unasked payment")
        self.book.pay((self.pending[1]+1)//2,y[self.v])
        super().learn(y)


class Insist(Priority):
    """Repetition alone cannot overturn a nonzero long bid."""
    insist=True
