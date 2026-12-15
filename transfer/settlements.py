"""A short, prospective account for the delayed part of one paid bill.

Nobody supplies which price won. Each delayed quote q predicts a
contribution a*q to a future bill; pair it today with the innovation
a-m of the *chosen* signed command and the conditional variance 1-m*m.
After settlement the quadratic score tests the direction and scale
against no action-linked delayed price. A heuristic, not a confidence
sequence or a guarantee against changing opportunities and policies.
"""
from collections import deque
from math import log


class Settlements:
    def __init__(self,horizon,window=128):
        self.due=deque([(0.,0.)]*horizon)
        self.recent=deque(maxlen=window)

    def issue(self,links,address,a,m):
        for q in links:
            if q.lag:
                value=q.quote(address)
                effect,cost=self.due[q.lag]
                self.due[q.lag]=effect+(a-m)*value,cost+(1-m*m)*value**2

    def settle(self,bill):
        z,cost=self.due.popleft()
        self.due.append((0.,0.))
        self.recent.append(4*z*(bill-.5)-2*cost)

    def earned(self):
        return sum(self.recent)>log(2)
