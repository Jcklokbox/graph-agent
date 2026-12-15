"""One-step affine forecast correction, not a second source of pay.

Fit every destination together from the most recent observed
transitions. No specified index, trigger from the evaluator, or
access to the distribution of visits in the future.
"""
from transfer.visible import Reach
from transfer.affine import Parity


def recent(frames,d):
    m=Parity(d)
    for bits,a,y in tuple(frames)[-64:]:
        m.add(bits,a,y)
    return m


def forecasts(m,x,a,b):
    pairs=[]
    for j in range(m.d):
        hi,lo=(m.predict(x,u,j) for u in (1,-1))
        pairs.append((a[j],b[j]) if None in (hi,lo) else (hi,lo))
    return tuple(zip(*pairs,strict=True))


class NearMap(Reach):
    short=None

    def learn(self,y):
        super().learn(y)
        if self.steps>=64 and not self.steps%8:
            self.short=recent(self.map.frames,self.d)

    def next_price(self,a,b):
        if self.short is not None:
            a,b=forecasts(self.short,self.history.past[0],a,b)
        return super().next_price(a,b)
