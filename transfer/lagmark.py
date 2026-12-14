"""A deliberately strong and small rival for complementary binary payments.

If Pr(win | action 0)+Pr(win | action 1)=1, the paid action on
success and its opposite on failure is an unbiased noisy label.
This is an assumption, NOT access to any unchosen bill. It need not
hold elsewhere. Compare two priors for retrieving a previous sign.
Each association competes both globally and under one current literal.
"""
from collections import deque
from random import Random


class LagMark:
    latch=False
    span=16
    memory=128

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        if n_actions!=2:
            raise ValueError("Two commands required")
        self.v=value_index
        self.d=n_inputs-1
        self.rng=Random(seed)
        self.history=deque(maxlen=self.span)
        size=self.d*(1+(2*self.d if self.latch else self.span))
        self.ones=[0]*size
        self.seen=[0]*size
        self.full=(1<<self.memory)-1
        self.labels=0
        self.pending=None

    def signals(self,x):
        missing=(None,)*self.d
        if self.latch:
            for i in range(self.d):
                for b in (0,1):
                    yield from next((h for h in self.history if h[i]==b),missing)
        else:
            for j in range(self.span):
                yield from self.history[j] if j<len(self.history) else missing
        yield from x

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Missing feedback")
        word=(*x[:self.v],*x[self.v+1:])
        s=tuple(self.signals(word))
        eligible=[(z,old,seen) for z,old,seen in zip(s,self.ones,self.seen,strict=True)
                  if z is not None and seen]
        gates={self.full}
        for i,b in enumerate(word,-self.d):
            gates.add(self.ones[i] if b else self.seen[i]^self.ones[i])
        gates=sorted(gates)
        best,action=0.,None
        for value,bits,seen in eligible:
            error=bits^self.labels
            for g in gates:
                m=seen&g
                n=m.bit_count()
                gap=n-2*(m&error).bit_count()
                score=gap*gap/(1+n)
                if score>best:
                    best,action=score,value^(gap<0)
        coin=self.rng.random()
        a=int(coin<(.5 if action is None else .98 if action else .02))
        self.pending=a,s
        self.history.appendleft(word)
        return a

    def learn(self,y):
        if self.pending is None or y[self.v] not in (0,1):
            raise ValueError("Binary feedback required")
        a,s=self.pending
        self.pending=None
        self.labels=((self.labels<<1)|(a^int(not y[self.v])))&self.full
        self.ones=[((old<<1)|int(v==1))&self.full for old,v in zip(self.ones,s,strict=True)]
        self.seen=[((old<<1)|int(v is not None))&self.full for old,v in zip(self.seen,s,strict=True)]


class LastMark(LagMark):
    latch=True
