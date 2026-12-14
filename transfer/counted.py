"""Do 127 near-matches teach more than a single interruption?

A small factored frequency table in the SAME language as Circuit.
No claim against this representation's inductive bias.
"""
from transfer.circuit import Circuit,Rule,Window
from transfer.lagbook import LagBook


class Counts(Window):
    def best(self,j):
        y=self.next[j]
        candidates=[(self.choices,None,True)]
        for k,x in enumerate(self.past):
            candidates.extend(((x,k,False),(self.full^x^self.choices,k,True)))
        for d in (0,1):
            winner=None
            gain=0.
            for mask,context in self.masks(d):
                n=mask.bit_count()
                if n<self.minimum or y&mask in (0,mask) or self.choices&mask in (0,mask):
                    continue
                for b,k,driven in candidates:
                    if k is not None and self.past[k]&mask in (0,mask):
                        continue
                    miss=((y^b)&mask).bit_count()
                    error=min(miss,n-miss)
                    # Symmetric unit prior on dissent versus agreement.
                    if 8*(error+1)>n+2:
                        continue
                    # Prefer large and certain samples. Keep first on ties.
                    score=(n-2*error)**2/(n+2)
                    if score>gain:
                        gain=score
                        winner=Rule(1 if miss*2<n else -1,k,driven,context)
            if winner is not None:
                return (winner,)
        return ()


class Counted(Circuit):
    def read(self):
        LagBook.read(self)
        if len(self.frames)<self.frames.maxlen:
            return
        self.destinations=tuple((j,v) for j in range(self.d) if (v:=self.money(j)))
        self.edges=()
        if self.destinations:
            w=Counts(self.frames,self.depth,1)
            self.edges=tuple(w.best(j) for j in range(self.d))
