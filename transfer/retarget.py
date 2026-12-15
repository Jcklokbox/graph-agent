"""Retain a query's trigger and gate, not necessarily its last argument.

For a selected response, try the readings formerly selected elsewhere,
or all signals in the same temporal frame. Every alternative uses the
same dates, lag, sign convention, gate and randomized command history.
No alternative sees the value of an unchosen command.
"""
from dataclasses import replace
from math import log

from transfer.reserve import Reserve


def substitute(item,rows,grace,width,ports,fee):
    """Compare current or past *observed* signs with a finite lookup cost."""
    import numpy as np
    live=item.offer(fee)
    n=len(item.days)
    last=item.last
    other=sorted(set(ports)-{last.column%width})
    if n<1 or not other:
        return live
    stop=len(rows)-grace-last.lag
    if not n<=stop:
        raise ValueError("Incomplete history of a selected query")
    raw,u,w,_=zip(*rows[stop-n:stop])
    cash=[row[-1] for row in rows[stop-n+last.lag:stop+last.lag]]
    x=np.frombuffer(b"".join(raw),np.uint8).reshape(n,-1)
    start=width*(last.column//width)
    args=[start+j for j in other]
    signs=x[:,args].astype(float)-1
    if last.polarity:
        signs[x[:,last.gate]!=1+last.polarity]=0
    num=signs.T@(np.asarray(u)*(np.asarray(cash)-.5))
    support=1+(signs*signs).T@np.asarray(w)
    # Charge a separate family of possible replacements, not the old
    # question again. Compare *after* deducting the extra search cost.
    bids=2*num*num/support-log(len(args))
    j=int(bids.argmax())
    if bids[j]<=fee or live is not None and live.strength>=bids[j]:
        return live
    return replace(last,column=args[j],price=float(num[j]/support[j]),strength=float(bids[j]))


class Retarget(Reserve):
    directory=False

    def ports(self):
        return range(self.d) if self.directory else {x.last.column%self.d for x in self.saved.values()}

    def price(self):
        occupied={a.lag for a in self.links}
        if len(occupied)>=self.ledger.limit or not self.saved:
            return ()
        return self.select(self.candidates(occupied),occupied)

    def candidates(self,occupied):
        ports=self.ports()
        rows=list(self.ledger.rows)
        choices=[]
        for item in self.saved.values():
            if item.last.lag in occupied:
                continue
            q=substitute(item,rows,self.horizon-1,self.d,ports,log(2*self.capacity))
            if q is not None:
                choices.append(q)
        return choices


class Directory(Retarget):
    directory=True
