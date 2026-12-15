"""How much would the available choices be worth NEXT time?

Before predicting the next consequence, update remembered observations
with the actual current frame. No imagined reward, action, sensor name
or new parameter. At longer horizons keep the prior uncertainty rather
than assert that a marker cannot arrive. No search over future commands.
"""
from transfer.forecast import best
from transfer.quotes import Clerk
from transfer.retarget import Retarget


class Projection:
    def recorded(self,i):
        frame,j=divmod(i,self.d)
        if frame==1:
            return self.history.past[0][j]
        gate,bit=divmod(frame-2,2)
        return next((row[j] for row in self.history.past if row[gate]==2*bit-1),0)

    def next_price(self,a,b):
        # Same memory on both paths. Future physical readings must still
        # be known on both sides or contribute as unresolved fair signs.
        known=tuple(self.recorded(i) if i>=self.d else None for i in self.columns)
        def value(x):
            key=tuple(k if i>=self.d else x[i] if None not in (a[i],b[i]) else None
                      for k,i in zip(known,self.columns,strict=True))
            if key not in self.cache:
                self.cache[key]=best(self.links,self.columns,key)
            return self.cache[key]
        return value(a)-value(b)

    def gain(self,bits):
        if not self.map.edges or not self.links:
            return 0.
        plus=minus=bits
        extra=0.
        for k in range(1,self.horizon+1):
            plus=self.map.advance(plus,1 if k==1 else None)
            minus=self.map.advance(minus,-1 if k==1 else None)
            if plus==minus:
                break
            assess=self.next_price if k==1 else self.difference
            extra+=assess(plus,minus)*self.credit**k/2
        return extra


class Prospect(Projection,Retarget):
    """Let known historical terms affect the next opportunity."""


class Snapshot(Prospect):
    """Control: act as if the most recent sign were always the right one."""
    def recorded(self,i):
        return self.history.past[0][i%self.d]


class Pocket(Projection,Clerk):
    """No substitute credits, archives of nominees, local quotes or notices."""
