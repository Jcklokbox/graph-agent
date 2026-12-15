"""The open NearMap research bidder as a single-call stream reader.

No environment or score imports. Worker validates inputs. An explanation
decodes fitted conditional terms; it never consults the training answer.
"""
from transfer.forkprice import Fork
from transfer.nearmap import NearMap,forecasts
from transfer.reassign import Transfer
from transfer.station import port,source
from transfer.worker import Worker


class Frontier(Worker,NearMap):
    """Same one-tick protocol, timing and supported dimensions as Worker."""

    def gain(self,bits):
        self.forecast=None
        return super().gain(bits)

    def next_price(self,a,b):
        x=self.history.past[0]
        self.forecast=((a,b),forecasts(self.short,x,a,b) if self.short else (a,b))
        return super().next_price(a,b)

    def decision(self):
        record=super().decision()

        def future(j):
            if self.forecast is None:
                return None
            def raw(sign):
                return None if sign is None else (sign+1)//2
            return {k:[raw(b[j]),raw(a[j])]
                    for k,(a,b) in zip(("long","used"),self.forecast,strict=True)}

        for term,q in zip(record["terms"],self.links,strict=True):
            if isinstance(q,(Transfer,Fork)):
                term["partner"]=f"sensor[{port(q.partner,self.v)}]={(q.sign+1)//2}"
            if isinstance(q,Transfer):
                term["replacement"]=source(q.alternative,self.d,self.v)
                term["together"]=q.together
            elif isinstance(q,Fork):
                term["together"]=None
                term["switch"]=port(q.test,self.v)
                term["next"]=future(q.test)
                term["cases"]=[dict(reading=source(i,self.d,self.v),coefficient=float(p))
                               for i,p in (q.low,q.high)]
        return record
