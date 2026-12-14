"""Retain or withdraw the need for preparation while another word delivers payment."""
from random import Random
from hashlib import sha256
from statistics import fmean

from transfer.grove import Grove
from transfer.parcel import Parcel

LAWS=("live","free","onset","release")
FIELDS=("expected","earned","other","warm","after","early","late","fee","rest","miss","prior",
        "onset","absent","ready","repair","full","found","probe_moves")


class Rotation(Parcel):
    def __init__(self,namespace,area,index,task,law):
        if task not in ("first","last") or law not in LAWS:
            raise ValueError("Unknown rotation")
        super().__init__(namespace,area,index,"exchange",task+"_later")
        self.law=law
        self.before=law in ("live","release")
        self.dependent=law in ("live","onset")
        q=Random(sha256(f"{namespace}/{area}/{index}/exposed".encode()).digest())
        # Opposed cues exist from the start; only the resource need may change.
        for j in range(self.cut):
            start,stop,_=self.cycles[j]
            t,a,_=self.pairs[j]
            b=q.randrange(2)
            self.inputs[t]=1+b
            self.pairs[j]=(t,a,b)
            self.cycles[j]=(start,stop,a if self.first else b)

    def charge(self,t,a,last):
        if self.inputs[t]!=0:
            return super().charge(t,a,last)
        j=self.at[t]
        need=self.before if j<self.cut else self.dependent
        if a==self.c:
            return 25
        if a!=self.wants(self.cycles[j][2]):
            return 5
        return 45 if need and last!=self.c else 95

    def assess(self,choices,prices):
        r=Grove.assess(self,choices,prices)
        limit=len(choices)-self.cut
        onset=limit
        for j in range(self.cut,len(choices)):
            _,q,z=self.cycles[j]
            if choices[j-1]!=self.c and choices[j]==self.wants(z) and self.bill(q,45)!=self.bill(q,95):
                onset=j-self.cut
                break
        return dict(r,warm=fmean(prices[self.cut-64:self.cut]),after=fmean(prices[self.cut:]),
                    early=fmean(prices[self.cut:self.cut+32]),prior=100*fmean(b==self.c for b in choices[self.cut-64:self.cut]),
                    onset=onset,absent=100*(onset==limit))

    def probe(self,probes,actions):
        r=super().probe(probes,actions)
        if not self.dependent:
            # Prepare has no role here. The only reachable decision
            # state must follow the cue in all four combinations.
            if len(probes)!=1:
                raise ValueError("Expected a single available state")
            r.update(full=r["ready"],found=100,repair=100)
        return r
