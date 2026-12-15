"""Use the identical early Tide schedule and stop before the first joint offer.

3,520 commands are sufficient even on the latest allowable change.
This screen cannot test later joint purchases, refusals or Deep.
"""
from statistics import fmean

from transfer.arrival import first
from transfer.tide import Tide,PLAN as FULL,EXTRA

LIMIT=3520
PLAN=dict(FULL,domain="harbor",laws=("carry",),fields=EXTRA)


class Harbor(Tide):
    def units(self,j,signed,g,h):
        p,q=self.prices(j)
        return g*self.stream[j][0][0]*p*signed,h*self.targets[j]*q*signed

    def reprice(self,tapes):
        first(self,*tapes,LIMIT)

    def external(self,name,roster,saved=None):
        if not self.off+512+max(self.delays)<=LIMIT<=self.cut or self.law!="carry":
            raise ValueError("Not a complete price prefix")
        if saved is None:
            actor=roster[name](14,2,self.v,self.seed)
            state=self.start
            incoming=[50]*LIMIT
            last=.5
            actions,bills=[],[]
            for j in range(LIMIT):
                g,h=state[0],state[4]
                x=self.sensor(j,state,last)
                if j:
                    actor.learn(x)
                a=actor.step(x)
                if type(a) is not int or a not in (0,1):
                    raise ValueError("Bad action")
                signed=2*a-1
                for units,lag in zip(self.units(j,signed,g,h),self.delays,strict=True):
                    if j+lag<LIMIT:
                        incoming[j+lag]+=units
                last=int(self.rolls[j]<incoming[j])
                actions.append(str(a))
                bills.append(str(last))
                state=self.advance(j,signed,state)
            actor.learn(self.sensor(LIMIT,state,last))
            saved=["".join(actions),"".join(bills)]
        if len(saved)!=2 or any(len(s)!=LIMIT or set(s)-set("01") for s in saved):
            raise ValueError("Wrong tape")
        self.reprice(saved)
        score=dict(turns=LIMIT,probe_moves=0,earned=100*fmean(map(int,saved[1])),**self.windows(saved))
        return dict(tapes=saved,score=score,probes=[],extra={})
