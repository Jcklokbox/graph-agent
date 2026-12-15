"""A research worker with no world or grading imports.

One call per tick: action = worker(frame). Or use the two-phase
protocol step(frame), learn(next_frame), step(next_frame), ...
The one scalar payment port is known; every other input and the
action are binary. No reset, law, target, role, or task switch.
Not the default graph_agent.Agent.
"""
from math import isclose,isfinite
from numbers import Real

from transfer.coherent import LongList
from transfer.station import port,source


class Worker(LongList):
    def __init__(self,n_inputs,n_actions,value_index,seed=0,*,batched=False):
        if (type(n_inputs) is not int or not 2<=n_inputs<=17
                or type(value_index) is not int or not 0<=value_index<n_inputs
                or type(n_actions) is not int or n_actions!=2 or type(batched) is not bool):
            raise ValueError("Expected 1..16 binary sensors, one payment and two actions")
        super().__init__(n_inputs,n_actions,value_index,seed)
        if batched:
            from transfer.roller import fast
            self.map.builder=fast

    def frame(self,x):
        values=tuple(x)
        if len(values)!=self.d+1:
            raise ValueError("Wrong frame length")
        bill=values[self.v]
        if not isinstance(bill,Real) or not 0<=bill<=1 or not isfinite(bill):
            raise ValueError("Bounded scalar payment required")
        if any(v not in (0,1) for j,v in enumerate(values) if j!=self.v):
            raise ValueError("Binary sensors required")
        return tuple(float(v) if j==self.v else int(v) for j,v in enumerate(values))

    def step(self,x):
        return super().step(self.frame(x))

    def learn(self,y):
        super().learn(self.frame(y))

    def __call__(self,frame):
        x=self.frame(frame)
        if self.pending is not None:
            super().learn(x)
        return super().step(x)

    def gain(self,bits):
        self.projected=super().gain(bits)
        return self.projected

    def decision(self):
        """Explain a pending action without refitting, payment or a new coin."""
        if self.pending is None:
            raise ValueError("Call after a decision and before its payment")
        _,action,address,mean=self.pending
        def when(j,s):
            return f"sensor[{port(j,self.v)}]={(s+1)//2}" if s else "any"
        terms=[]
        for q in self.links:
            paired=getattr(q,"together",q.price)!=q.price
            terms.append(dict(delay=q.lag,reading=source(q.column,self.d,self.v),
                              when=when(q.gate,q.polarity),price=q.price,
                              partner=when(q.partner,q.sign) if paired else None,
                              together=q.together if paired else None,
                              offered=q.quote(address)))
        today=sum(row["offered"] for row in terms)
        total=today+self.projected
        if not isclose(mean,self.bonus*((total>0)-(total<0)),abs_tol=1e-12):
            raise ValueError("Inconsistent bid")
        return dict(tick=self.steps+1,action=(action+1)//2,chance_of_one=(1+mean)/2,
                    payment_sensor=self.v,current=today,access=self.projected,
                    total=total,terms=terms)
