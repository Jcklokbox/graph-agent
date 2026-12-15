"""Small interface to the Retarget research prototype, not graph_agent.Agent.

No environment, no study imports or task labels. One anonymous binary
frame with a scalar payment coordinate, one binary response per tick.
Record an explanation of this choice now, before it can be paid.
"""
from math import isclose

from transfer.retarget import Retarget


def port(i,v):
    return i+int(i>=v)


def source(column,width,value_index):
    frame,i=divmod(column,width)
    if frame<2:
        time=("now","previous")[frame]
    else:
        q,b=divmod(frame-2,2)
        time=f"last prior sensor[{port(q,value_index)}]={b} (16 frames)"
    return f"sensor[{port(i,value_index)}] at {time}"


def capture(actor):
    """Record issued terms, not a causal interpretation or calibrated reward."""
    if type(actor) is not Retarget or actor.pending is None:
        raise ValueError("Capture Retarget only, after step and before learn")
    d=actor.last_decision
    bits,signed,address,m=actor.pending
    if (signed+1)//2!=d.action or d.mean!=m:
        raise ValueError("Different recorded decision")
    terms=[]
    for group,values in (("long",actor.links),("recalled",actor.loans)):
        for q in values:
            if not q.lag:
                continue
            condition=f"sensor[{port(q.gate,actor.v)}]={(q.polarity+1)//2}" if q.polarity else "any"
            terms.append(dict(origin=group,reading=source(q.column,actor.d,actor.v),
                              when=condition,delay=q.lag,price=q.price,offered=q.quote(address)))
    supported=d.delayed
    proposed=sum(t["offered"] for t in terms)
    if not isclose(proposed,supported,abs_tol=1e-11) and supported:
        raise ValueError("Not a veto or the quoted delayed total")
    return dict(tick=actor.steps+1,payment_sensor=actor.v,action=d.action,
                chance_of_one=(1+m)/2,current_source=d.basis,
                current=d.current,delayed=d.delayed,access=d.access,
                total=d.total,delayed_offers=terms)


class Stream:
    def __init__(self,n_inputs,value_index,seed=0):
        if (type(n_inputs) is not int or type(value_index) is not int
                or not 2<=n_inputs<=17 or not 0<=value_index<n_inputs):
            raise ValueError("Use one to sixteen binary sensors and one payment port")
        self.actor=Retarget(n_inputs,2,value_index,seed)

    def __call__(self,frame):
        actor=self.actor
        row=tuple(frame)
        if (len(row)!=actor.d+1 or not 0<=row[actor.v]<=1 or
                any(x not in (0,1) for i,x in enumerate(row) if i!=actor.v)):
            raise ValueError("One bounded payment and binary readings required")
        if actor.pending is not None:
            actor.learn(row)
        return actor.step(row)

    def decision(self):
        return capture(self.actor)
