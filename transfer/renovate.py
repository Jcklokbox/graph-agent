"""Change of sensor dynamics alone, with a gap in joint buying.

The switch is visible through marks in the ordinary stream. The only
offers priced by their value are withheld during the gap. No state,
choice or payment is reset in any history.
"""
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random

from transfer.agency import Agency
from transfer.invite import fraction
from transfer.switchboard import CASES,source,PLAN as BASE


RULES=("positive","negative","same")
FIELDS=tuple("expected earned cash trained initial before before_clash first forecast dispute sole first_round first_conflict late conflict negative positive last_edits".split())
PLAN=dict(BASE,namespace="opportunity:open:renovate-1",domain="renovate",
          laws=tuple(k+s for k,s in product(RULES,("_stay","_turn"))),
          tasks=("passive","active"),fields=FIELDS)


def opposition(door,k,u):
    return door<0 and k!=u


class Renovate(Agency):
    count=8064

    def __init__(self,namespace,area,i,task,law):
        if law not in PLAN["laws"]:
            raise ValueError("No such law")
        rule,mode=law.split("_")
        super().__init__(namespace,area,i,task,rule)
        self.turn=mode=="turn"
        rng=Random(sha256(f"{namespace}/{area}/{i}/pause".encode()).digest())
        j=self.change=self.tickets[384]
        span=rng.randint(72,120)
        for n in self.tickets[384:]:
            if n>=j+span:
                break
            self.trades.remove(n)
            self.stream[n]=(0,*self.stream[n][1:])
        self.tickets=sorted(self.trades)
        if len(self.tickets)<544:
            raise ValueError("Too few tickets")
        self.back=self.count
        self.probe_at=tuple(self.tickets[n] for n in (383,384,543))

    def motion(self,j,c,a):
        return c*a if self.controlled^(self.turn and j>=self.change) else c

    def audit_price(self,answers,correct):
        return dict(dispute=fraction(v for (d,k,u,c),v in correct.items() if opposition(d,k,u)))

    def record(self,period,reports):
        _,first,last=reports
        return dict(initial=period(96,160),before=period(288,384),before_clash=period(288,384,True),
                    first=period(384,385),forecast=first["edits"],dispute=first["dispute"],sole=first["sole"],
                    first_round=period(384,448),first_conflict=period(384,448,True),
                    late=period(448,544),conflict=period(448,544,True),negative=period(448,544,True,-1),
                    positive=period(448,544,True,1),last_edits=last["clash"])


def compare(w,v,x,y):
    j=w.tickets[384]
    if not (72<=j-w.change<=129 and w.change==v.change and
            not (w.trades & set(range(w.change,j))) and
            (w.stream,w.order,w.signs,w.seed,w.tickets,w.rolls,w.cues,w.extra,w.v)==
            (v.stream,v.order,v.signs,v.seed,v.tickets,v.rolls,v.cues,v.extra,v.v)):
        raise ValueError("Unpaired continuation")
    if x[0][:w.change+1]!=y[0][:w.change+1] or x[1][:w.change+1]!=y[1][:w.change+1] or x[2]!=y[2]:
        raise ValueError("Different before physical split")
    _,_,_,_,z,t,d=w.stream[j]
    both,switches=[],[]
    for (b,p,k,u,c),a,h in zip(CASES,x[3],y[3],strict=True):
        if not b:
            continue
        signs=[p*(z if d else t)*source(m.price(j),k,u,m.motion(j,c,p)) for m in (w,v)]
        if (signs[0]!=signs[1])!=(opposition(p,k,u) and w.law!="same"):
            raise ValueError("Wrong dispute")
        if signs[0]==signs[1]:
            switches.append(a!=h)
        else:
            both.append([2*int(a)-1,2*int(h)-1]==signs)
    return [j-w.change,sum(both),len(both),sum(switches),len(switches)]


def paired(root,plan,key):
    rows=[]
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        def read(l):
            h,z=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{l}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,l,m]:
                raise ValueError("Wrong cell")
            return Renovate(plan["namespace"],a,i,t,l),z["tapes"]
        first,prices=read("positive_stay")
        for law in RULES:
            w,x=read(law+"_stay")
            v,y=read(law+"_turn")
            cut=w.opening+1+w.delays[0]
            if prices[0][:cut+1]!=x[0][:cut+1] or prices[1][:cut]!=x[1][:cut]:
                raise ValueError("Commands diverge before price evidence")
            rows.append([a,i,t,law,m,*compare(w,v,x,y)])
    return dict(fields="area index task law method span both opposed changes equal".split(),rows=rows)
