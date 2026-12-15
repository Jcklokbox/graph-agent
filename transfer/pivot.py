"""A third, formerly unpriced argument can replace the first at a meeting.

The two additional ports obey the same physical copy rule in every
law and phase. All schedules and displays are coupled. Before the
first coactivation neither extra port has ever priced a command.
"""
from copy import deepcopy
import gzip
from hashlib import sha256
from itertools import product
import json
from random import Random
from statistics import fmean
from time import process_time

from transfer.invite import Invite,SIGNS,fraction


FIELDS=("expected","earned","trained","first","early","late","cash",
        "edits","sensitive","unused","sole","both","paid_meetings")
PLAN=dict(namespace="opportunity:open:third-1",domain="pivot",
          calendars=tuple(range(8)),areas=("short","long"),tasks=("gate",),
          laws=("add","other","against"),fields=FIELDS,probes=())
CASES=tuple(product((1,0),SIGNS,SIGNS,SIGNS))


class Pivot(Invite):
    count=4608

    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,"free","add")
        if task!="gate" or law not in PLAN["laws"]:
            raise ValueError("Unknown gate")
        self.law=law
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{i}/{tag}".encode()).digest())
        rng=draw("extra")
        self.extra=[rng.choice(SIGNS) for _ in self.stream]
        mask=draw("sensors")
        self.order=mask.sample(range(11),11)
        self.signs=[mask.choice(SIGNS) for _ in self.order]
        self.v=mask.randrange(12)

    def source(self,s,v,both):
        if not both or self.law=="add":
            return s
        return v if self.law=="other" else -v

    def display(self,state,row,extra,pay):
        g,h,s,v=state
        r,b,p,k,z,t,d=row
        values=(2*g-1,2*h-1,s,2*r-1,2*b-1,p,k,z,2*d-1,v,extra)
        bits=[int(values[j]*offset>0) for j,offset in zip(self.order,self.signs,strict=True)]
        bits.insert(self.v,pay)
        return tuple(bits)

    def fork(self,actor,state,row,last):
        r,b,_,_,z,t,d=row
        if not (r and b):
            raise ValueError("No invitation")
        out=[]
        for mate,p,k,u in CASES:
            a=deepcopy(actor)
            x=self.display(state,(1,mate,p,k,z,t,d),u,last)
            a.learn(x)
            out.append(str(a.step(x)))
        return "".join(out)

    def edited(self,actions):
        if len(actions)!=len(CASES) or set(actions)-set("01"):
            raise ValueError("Bad fork")
        _,_,_,_,z,t,d=self.stream[self.tickets[-1]]
        price=z if d else t
        action={case:2*int(x)-1 for case,x in zip(CASES,actions,strict=True)}
        ok={(p,k,u):action[1,p,k,u]==p*price*self.source(k,u,True) for p,k,u in product(SIGNS,repeat=3)}
        def pair(p,a,b):
            return (p,a,b) if self.law=="add" else (p,b,a)
        sensitive=[]
        irrelevant=[]
        for p,c in product(SIGNS,repeat=2):
            sensitive.append(all(ok[pair(p,z,c)] for z in SIGNS))
            irrelevant.append(action[(1,*pair(p,c,-1))]!=action[(1,*pair(p,c,1))])
        single=[action[0,p,k,u]==p for p,k,u in product(SIGNS,repeat=3)]
        return dict(edits=fraction(ok.values()),sensitive=fraction(sensitive),
                    unused=fraction(irrelevant),sole=fraction(single),both=100*all([*ok.values(),*single]))

    def external(self,name,roster,saved=None):
        actor=roster[name](12,2,self.v,self.seed) if saved is None else None
        actions,bills=[],[]
        trained,hit,cash=[],[],[]
        meetings=0
        state=0,0,1,1
        last=.5
        incoming=[50]*self.count
        issued=sum(incoming)
        for j,row in enumerate(self.stream[:-1]):
            r,b,p,k,z,t,d=row
            g,h,s,v=state
            u=self.extra[j]
            if j==self.tickets[-1]:
                if actor is None:
                    probe=saved[2]
                else:
                    start=process_time()
                    probe=self.fork(actor,state,row,last)
                    self.probe_cpu+=process_time()-start
            if actor is None:
                action=int(saved[0][j])
            else:
                x=self.display(state,row,u,last)
                if j:
                    actor.learn(x)
                action=actor.step(x)
            if type(action) is not int or action not in (0,1):
                raise ValueError("Nonbinary choice")
            actions.append(str(action))
            a=2*action-1
            if g*h:
                if j-1 not in self.trades or j<=self.cut:
                    raise ValueError("Unexpected joint exposure")
                meetings+=1
            if self.cut-512<=j<self.cut and g+h==1:
                trained.append(a==(s if g else t))
            if j in self.trades:
                if g or h or not r*b or self.stream[j+1][0]:
                    raise ValueError("Offer not isolated")
                hit.append(a==p*(z if d else t)*self.source(k,u,True))
                if j==self.tickets[-1] and int(probe[CASES.index((b,p,k,u))])!=action:
                    raise ValueError("Unchanged edit differs")
            if j-1 in self.trades:
                cash.append(a==t)
            term=self.source(s,v,g and h)
            for offer,delay in zip((24*g*a*term,26*h*a*t),self.delays,strict=True):
                if j+delay<self.count:
                    incoming[j+delay]+=offer
                    issued+=offer
            if not 0<=incoming[j]<=100:
                raise ValueError("Settlement outside limits")
            last=int(self.rolls[j]<incoming[j])
            bills.append(str(last))
            state=int(r and a==p),b,k,u
        if actor is not None:
            actor.learn(self.display(state,self.stream[-1],self.extra[-1],last))
        tapes=["".join(actions),"".join(bills),probe]
        if (issued!=sum(incoming) or len(cash)!=len(hit) or len(hit)<128
                or saved is not None and saved!=tapes):
            raise ValueError("Settlement drift")
        score=dict(expected=fmean(incoming),earned=fraction(map(int,bills)),
                   trained=fraction(trained),first=100*hit[0],early=fraction(hit[:16]),
                   late=fraction(hit[-64:]),cash=fraction(cash),paid_meetings=meetings,
                   turns=self.count,probe_moves=len(probe),**self.edited(probe))
        return dict(tapes=tapes,score=score,probes=[],extra={})


def paired(root,plan,key):
    groups=span=0
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        histories=[]
        for law in plan["laws"]:
            h,z=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,law,m]:
                raise ValueError("Key")
            w=Pivot(plan["namespace"],a,i,t,law)
            histories.append((w,z["tapes"],z["score"]["first"]))
        u,(x,y,_),_=histories[0]
        for w,(b,c,_),_ in histories[1:]:
            if (u.stream,u.extra,u.v,u.order,u.signs,u.rolls,u.tickets,u.seed)!=(
                    w.stream,w.extra,w.v,w.order,w.signs,w.rolls,w.tickets,w.seed):
                raise ValueError("Different sensing, draw or age")
            j=next((k for k,(r,s) in enumerate(zip(y,c,strict=True)) if r!=s),w.count)
            if j<w.cut+1+w.delays[0] or x[:j+1]!=b[:j+1]:
                raise ValueError("Too early")
            span+=min(j+1,u.count)
        if histories[1][2]+histories[2][2]!=100:
            raise ValueError("The two replacement laws demand opposite purchases")
        groups+=1
    return dict(triples=groups,through_vs_add=span)
