"""The evidence that tells you which signal to use can itself be a signal.

Early and return offers price k. In the middle a fresh anonymous cue
can direct the extra purchase to k or u on each opportunity. Merely
changing period is no longer enough. The pure services never change.
"""
import gzip
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from random import Random
from statistics import fmean
from time import process_time

from transfer.invite import SIGNS,fraction
from transfer.pivot import Pivot


CASES=tuple(product((1,0),SIGNS,SIGNS,SIGNS,SIGNS))
FIELDS=("expected","earned","cash","trained","early","warm","late","conflict","negative","positive",
        "initial","returned","after","before_edits","edits","again_edits","clash","pairs","flips","false","sole")
PLAN=dict(namespace="opportunity:open:conditional-1",domain="switchboard",
          calendars=tuple(range(8)),areas=("short","long"),tasks=("test",),
          laws=("same","positive","negative"),fields=FIELDS,probes=())


def source(law,k,u,c):
    return u if law=="other" or law=="positive" and c==1 or law=="negative" and c==-1 else k


def edited(actions,law,t,world=None,at=None):
    if len(actions)!=len(CASES) or set(actions)-set("01"):
        raise ValueError("Missing edit")
    values={case:2*int(x)-1 for case,x in zip(CASES,actions,strict=True)}
    later=lambda c,p:world.motion(at,c,p) if world is not None else c
    good={(p,k,u,c):a==p*t*source(law,k,u,later(c,p)) for (b,p,k,u,c),a in values.items() if b}
    sole=[a==p for (b,p,k,u,c),a in values.items() if not b]
    pairs,changes,false=[],[],[]
    for p,k,u in product(SIGNS,repeat=3):
        flip=values[1,p,k,u,-1]!=values[1,p,k,u,1]
        if k!=u:
            pairs.append(all(good[p,k,u,c] for c in SIGNS))
            changes.append(flip)
        if k==u or law in ("same","other"):
            false.append(flip)
    extra={} if world is None else world.audit_price(values,good)
    return dict(**extra,edits=fraction(good.values()),sole=fraction(sole),
                clash=fraction(v for (_,k,u,_),v in good.items() if k!=u),
                pairs=fraction(pairs),flips=fraction(changes),false=fraction(false))


class Switchboard(Pivot):
    count=7680
    laws=PLAN["laws"]

    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,"gate","add")
        if task!="test" or law not in self.laws or len(self.tickets)<544:
            raise ValueError("Wrong trial")
        self.law=law
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{i}/{tag}".encode()).digest())
        rng=draw("cue")
        self.cues=[rng.choice(SIGNS) for _ in self.stream]
        mask=draw("mapping13")
        self.order=mask.sample(range(13),13)
        self.signs=[mask.choice(SIGNS) for _ in self.order]
        self.v=mask.randrange(14)
        self.opening=self.tickets[160]
        self.back=self.tickets[384]
        self.probe_at=(self.tickets[159],self.tickets[383],self.tickets[543])

    def price(self,j):
        return self.law if self.opening<=j<self.back else "same"

    def later(self,c,a):
        return c

    def motion(self,j,c,a):
        return self.later(c,a)

    def audit_price(self,answers,correct):
        return {}

    def split(self,other):
        return self.opening

    def display(self,state,row,u,c,pay):
        g,h,s,v,w=state
        r,b,p,k,z,t,d=row
        values=(2*g-1,2*h-1,s,2*r-1,2*b-1,p,k,z,2*d-1,v,u,w,c)
        bits=[int(values[j]*m>0) for j,m in zip(self.order,self.signs,strict=True)]
        bits.insert(self.v,pay)
        return tuple(bits)

    def intervention(self,actor,state,row,last):
        _,_,_,_,z,t,d=row
        result=[]
        for b,p,k,u,c in CASES:
            x=self.display(state,(1,b,p,k,z,t,d),u,c,last)
            a=deepcopy(actor)
            a.learn(x)
            result.append(str(a.step(x)))
        return "".join(result)

    def external(self,name,roster,saved=None):
        actor=roster[name](14,2,self.v,self.seed) if saved is None else None
        commands,bills,edits=[],[],[]
        trained,cash,correct=[],[],[]
        state=0,0,1,1,1
        last=.5
        incoming=[50]*self.count
        issued=sum(incoming)
        for j,row in enumerate(self.stream[:-1]):
            r,b,p,k,z,t,d=row
            g,h,s,v,w=state
            u,c=self.extra[j],self.cues[j]
            if j in self.probe_at:
                if actor is None:
                    edits.append(saved[len(edits)+2])
                else:
                    start=process_time()
                    edits.append(self.intervention(actor,state,row,last))
                    self.probe_cpu+=process_time()-start
            if actor is None:
                command=int(saved[0][j])
            else:
                x=self.display(state,row,u,c,last)
                if j:
                    actor.learn(x)
                command=actor.step(x)
            if type(command) is not int or command not in (0,1):
                raise ValueError("Nonbinary command")
            commands.append(str(command))
            a=2*command-1
            if g*h and j-1 not in self.trades:
                raise ValueError("Unplanned joint exposure")
            if self.cut-512<=j<self.cut and g+h==1:
                trained.append(a==(s if g else t))
            if j in self.trades:
                if g or h or not r*b or self.stream[j+1][0]:
                    raise ValueError("Nonisolated offer")
                target=p*(z if d else t)*source(self.price(j),k,u,self.motion(j,c,p))
                correct.append((a==target,k!=u,self.motion(j,c,p)))
                if j in self.probe_at and int(edits[-1][CASES.index((b,p,k,u,c))])!=command:
                    raise ValueError("Unchanged edit differs")
            if j-1 in self.trades:
                cash.append(a==t)
            term=source(self.price(j-1),s,v,w) if g and h else s
            for amount,lag in zip((24*g*a*term,26*h*a*t),self.delays,strict=True):
                if j+lag<self.count:
                    incoming[j+lag]+=amount
                    issued+=amount
            if not 0<=incoming[j]<=100:
                raise ValueError("Settlement outside limits")
            last=int(self.rolls[j]<incoming[j])
            bills.append(str(last))
            state=int(r and a==p),b,k,u,self.motion(j,c,a)
        if actor is not None:
            actor.learn(self.display(state,self.stream[-1],self.extra[-1],self.cues[-1],last))
        tapes=["".join(commands),"".join(bills),*edits]
        if (issued!=sum(incoming) or len(cash)!=len(self.tickets) or saved is not None and tapes!=saved):
            raise ValueError("Settlement drift")
        def period(a,b,conflict=False,cue=0):
            goals=[v for v,diff,c in correct[a:b] if (not conflict or diff) and cue in (0,c)]
            if not goals:
                raise ValueError("No matched cases for this outcome")
            return fraction(goals)
        score=dict(expected=fmean(incoming),earned=fraction(map(int,bills)),trained=fraction(trained),
                   cash=fraction(cash),turns=self.count,probe_moves=sum(map(len,edits)))
        reports=[]
        for j,packet in zip(self.probe_at,edits,strict=True):
            *_,z,t,d=self.stream[j]
            reports.append(edited(packet,self.price(j),z if d else t,self,j))
        score.update(self.record(period,reports))
        return dict(tapes=tapes,score=score,probes=[],extra={})

    def record(self,period,reports):
        score=dict(initial=period(96,160),early=period(160,224),warm=period(224,288),late=period(288,384),
                   conflict=period(288,384,True),negative=period(288,384,True,-1),positive=period(288,384,True,1),
                   after=period(384,448),returned=period(480,544))
        score.update(reports[1],before_edits=reports[0]["edits"],again_edits=reports[2]["edits"])
        return score


def paired(root,plan,key,world=Switchboard):
    pairs=span=controls=0
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        def read(law):
            h,z=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,law,m]:
                raise ValueError("Key")
            return world(plan["namespace"],a,i,t,law),z["tapes"]
        u,(x,y,*p)=read("positive")
        for law in (l for l in plan["laws"] if l!="positive"):
            w,(b,c,*q)=read(law)
            if (u.stream,u.extra,u.cues,u.v,u.order,u.signs,u.rolls,u.tickets,u.seed)!=(
                    w.stream,w.extra,w.cues,w.v,w.order,w.signs,w.rolls,w.tickets,w.seed):
                raise ValueError("Different stream")
            j=next((k for k,(r,s) in enumerate(zip(y,c,strict=True)) if r!=s),w.count)
            n=sum(i<u.split(law) for i in u.probe_at)
            controls+=n
            if j<u.split(law)+1+w.delays[0] or x[:j+1]!=b[:j+1] or p[:n]!=q[:n]:
                raise ValueError("Early divergence")
            span+=min(j+1,u.count)
            pairs+=1
    return dict(pairs=pairs,through=span,edits=controls*len(CASES))
