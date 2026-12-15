"""Two arguments swap relevance and may exchange back in one history.

The old and new purchases are physically identical. Only a delayed
payment changes. The unpaid signal may independently become sticky.
No learner receives a marker, date, treatment or an edited history.
"""
import gzip
from hashlib import sha256
from itertools import product
import json
from random import Random
from statistics import fmean
from time import process_time

from transfer.invite import fraction
from transfer.pivot import Pivot,CASES


STAGES=("initial","middle","end")
FIELDS=("expected","earned","trained","cash","sole")+tuple(
    f"{s}_{k}" for s in STAGES for k in
    ("early","next","late","conflict","table","unused","clean"))
PLAN=dict(namespace="opportunity:open:change-1",domain="exchangeback",
          calendars=tuple(range(8)),areas=("short","long"),tasks=("plain","drift"),
          laws=("unchanged","once","return"),fields=FIELDS,probes=())


def uses_extra(law,part):
    return part==1 and law!="unchanged" or part==2 and law=="once"


def right(p,k,u,t,extra):
    return p*t*(u if extra else k)


def edited(actions,extra,t):
    if len(actions)!=len(CASES) or set(actions)-set("01"):
        raise ValueError("Bad intervention")
    actions={key:2*int(x)-1 for key,x in zip(CASES,actions,strict=True)}
    joint=[a==right(p,k,u,t,extra) for (b,p,k,u),a in actions.items() if b]
    sole=[a==p for (b,p,k,u),a in actions.items() if not b]
    pairs=[]
    for p,v in product((-1,1),repeat=2):
        def answer(j):
            return actions[1,p,j,v] if extra else actions[1,p,v,j]
        pairs.append(answer(-1)!=answer(1))
    return fraction(joint),fraction(pairs),fraction(sole),100*all(joint+sole)


class ExchangeBack(Pivot):
    count=7680

    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,"gate","add")
        if task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Unknown change")
        self.law=law
        if len(self.tickets)<480:
            raise ValueError("Short history")
        self.starts=(self.tickets[0],self.tickets[160],self.tickets[320])
        self.ends=(self.tickets[159],self.tickets[319],self.tickets[-1])
        if task=="drift":
            rng=Random(sha256(f"{namespace}/{area}/{i}/stick".encode()).digest())
            for j in range(self.starts[1],self.starts[2]):
                if rng.randrange(4):
                    self.extra[j]=self.extra[j-1]

    def part(self,j):
        return int(j>=self.starts[1])+int(j>=self.starts[2])

    def external(self,name,roster,saved=None):
        actor=roster[name](12,2,self.v,self.seed) if saved is None else None
        commands,bills,edits=[],[],[]
        trained,cash=[],[]
        correct=[[] for _ in STAGES]
        state=0,0,1,1
        last=.5
        incoming=[50]*self.count
        issued=sum(incoming)
        for j,row in enumerate(self.stream[:-1]):
            r,b,p,k,z,t,d=row
            g,h,s,v=state
            u=self.extra[j]
            part=self.part(j)
            if j in self.ends:
                if actor is None:
                    edits.append(saved[2+part])
                else:
                    start=process_time()
                    edits.append(self.fork(actor,state,row,last))
                    self.probe_cpu+=process_time()-start
            if actor is None:
                command=int(saved[0][j])
            else:
                x=self.display(state,row,u,last)
                if j:
                    actor.learn(x)
                command=actor.step(x)
            if type(command) is not int or command not in (0,1):
                raise ValueError("Nonbinary choice")
            commands.append(str(command))
            a=2*command-1
            if g*h and j-1 not in self.trades:
                raise ValueError("Unexpected joint exposure")
            if self.cut-512<=j<self.cut and g+h==1:
                trained.append(a==(s if g else t))
            if j in self.trades:
                if g or h or not r*b or self.stream[j+1][0]:
                    raise ValueError("Nonisolated offer")
                target=right(p,k,u,z if d else t,uses_extra(self.law,part))
                correct[part].append((a==target,k!=u))
                if j in self.ends and int(edits[part][CASES.index((b,p,k,u))])!=command:
                    raise ValueError("Unchanged edit differs")
            if j-1 in self.trades:
                cash.append(a==t)
            swapped=g*h and uses_extra(self.law,self.part(j-1))
            term=v if swapped else s
            for amount,lag in zip((24*g*a*term,26*h*a*t),self.delays,strict=True):
                if j+lag<self.count:
                    incoming[j+lag]+=amount
                    issued+=amount
            if not 0<=incoming[j]<=100:
                raise ValueError("Settlement outside limits")
            last=int(self.rolls[j]<incoming[j])
            bills.append(str(last))
            state=int(r and a==p),b,k,u
        if actor is not None:
            actor.learn(self.display(state,self.stream[-1],self.extra[-1],last))
        tapes=["".join(commands),"".join(bills),*edits]
        if (issued!=sum(incoming) or len(cash)!=len(self.tickets)
                or saved is not None and tapes!=saved):
            raise ValueError("Settlement drift")
        score=dict(expected=fmean(incoming),earned=fraction(map(int,bills)),
                   trained=fraction(trained),cash=fraction(cash),
                   turns=self.count,probe_moves=sum(map(len,edits)))
        single=[]
        for i,tag in enumerate(STAGES):
            hits=correct[i]
            if len(hits)<160:
                raise ValueError("Incomplete")
            for k,group in zip(("early","next","late"),(hits[:48],hits[48:112],hits[-48:]),strict=True):
                score[f"{tag}_{k}"]=fraction(x for x,_ in group)
            score[f"{tag}_conflict"]=fraction(x for x,diff in hits[-48:] if diff)
            *_,z,t,d=self.stream[self.ends[i]]
            table,unused,sole,clean=edited(edits[i],uses_extra(self.law,i),z if d else t)
            score[f"{tag}_table"]=table
            score[f"{tag}_unused"]=unused
            score[f"{tag}_clean"]=clean
            single.append(sole)
        score["sole"]=fmean(single)
        return dict(tapes=tapes,score=score,probes=[],extra={})


def paired(root,plan,key):
    comparisons=span=controls=0
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        def read(law):
            h,z=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,law,m]:
                raise ValueError("Key")
            return ExchangeBack(plan["namespace"],a,i,t,law),z["tapes"]
        u,(x,y,*p)=read("return")
        for stage,law in enumerate(("unchanged","once"),start=1):
            w,(b,c,*q)=read(law)
            if (u.stream,u.extra,u.v,u.order,u.signs,u.rolls,u.tickets,u.seed)!=(
                    w.stream,w.extra,w.v,w.order,w.signs,w.rolls,w.tickets,w.seed):
                raise ValueError("Different sensing, draw or age")
            j=next((k for k,(r,s) in enumerate(zip(y,c,strict=True)) if r!=s),w.count)
            if j<w.starts[stage]+1+w.delays[0] or x[:j+1]!=b[:j+1] or p[:stage]!=q[:stage]:
                raise ValueError("Early divergence")
            span+=min(j+1,u.count)
            controls+=stage
            comparisons+=1
    return dict(pairs=comparisons,through=span,edits=controls*len(CASES))
