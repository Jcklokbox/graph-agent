"""New lives with short, long and short service, presented without seams.

Use seven fresh Field Panel draws with ten nuisance readings each
before and after a full Passage stream. A new draw every time, not
a reset. The last real bill of one segment arrives with the first
frame of the next; there is no extra paid action between them.
"""
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
import gzip
import json

from field_panel import worlds
from transfer.passage import Passage,FIELDS as LONG,PLAN as BASE
from transfer.tour import Playback


SHORT=worlds.TASKS
FIELDS=(*LONG,"single","lead","tail","lead_hits","tail_hits",
        *("lead_"+t for t in SHORT),*("tail_"+t for t in SHORT))
PLAN=dict(BASE,namespace="opportunity:open:splice-1",domain="splice",
          calendars=tuple(range(4)),laws=("same","positive","negative"),fields=FIELDS)
TOTAL=Passage.count+2*worlds.HORIZON*len(SHORT)


def rng(label):
    return Random(sha256(label.encode()).digest())


class Join:
    def __init__(self,actor,port):
        self.actor=actor
        self.port=port
        self.steps=self.bills=0
        self.cash=.5
        self.last=None

    def step(self,x):
        if self.steps!=self.bills or len(x)!=14:
            raise ValueError("Missing payment")
        v=self.port
        frame=(*x[:v],self.cash,*x[v+1:])
        if self.steps:
            self.actor.learn(frame)
        self.steps+=1
        return self.actor.step(frame)

    def learn(self,y):
        if self.steps!=self.bills+1 or len(y)!=14 or y[self.port] not in (0,1):
            raise ValueError("Unexpected payment")
        self.cash=y[self.port]
        self.bills+=1
        self.last=y

    def finish(self):
        if self.steps!=TOTAL or self.bills!=self.steps:
            raise ValueError("Wrong action count")
        self.actor.learn(self.last)


class Face:
    def __init__(self,reader,label):
        self.reader=reader
        self.noise=rng(label+"/dust")
        order=rng(label+"/order")
        self.ids=order.sample(range(13),13)
        self.mask=[order.randrange(2) for _ in self.ids]
        self.last=None

    def display(self,x):
        bits=(*x[:3],*(self.noise.randrange(2) for _ in range(10)))
        row=[bits[i]^m for i,m in zip(self.ids,self.mask,strict=True)]
        row.insert(self.reader.port,x[3])
        return tuple(row)

    def step(self,x):
        if self.last is not None:
            original,frame=self.last
            if original!=x:
                raise ValueError("Changed field input")
        else:
            frame=self.display(x)
        self.last=None
        return self.reader.step(frame)

    def learn(self,y):
        frame=self.display(y)
        self.last=y,frame
        self.reader.learn(frame)


class Splice(Passage):
    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,task,law)
        self.key=f"{namespace}/{area}/{i}"
        self.i=i

    def external(self,name,roster,saved=None):
        chain=Join(roster[name](14,2,self.v,self.seed),self.v) if saved is None else None
        tapes={}
        performance={}
        h=worlds.HORIZON
        def panel(tag):
            results=[]
            for t in rng(self.key+"/"+tag).sample(SHORT,len(SHORT)):
                code=tag+"_"+t
                tape=worlds.Tape(self.key+"/"+tag,self.i,t)
                actor=Face(chain,self.key+"/"+code) if chain else Playback(saved[code][0])
                r=worlds.play(tape,"live",actor,name)
                tapes[code]=[r["actions"],r["rewards"]]
                performance[code]=100*r["hit"]/r["total"]
                results.append(100*r["expected"]/h)
            performance[tag+"_hits"]=fmean(performance[tag+"_"+t] for t in SHORT)
            performance[tag]=fmean(results)
        panel("lead")
        row=super().external(name,{name:lambda *args:chain},None if chain else saved["long"])
        tapes["long"]=row["tapes"]
        panel("tail")
        if chain:
            chain.finish()
        elif tapes!=saved:
            raise ValueError("Changed receipt")
        score=row["score"]
        score["single"]=score["expected"]
        score["expected"]=(self.count*score["single"]+h*len(SHORT)*(performance["lead"]+performance["tail"]))/TOTAL
        score["earned"]=100*sum(sum(map(int,c[1])) for c in tapes.values())/TOTAL
        score["turns"]=TOTAL
        score.update(performance)
        return dict(tapes=tapes,score=score,probes=[],extra={})


def paired(root,plan,key):
    pairs=span=0
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        def read(law):
            h,z=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,law,m]:
                raise ValueError("Bad receipt")
            return Splice(plan["namespace"],a,i,t,law),z["tapes"]
        u,p=read("positive")
        x,y,*f=p["long"]
        for law in ("same","negative"):
            w,q=read(law)
            b,c,*g=q["long"]
            if (u.key,u.stream,u.extra,u.cues,u.v,u.order,u.signs,u.rolls,u.tickets,u.seed)!=(
                    w.key,w.stream,w.extra,w.cues,w.v,w.order,w.signs,w.rolls,w.tickets,w.seed):
                raise ValueError("Matched stream")
            if any(p["lead_"+k]!=q["lead_"+k] for k in SHORT):
                raise ValueError("Different early responses")
            j=next((k for k,(r,s) in enumerate(zip(y,c,strict=True)) if r!=s),w.count)
            n=sum(step<u.split(law) for step in u.probe_at)
            if j<u.split(law)+1+w.delays[0] or x[:j+1]!=b[:j+1] or f[:n]!=g[:n]:
                raise ValueError("Early divergence")
            span+=min(j+1,u.count)+worlds.HORIZON*len(SHORT)
            pairs+=1
    return dict(pairs=pairs,through=span)
