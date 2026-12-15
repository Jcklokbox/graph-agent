"""One paid stream, not a fresh actor at every change.

Reuse complete Spread and Rain trajectories as environments. Each
source keeps its own random stream and end accounting, including its
usual cutoff on deferred bills. No resetting the agent, its actions
or its coin stream. Only the explicit guided diagnostic has resets.
"""
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
import gzip
import json

from field_panel import worlds
from transfer.postmark import Postmark
from transfer.screened import Screen
from transfer.spread import Spread,PLAN as ORIGINAL
from transfer.yard import Yard


VISITS=(*worlds.TASKS,"stamp","passive")
CASH=("expected","buy","save","deep","joint","table")
FIELDS=("earned","expected","middle","short_hits","before","stamped","fresh",*VISITS,
        *("out_"+k for k in CASH),*("home_"+k for k in CASH),"probe_moves")
PLAN=dict(ORIGINAL,domain="tour",calendars=(0,1,2,3),fields=FIELDS)
TOTAL=2*Spread.count+len(VISITS)*worlds.HORIZON


class Relay:
    """Supply a pending bill with the ACTUAL next frame, never a final dummy.

    The clocks of the two old evaluators differ: both call learn after
    a paid command, but only one asks the next step immediately. Delay
    the forwarding until that step arrives. The very last learn gets
    the ordinary terminal frame. Only one .5 at the start of the life.
    """
    def __init__(self,build,v,seed,assisted=False):
        self.build=build
        self.v=v
        self.seed=seed
        self.actor=None
        self.assisted=assisted
        self.paid=None
        self.pending=False
        self.steps=self.bills=self.openings=0
        self.last=None

    def begin(self,port):
        if not 0<=port<13 or self.pending:
            raise ValueError("Unsettled segment")
        self.port=port
        if self.actor is None or self.assisted:
            coins=self.actor.rng if self.actor is not None else None
            if self.actor is not None:
                self.finish()
            self.actor=self.build(13,2,self.v,self.seed)
            if coins is not None:
                self.actor.rng=coins  # No resampling exploration on reset.
            self.openings+=1

    def frame(self,x,cash):
        if len(x)!=13:
            raise ValueError("Wrong display width")
        bits=(*x[:self.port],*x[self.port+1:])
        return (*bits[:self.v],cash,*bits[self.v:])

    def step(self,x):
        if self.pending:
            raise ValueError("Missing one bill")
        if self.paid is not None:
            actual=self.frame(x,self.paid)
            self.actor.learn(actual)
            self.bills+=1
            self.paid=None
        else:
            if self.steps and not self.assisted:
                raise ValueError("Unpaid splice")
            actual=self.frame(x,.5)
        self.pending=True
        self.steps+=1
        a=self.actor.step(actual)
        if type(a) is not int or a not in (0,1):
            raise ValueError("Bad action")
        return a

    def learn(self,y):
        if not self.pending or self.paid is not None or y[self.port] not in (0,1):
            raise ValueError("Unexpected payment")
        self.paid=y[self.port]
        self.last=self.frame(y,self.paid)
        self.pending=False

    def finish(self):
        if self.pending or self.paid is None:
            raise ValueError("Last step unpaid")
        self.actor.learn(self.last)
        self.bills+=1
        self.paid=None
        if self.steps!=self.bills:
            raise ValueError("Missing settlement")


class Playback:
    def __init__(self,actions):
        self.moves=iter(map(int,actions))

    def step(self,x):
        return next(self.moves)

    def learn(self,y):
        pass


class Tour(Yard):
    home_kind=Spread

    def __init__(self,namespace,area,i,task,law):
        if namespace!=PLAN["namespace"] or i not in PLAN["calendars"]:
            raise ValueError("Wrong calendar")
        self.law=law
        self.details=[]
        self.probe_cpu=0.
        self.i=i
        self.out=Spread(namespace,area,i,task,law)
        self.home=self.home_kind(namespace,area,i+4,task,law)
        if (self.out.sign,self.out.orientation)!=(self.home.sign,self.home.orientation):
            raise ValueError("Price or wiring drift")
        for k in ("order","offset","v"):
            setattr(self.home,k,getattr(self.out,k))
        self.slot=2*i+int(area=="long")
        seed=sha256(f"tour:open:order-1/{area}/{i}".encode()).digest()
        self.order=Random(seed).sample(VISITS,len(VISITS))

    def external(self,name,roster,saved=None):
        relay=None
        assisted=name=="guided"
        if saved is None:
            relay=Relay(roster[name],self.out.v,self.out.seed,assisted)
        def wrap(*unused):
            return relay
        def receipt(key):
            return None if saved is None else saved[key]
        tapes={}
        def service(task,key,v):
            if relay:
                relay.begin(v)
            r=task.external(name,{name:wrap},receipt(key))
            self.probe_cpu+=getattr(task,"probe_cpu",0.)
            tapes[key]=r["tapes"]
            return r["score"]
        out=service(self.out,"out",self.out.v)
        middle=[]
        score=None
        earned=hits=answers=0
        buy={}
        for key in self.order:
            if key=="stamp":
                mark=Postmark("first","set",(self.slot+4)%12,"rain","stamp")
                score=service(mark,"stamp",12)
                middle.append(score["expected"])
                earned+=sum(map(int,tapes[key][1]))
                buy[key]=score["after"]
                continue
            task,branch=("resource","null") if key=="passive" else (key,"live")
            idx=(self.slot+4)%12 if key=="passive" else self.slot
            tape=worlds.Tape("first",idx,task)
            label=f"field:display:one:first:{idx}:{task}"
            if relay:
                relay.begin(12)
            player=relay if relay else Playback(receipt(key)[0])
            r=worlds.play(tape,branch,Screen(player,label,"rain"),name)
            tapes[key]=[r["actions"],r["rewards"]]
            middle.append(100*r["expected"]/worlds.HORIZON)
            earned+=sum(map(int,r["rewards"]))
            buy[key]=100*r["hit"]/r["total"]
            hits+=r["hit"]
            answers+=r["total"]
        if score is None:
            raise ValueError("Missing message")
        home=service(self.home,"home",self.home.v)
        if relay:
            relay.finish()
            if (relay.steps,relay.openings)!=(TOTAL,len(VISITS)+2 if assisted else 1):
                raise ValueError("Unexpected reset or time")
        if saved is not None and saved!=tapes:
            raise ValueError("Changed tape")
        earned+=sum(sum(map(int,tapes[k][1])) for k in ("out","home"))
        expected=(sum(middle)*worlds.HORIZON+(out["expected"]+home["expected"])*Spread.count)/TOTAL
        row=dict(earned=100*earned/TOTAL,expected=expected,middle=fmean(middle),short_hits=100*hits/answers,
                 before=score["before"],stamped=score["stamped"],fresh=score["fresh"],
                 probe_moves=score["probe_moves"]+out["probe_moves"]+home["probe_moves"],
                 turns=TOTAL,**buy)
        for prefix,leg in (("out",out),("home",home)):
            row.update({f"{prefix}_{k}":leg[k] for k in CASH})
        return dict(tapes=tapes,score=row,probes=[],extra={})


def verify_tour(root,plan,key):
    pairs=prefix=0
    for area,i,task,name in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        def fetch(law):
            header,r=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{name}.json.gz").read_bytes()))
            if header!=[key,area,i,task,law,name]:
                raise ValueError("Wrong source")
            return r["tapes"]["out"]
        x,y=fetch("carry"),fetch("trick")
        n=Spread(plan["namespace"],area,i,task,"carry").cut+1
        if x[2]!=y[2] or x[0][:n]!=y[0][:n] or x[1][:n]!=y[1][:n]:
            raise ValueError("First-purchase divergence")
        pairs+=1
        prefix+=n
    return dict(pairs=pairs,through=prefix)
