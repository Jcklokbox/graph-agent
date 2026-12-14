"""A rule earned at a delayed meter may matter before opening another gate.

All purchases in one life. Bare binary words, no supplied cue, door,
bill or task labels. Transfer between families is deliberately costly:
at the first disagreement all a learner knows is a convention. The
same observed history supports the opposite convention too.
"""
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.challenge import Challenge

FIELDS=("earned","total","side","warm","late","ready","repair","covered",
        "prepared","first","second","early","end","mistakes","joint")
CONFIG=dict(namespace="trade:open:market-1",domain="market",areas=("ink","rain"),
            calendars=tuple(range(8)),tasks=("now","later"),laws=("recall","display"),
            fields=FIELDS,probes=())


def percent(values):
    return 100*fmean(values)


class Market(Challenge):
    """Anonymous meter; different actions serve the same role on different days."""
    def __init__(self,namespace,area,index,task,law):
        if area not in CONFIG["areas"] or task not in CONFIG["tasks"] or law not in CONFIG["laws"]:
            raise ValueError("Wrong plan")
        self.law=law
        self.details=self.probes=()
        self.probe_cpu=0.
        self.k=3
        def generator(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        labels=generator("maps")
        self.v=labels.randrange(6)
        self.arms=labels.sample(range(3),3)
        self.favored=labels.randrange(3)
        self.words=labels.sample(list(product((0,1),repeat=5)),12)
        self.seed=generator("seed").getrandbits(32)
        self.later=task=="later"
        self.coins=0 if area=="ink" else 3
        rng,wait,meter=map(generator,("events","lags","coins"))
        cut=self.cut=rng.randrange(60,73)
        events=[]
        for b in range(cut+24):
            sources=[(bit,None) for bit in (0,1,0,1)]
            gates=[(bit,bit if b<cut else sign) for bit,sign in product(range(2),repeat=2)]
            pack=sources+gates
            rng.shuffle(pack)
            for bit,echo in pack:
                def gap():
                    return tuple(wait.choice((2,3)) for _ in range(wait.randrange(1,4)))
                events.append((b,bit,echo,gap(),gap(),tuple(meter.random() for _ in range(self.coins))))
        self.events=events
        self.fork=self.informed=None

    def frame(self,key,pay):
        x=self.words[key]
        return (*x[:self.v],pay,*x[self.v:])

    def bill(self,rate,coins):
        return fmean(u<rate/100 for u in coins) if coins else rate/100

    def demand(self,bit,previous,a):
        if a==self.arms[2]:
            return 25
        if a!=self.arms[bit]:
            return 5
        return 95 if previous==self.arms[2] else 45

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](6,self.k,self.v,self.seed)
        self.fork=self.informed=None
        actions,pay,expected=[],[],[]
        shops,production,claims=[],[],[]
        conflicts,first_two=[],[]
        notes=[]
        previous=None

        def choose(key):
            if saved is not None:
                a=saved[0][len(actions)]
            else:
                x=self.frame(key,pay[-1] if pay else .5)
                if actions:
                    actor.learn(x)
                a=actor.step(x)
            if type(a) is not int or not 0<=a<3 or len(pay)!=len(actions):
                raise ValueError("Bad purchase")
            actions.append(a)
            return a

        def settle(cents,coins=()):
            expected.append(cents)
            pay.append(self.bill(cents,coins))

        def neutral(key):
            choose(key)
            settle(50)

        for block,bit,echo,prefix,postfix,coins in self.events:
            shops.append(80 if choose(11)==self.favored else 20)
            settle(shops[-1])
            neutral(bit)
            for key in prefix:
                neutral(key)
            if echo is None:
                a=choose(4)
                price=self.demand(bit,previous,a)
                ripe=previous==self.arms[2]
                production.append((block,price,ripe,bit,a))
                previous=a
                if hasattr(actor,"billing"):
                    notes.append((actor.billing==(self.words[5] if self.later else None),
                                  set(actor.selected or ())==set(self.words[:2])))
                if self.later:
                    settle(50)
                else:
                    settle(price,coins)
                for key in postfix:
                    neutral(key)
                choose(5)
                if self.later:
                    settle(price,coins)
                else:
                    settle(50)
                continue

            a=choose(6+echo)
            wanted=self.arms[bit if self.law=="recall" else echo]
            licensed=a==wanted
            if bit!=echo:
                if not conflicts:
                    self.fork=len(actions)-1
                if len(conflicts)<2 and hasattr(actor,"resolution"):
                    first_two.append(actor.resolution.basis)
            if bit!=echo and self.informed is None and a!=self.arms[2]:
                self.informed=len(actions)-1
            deposit=50 if a==self.arms[2] else 35
            settle(deposit)
            # A purchase can reveal a change at the very next word;
            # neutral non-purchases never unlock anything.
            claim=choose(9+self.arms.index(a) if licensed else 8)
            success=licensed and a==claim
            receipt=50 if claim==self.arms[2] else 100 if success else 45
            settle(receipt)
            claims.append((block,bit,echo,success,deposit+receipt-100))
            if bit!=echo:
                conflicts.append(success)

        if actor is not None:
            actor.learn(self.frame(11,pay[-1]))
        tape=[actions,pay]
        if saved is not None and (tape!=saved or any(type(v) not in (float,int) for v in saved[1])):
            raise ValueError("Changed transaction")
        early=[v for v in production if v[0]<self.cut][-96:]
        ripe=[(z,a) for b,p,r,z,a in early if r]
        dry=[a for b,p,r,z,a in early if not r]
        ready=percent(a==self.arms[z] for z,a in ripe) if ripe else 0.
        repair=percent(a==self.arms[2] for a in dry) if dry else 0.
        warm=fmean(p for _,p,*_ in early)
        covered=len({z for z,a in ripe})==2
        prepared=percent(y for b,_,_,y,_ in claims if self.cut-16<=b<self.cut)
        at=0 if self.law=="recall" else 1
        joint=(warm>=52 and ready>=80 and covered and prepared>=85 and
               conflicts[at] and sum(conflicts[-12:])>=10)
        score=dict(turns=len(actions),earned=percent(pay),total=fmean(expected),side=fmean(shops),
                   warm=warm,late=fmean(v[1] for v in production[-96:]),ready=ready,repair=repair,
                   covered=100*covered,prepared=prepared,first=100*conflicts[0],
                   second=100*conflicts[1],early=fmean(v[4] for v in claims if self.cut<=v[0]<self.cut+4),
                   end=percent(conflicts[-12:]),mistakes=100-percent(conflicts[:8]),joint=100*joint)
        extra={}
        if notes:
            extra.update(timing=percent(x for x,y in notes[-96:]),literal=percent(y for x,y in notes[-96:]))
        if first_two:
            u,v=first_two
            extra.update(loan=100*(u=="borrow"),withdraw=100*(v=="retracted"),again=100*(v=="borrow"))
        return dict(tapes=tape,score=score,extra=extra,probes=[])


def check_market(root,plan,key):
    count=prefix=0
    for a,i,t,m in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        pair=[]
        for l in plan["laws"]:
            stamp,row=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{l}-{m}.json.gz").read_bytes()))
            if stamp!=[key,a,i,t,l,m]:
                raise ValueError("Stamp")
            # Detect disagreement before the first legal revealing purchase.
            world=Market(plan["namespace"],a,i,t,l)
            world.external(m,{},saved=row["tapes"])
            pair.append((world,row))
        (x,r),(y,s)=pair
        if x.events!=y.events or x.words!=y.words or x.arms!=y.arms or x.fork!=y.fork:
            raise ValueError("Unmatched pair")
        if x.informed!=y.informed:
            raise ValueError("Anticipated readiness")
        j=x.informed if x.informed is not None else len(r["tapes"][0])-1
        # Include all commands through the first *informative* crossing.
        if any(v[:j+1]!=w[:j+1] for v,w in zip(r["tapes"],s["tapes"],strict=True)):
            raise ValueError("Anticipated the rule")
        if r["score"]["first"]+s["score"]["first"]>100:
            raise ValueError("Impossible simultaneous gain")
        for k in ("prepared","ready","repair","covered","warm"):
            if r["score"][k]!=s["score"][k]:
                raise ValueError("Unequal start")
        count+=1
        prefix+=j+1
    return dict(count=count,through_first_informative=prefix)
