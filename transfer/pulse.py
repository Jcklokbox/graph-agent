"""Do two purchases have to compete for ownership of one binary receipt?

The two effects can arrive in one payment, or the hidden schedule
separates them. No action-independent station or neutral time. Every
paid choice can affect two future bills. Twin histories share inputs
and coins up to and beyond the first action revealing the change.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random
from statistics import fmean
from time import process_time

from transfer.challenge import Challenge

VECTORS=tuple(product(range(2),repeat=4))
FIELDS=("earned","expected","oracle","regret","post","late","solo_a","solo_b",
        "early_b","both","all","read_a","read_b","read_both","probe_moves","share")
PLAN=dict(namespace="pulse:open:mixed-1",areas=("fast","slow"),domain="pulse",
          calendars=tuple(range(4)),tasks=("apart","mixed"),laws=("hold","flip"),
          fields=FIELDS,probes=())


class Pulse(Challenge):
    count=4096
    noise=0

    def __init__(self,namespace,area,index,task,law):
        if area not in PLAN["areas"] or task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Wrong pulse condition")
        self.law=law
        self.probes=self.details=()
        self.probe_cpu=0.
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        self.seed=draw("agent").getrandbits(32)
        self.cut=draw("cut").randint(7*self.count//16,self.count//2)
        self.delays=(3,11) if area=="fast" else (11,3)
        da,db=self.delays
        self.width=4+self.noise
        labels=draw("labels")
        self.v=labels.randrange(self.width+1)
        self.offset=tuple(labels.randrange(2) for _ in range(self.width))
        self.order=labels.sample(range(self.width),self.width)
        coins=draw("payment")
        self.rolls=[coins.randrange(100) for _ in range(self.count)]
        rng=draw("inputs")
        mask=[rng.randrange(2) for _ in range(self.count+33)]
        self.inputs=[]
        for t in range(self.count+1):
            a,b,h=rng.randrange(2),rng.randrange(2),rng.randrange(2)
            g=mask[t+16]
            if task=="apart":
                h=1-mask[t+16+db-da]
            self.inputs.append((a,b,g,h))
        extra=draw("extra")
        self.extras=[tuple(extra.randrange(2) for _ in range(self.noise)) for _ in self.inputs]

    def sensor(self,t,bits,previous):
        raw=(*bits,*self.extras[t])
        word=tuple(raw[j]^self.offset[j] for j in self.order)
        return (*word[:self.v],previous,*word[self.v:])

    def effects(self,t,x):
        """Hidden, action-conditional future cents, excluding unpaid endpoints."""
        a,b,g,h=x
        da,db=self.delays
        reverse=-1 if t>=self.cut and self.law=="flip" else 1
        return (20*(2*a-1)*g*(t+da<self.count),
                14*(2*b-1)*h*reverse*(t+db<self.count))

    def probe(self,actor,t,last):
        actions=[]
        for bits in VECTORS:
            p=deepcopy(actor)
            x=self.sensor(t,bits,last)
            p.learn(x)
            a=p.step(x)
            if type(a) is not int or not 0<=a<2:
                raise ValueError("Invalid intervention")
            actions.append(str(a))
        return "".join(actions)

    def external(self,name,roster,saved=None):
        actor=roster[name](self.width+1,2,self.v,self.seed) if saved is None else None
        paid=[]
        acts=[]
        self.rates=[]
        incoming=[0]*self.count
        arrivals=[0]*self.count
        observed=[]
        peaks=[]
        directions=[]
        readings={}
        late=self.count-512
        look=self.count-128
        last=.5
        for t in range(self.count):
            bits=self.inputs[t]
            if t==look:
                if actor is not None:
                    begin=process_time()
                    checks=self.probe(actor,t,last)
                    self.probe_cpu+=process_time()-begin
                else:
                    checks=saved[2]
                if len(checks)!=len(VECTORS) or set(checks)-set("01"):
                    raise ValueError("Bad probes")
            if saved is None:
                x=self.sensor(t,bits,last)
                if t:
                    actor.learn(x)
                command=actor.step(x)
            else:
                command=int(saved[0][t])
            if type(command) is not int or not 0<=command<2:
                raise ValueError("Invalid purchase")
            acts.append(str(command))
            if t==look and acts[t]!=checks[VECTORS.index(bits)]:
                raise ValueError("Sham did not match")
            v=2*command-1
            effects=self.effects(t,bits)
            for effect,delay in zip(effects,self.delays,strict=True):
                if effect:
                    incoming[t+delay]+=v*effect
                    arrivals[t+delay]+=1
            rate=50+incoming[t]
            if not 0<=rate<=100:
                raise ValueError("Rate out of range")
            self.rates.append(rate)
            last=int(self.rolls[t]<rate)
            paid.append(str(last))
            peaks.append(50+abs(sum(effects)))
            observed.append(50+v*sum(effects))
            directions.append(tuple(int(bool(q)) for q in effects))
            if actor is not None and t+1==self.count and hasattr(actor,"links"):
                for source,d in zip(("a","b"),self.delays,strict=True):
                    readings["priced_"+source]=100*any(r.lag==d for r in actor.links)
        if actor is not None:
            actor.learn(self.sensor(self.count,self.inputs[-1],last))
        tape=["".join(acts),"".join(paid),checks]
        if saved is not None and saved!=tape:
            raise ValueError("Different payments")
        if sum(self.rates)!=sum(observed):
            raise ValueError("Unsettled contribution")
        def window(pair,start=late,end=self.count):
            return fmean(observed[j] for j in range(start,end) if directions[j]==pair)
        def truth(pair):
            return fmean(100*int((int(a)*2-1)*sum(self.effects(look,x))>0)
                         for a,x in zip(checks,VECTORS,strict=True) if x[2:]==pair)
        ra,rb,rc=(truth(k) for k in ((1,0),(0,1),(1,1)))
        score=dict(turns=len(acts),earned=100*fmean(map(int,paid)),expected=fmean(self.rates),
                   oracle=fmean(peaks),regret=fmean(peaks)-fmean(observed),
                   post=fmean(observed[self.cut:]),late=fmean(observed[late:]),
                   solo_a=window((1,0)),solo_b=window((0,1)),
                   early_b=window((0,1),self.cut,self.cut+512),both=window((1,1)),
                   all=100*(ra==rb==rc==100),read_a=ra,read_b=rb,read_both=rc,
                   probe_moves=len(checks),share=100*arrivals.count(2)/len(arrivals))
        if hasattr(actor,"repairs"):
            readings.update(resets=len(actor.repairs),
                            resets_weak=sum(d==self.delays[1] for _,d in actor.repairs),
                            before=sum(k<self.cut for k,_ in actor.repairs))
        return dict(tapes=tape,score=score,probes=[],extra=readings)


def verify_pulse(root,plan,key):
    pairs=equal=changed=0
    for area,i,t,m in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        checks=[]
        for l in plan["laws"]:
            stamp,r=json.loads(gzip.decompress((root/f"{area}-{i}-{t}-{l}-{m}.json.gz").read_bytes()))
            if stamp!=[key,area,i,t,l,m]:
                raise ValueError("Wrong pulse")
            w=Pulse(plan["namespace"],area,i,t,l)
            w.external(m,{},r["tapes"])
            if t=="apart" and r["score"]["share"]!=0:
                raise ValueError("Unexpected overlap")
            checks.append((w,r["tapes"]))
        (x,u),(y,v)=checks
        for attr in ("inputs","extras","order","offset","rolls","v","seed","cut","delays"):
            if getattr(x,attr)!=getattr(y,attr):
                raise ValueError("Unmatched observations")
        j=next((k for k,(a,b) in enumerate(zip(u[1],v[1],strict=True)) if a!=b),x.count)
        if j<x.cut+x.delays[1] or u[0][:j+1]!=v[0][:j+1]:
            raise ValueError("Changed before the first different payment")
        if j>=x.count-128 and u[2]!=v[2]:
            raise ValueError("Intervention changed before the first different payment")
        if j<x.count:
            changed+=1
        pairs+=1
        equal+=min(j+1,x.count)
    return dict(pairs=pairs,changed=changed,identical=equal)
