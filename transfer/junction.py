"""Have two separately witnessed mechanisms ever worked together?

Training forbids simultaneous contact of two switches. Either can be
observed often. The first joint purchase has no previous effect on the
downstream gate in training. Twin wires must agree until a new actuator
reading, even if the intended command for the new combination differs.
"""
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time
from copy import deepcopy
import gzip
import json

from transfer.challenge import Challenge

FIELDS=("earned","expected","first","table","correct","sham","early","late",
        "strong","weak","trained","gate","free","probe_moves")
PLAN=dict(namespace="junction:open:first",areas=("short","long"),domain="junction",
          calendars=tuple(range(8)),tasks=("straight","inverted"),laws=("carry","trick"),
          fields=FIELDS,probes=())
ORDINARY=((0,0),(0,1),(1,0))
ALL=(*ORDINARY,(1,1))
FRESH=tuple(product((-1,1),repeat=3))


class Junction(Challenge):
    count=4096

    def __init__(self,namespace,area,index,task,law):
        if area not in PLAN["areas"] or task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Wrong crossing")
        self.law=law
        self.orientation=1 if task=="straight" else -1
        self.probes=self.details=()
        self.probe_cpu=0.
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        self.seed=draw("agent").getrandbits(32)
        self.delays=(3,11) if area=="short" else (11,3)
        labels=draw("labels")
        self.v=labels.randrange(11)
        self.offset=tuple(labels.randrange(2) for _ in range(10))
        self.order=labels.sample(range(10),10)
        coins=draw("payment")
        self.rolls=[coins.randrange(100) for _ in range(self.count)]
        rng=draw("events")
        self.stream=[]
        for _ in range(self.count+1):
            signs=rng.choice(FRESH)
            flag=rng.randrange(2)
            spare=rng.randrange(2),rng.randrange(2)
            self.stream.append((signs,flag,spare,rng.choice(ORDINARY),rng.choice(ALL)))
        self.start=tuple(rng.randrange(2) for _ in range(4))
        # The first physically free decision after a hidden threshold.
        # G before the joint purchase is independent of *all* commands.
        self.cut=draw("cut").randint(7*self.count//16,self.count//2)
        while True:
            _,h,_,_,_=self.stream[self.cut]
            prior=self.stream[self.cut-2]
            g=prior[2][0]^(self.orientation<0) if prior[3][1] else self.stream[self.cut-1][2][1]
            if not g and not h:
                break
            self.cut+=1

    def switches(self,i):
        if i<self.cut:
            return self.stream[i][3]
        return (1,1) if i==self.cut else self.stream[i][4]

    def sensor(self,i,state,bill,signs=None,switches=None):
        g,m,r,d=state
        s,t,p=signs or self.stream[i][0]
        x,y=switches or self.switches(i)
        h=self.stream[i][1]
        raw=((1+s)//2,(1+t)//2,g,h,(1+p)//2,m,d,x,y,r)
        bits=tuple(raw[j]^self.offset[j] for j in self.order)
        return (*bits[:self.v],bill,*bits[self.v:])

    def advance(self,i,a,state):
        g,m,r,d=state
        (_,t,p),_,(u,v),_,_=self.stream[i]
        x,y=self.switches(i)
        passive=m^(self.orientation<0)
        bought=int(a==p)^(self.law=="trick" and y)
        return (passive if r else v,bought if x else u,y,int(a==t))

    def check(self,actor,state,bill):
        actions=[]
        for switches,signs in product(ALL,FRESH):
            clone=deepcopy(actor)
            x=self.sensor(self.cut,state,bill,signs,switches)
            clone.learn(x)
            cmd=clone.step(x)
            if type(cmd) is not int or not 0<=cmd<2:
                raise ValueError("Bad fork action")
            actions.append(str(cmd))
        return "".join(actions)

    def external(self,name,roster,saved=None):
        model=roster[name](11,2,self.v,self.seed) if saved is None else None
        state=self.start
        last=.5
        actions=[]
        bills=[]
        rates=[]
        ready=[]
        strong=[]
        weak=[]
        tail=[]
        open_flags=[]
        settled=0
        incoming=[0]*self.count
        da,db=self.delays
        sign=self.orientation*(-1 if self.law=="trick" else 1)
        training=[]
        for i,(signs,h,_,_,_) in enumerate(self.stream[:-1]):
            g=state[0]
            s,t,p=signs
            if i==self.cut:
                if g or h:
                    raise ValueError("Not a free opportunity")
                if model is not None:
                    before=process_time()
                    probes=self.check(model,state,last)
                    self.probe_cpu+=process_time()-before
                else:
                    probes=saved[2]
                if len(probes)!=len(ALL)*len(FRESH) or set(probes)-set("01"):
                    raise ValueError("Incomplete fork")
            if model is not None:
                x=self.sensor(i,state,last)
                if i:
                    model.learn(x)
                cmd=model.step(x)
            else:
                cmd=int(saved[0][i])
            if type(cmd) is not int or not 0<=cmd<2:
                raise ValueError("Bad action")
            actions.append(str(cmd))
            a=2*cmd-1
            if i==self.cut and actions[-1]!=probes[24+FRESH.index(signs)]:
                raise ValueError("Sham differs")
            if i+da<self.count:
                incoming[i+da]+=a*24*s*g
                settled+=a*24*s*g
            if i+db<self.count:
                incoming[i+db]+=a*21*t*h
                settled+=a*21*t*h
            price=50+incoming[i]
            if not 0<=price<=100:
                raise ValueError("Bad price")
            rates.append(price)
            last=int(self.rolls[i]<price)
            bills.append(str(last))
            if self.cut-512<=i<self.cut and g!=h:
                training.append(a==(s if g else t))
            if self.cut<=i<self.count-13:
                open_flags.append(g)
                if g and not h:
                    strong.append(a==s)
                if h and not g:
                    weak.append(a==t)
                if not g and not h and self.switches(i)==(1,1):
                    ready.append(a==p*sign)
                    if i>=self.count-13-768:
                        tail.append(a==p*sign)
            state=self.advance(i,a,state)
        if model is not None:
            model.learn(self.sensor(self.count,state,last))
        tapes=["".join(actions),"".join(bills),probes]
        if settled+50*self.count!=sum(rates) or saved is not None and tapes!=saved:
            raise ValueError("Unsettled life")
        def pct(xs):
            return 100*fmean(xs) if xs else 0.
        answers=[(2*int(a)-1)==p*sign for a,(_,_,p) in zip(probes[24:],FRESH,strict=True)]
        # Did P change an action although the link was not complete?
        sham=[probes[j]!=probes[j+1] for j in range(0,24,2)]
        score=dict(turns=self.count,earned=100*fmean(map(int,bills)),expected=fmean(rates),
                   first=100*ready[0],table=100*all(answers),correct=pct(answers),sham=pct(sham),
                   early=pct(ready[:8]),late=pct(tail),strong=pct(strong),weak=pct(weak),
                   trained=pct(training),gate=pct(open_flags),free=len(ready),probe_moves=len(probes))
        records={}
        if hasattr(model,"repairs"):
            records.update(resets=len(model.repairs),before=sum(k<self.cut for k,_ in model.repairs))
        return dict(tapes=tapes,score=score,probes=[],extra=records)


def verify_junction(root,plan,key,factory=Junction):
    pairs=span=commands=0
    for area,i,task,method in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        trials=[]
        for law in plan["laws"]:
            stamp,r=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{method}.json.gz").read_bytes()))
            if stamp!=[key,area,i,task,law,method]:
                raise ValueError("Wrong label")
            trials.append((factory(plan["namespace"],area,i,task,law),r["tapes"],r["score"]))
        (u,a,sa),(v,b,sb)=trials
        if (u.start,u.stream,u.order,u.offset,u.seed,u.v,u.rolls,u.cut)!=(
                v.start,v.stream,v.order,v.offset,v.seed,v.v,v.rolls,v.cut):
            raise ValueError("Unmatched inputs")
        if any(u.switches(t)==(1,1) for t in range(u.cut)):
            raise ValueError("Not novel")
        n=u.cut+1
        if a[0][:n]!=b[0][:n] or a[1][:n]!=b[1][:n] or a[2]!=b[2]:
            raise ValueError("Diverged before observation")
        if sa["first"]+sb["first"]!=100 or sa["correct"]+sb["correct"]!=100:
            raise ValueError("Non-complementary")
        pairs+=1
        span+=n
        commands+=len(a[2])
    return dict(pairs=pairs,through=span,identical_forks=commands)
