"""Pay for a second chance only when no better one is already on the way.

Two offered actions. The same voluntary sacrifice opens the same
future gate. A separate pair of observed connections can make that
gate worth less: another offer is on its way. No answer is given to
the learner. Dollar-free units: expected cents per paid command.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time
import gzip
import json

from transfer.junction import Junction,ALL
from transfer.mosaic import fraction

FIELDS=("expected","earned","first","table","correct","adjust","sham","need","spare",
        "agree","buy","save","joint","other","early","late","stakes","loss",
        "regret","ideal","probe_moves")
PLAN=dict(namespace="junction:open:bargain",areas=("short","long"),domain="bargain",
          calendars=tuple(range(6)),tasks=("straight","inverted"),laws=("carry","trick"),
          fields=FIELDS,probes=())
FORK=tuple(product(ALL,(-1,1),(-1,1),(0,1)))


def price(s,t,g,h):
    return 21*s*g+25*t*h


def future(opened,other):
    # At the settlement opportunity either sign can be selected *after*
    # seeing both offers. Average over independent signs, not actions.
    return 25 if other else 21*opened


class Bargain(Junction):
    def __init__(self,namespace,area,index,task,law):
        super().__init__(namespace,area,index,task,law)
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        labels=draw("ports")
        self.v=labels.randrange(13)
        self.order=labels.sample(range(12),12)
        self.offset=tuple(labels.randrange(2) for _ in range(12))
        rng=draw("signals")
        self.start=(*self.start,rng.randrange(2),rng.randrange(2))
        self.queue=[rng.randrange(2) for _ in self.stream]
        self.cut=draw("cut").randint(7*self.count//16,self.count//2)
        self.events=set()
        i=self.cut
        while i<self.count-13:
            self.events.add(i)
            # Interventions on the external draws. They do not change
            # any rule of the world. The first two cash desks are open.
            self.queue[i-2]=1
            self.prepare(i)
            i+=rng.randint(3,5)
        self.sign=self.orientation*(-1 if law=="trick" else 1)

    def prepare(self,i):
        if self.stream[i-2][3][1]:
            self.change(i-2,0,int(self.orientation>0))
        else:
            self.change(i-1,1,1)
        (s,_,p),*rest=self.stream[i]
        self.stream[i]=((s,-s,p),*rest)

    def change(self,i,k,value):
        signs,h,spare,x,y=self.stream[i]
        both=list(spare)
        both[k]=value
        self.stream[i]=(signs,h,tuple(both),x,y)

    def switches(self,i):
        return (1,1) if i in self.events else self.stream[i][3]

    def advance(self,i,a,state):
        return (*super().advance(i,a,state[:4]),state[5],self.queue[i])

    def sensor(self,i,state,bill,question=None):
        g,m,r,d,h,j=state
        if question is None:
            s,t,p=self.stream[i][0]
            x,y=self.switches(i)
            q=self.queue[i]
        else:
            (x,y),s,p,q=question
            t=-s
        raw=((1+s)//2,(1+t)//2,g,h,(1+p)//2,m,d,x,y,r,q,j)
        bits=tuple(raw[j]^self.offset[j] for j in self.order)
        return (*bits[:self.v],bill,*bits[self.v:])

    def check(self,actor,state,bill):
        votes=[]
        for question in FORK:
            clone=deepcopy(actor)
            x=self.sensor(self.cut,state,bill,question)
            clone.learn(x)
            a=clone.step(x)
            if type(a) is not int or a not in (0,1):
                raise ValueError("Bad probe")
            votes.append(str(a))
        return "".join(votes)

    def wants(self,s,p,q):
        return -s if q else self.sign*p

    def questions(self,probes):
        if len(probes)!=len(FORK) or set(probes)-set("01"):
            raise ValueError("Bad fork")
        full=[]
        adjust=[]
        harmless=[]
        for i,((x,y),s,p,q) in enumerate(FORK):
            if x and y:
                ok=2*int(probes[i])-1==self.wants(s,p,q)
                full.append(ok)
                if self.sign*p==s:
                    adjust.append(ok)
            elif not q:
                harmless.append(probes[i]!=probes[i+1])
        return dict(table=100*all(full),correct=fraction(full),adjust=100*all(adjust),
                    sham=fraction(harmless),probe_moves=len(probes))

    def external(self,name,roster,saved=None):
        model=roster[name](13,2,self.v,self.seed) if saved is None else None
        state=self.start
        last=.5
        actions=[]
        bills=[]
        rates=[]
        incoming=[0]*self.count
        opportunity_loss=outside_loss=ideal=0
        joint=[]
        buy=[]
        save=[]
        other=[]
        agree=[]
        da,db=self.delays
        sent=0
        for i,(signals,_,_,_,_) in enumerate(self.stream[:-1]):
            g,m,r,d,h,j=state
            s,t,p=signals
            q=self.queue[i]
            if i==self.cut:
                if model is None:
                    probes=saved[2]
                else:
                    start=process_time()
                    probes=self.check(model,state,last)
                    self.probe_cpu+=process_time()-start
            if model is None:
                cmd=int(saved[0][i])
            else:
                x=self.sensor(i,state,last)
                if i:
                    model.learn(x)
                cmd=model.step(x)
            if type(cmd) is not int or cmd not in (0,1):
                raise ValueError("Bad purchase")
            a=2*cmd-1
            actions.append(str(cmd))
            if i==self.cut and actions[-1]!=probes[FORK.index(((1,1),s,p,q))]:
                raise ValueError("Physical fork mismatch")
            bid=0
            for value,lag in ((21*s*g,da),(25*t*h,db)):
                if i+lag<self.count:
                    incoming[i+lag]+=a*value
                    bid+=value
                    sent+=a*value
            if i in self.events:
                if (g,h,t)!=(1,1,-s) or i-2 in self.events or i+2 in self.events:
                    raise ValueError("Not a distinct competition")
                def gain(command):
                    return command*bid+future(command==self.sign*p,q)
                wanted=self.wants(s,p,q)
                if gain(wanted)<=gain(-wanted):
                    raise ValueError("Wrong preference")
                ideal+=gain(wanted)
                opportunity_loss+=gain(wanted)-gain(a)
                joint.append(a==wanted)
                if self.sign*p==s:
                    (save if q else buy).append(a==wanted)
                else:
                    agree.append(a==wanted)
            else:
                # Decisions at settlement are genuinely charged. Only
                # the benchmark averages over their two unknown signs.
                if i-2 not in self.events:
                    ideal+=abs(bid)
                outside_loss+=abs(bid)-a*bid
                if i>=self.cut and bid and g!=h:
                    other.append(a*bid>0)
            value=50+incoming[i]
            if not 0<=value<=100:
                raise ValueError("Bad price")
            rates.append(value)
            last=int(self.rolls[i]<value)
            bills.append(str(last))
            state=self.advance(i,a,state)
        if model is not None:
            model.learn(self.sensor(self.count,state,last))
        tapes=["".join(actions),"".join(bills),probes]
        if sent+50*self.count!=sum(rates) or saved is not None and saved!=tapes:
            raise ValueError("Unsettled life")
        score=dict(turns=self.count,expected=fmean(rates),earned=fraction(list(map(int,bills))),
                   first=100*joint[0],need=len(buy),spare=len(save),agree=fraction(agree),
                   buy=fraction(buy),save=fraction(save),joint=fraction(joint),other=fraction(other),
                   early=fraction(joint[:16]),late=fraction(joint[-128:]),stakes=len(joint),
                   loss=opportunity_loss/len(joint),regret=(opportunity_loss+outside_loss)/self.count,
                   ideal=50+ideal/self.count,**self.questions(probes))
        return dict(tapes=tapes,score=score,probes=[],extra={})


def verify_bargain(root,plan,key,factory=Bargain):
    pairs=through=opportunities=0
    for area,i,task,method in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        trials=[]
        for law in plan["laws"]:
            tag,r=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{method}.json.gz").read_bytes()))
            if tag!=[key,area,i,task,law,method]:
                raise ValueError("Wrong receipt")
            trials.append((factory(plan["namespace"],area,i,task,law),r["tapes"],r["score"]))
        (u,a,sa),(v,b,sb)=trials
        for k in ("queue","events","rolls","stream","order","offset","seed","v","cut","start"):
            if getattr(u,k)!=getattr(v,k):
                raise ValueError("Unmatched worlds")
        n=u.cut+1
        if a[2]!=b[2] or any(a[j][:n]!=b[j][:n] for j in (0,1)):
            raise ValueError("Early divergence")
        if sa["correct"]+sb["correct"] not in (50,75,100,125,150):
            raise ValueError("Impossible score")
        if sa["need"]+sa["spare"]+sb["need"]+sb["spare"]!=len(u.events):
            raise ValueError("Unpaired dilemmas")
        pairs+=1
        opportunities+=len(u.events)
        through+=n
    return dict(pairs=pairs,through=through,opportunities=opportunities)
