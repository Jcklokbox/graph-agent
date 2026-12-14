"""A fresh transfer with an arbitrary hidden table inside the path.

Hold the same payment model fixed. Change only the final physical law:
two downstream bits choose a copy, inverse, open or closed gate. Learn
which physical input does what from ordinary separate exposures.
"""
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time
import gzip
import json

from transfer.junction import Junction,FRESH,ORDINARY

FIELDS=("expected","earned","first","available","table","full","correct","sham","idle",
        "trained","strong","weak","early","late","free","starts","probe_moves")
PLAN=dict(namespace="junction:open:mosaic",areas=("short","long"),domain="mosaic",
          calendars=tuple(range(4)),tasks=("plain","mixed"),laws=("carry","trick"),
          fields=FIELDS,probes=())


def fraction(values):
    return 100*fmean(values) if values else 0.


class Mosaic(Junction):
    def __init__(self,namespace,area,index,task,law):
        if task not in PLAN["tasks"]:
            raise ValueError("Wrong table")
        super().__init__(namespace,area,index,"straight",law)
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        labels=draw("ports")
        self.v=labels.randrange(13)
        self.order=labels.sample(range(12),12)
        self.offset=tuple(labels.randrange(2) for _ in range(12))
        self.start=(*self.start,1,-1)
        table=draw("selector")
        self.rule=tuple(table.sample((-2,-1,1,2),4)) if task=="mixed" else (table.choice((-1,1)),)*4
        self.cut=draw("cut").randint(7*self.count//16,self.count//2)
        while True:
            prior=self.stream[self.cut-2]
            g=self.gate(prior[2][0],*prior[0][:2]) if prior[3][1] else self.stream[self.cut-1][2][1]
            if not g and not self.stream[self.cut][1]:
                break
            self.cut+=1

    def mode(self,s,t):
        return self.rule[2*(s>0)+(t>0)]

    def gate(self,m,s,t):
        k=self.mode(s,t)
        return int(k>0) if abs(k)==2 else m^(k<0)

    def advance(self,i,a,state):
        g,m,r,d,u,v=state
        s,t,_=self.stream[i][0]
        spare=self.stream[i][2][1]
        _,new_m,new_r,new_d=super().advance(i,a,state[:4])
        return (self.gate(m,u,v) if r else spare,new_m,new_r,new_d,s,t)

    def sensor(self,i,state,bill,signs=None,switches=None):
        g,m,r,d,u,v=state
        s,t,p=signs or self.stream[i][0]
        x,y=switches or self.switches(i)
        h=self.stream[i][1]
        raw=((1+s)//2,(1+t)//2,g,h,(1+p)//2,m,d,x,y,r,(1+u)//2,(1+v)//2)
        bits=tuple(raw[j]^self.offset[j] for j in self.order)
        return (*bits[:self.v],bill,*bits[self.v:])

    def wanted(self,signs):
        s,t,p=signs
        k=self.mode(s,t)
        if abs(k)==2:
            return None
        return k*p*(-1 if self.law=="trick" else 1)

    def external(self,name,roster,saved=None):
        actor=roster[name](13,2,self.v,self.seed) if saved is None else None
        last=.5
        state=self.start
        actions=[]
        bills=[]
        rates=[]
        trained=[]
        strong=[]
        weak=[]
        useful=[]
        late=[]
        expected=0
        invoices=[0]*self.count
        da,db=self.delays
        for i,(signals,h,_,_,_) in enumerate(self.stream[:-1]):
            g=state[0]
            s,t,p=signals
            if i==self.cut:
                if g or h:
                    raise ValueError("Not free")
                if actor is not None:
                    start=process_time()
                    probes=self.check(actor,state,last)
                    self.probe_cpu+=process_time()-start
                else:
                    probes=saved[2]
                if len(probes)!=32 or set(probes)-set("01"):
                    raise ValueError("Incomplete fork")
            if actor is not None:
                x=self.sensor(i,state,last)
                if i:
                    actor.learn(x)
                cmd=actor.step(x)
            else:
                cmd=int(saved[0][i])
            if type(cmd) is not int or not 0<=cmd<2:
                raise ValueError("Bad command")
            actions.append(str(cmd))
            a=2*cmd-1
            for price,lag in ((24*s*g,da),(21*t*h,db)):
                if i+lag<self.count:
                    invoices[i+lag]+=a*price
                    expected+=a*price
            actual=50+invoices[i]
            if not 0<=actual<=100:
                raise ValueError("Bad price")
            rates.append(actual)
            last=int(self.rolls[i]<actual)
            bills.append(str(last))
            guess=self.wanted(signals)
            if i==self.cut:
                if probes[24+FRESH.index(signals)]!=str(cmd):
                    raise ValueError("Physical probe mismatch")
                available=int(guess is not None)
                first=int(a==guess)
            if self.cut-512<=i<self.cut and g!=h:
                trained.append(a==(s if g else t))
            if self.cut<=i<self.count-13:
                if g and not h:
                    strong.append(a==s)
                if h and not g:
                    weak.append(a==t)
                if not g and not h and self.switches(i)==(1,1) and guess is not None:
                    useful.append(a==guess)
                    if i>=self.count-13-768:
                        late.append(a==guess)
            state=self.advance(i,a,state)
        if actor is not None:
            actor.learn(self.sensor(self.count,state,last))
        tapes=["".join(actions),"".join(bills),probes]
        if (saved is not None and tapes!=saved) or expected+50*self.count!=sum(rates):
            raise ValueError("Invalid life")
        paired=[]
        idle=[]
        for j,signs in enumerate(FRESH):
            wanted=self.wanted(signs)
            if wanted is not None:
                paired.append(2*int(probes[24+j])-1==wanted)
            elif j%2==0:
                idle.append(probes[24+j]!=probes[25+j])
        changed=[probes[j]!=probes[j+1] for j in range(0,24,2)]
        score=dict(turns=self.count,expected=fmean(rates),earned=100*fmean(map(int,bills)),
                   first=100*first,available=100*available,table=100*all(paired),
                   full=100*(all(paired) and not any(idle) and not any(changed)),
                   correct=fraction(paired),sham=fraction(changed),idle=fraction(idle),
                   trained=fraction(trained),strong=fraction(strong),weak=fraction(weak),
                   early=fraction(useful[:8]),late=fraction(late),free=len(useful),
                   starts=100*useful[0] if useful else 0,probe_moves=len(probes))
        return dict(tapes=tapes,score=score,extra={},probes=[])


def verify_mosaic(root,plan,key):
    span=pairs=neutral=0
    for area,i,task,method in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        tests=[]
        for law in plan["laws"]:
            raw=gzip.decompress((root/f"{area}-{i}-{task}-{law}-{method}.json.gz").read_bytes())
            tag,r=json.loads(raw)
            if tag!=[key,area,i,task,law,method]:
                raise ValueError("Unmatched key")
            tests.append((Mosaic(plan["namespace"],area,i,task,law),r["tapes"],r["score"]))
        (u,a,sa),(v,b,sb)=tests
        for k in ("rule","rolls","stream","order","offset","seed","v","cut","start"):
            if getattr(u,k)!=getattr(v,k):
                raise ValueError("Unmatched worlds")
        n=u.cut+1
        if a[2]!=b[2] or any(a[j][:n]!=b[j][:n] for j in (0,1)):
            raise ValueError("Early divergence")
        if (sa["correct"]+sb["correct"]!=100 or sa["available"]!=sb["available"] or
                sa["first"]+sb["first"]!=sa["available"]):
            raise ValueError("Unpaired opportunities")
        if any(u.switches(j) not in ORDINARY for j in range(u.cut)):
            raise ValueError("Early opening")
        neutral+=int(not sa["available"])
        span+=n
        pairs+=1
    return dict(pairs=pairs,through=span,neutral=neutral)
