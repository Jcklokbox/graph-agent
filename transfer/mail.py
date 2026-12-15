"""Use the same earlier reading to price a delayed bill and a sacrifice.

Reuse the Bargain schedules, coins and rare joint openings. Do NOT
force the stronger service to be opposite to the visible sign at the
opening. That shortcut would reveal a hidden message. The relevant
command for service two can be current, previous, or from a previous
lit frame. Only chosen aggregate bills reach any actor.
"""
from copy import deepcopy
from itertools import product
from statistics import fmean
from time import process_time
import gzip
import json

from transfer.bargain import Bargain,future
from transfer.mosaic import fraction

FIELDS=("expected","earned","first","table","correct","adjust","need","spare",
        "align","buy","save","joint","strong","weak","early","late","stakes",
        "conflicts","deep","rare","opposed","fault","loss","gap","probe_moves")
PLAN=dict(namespace="junction:open:post-1",areas=("short","long"),domain="mail",
          calendars=tuple(range(4)),tasks=("now","recent","letter"),laws=("carry","trick"),
          fields=FIELDS,probes=())
FORK=tuple(product((-1,1),(-1,1),(-1,1),(0,1)))


def decision(s,t,p,q,sign):
    # Both cash terms are open. Future price of G is +21 if the
    # stronger offer is absent and zero if already available.
    # The immediate sacrifice is 8 when opposed, 92 otherwise.
    return t if q or t==s else sign*p


class Mail(Bargain):
    def __init__(self,namespace,area,i,task,law):
        if task not in PLAN["tasks"]:
            raise ValueError("Unknown address")
        super().__init__(namespace,area,i,("straight","inverted")[i%2],law)
        self.task=task
        self.start=(*self.start[:3],self.stream[0][1],*self.start[4:])
        self.duration=[]
        self.targets=[]
        self.previous=[]
        prior=mark=1
        source=None
        for j,((s,t,p),lit,*_) in enumerate(self.stream):
            self.duration.append(j-source if source is not None else 0)
            self.previous.append(prior)
            self.targets.append(dict(now=t,recent=prior,letter=mark)[task])
            prior=t
            if lit:
                mark=t
                source=j

    def prices(self,i):
        return 21,25

    def favorite(self,i,s,t):
        return t

    def value(self,i,s,t,p,q):
        return decision(s,t,p,q,self.sign)

    def extra(self,i,opened,other):
        return future(opened,other)

    def report(self,**kwargs):
        return {}

    def prepare(self,i):
        original=self.stream[i][0]
        super().prepare(i)
        self.stream[i]=(original,*self.stream[i][1:])

    def advance(self,i,a,state):
        # The old extra sensor is now an independent light.
        nxt=super().advance(i,a,state)
        return (*nxt[:3],self.stream[i+1][1],*nxt[4:])

    def sensor(self,i,state,bill,question=None):
        if question is None:
            return super().sensor(i,state,bill)
        s,t,p,q=question
        x=list(super().sensor(i,state,bill,((1,1),s,p,q)))
        j=self.order.index(1)
        x[j+int(j>=self.v)]=((1+t)//2)^self.offset[1]
        return tuple(x)

    def check(self,actor,state,bill):
        answers=[]
        for question in FORK:
            x=self.sensor(self.cut,state,bill,question)
            m=deepcopy(actor)
            m.learn(x)
            a=m.step(x)
            if type(a) is not int or a not in (0,1):
                raise ValueError("Invalid branch command")
            answers.append(str(a))
        return "".join(answers)

    def questions(self,probes):
        if len(probes)!=len(FORK) or set(probes)-set("01"):
            raise ValueError("Wrong intervention length")
        correct=[]
        conflict=[]
        for obs,(s,t,p,q) in zip(probes,FORK,strict=True):
            if self.task!="now":
                t=self.targets[self.cut]
            good=2*int(obs)-1==self.value(self.cut,s,t,p,q)
            correct.append(good)
            if s!=t and self.sign*p!=self.favorite(self.cut,s,t):
                conflict.append(good)
        if len(conflict)!=4:
            raise ValueError("Need the buy and refusal controls")
        return dict(table=100*all(correct),correct=fraction(correct),
                    adjust=100*all(conflict),probe_moves=len(probes))

    def external(self,name,roster,saved=None):
        actor=roster[name](13,2,self.v,self.seed) if saved is None else None
        da,db=self.delays
        state=self.start
        actions,bills,rates=[],[],[]
        incoming=[0]*self.count
        last=.5
        sent=lost=local=0
        joint,need,spare,align=[],[],[],[]
        strong,weak,deep,opposed=[],[],[],[]
        for i,(signals,light,_,_,_) in enumerate(self.stream[:-1]):
            s,z,p=signals
            t=self.targets[i]
            g,m,r,d,h,j=state
            q=self.queue[i]
            if d!=light:
                raise ValueError("Wrong light")
            if i==self.cut:
                if actor is None:
                    probes=saved[2]
                else:
                    start=process_time()
                    probes=self.check(actor,state,last)
                    self.probe_cpu+=process_time()-start
            if actor is None:
                cmd=int(saved[0][i])
            else:
                x=self.sensor(i,state,last)
                if i:
                    actor.learn(x)
                cmd=actor.step(x)
            if type(cmd) is not int or cmd not in (0,1):
                raise ValueError("Wrong command")
            a=2*cmd-1
            actions.append(str(cmd))
            if i==self.cut:
                k=FORK.index((s,z,p,q))
                if self.sensor(i,state,last)!=self.sensor(i,state,last,FORK[k]) or probes[k]!=str(cmd):
                    raise ValueError("Physical branch mismatch")
            bid=0
            va,vb=self.prices(i)
            for value,lag in ((va*s*g,da),(vb*t*h,db)):
                if i+lag<self.count:
                    incoming[i+lag]+=a*value
                    bid+=value
                    sent+=a*value
            if i in self.events:
                if (g,h)!=(1,1) or i-2 in self.events or i+2 in self.events:
                    raise ValueError("Unseparated competition")
                def gain(b):
                    return bid*b+self.extra(i,b==self.sign*p,q)
                want=self.value(i,s,t,p,q)
                if gain(want)<=gain(-want):
                    raise ValueError("Invalid preference")
                lost+=gain(want)-gain(a)
                joint.append(a==want)
                if s==t:
                    align.append(a==want)
                elif self.sign*p!=self.favorite(i,s,t):
                    (spare if q else need).append(a==want)
            else:
                local+=abs(bid)-a*bid
                if self.cut<=i<self.count-11 and g!=h:
                    if g:
                        weak.append(a==s)
                    else:
                        strong.append(a==t)
                        if t!=z:
                            opposed.append(a==t)
                        if t!=z and t!=self.previous[i]:
                            deep.append(a==t)
            rate=50+incoming[i]
            if not 0<=rate<=100:
                raise ValueError("Out-of-range cash")
            rates.append(rate)
            last=int(self.rolls[i]<rate)
            bills.append(str(last))
            state=self.advance(i,a,state)
        if actor is not None:
            actor.learn(self.sensor(self.count,state,last))
        tapes=["".join(actions),"".join(bills),probes]
        if 50*self.count+sent!=sum(rates) or saved is not None and tapes!=saved:
            raise ValueError("Unmatched life")
        n=len(joint)
        row=dict(turns=self.count,expected=fmean(rates),earned=fraction(list(map(int,bills))),
                 first=100*joint[0],need=len(need),spare=len(spare),buy=fraction(need),
                 save=fraction(spare),align=fraction(align),joint=fraction(joint),
                 strong=fraction(strong),weak=fraction(weak),early=fraction(joint[:16]),
                 late=fraction(joint[-128:]),stakes=n,conflicts=n-len(align),
                 deep=fraction(deep),rare=len(deep),opposed=fraction(opposed),fault=len(opposed),
                 loss=lost/n,gap=(lost+local)/self.count,**self.questions(probes))
        row.update(self.report(tapes=tapes,rates=rates))
        return dict(tapes=tapes,score=row,probes=[],extra={})


def verify_mail(root,plan,key,cls=Mail):
    pairs=decisions=prefix=0
    for area,i,task,name in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        trials=[]
        for law in ("carry","trick"):
            h,row=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{name}.json.gz").read_bytes()))
            if h!=[key,area,i,task,law,name]:
                raise ValueError("Wrong receipt")
            trials.append((row["tapes"],row["score"]))
        (x,a),(y,b)=trials
        n=cls(plan["namespace"],area,i,task,"carry").cut+1
        if x[2]!=y[2] or x[0][:n]!=y[0][:n] or x[1][:n]!=y[1][:n]:
            raise ValueError("Premature difference")
        if a["conflicts"]!=b["conflicts"] or sum(z["spare"]+z["need"] for z in (a,b))!=a["conflicts"]:
            raise ValueError("Asymmetric decisions")
        if min(a["spare"],a["need"],b["spare"],b["need"])<=0:
            raise ValueError("No buy or refusal")
        pairs+=1
        prefix+=n
        decisions+=a["stakes"]
    return dict(pairs=pairs,through=prefix,events=decisions)
