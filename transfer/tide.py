"""A silent midstream change of arguments, not a return after a vacation.

All payments are issued against the signals relevant when the command
was made. A bill can combine a contribution from each side of a change.
There is no gap, warning, final frame or settlement reset. A separate
distractor can change its statistics with or without a change of pay.
"""
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
import gzip
import json

from transfer.mail import verify_mail
from transfer.spread import Spread,PLAN as BASE
from transfer.recast import messages
from transfer.recall import hits


LABELS=("before","switch","middle","return")
METRICS=("income","conflict","short","later","current","stored","first")
EXTRA=tuple(a+"_"+b for a,b in product(LABELS,METRICS))
PLAN=dict(BASE,domain="tide",namespace="junction:open:tide-1",
          calendars=tuple(range(4)),tasks=("flat","noise","silent","sync"),
          fields=(*BASE["fields"],*EXTRA))


class Tide(Spread):
    count=8192

    def __init__(self,namespace,area,i,task,law):
        if task not in PLAN["tasks"]:
            raise ValueError("Unknown change")
        super().__init__(namespace,area,i,"wide" if i%2 else "narrow",law)
        rng=Random(sha256(f"{namespace}/{area}/{i}/shift".encode()).digest())
        self.treatment=task
        self.on=rng.randint(1300,1530)
        self.off=rng.randint(2600,2960)
        self.port=rng.randrange(13)
        self.extra_bit=[rng.randrange(2) for _ in self.stream]
        if task in ("noise","sync"):
            self.extra_bit[self.on:self.off]=[j%2 for j in range(self.on,self.off)]
        self.wires=messages(self)
        if task in ("silent","sync"):
            for j in range(self.on,self.off):
                s,t=self.wires["both"][j]
                (old,z,p),*tail=self.stream[j]
                self.stream[j]=((s,z,p),*tail)
                self.targets[j]=t
        if self.on+1024>self.off or self.off+512>=self.cut:
            raise ValueError("Overlapping or optimized windows")

    def sensor(self,j,state,bill,question=None):
        # The learner still sees exactly the old signals, including S.
        x=list(super().sensor(j,state,bill,question))
        if question is None:
            pos=self.order.index(0)
            raw=self.wires["same"][j][0]
            x[pos+int(pos>=self.v)]=((1+raw)//2)^self.offset[0]
        x.pop(self.v)
        x.insert(self.port,self.extra_bit[j])
        x.insert(self.v,bill)
        return tuple(x)

    def external(self,name,roster,saved=None):
        def width(n,a,v,seed):
            return roster[name](n+1,a,v,seed)
        return super().external(name,{name:width},saved)

    def report(self,tapes,rates):
        result=super().report(tapes,rates)
        result.update(self.windows(tapes))
        return result

    def issued(self,j,a,g,h,value):
        return 50+a*value

    def windows(self,tapes):
        result={}
        state=reverse=self.start
        rows=[]
        for j in range(self.off+512):
            g,h=state[0],state[4]
            if (g,h)!=(reverse[0],reverse[4]) or j in self.events:
                raise ValueError("Action-dependent opportunity")
            a=2*int(tapes[0][j])-1
            x,y=self.prices(j)
            value=x*g*self.stream[j][0][0]+y*h*self.targets[j]
            conflict=g!=h and self.wires["same"][j][h]!=self.wires["both"][j][h]
            rows.append((self.issued(j,a,g,h,value),a*value>0 if conflict else None,h))
            state=self.advance(j,a,state)
            reverse=self.advance(j,-a,reverse)
        for label,t in zip(LABELS,(self.on-512,self.on,self.off-512,self.off),strict=True):
            data=rows[t:t+512]
            def accuracy(lines,side=None):
                return hits(ok for _,ok,h in lines if ok is not None and (side is None or side==h))
            values=(fmean(x for x,_,_ in data),accuracy(data),accuracy(data[:128]),
                    accuracy(data[-128:]),accuracy(data,0),accuracy(data,1),fmean(x for x,_,_ in data[:128]))
            result.update({label+"_"+k:v for k,v in zip(METRICS,values,strict=True)})
        return result


def paired(root,plan,key):
    out={} if plan["domain"]=="harbor" else verify_mail(root,plan,key,Tide)
    paid=timing=0
    for area,i in product(plan["areas"],plan["calendars"]):
        w=Tide(plan["namespace"],area,i,"flat","carry")
        for law,m in product(plan["laws"],plan["methods"]):
            def load(task):
                h,r=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{m}.json.gz").read_bytes()))
                if h!=[key,area,i,task,law,m]:
                    raise ValueError("Wrong key")
                return r["tapes"]
            a,b,c,d=map(load,plan["tasks"])
            for x in (b,c,d):
                if x[0][:w.on]!=a[0][:w.on] or x[1][:w.on]!=a[1][:w.on]:
                    raise ValueError("Early change")
                timing+=1
            for x,y in ((a,c),(b,d)):
                j=next((k for k,(r,s) in enumerate(zip(x[1],y[1],strict=True)) if r!=s),w.count)
                if j<w.on+min(w.delays) or j>=w.off or x[0][:j+1]!=y[0][:j+1]:
                    raise ValueError("Different choice before the changed bill")
                paid+=1
    return dict(**out,clock=timing,price=paid)
