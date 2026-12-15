"""An equally visible sign may be worth more OR less than the stored one.

The sign on the collection token now arrives with probability .25.
Keep both total strength and observable frame rules fixed. Reverse
which quote is the larger, optionally partway through a life without
a flag. Count an absent decision or an unreachable category explicitly.
"""
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.mail import Mail,verify_mail,FIELDS as BASE_FIELDS
from transfer.mosaic import fraction

MORE=("before","after","start","finish","post_n","stale","last_yes","last_yes_n","last_no","last_no_n",
      "first_yes","first_yes_n","first_no","first_no_n",
      "yes","yes_n","no","no_n","initial","final","rest","rest_n","premium","premium_n")
PLAN=dict(namespace="junction:open:reversal-2",areas=("short","long"),domain="exchange",
          calendars=tuple(range(6)),tasks=("low","high","raised","cut"),laws=("carry","trick"),
          fields=BASE_FIELDS+MORE,probes=())


class Exchange(Mail):
    def __init__(self,namespace,area,i,task,law):
        if task not in PLAN["tasks"]:
            raise ValueError("Wrong economic intervention")
        super().__init__(namespace,area,i,"letter",law)
        self.task=task
        self.delays=(2,9) if area=="short" else (9,2)
        rng=Random(sha256(f"{namespace}/{area}/{i}/post".encode()).digest())
        self.pivot=rng.randint(2440,2680)
        payload=1
        index=-1
        for j,(word,_,*rest) in enumerate(self.stream):
            lit=int(rng.randrange(4)==0)
            self.stream[j]=(word,lit,*rest)
            self.targets[j]=payload
            self.duration[j]=j-index if index>=0 else 0
            if lit:
                payload=word[1]
                index=j
        self.start=(*self.start[:3],self.stream[0][1],*self.start[4:])

    def prices(self,i):
        high=self.task=="high" or (self.task=="raised" and i>=self.pivot) or (self.task=="cut" and i<self.pivot)
        return (21,25) if high else (25,21)

    def favorite(self,i,s,t):
        a,b=self.prices(i)
        return t if a<b else s

    def value(self,i,s,t,p,q):
        return self.sign*p if not q and s!=t else self.favorite(i,s,t)

    def extra(self,i,opened,other):
        a,b=self.prices(i+2)
        return max(a*opened,b*other)

    def report(self,tapes,rates):
        # Only exogenous events and the actual command are needed here.
        hit=[]
        miss=[]
        last={k:[] for k in ("first_yes","first_no","last_yes","last_no","yes","no","rest","premium")}
        early,late=[],[]
        for i in sorted(self.events):
            s,z,p=self.stream[i][0]
            t=self.targets[i]
            q=self.queue[i]
            a=2*int(tapes[0][i])-1
            correct=a==self.value(i,s,t,p,q)
            if i<self.pivot:
                hit.append(correct)
                continue
            miss.append(not 1<=self.duration[i]<=16)
            (early if i<self.pivot+512 else late).append(correct)
            if s==t:
                last["rest"].append(correct)
                continue
            if q:
                last["premium"].append(correct)
            if self.sign*p!=self.favorite(i,s,t):
                last["no" if q else "yes"].append(correct)
                if i>=self.count-640:
                    last["last_no" if q else "last_yes"].append(correct)
                if i<self.pivot+512:
                    last["first_no" if q else "first_yes"].append(correct)
        if not all(last.values()) or not hit or not early or not late:
            raise ValueError("Empty decision family")
        row=dict(before=fraction(hit),after=fraction(early+late),
                 start=fraction(early),finish=fraction(late),post_n=len(miss),
                 stale=fraction(miss),initial=fmean(rates[:self.pivot]),
                 final=fmean(rates[self.pivot:]))
        for label,events in last.items():
            row[label]=fraction(events)
            row[label+"_n"]=len(events)
        return row


def crossed(root,plan,key):
    data=verify_mail(root,plan,key,Exchange)
    paired=through=absent=0
    for area,i,law,name in product(*(plan[k] for k in ("areas","calendars","laws","methods"))):
        for base,change in (("low","raised"),("high","cut")):
            def tapes(task):
                h,d=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{name}.json.gz").read_bytes()))
                if h!=[key,area,i,task,law,name]:
                    raise ValueError("Wrong receipt")
                return d["tapes"]
            x,y=tapes(base),tapes(change)
            w=Exchange(plan["namespace"],area,i,base,law)
            j=next((k for k,(u,v) in enumerate(zip(x[1],y[1],strict=True)) if u!=v),w.count)
            if j<w.pivot+min(w.delays) or x[0][:j+1]!=y[0][:j+1] or x[2]!=y[2]:
                raise ValueError("Difference before a new observed outcome")
            paired+=1
            through+=min(j+1,w.count)
            absent+=j==w.count
    return dict(**data,paired=paired,prefix=through,identical=absent)
