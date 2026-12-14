"""Can the same learner remember a cue AND prepare the next decision?

Only the grader knows the unnamed target, availability, marker,
command permutation, branching points, desired actions or price laws.
Every law is played from birth; income never includes probe actions.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations,product
import gzip
import json
from random import Random
from statistics import fmean
from time import process_time

from transfer.orchard import Orchard,gaps
from transfer.shelves import check_twins

AREAS={"scale":(3,0),"coin":(3,1),"four":(4,3)}
LAWS=("plain","signal","prepare","joint")
FIELDS=("earned","expected","other","target","late","fee","ready","repair","full",
        "found","miss","rest","probe_moves")


class Grove(Orchard):
    """A controlled action changes next visit, not the later cue."""
    def __init__(self,namespace,area,index,task,law):
        if task!="stream" or law not in LAWS:
            raise ValueError("Unknown grove")
        self.law=law
        self.dependent=law in ("prepare","joint")
        self.marked=law in ("signal","joint")
        self.k,self.coins=AREAS[area]
        def rng(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{task}/{tag}".encode()).digest())
        labels=rng("labels")
        self.seed=rng("seed").getrandbits(32)
        self.v=labels.randrange(6)
        self.c,*self.harvest=labels.sample(range(self.k),3)
        self.words=[tuple((x>>i)&1 for i in range(5)) for x in labels.sample(range(32),8)]
        self.favorites=[labels.randrange(self.k) for _ in self.words]
        raw,structure=rng("cue"),rng("length")
        self.inputs,self.cycles,self.at,self.inspect=[],[],{},{}
        n=structure.randint(256,320)
        # All ticks are paid. Visits to other shops and neutral words
        # between markers and queries have the same meter as the target.
        for j in range(n):
            self.inputs.extend(structure.choice([6,7]) for _ in range(structure.randint(0,2)))
            cue=len(self.inputs)
            z=raw.randrange(2)
            self.inputs.append(1+z)
            self.inputs.extend(structure.randint(3,5) for _ in range(structure.randint(1,4)))
            target=len(self.inputs)
            self.inputs.append(0)
            self.at[target]=j
            self.cycles.append((cue,target,z))
            if j>=n-32:
                self.inspect[cue]=j
        self.inputs.append(3)
        meter=rng("meter")
        self.draws=[tuple(meter.random() for _ in range(self.coins)) for _ in self.inputs[:-1]]
        self.probe_cpu=0.

    def available(self,last):
        return not self.dependent or last==self.c

    def wants(self,z):
        return self.harvest[z if self.marked else 0]

    def charge(self,t,a,last):
        key=self.inputs[t]
        if key==0:
            z=self.cycles[self.at[t]][2]
            if a==self.c:
                return 25
            if a==self.wants(z):
                return 95 if self.available(last) else 45
            return 5
        if key>=6:
            return 80 if a==self.favorites[key] else 30
        return 50

    def frame(self,key,bill):
        word=self.words[key]
        return (*word[:self.v],bill,*word[self.v:])

    def fork(self,actor,j,bill,flip):
        """Start BEFORE indexing the first changed reading, not one tick after."""
        other=deepcopy(actor)
        start,stop,z=self.cycles[j]
        out=[]
        for t in range(start,stop+1):
            key=1+(z^flip) if t==start else self.inputs[t]
            x=self.frame(key,bill)
            other.learn(x)
            a=other.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad probe command")
            out.append(str(a))
            if t<stop:
                if self.charge(t,a,None)!=50:
                    raise ValueError("A neutral probe got an informative bill")
                bill=self.bill(t,50)/(self.coins or 100)
        # Never disclose the target's answer or bill to this copy.
        return "".join(out)

    def probe(self,probes,actions):
        counted=0
        passed=[False,not self.dependent]
        for j,x,y in probes:
            cue,target,z=self.cycles[j]
            if (x!=actions[cue:target+1] or len(y)!=len(x) or
                    any(a not in "0123456789" or int(a)>=self.k for a in y)):
                raise ValueError("Broken sham replay or illegal flip")
            ready=self.available(int(actions[self.cycles[j-1][1]]))
            def expected(u):
                return self.wants(u) if ready else self.c
            passed[int(not ready)]=(int(x[-1])==expected(z) and int(y[-1])==expected(1-z))
            counted+=len(x)+len(y)
        return dict(ready=100*passed[0],repair=100*passed[1],full=100*all(passed),
                    found=100*(len(probes)==1+int(self.dependent)),probe_moves=counted)

    def assess(self,choices,prices):
        moves=[int(a!=self.c) for a in choices]
        # Collapse all non-rest commands to one state; then charge
        # wrong harvest identities in addition to the optimality gap.
        table=[[25,95],[25,45 if self.dependent else 95]]
        seq=moves[-64:]
        p=moves[-65]
        loss=gaps(table,p,seq)
        wrong=[]
        for i,(previous,a,r) in enumerate(zip([p,*seq[:-1]],seq,prices[-64:],strict=True)):
            short=table[previous][a]-r
            if short<0:
                raise ValueError("Impossible recovery")
            loss[i]+=short
            wrong.append(short>0)
        return dict(target=fmean(prices),late=fmean(prices[-64:]),fee=fmean(loss),
                    miss=100*fmean(wrong),rest=100*(1-fmean(seq)))

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](6,self.k,self.v,self.seed)
        actions,bills,fees,rates=[],[],[],[]
        choices,prices,shop=[],[],[]
        inspected=set()
        selected=[]
        probes=[]
        last=None
        x=self.frame(self.inputs[0],.5)
        for t,key in enumerate(self.inputs[:-1]):
            a=int(saved[0][t]) if saved is not None else actor.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Illegal purchase")
            units=self.charge(t,a,last)
            receipt=self.bill(t,units)
            y=receipt/(self.coins or 100)
            actions.append(str(a))
            rates.append(units)
            bills.append(receipt)
            fees.append(y)
            if key==0:
                if hasattr(actor,"selected"):
                    selected.append(actor.selected)
                prices.append(units)
                choices.append(a)
                last=a
            elif key>=6:
                shop.append(units)
            x=self.frame(self.inputs[t+1],y)
            if t+1 in self.inspect and self.available(last) not in inspected:
                j=self.inspect[t+1]
                inspected.add(self.available(last))
                if saved is None:
                    start=process_time()
                    probes.append([j,self.fork(actor,j,y,0),self.fork(actor,j,y,1)])
                    self.probe_cpu+=process_time()-start
                else:
                    item=saved[2][len(probes)]
                    if item[0]!=j or len(item)!=3:
                        raise ValueError("Wrong occasion")
                    probes.append(item)
            if saved is None:
                actor.learn(x)
        tape=["".join(actions),bytes(bills).hex(),probes]
        if saved is not None and tape!=saved:
            raise ValueError("Wrong paid history")
        score=dict(turns=len(actions),earned=100*fmean(fees),expected=fmean(rates),other=fmean(shop),
                   **self.assess(choices,prices),**self.probe(probes,tape[0]))
        extra={}
        if selected:
            markers=set(self.words[1:3])
            extra["active"]=100*fmean(r is not None for r in selected[-64:])
            extra["literal"]=100*fmean(set(r or ())==markers for r in selected[-64:])
        return dict(tapes=tape,score=score,extra=extra,probes=[])


def verify_grove(root,plan,key):
    count=ticks=0
    for a,i,t,m in product(*(plan[x] for x in ("areas","calendars","tasks","methods"))):
        cases=[]
        for law in plan["laws"]:
            stamp,r=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if stamp!=[key,a,i,t,law,m]:
                raise ValueError("Wrong label")
            actions,bills,_=r["tapes"]
            cases.append((actions,bytes.fromhex(bills)))
        for u,v in combinations(cases,2):
            ticks+=check_twins(u,v)
            count+=1
    return dict(count=count,charged_prefix_ticks=ticks)
