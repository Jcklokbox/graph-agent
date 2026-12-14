"""Can an ambiguous observation acquire meaning from two other contexts?

Any one shop has several perfect ways to explain its training bills.
The same candidate instruction is *not* necessarily useful elsewhere.
The candidate question can be. No channel index, query, color, bill,
shop, cutover or assigned command convention is given to the learner.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time
import gzip
import json

from transfer.challenge import Challenge

TRIPLES=tuple(product(range(2),repeat=3))
FIELDS=("total","side","other","trained","first","first_money","early","opposed","late",
        "misses","all_a","all_b","all_c","authority","correct8","rows","probe_moves")
PLAN=dict(namespace="trade:open:questions-1",domain="union",areas=("local","later"),
          calendars=tuple(range(8)),tasks=("same","opposite","blind"),laws=("keep","change"),
          fields=FIELDS,probes=())


def percent(seq):
    return 100*fmean(seq)


class Union(Challenge):
    def __init__(self,namespace,area,index,task,law):
        if area not in PLAN["areas"] or task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Unknown condition")
        self.law=law
        self.details=self.probes=()
        self.probe_cpu=0.
        def draw(label):
            return Random(sha256(f"{namespace}/{area}/{index}/{label}".encode()).digest())
        labels=draw("labels")
        self.seed=draw("seed").getrandbits(32)
        self.v=labels.randrange(5)
        self.words=labels.sample(list(product(range(2),repeat=4)),12)
        self.positive=labels.randrange(2)
        self.side=labels.randrange(2)
        self.sign=tuple(self.positive^int(k==2 and task!="same") for k in range(3))
        self.deferred=area=="later"
        rng=draw("events")
        sequence=draw("order")
        self.data=[]
        self.cut=rng.randrange(14,18)
        for b in range(self.cut+8):
            times=[]
            for shop in range(3):
                for a,x,y in TRIPLES:
                    if shop==2 and b>=self.cut:
                        signs=a,x,y
                    elif task=="blind" or shop==2:
                        signs=a,a,a
                    elif shop==0:
                        signs=a,a,x
                    else:
                        signs=a,x,a
                    times.append((shop,signs))
            rng.shuffle(times)
            if b==self.cut:
                # Opposite A and B. Neither singling out nor majority
                # can always identify the intended series across calendars.
                a=index%2
                chosen=(2,(a,1-a,a^(index//2%2)))
                times.remove(chosen)
                times.insert(0,chosen)
            for k,triple in times:
                order=tuple(sequence.sample(range(3),3))
                self.data.append((b,k,triple,order,sequence.randrange(3),sequence.randrange(1,4)))

    def frame(self,i,cents):
        bits=self.words[i]
        return (*bits[:self.v],cents/100,*bits[self.v:])

    def signals(self,x,order,n):
        return [*(2*i+x[i] for i in order),*([10]*n)]

    def probe(self,actor,rate,shop,order,n):
        # Fork after the last paid action and before seeing the first signal.
        paths=[]
        for triple in TRIPLES:
            p=deepcopy(actor)
            record=[]
            cents=rate
            for key in (*self.signals(triple,order,n),6+shop):
                x=self.frame(key,cents)
                p.learn(x)
                a=p.step(x)
                if type(a) is not int or not 0<=a<=1:
                    raise ValueError("Bad probe purchase")
                cents=50
                record.append(str(a))
            paths.append("".join(record))
        return paths

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](5,2,self.v,self.seed)
        actions,rates=[],[]
        prior,after,remaining,prices,side=[],[],[],[],[]
        extras={}
        paths=None
        self.bought=self.paid=None

        def choose(label):
            if saved is not None:
                a=int(saved[0][len(actions)])
            else:
                x=self.frame(label,rates[-1] if rates else 50)
                if actions:
                    actor.learn(x)
                a=actor.step(x)
            if type(a) is not int or a not in (0,1) or len(actions)!=len(rates):
                raise ValueError("Invalid action")
            actions.append(str(a))
            return a

        def pay(label,cents=50):
            choose(label)
            rates.append(cents)

        for b,shop,triple,order,pause,delay in self.data:
            side.append(75 if choose(11)==self.side else 25)
            rates.append(side[-1])
            new=b>=self.cut and shop==2
            inspect=new and not after
            start=len(actions)
            if inspect:
                if saved is None:
                    timer=process_time()
                    paths=self.probe(actor,rates[-1],shop,order,pause)
                    self.probe_cpu+=process_time()-timer
                else:
                    paths=saved[2]
            for key in self.signals(triple,order,pause):
                pay(key)
            buying=len(actions)
            a=choose(6+shop)
            if inspect:
                self.bought=buying
                self.paid=buying+(delay+1 if self.deferred else 0)
                sham=TRIPLES.index(triple)
                if (len(paths)!=8 or any(len(z)!=buying-start+1 or set(z)-set("01") for z in paths)
                        or paths[sham]!="".join(actions[start:])):
                    raise ValueError("Wrong intervention")
                if getattr(actor,"alias",None) is not None:
                    j,u,n,t,w=actor.alias
                    extras=dict(choices=n,disagree=t,votes=w,redirect=int(u!=j))
                if hasattr(actor,"selected"):
                    pair=set(actor.selected or ())
                    extras.update(known=int(bool(pair)),match=int(pair==set(self.words[:2])))
            active=1 if new and self.law=="change" else 0
            correct=a==(self.sign[shop]^triple[active])
            value=90 if correct else 10
            if new:
                after.append((correct,triple))
                prices.append(value)
            elif shop==2:
                prior.append(correct)
            else:
                remaining.append(correct)
            rates.append(50 if self.deferred else value)
            for _ in range(delay):
                pay(10)
            pay(9,value if self.deferred else 50)
        if actor is not None:
            actor.learn(self.frame(11,rates[-1]))
        tape=["".join(actions),bytes(rates).hex(),paths]
        if saved is not None and tape!=saved:
            raise ValueError("Wrong receipt")
        results=[[int(path[-1])==(self.sign[2]^bits[i]) for path,bits in zip(paths,TRIPLES,strict=True)] for i in range(3)]
        good=results[int(self.law=="change")]
        opposite=[hit for hit,(a,b,c) in after if a!=b]
        ok=[hit for hit,_ in after]
        scores=dict(turns=len(actions),total=fmean(rates),side=fmean(side),other=percent(remaining),
                    trained=percent(prior[-48:]),first=100*ok[0],first_money=prices[0],early=percent(ok[:8]),
                    opposed=percent(opposite),late=percent(ok[-24:]),misses=sum(not v for v in ok),
                    all_a=100*all(results[0]),all_b=100*all(results[1]),all_c=100*all(results[2]),
                    authority=100*all(good),correct8=percent(good),rows=len(ok),probe_moves=sum(map(len,paths)))
        # Identical keys even when no local marker ever activated.
        if saved is None:
            extras={k:extras.get(k,0) for k in ("known","match","choices","disagree","votes","redirect")}
        return dict(tapes=tape,score=scores,extra=extras,probes=[])


def verify_union(root,plan,key):
    pairs=paid=0
    for area,i,t,m in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        runs=[]
        for l in plan["laws"]:
            header,row=json.loads(gzip.decompress((root/f"{area}-{i}-{t}-{l}-{m}.json.gz").read_bytes()))
            if header!=[key,area,i,t,l,m]:
                raise ValueError("Changed case")
            w=Union(plan["namespace"],area,i,t,l)
            w.external(m,{},row["tapes"])
            runs.append((w,row))
        (x,r),(y,s)=runs
        if x.data!=y.data or x.words!=y.words or x.sign!=y.sign or x.paid!=y.paid:
            raise ValueError("World mismatch")
        a,b,c=r["tapes"]
        u,v,z=s["tapes"]
        j=x.paid
        if a[:j+1]!=u[:j+1] or b[:2*j]!=v[:2*j] or b[2*j:2*j+2]==v[2*j:2*j+2] or c!=z:
            raise ValueError("Did not match to the first opposing receipt")
        if r["score"]["first"]+s["score"]["first"]!=100:
            raise ValueError("Both cannot win")
        pairs+=1
        paid+=j+1
    return dict(pairs=pairs,decisions=paid)
