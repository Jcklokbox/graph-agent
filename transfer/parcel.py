"""A proposal may pay here or at an unnamed later event.

The first and last cues agree until halfway. The learner must then
work out which one still matters. For a fixed paid action string,
changing timing moves a bill but preserves each complete cycle total,
including the actual coins. Unexecuted commands are never credited.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time

from transfer.grove import Grove

LAWS=("first_now","last_now","first_later","last_later")
FIELDS=("earned","expected","other","target","warm","late","fee","ready","repair",
        "full","found","miss","rest","probe_moves","onset","absent","conflict","seen")


class Parcel(Grove):
    def __init__(self,namespace,area,index,task,law):
        if task!="exchange" or law not in LAWS:
            raise ValueError("Wrong parcel plan")
        super().__init__(namespace,area,index,"stream","joint")
        self.law=law
        self.first,self.later=law.startswith("first"),law.endswith("later")
        def rng(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/parcel/{tag}".encode()).digest())
        words=[tuple((n>>i)&1 for i in range(5)) for n in range(32)]
        self.words.append(rng("stamp").choice([w for w in words if w not in self.words]))
        p,q=rng("sequence"),rng("time")
        n=len(self.cycles)
        self.cut=n//2
        self.inputs,self.cycles,self.at,self.inspect=[],[],{},{}
        self.pairs,self.mail,self.delivery=[],{},{}
        for j in range(n):
            self.inputs.extend(q.choice([6,7]) for _ in range(q.randint(0,2)))
            a=p.randrange(2)
            b=a if j<self.cut else p.randrange(2)
            cue=len(self.inputs)
            self.inputs.append(1+a)
            self.inputs.extend(q.randint(3,5) for _ in range(q.randint(0,2)))
            second=len(self.inputs)
            self.inputs.append(1+b)
            self.inputs.extend(q.randint(3,5) for _ in range(q.randint(1,3)))
            target=len(self.inputs)
            self.inputs.append(0)
            self.inputs.extend(q.randint(3,5) for _ in range(q.randint(1,3)))
            slip=len(self.inputs)
            self.inputs.append(8)
            self.at[target]=j
            self.cycles.append((cue,target,a if self.first else b))
            self.pairs.append((second,a,b))
            self.mail[target]=slip
            self.delivery[slip]=target
            if j>=n-32:
                self.inspect[cue]=j
        self.inputs.append(3)
        meter=rng("draws")
        self.draws=[tuple(meter.random() for _ in range(self.coins)) for _ in self.inputs[:-1]]

    def fork(self,actor,j,bill,pair):
        other=deepcopy(actor)
        start,stop,_=self.cycles[j]
        second=self.pairs[j][0]
        substitute={start:1+pair[0],second:1+pair[1]}
        moves=[]
        for t in range(start,stop+1):
            x=self.frame(substitute.get(t,self.inputs[t]),bill)
            other.learn(x)
            a=other.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad probe")
            moves.append(str(a))
            if t<stop:
                if self.charge(t,a,None)!=50:
                    raise ValueError("Asymmetric probe")
                bill=self.bill(t,50)/(self.coins or 100)
        return "".join(moves)

    def probe(self,probes,actions):
        count=0
        passed=[False,False]
        for j,branches in probes:
            cue,stop,_=self.cycles[j]
            _,a,b=self.pairs[j]
            origin=actions[cue:stop+1]
            if len(branches)!=4 or branches[2*a+b]!=origin:
                raise ValueError("Sham drift")
            ready=self.available(int(actions[self.cycles[j-1][1]]))
            valid=True
            for (x,y),tape in zip(product(range(2),repeat=2),branches,strict=True):
                if len(tape)!=len(origin) or any(c not in "0123456789" or int(c)>=self.k for c in tape):
                    raise ValueError("Invalid branch")
                want=self.wants(x if self.first else y) if ready else self.c
                valid &= int(tape[-1])==want
                count+=len(tape)
            passed[int(not ready)]=valid
        return dict(ready=100*passed[0],repair=100*passed[1],full=100*all(passed),
                    found=100*(len(probes)==2),probe_moves=count)

    def assess(self,choices,prices):
        row=super().assess(choices,prices)
        delay=len(choices)-self.cut
        correct=[]
        for j in range(self.cut,len(choices)):
            target=self.cycles[j][1]
            _,a,b=self.pairs[j]
            if a==b:
                continue
            price=95 if self.available(choices[j-1]) else 45
            if choices[j] in self.harvest and self.bill(target,price)!=self.bill(target,5):
                delay=min(delay,j-self.cut)
            if j>=len(choices)-64:
                want=self.wants(a if self.first else b) if self.available(choices[j-1]) else self.c
                correct.append(choices[j]==want)
        if not correct:
            raise ValueError("No conflicting opportunities")
        return dict(row,warm=fmean(prices[self.cut-64:self.cut]),onset=delay,
                    absent=100*(delay==len(choices)-self.cut),seen=len(correct),
                    conflict=100*fmean(correct))

    def probe_state(self,last):
        return self.available(last)

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](6,self.k,self.v,self.seed)
        actions,bills,fees,rates=[],[],[],[]
        choices,prices,shop=[],[],[]
        details=[]
        aliases=[]
        inspected=set()
        probes=[]
        last=None
        x=self.frame(self.inputs[0],.5)
        owed=None
        for t,key in enumerate(self.inputs[:-1]):
            a=int(saved[0][t]) if saved is not None else actor.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Illegal purchase")
            if key==0:
                units=self.charge(t,a,last)
                prices.append(units)
                choices.append(a)
                last=a
                if hasattr(actor,"billing"):
                    details.append((actor.billing,actor.comparison,actor.selected))
                if hasattr(actor,'role_active'):
                    aliases.append(actor.role_active)
                earned=self.bill(t,units)
                quiet=self.bill(self.mail[t],50)
                if owed is not None:
                    raise ValueError("Unsettled bill")
                owed=(units,earned) if self.later else (50,quiet)
                units,receipt=(50,quiet) if self.later else (units,earned)
            elif key==8:
                units,receipt=owed
                owed=None
            else:
                units=self.charge(t,a,last)
                receipt=self.bill(t,units)
                if key>=6:
                    shop.append(units)
            y=receipt/(self.coins or 100)
            actions.append(str(a))
            rates.append(units)
            bills.append(receipt)
            fees.append(y)
            x=self.frame(self.inputs[t+1],y)
            if t+1 in self.inspect and self.probe_state(last) not in inspected:
                j=self.inspect[t+1]
                inspected.add(self.probe_state(last))
                if saved is None:
                    start=process_time()
                    probes.append([j,[self.fork(actor,j,y,pair) for pair in product(range(2),repeat=2)]])
                    self.probe_cpu+=process_time()-start
                else:
                    item=saved[2][len(probes)]
                    if item[0]!=j or len(item)!=2:
                        raise ValueError("Wrong occasion")
                    probes.append(item)
            if saved is None:
                actor.learn(x)
        tape=["".join(actions),bytes(bills).hex(),probes]
        if owed is not None or saved is not None and tape!=saved:
            raise ValueError("Wrong sequence")
        score=dict(turns=len(actions),earned=100*fmean(fees),expected=fmean(rates),other=fmean(shop),
                   **self.assess(choices,prices),**self.probe(probes,tape[0]))
        extra={}
        if details:
            if len(details)!=len(choices):
                raise ValueError("Unaccounted choice")
            origin=self.words[8] if self.later else None
            good="first" if self.first else "last"
            extra["on_bill"]=100*fmean(k==origin for k,r,_ in details[-64:])
            extra["literal_order"]=100*fmean(r==good and set(s or ())==set(self.words[1:3])
                                               for _,r,s in details[-64:])
            extra["on_order"]=100*fmean(r==good for k,r,_ in details[-64:])
            extra["has_order"]=100*fmean(r is not None for k,r,_ in details[-64:])
        if aliases:
            extra['role_use']=100*fmean(aliases[-64:])
        return dict(tapes=tape,score=score,extra=extra,probes=[])
