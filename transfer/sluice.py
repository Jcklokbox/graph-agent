"""Can a command buy access to a later choice, not just a later reward?

All sensor assignments and the transition law are hidden from the actor.
An unrelated bit is also controllable. The profitable bit may be actuated
directly or reached through a passive copy. Bills still overlap in time.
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

VALUES=tuple(product((-1,1),(-1,1),(0,1),(-1,1)))  # fresh signs S,T, flag H, direction P
FIELDS=("earned","expected","oracle","regret","post","late","prepare","early","close","strong","weak",
        "free_table","cost_table","full_table","probe_moves","coverage","stock")
PLAN=dict(namespace="sluice:open:1",areas=("short","long"),domain="sluice",
          calendars=tuple(range(4)),tasks=("gate","wire"),laws=("live","reverse","release","empty"),
          fields=FIELDS,probes=())


def current(law,t,cut):
    if law=="empty":
        return 0
    if t<cut or law=="live":
        return 1
    return -1 if law=="reverse" else 0


def oracle(n,wire,da,db,cut,law):
    """Finite-horizon conditional value, in cents above the 50-cent base.

    V_t(G,M)=constant+u G+v M. For a one-step gate, buying G' instead
    of closing it changes continuation by u. For a wire, G'=M and buying
    M' changes continuation by v. A passive successor changes with S
    only; its expectation is 1/2 but it cannot respond to the command.
    Pending receipts are sunk; each quoted contribution is counted at
    purchase only when its resulting bill will really be paid.
    """
    u=v=c=0.
    cont=[0.]*n
    for i in reversed(range(n)):
        a=24*(i+da<n)
        b=21*(i+db<n)
        delta=(v if wire else u)/2
        cont[i]=current(law,i,cut)*delta
        d=abs(cont[i])
        # Average |A's direct coefficient + P * signed continuation|
        # over independent fair S,T,P and half-open flag H.
        low=(d+max(b,d))/2
        high=max(a,d)/2+(max(a+b,d)+max(abs(a-b),d))/4
        u,v,c=high-low,u if wire else 0,c+delta+low
    return cont,(c,u,v)


class Sluice(Challenge):
    count=4096

    def __init__(self,namespace,area,index,task,law):
        if area not in PLAN["areas"] or task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Wrong sluice")
        self.law=law
        self.wire=task=="wire"
        self.probes=self.details=()
        self.probe_cpu=0.
        def draw(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        self.seed=draw("agent").getrandbits(32)
        self.cut=draw("change").randint(7*self.count//16,self.count//2)
        self.delays=(3,11) if area=="short" else (11,3)
        labels=draw("labels")
        self.v=labels.randrange(8)
        self.offset=tuple(labels.randrange(2) for _ in range(7))
        self.order=labels.sample(range(7),7)
        coins=draw("payment")
        self.rolls=[coins.randrange(100) for _ in range(self.count)]
        rng=draw("inputs")
        self.fresh=[rng.choice(VALUES) for _ in range(self.count+1)]
        self.spare=[rng.randrange(2) for _ in self.fresh]
        self.start=(rng.randrange(2),self.spare[0],rng.randrange(2))
        self.cont,(c,u,v)=oracle(self.count,self.wire,*self.delays,self.cut,law)
        self.best=50+(c+u*self.start[0]+v*self.start[1])/self.count

    def sensor(self,fresh,state,bill):
        s,t,h,p=fresh
        g,m,d=state
        x=((1+s)//2,(1+t)//2,g,h,(1+p)//2,m,d)
        r=tuple(x[j]^self.offset[j] for j in self.order)
        return (*r[:self.v],bill,*r[self.v:])

    def advance(self,i,a,state):
        s,t,h,p=self.fresh[i]
        z=current(self.law,i,self.cut)
        buy=(1+(a*p*z if z else s))//2
        return (state[1],buy,(1+a*t)//2) if self.wire else (buy,self.spare[i+1],(1+a*t)//2)

    def probe(self,actor,state,last):
        actions=[]
        for fresh in VALUES:
            p=deepcopy(actor)
            x=self.sensor(fresh,state,last)
            p.learn(x)
            a=p.step(x)
            if type(a) is not int or not 0<=a<2:
                raise ValueError("Bad probe")
            actions.append(str(a))
        return "".join(actions)

    def external(self,name,roster,saved=None):
        actor=roster[name](8,2,self.v,self.seed) if saved is None else None
        acts=[]
        bills=[]
        prices=[]
        invoices=[0]*self.count
        checks={}
        rows=[]
        last=.5
        state=self.start
        da,db=self.delays
        late=self.count-13-768
        end=self.count-13
        observe=self.count-256
        self.states=[]
        for i,x in enumerate(self.fresh[:-1]):
            s,t,h,p=x
            self.states.append(state)
            g,m,d=state
            if observe<=i<end and g not in checks:
                if actor is not None:
                    before=process_time()
                    actions=self.probe(actor,state,last)
                    self.probe_cpu+=process_time()-before
                else:
                    actions=saved[2][str(g)][1]
                if len(actions)!=len(VALUES) or set(actions)-set("01"):
                    raise ValueError("Bad probe actions")
                checks[g]=(i,actions)
            if actor is not None:
                word=self.sensor(x,state,last)
                if i:
                    actor.learn(word)
                command=actor.step(word)
            else:
                command=int(saved[0][i])
            if type(command) is not int or not 0<=command<2:
                raise ValueError("Bad command")
            acts.append(str(command))
            if g in checks and i==checks[g][0] and checks[g][1][VALUES.index(x)]!=acts[-1]:
                raise ValueError("Sham differs")
            a=2*command-1
            gain=24*s*g*(i+da<self.count)
            fee=21*t*h*(i+db<self.count)
            if gain:
                invoices[i+da]+=a*gain
            if fee:
                invoices[i+db]+=a*fee
            actual=50+invoices[i]
            if not 0<=actual<=100:
                raise ValueError("Infeasible payment")
            last=int(self.rolls[i]<actual)
            bills.append(str(last))
            prices.append(actual)
            q=gain+fee+self.cont[i]*p
            loss=abs(q)-a*q
            ready=(-p if self.law=="reverse" and i>=self.cut else p)
            rows.append((g,h,s,t,a,ready,loss,a*(gain+fee)))
            state=self.advance(i,a,state)
        if actor is not None:
            actor.learn(self.sensor(self.fresh[-1],state,last))
        tapes=["".join(acts),"".join(bills),{str(k):list(r) for k,r in checks.items()}]
        if saved is not None and tapes!=saved:
            raise ValueError("Changed payments or probes")
        if sum(prices)!=50*self.count+sum(r[-1] for r in rows):
            raise ValueError("Unsettled payment")
        def subset(which,seq):
            eligible=[]
            for g,h,s,t,a,target,*_ in seq:
                if which=="free" and not g and not h:
                    eligible.append(a==target)
                if which=="close" and g and h and s==-t and s!=target:
                    eligible.append(a==target)
                if which=="strong" and g and not h:
                    eligible.append(a==s)
                if which=="weak" and h and not g:
                    eligible.append(a==t)
            return 100*fmean(eligible) if eligible else 0.
        results=[[],[]]
        for g,(i,actions) in checks.items():
            for (s,t,h,p),act in zip(VALUES,actions,strict=True):
                q=24*g*s+21*h*t+self.cont[i]*p
                if q:
                    results[g].append((2*int(act)-1)*q>0)
        full=[bool(r) and all(r) for r in results]
        tail=rows[late:end]
        score=dict(turns=self.count,earned=100*fmean(map(int,bills)),expected=fmean(prices),
                   oracle=self.best,regret=fmean(r[-2] for r in rows),
                   post=fmean(r[-2] for r in rows[self.cut:]),late=fmean(r[-2] for r in tail),
                   prepare=subset("free",tail),early=subset("free",rows[self.cut:self.cut+384]),
                   close=subset("close",tail),strong=subset("strong",tail),weak=subset("weak",tail),
                   free_table=100*full[0],cost_table=100*full[1],full_table=100*all(full),
                   probe_moves=len(checks)*len(VALUES),coverage=50*len(checks),
                   stock=100*fmean(r[0] for r in tail))
        return dict(tapes=tapes,score=score,probes=[],extra={})


def verify_sluice(root,plan,key):
    pairs=common=moves=0
    for area,i,task,method in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        paths={}
        for law in plan["laws"]:
            stamp,r=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{method}.json.gz").read_bytes()))
            if stamp!=[key,area,i,task,law,method]:
                raise ValueError("Wrong case")
            paths[law]=r["tapes"]
        w=Sluice(plan["namespace"],area,i,task,"live")
        u=paths["live"]
        for law in ("reverse","release"):
            z=Sluice(plan["namespace"],area,i,task,law)
            if (w.fresh,w.spare,w.start,w.order,w.offset,w.v,w.seed,w.rolls,w.cut)!=(
                    z.fresh,z.spare,z.start,z.order,z.offset,z.v,z.seed,z.rolls,z.cut):
                raise ValueError("Unmatched")
            v=paths[law]
            first=w.cut
            if law=="release":
                while first<w.count:
                    s,_,_,p=w.fresh[first]
                    if s!=p*(2*int(u[0][first])-1):
                        break
                    first+=1
            # The actuator first changes at the end of that choice.
            count=min(w.count,first+1)
            if u[0][:count]!=v[0][:count] or u[1][:count]!=v[1][:count]:
                raise ValueError("Acted differently before the new sensor")
            pairs+=1
            common+=count
            moves+=int(first<w.count)
    return dict(pairs=pairs,common=common,moves=moves)
