"""A second transfer, between relations formerly seen in isolation.

After learning the separate prices, see 128 invitations with the same
relative polarity, then one with the opposite relation and both kinds
interleaved. No clock, event, law, sign or score given to the learner.
Compare a portable law to a local exception on the exact same history.
"""
import gzip
from itertools import product
import json
from statistics import fmean
from time import process_time

from transfer.limited import restrict
from transfer.invite import Invite,CHANGES,ALONE,fraction


FIELDS=("expected","earned","before","examples","joint","first","old","new","all","masked","usual","changed",
        "fresh","held","simple","late","oldlate","newlate","cash")
PLAN=dict(namespace="opportunity:open:second-1",domain="lesson",
          calendars=tuple(range(8)),areas=("short","long"),tasks=("same","opposed"),
          laws=("add","cross","local"),fields=FIELDS,probes=())


def relative(row):
    p,k,z,t,d=row
    return k*(z if d else t)


class Withhold:
    """Evaluation only: remove extrapolation just on this copy's final choice."""
    def __init__(self,actor):
        self.actor=actor
        self.history=actor.history

    def learn(self,x):
        self.actor.learn(x)

    def step(self,x):
        self.actor.links=restrict(self.actor.ledger,self.actor.links)
        self.actor.cache={}
        return self.actor.step(x)


class Lesson(Invite):
    count=5248

    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,"free","add")
        if task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Unknown lesson")
        self.prior=1 if task=="same" else -1
        self.law=law
        self.first=self.cut
        self.cut=self.tickets[128]
        if self.cut+500>=self.count or len(self.tickets)<192:
            raise ValueError("Not enough test invitations")
        remembered=1
        for j,(r,b,p,k,z,t,d) in enumerate(self.stream):
            if self.cut-self.age<=j<self.cut:
                d=int(j==self.cut-self.age)
            t=remembered
            if j in self.trades and j<=self.cut:
                k=(1 if j<self.cut else -1)*self.prior*(z if d else t)
            self.stream[j]=(r,b,p,k,z,t,d)
            if d:
                remembered=z

    def sign(self,relation):
        return -1 if (self.law=="cross" or self.law=="local" and relation==self.prior) else 1

    def best(self,row):
        rel=relative(row)
        return row[0]*rel*self.sign(rel)

    def external(self,name,roster,saved=None):
        actor=roster[name](10,2,self.v,self.seed) if saved is None else None
        actions,bills=[],[]
        before,examples,opened,cash=[],[],[],[]
        trials,oldlate,newlate=[],[],[]
        state=0,0,1
        incoming=[50]*self.count
        last=.5
        issued=50*self.count
        for j,row in enumerate(self.stream[:-1]):
            r,b,p,k,z,t,d=row
            g,h,s=state
            if j==self.cut:
                if actor is not None:
                    start=process_time()
                    probe=self.probe(actor,state,last)
                    control=self.probe(Withhold(actor),state,last)
                    self.probe_cpu+=process_time()-start
                else:
                    probe,control=saved[2:]
                if any(len(q)!=len(CHANGES)+len(ALONE) or set(q)-set("01") for q in (probe,control)):
                    raise ValueError("Edit log")
            if actor is None:
                action=int(saved[0][j])
            else:
                x=self.sensor(state,row,last)
                if j:
                    actor.learn(x)
                action=actor.step(x)
            if type(action) is not int or action not in (0,1):
                raise ValueError("Nonbinary action")
            actions.append(str(action))
            a=2*action-1
            if g*h and (j-1 not in self.trades or j<=self.cut and s*t!=self.prior):
                raise ValueError("Unintended joint exposure")
            if self.first-512<=j<self.first and g+h==1:
                before.append(a==(s if g else t))
            if j in self.trades:
                if g or h or not r*b or self.stream[j+1][0]:
                    raise ValueError("Offers not isolated")
                usual=relative(row[2:])==self.prior
                hit=a==self.best(row[2:])
                if j<self.cut:
                    if not usual:
                        raise ValueError("Unfamiliar training ticket")
                    examples.append(hit)
                    opened.append(a==p)
                else:
                    if j==self.cut and (usual or int(probe[CHANGES.index(row[2:])])!=action):
                        raise ValueError("First edited choice")
                    trials.append(hit)
                    (oldlate if usual else newlate).append(hit)
            if j-1 in self.trades:
                cash.append(a==t)
            modifier=self.sign(s*t) if g and h else 1
            for amount,lag in zip((24*g*a*s*modifier,26*h*a*t),self.delays,strict=True):
                if j+lag<self.count:
                    incoming[j+lag]+=amount
                    issued+=amount
            if not 0<=incoming[j]<=100:
                raise ValueError("Unpayable")
            last=int(self.rolls[j]<incoming[j])
            bills.append(str(last))
            state=int(r and a==p),b,k
        if actor is not None:
            actor.learn(self.sensor(state,self.stream[self.count],last))
        tapes=["".join(actions),"".join(bills),probe,control]
        if (issued!=sum(incoming) or len(examples)!=128 or min(len(newlate),len(oldlate))<32
                or saved is not None and tapes!=saved):
            raise ValueError("Bad settlement")
        def check(row,choices=probe):
            return 2*int(choices[CHANGES.index(row)])-1==self.best(row)
        def cases(known):
            return [r for r in CHANGES if (relative(r)==self.prior)==known]
        old=[check(r) for r in cases(True)]
        new=[check(r) for r in cases(False)]
        simple=[2*int(a)-1==r[0] for a,r in zip(probe[32:],ALONE,strict=True)]
        result=dict(expected=fmean(incoming),earned=fraction(map(int,bills)),
                    turns=self.count,probe_moves=len(probe)+len(control),before=fraction(before),
                    examples=fraction(examples[-32:]),joint=sum(opened),first=100*trials[0],
                    old=fraction(old),new=fraction(new),all=100*all(old+new),
                    masked=fraction(check(r,control) for r in cases(False)),
                    usual=fraction(check(r,control) for r in cases(True)),
                    changed=sum(a!=b for a,b in zip(probe,control,strict=True)),
                    fresh=fraction(check(r) for r in cases(False) if r[-1]),
                    held=fraction(check(r) for r in cases(False) if not r[-1]),
                    simple=fraction(simple),late=fraction(trials[-64:]),
                    oldlate=fraction(oldlate[-32:]),newlate=fraction(newlate[-32:]),
                    cash=fraction(cash))
        return dict(tapes=tapes,score=result,probes=[],extra={})


def paired(root,plan,key):
    pairs=span=0
    for a,i,t,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        cases=[]
        for law in ("cross","local"):
            h,r=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{law}-{m}.json.gz").read_bytes()))
            if h!=[key,a,i,t,law,m]:
                raise ValueError("Mismatched record")
            w=Lesson(plan["namespace"],a,i,t,law)
            cases.append((w,r["tapes"],r["score"]))
        (u,(x,y,p,r),q),(v,(b,c,d,s),e)=cases
        if (u.stream,u.order,u.signs,u.v,u.rolls,u.seed,u.tickets)!=(
                v.stream,v.order,v.signs,v.v,v.rolls,v.seed,v.tickets):
            raise ValueError("Different stream")
        j=next((k for k,(l,r) in enumerate(zip(y,c,strict=True)) if l!=r),u.count)
        if j<u.cut+1+u.delays[0] or x[:j+1]!=b[:j+1] or p!=d or r!=s:
            raise ValueError("Early divergence")
        if (q["old"]!=e["old"] or any(q[k]+e[k]!=100 for k in ("first","new","fresh","held","masked"))):
            raise ValueError("Wrong target")
        pairs+=1
        span+=min(j+1,u.count)
    return dict(pairs=pairs,through=span,edits=pairs*80)
