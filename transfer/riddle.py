"""Interventions on the observed shortcut in open Market: no feedback from probes."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from copy import copy,deepcopy
from itertools import product
import json
import os
from pathlib import Path
from time import process_time

from transfer.agreement import indices
from transfer.current import Paired
from transfer.compact import Folded,FoldedBearer
from transfer.market import Market
from transfer.panel import panel

CONDITIONS=tuple(product(range(2),repeat=2))


def overlap(left,right):
    n,m=left.total(),right.total()
    # Integer numerator makes the tie independent of floating point summation.
    return sum(min(count*m,right[k]*n) for k,count in left.items())/(n*m) if n and m else 0.


class Choices(Folded):
    """Keep three cheap alternative rankings in shadow until the final read."""
    rank=None

    def reset(self):
        super().reset()
        self.past=defaultdict(Counter)
        self.future=defaultdict(Counter)
        self.count=Counter()
        self.gaps=defaultdict(Counter)

    def record(self,key,a,x,signs):
        if self.previous is not None:
            old=self.previous[0]
            self.past[key][old]+=1
            self.future[old][key]+=1
        if key in self.last:
            self.gaps[key][min(self.horizon+1,self.now-self.last[key])]+=1
        self.count[key]+=1
        super().record(key,a,x,signs)

    def likeness(self,j):
        u,v=self.pairs[j%len(self.pairs)]
        if self.rank=="count":
            return -abs(self.count[u]-self.count[v])
        if self.rank=="rhythm":
            return overlap(self.gaps[u],self.gaps[v])
        if self.rank=="edges":
            return overlap(self.past[u],self.past[v])+overlap(self.future[u],self.future[v])
        raise ValueError("Unknown readout")

    def donors(self,key):
        for site in super().donors(key):
            q=site.test
            if self.rank and q.best is not None:
                j=max(indices(q.equivalent(q.best)),key=self.likeness)
                if j!=q.best:
                    trial=copy(q)
                    trial.best=j
                    site=Paired(self.k,trial)
            yield site


class Audit(Choices):
    """Only a deliberate grader-side override may change the borrowing read."""
    flip=None
    marker=None

    def borrow(self,key,bits):
        if self.flip is not None:
            bits=bits.copy()
            bits[self.flip]=not bits[self.flip]
        bid=super().borrow(key,bits)
        self.marker=None if bid is None else bid[0]
        return bid


class Audited(FoldedBearer):
    guide_type=Audit


def advance(world,actor,key,prior):
    x=world.frame(key,.5 if prior is None else prior)
    if prior is not None:
        actor.learn(x)
    a=actor.step(x)
    if type(a) is not int or not 0<=a<3:
        raise ValueError("Bad deposit")
    return a


def prepare(world,tape):
    """Re-price the whole old exposure. Then redraw the actual prefix."""
    world.external("old",{},tape)
    actions,prices=tape
    actor=Audited(6,world.k,world.v,world.seed)
    start=0
    for block,bit,echo,before,after,coins in world.events:
        if echo is not None and bit!=echo:
            if start+len(before)+2!=world.fork:
                raise ValueError("Different conflict")
            return actor,start,bit,echo,before
        keys=[11,bit,*before]
        if echo is None:
            keys.extend((4,*after,5))
        else:
            a=actions[start+len(keys)]
            keys.extend((6+echo,9+bit if a==world.arms[bit] else 8))
        for label in keys:
            prior=prices[start-1] if start else None
            if advance(world,actor,label,prior)!=actions[start]:
                raise ValueError("Prefix changed")
            start+=1
    raise ValueError("Missing fork")


def path(world,actor,prior,bit,echo,before,move=False,flip=None,rank=None):
    """Independent physical fork, plus an optional *internal* ablation."""
    p=deepcopy(actor)
    order=(bit,11) if move else (11,bit)
    actions=[]
    for label in (*order,*before):
        a=advance(world,p,label,prior)
        actions.append(a)
        prior=(.8 if a==world.favored else .2) if label==11 else .5
    p.guide.marker=None
    p.guide.flip=flip
    p.guide.rank=rank
    actions.append(advance(world,p,6+echo,prior))
    return actions,p.guide.marker,p.resolution.basis


def location(world,actor,j):
    if j is None:
        return None
    q=actor.guide
    u,v=q.pairs[j%len(q.pairs)]
    return (int(j>=len(q.pairs)),world.words.index(u),world.words.index(v))


def inspect(case):
    namespace,area,i,tape=case
    timer=process_time()
    world=Market(namespace,area,i,"later","recall")
    actor,start,u,v,before=prepare(world,tape)
    prefix=process_time()-timer
    sample,labels,source={},{},{}
    ticks=0
    for name in ("original","moved","sham","count","edges","rhythm"):
        reserve=name in ("count","edges","rhythm")
        moves=[]
        for a,b in CONDITIONS:
            gap=tuple(reversed(before)) if name=="sham" else before
            actions,j,why=path(world,actor,tape[1][start-1],a,b,gap,
                               move=reserve or name=="moved",rank=name if reserve else None)
            ticks+=len(actions)
            moves.append(world.arms.index(actions[-1]))
            if (a,b)==(u,v):
                if name=="original":
                    if actions!=tape[0][start:world.fork+1]:
                        raise ValueError("Unchanged readout drifted")
                    actual=j
                labels[name]=location(world,actor,j)
                source[name]=why
        sample[name]=moves
    affected=None
    placebo=None
    if actual is not None:
        changed=[]
        for index in (actual,(actual+1)%(2*len(actor.guide.pairs))):
            actions,_,_=path(world,actor,tape[1][start-1],u,v,before,flip=index)
            if actions[:-1]!=tape[0][start:world.fork]:
                raise ValueError("Override began too early")
            changed.append(int(actions[-1]!=tape[0][world.fork]))
            ticks+=len(actions)
        affected,placebo=changed
        if placebo:
            raise ValueError("Negative control changed")
    return dict(area=area,index=i,actual=[u,v],marker=labels,basis=source,first=sample,
                sham_changed=int(before!=tuple(reversed(before))),prefix=start,probed=ticks,
                causal=affected,control=placebo,prefix_cpu=prefix,cpu=process_time()-timer)


def run():
    directory=Path(os.environ["GA_OUTPUT"])/"market"
    config,cells=panel(directory)
    jobs=[(config["namespace"],a,i,cells[a,i,"later","recall","bearer"]["tapes"])
          for a in config["areas"] for i in config["calendars"]]
    if len(jobs)!=16:
        raise ValueError("Wrong count")
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(inspect,jobs))
    print(json.dumps(dict(mode="riddle",revision=os.environ["GA_COMMIT"],
                          market=json.loads((directory/"summary.json").read_text())["evidence"],
                          data=rows),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    run()
