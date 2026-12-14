"""Scope of a paid contradiction: two anonymous places, one or two receipt sets."""
from dataclasses import replace
from hashlib import sha256
from itertools import combinations,product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.challenge import Challenge, _Trial, _World, _scores, CUE, FORK, SETTLE

FIELDS=("mean_payment","direct_tail_aligned_correct","direct_tail_conflict_correct",
        "reserve_tail_collected","first_a","first_b","other_a","other_b",
        "other_both","cold_aligned_collected","cold_conflict_collected","cold_gain",
        "back","late_gain","other_cue","first_b_cue")
LAWS=("RR","RD","DR","DD")


class Branches(Challenge):
    """The first A, B, reversed A, reversed B conflicts test transfer.

    Both stores use the same physical commands. On the public layout
    the receipt words are shared; in the private layout the receipt
    words are disjoint. All earlier announcements are identical in law.
    """
    def __init__(self,namespace,area,index,task,law):
        if area not in ("drift","buzz") or task not in ("private","public") or law not in LAWS:
            raise ValueError("Unknown branch worlds")
        self.details=self.probes=()
        self.law=law
        self.probe_cpu=0.
        self.private=task=="private"
        self.k=3
        def stream(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())
        labels=stream("map")
        self.vi=labels.randrange(7)
        self.commands=labels.sample(range(3),3)
        self.translate=dict(zip(product((0,1),repeat=6),labels.sample(list(product((0,1),repeat=6)),64),strict=True))
        self._seed=stream("seed").getrandbits(32)
        p,q=stream("logic"),stream("transit")
        cut=self._cutoff=p.randint(43,51)*12
        trials,self.shop,self.disputes=[],[],[]
        self.fork={}
        ticks=0
        for start in range(0,cut+192,12):
            direct=[(a,b,None) for a,b in product(range(2),repeat=2)]
            alignment=[(a,a,k) for a,k in product(range(2),repeat=2)]
            conflicts=[(a,1-a,k) for a,k in product(range(2),repeat=2)]
            pack=direct+alignment+(alignment if start<cut else conflicts)
            if start!=cut:
                p.shuffle(pack)
            else:
                p.shuffle(pack)
                picks=[index%2,(index//2)%2]
                substitutes=iter((picks[k]^rev,1-(picks[k]^rev),k)
                                 for rev,k in product(range(2),repeat=2))
                pack=[next(substitutes) if s is not None and a!=b else (a,b,s) for a,b,s in pack]
            for a,b,s in pack:
                n=q.randint(1,3)
                travel=tuple(q.randrange(2) if area=="drift" else b for _ in range(n))
                if s is not None and a!=b:
                    self.disputes.append(len(trials))
                    self.fork[len(trials)]=ticks+1+n
                self.shop.append(s)
                trials.append(_Trial(a,b,int(s is not None),travel))
                ticks+=3+n
        self._trials=tuple(trials)
        self.actual=tuple(replace(t,target=t.echo) if s is not None and law[s]=="D" else t
                          for t,s in zip(trials,self.shop,strict=True))
        self._turns=ticks

    def frame(self,raw,w):
        j=w.i%len(self._trials)
        if w.stage==CUE:
            raw=(*raw[:3],self._trials[j].target,*raw[4:])
        show=(w.stage==FORK or w.stage==SETTLE and self.private)
        label=(self.shop[j] or 0) if show else 0
        word=self.translate[(label,*raw[:5])]
        return (*word[:self.vi],raw[5],*word[self.vi:])

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](7,self.k,self.vi,self._seed)
        world=_World(self.actual)
        actions,payments=[],[]
        x=self.frame(world.start(),world)
        for step in range(self._turns):
            a=saved[0][step] if saved is not None else actor.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad action")
            actions.append(a)
            x=self.frame(world.step(self.commands[a]),world)
            payments.append(x[self.vi])
            if actor is not None:
                actor.learn(x)
        tape=[actions,payments]
        if saved is not None and (tape!=saved or any(type(b) not in (float,int) for b in saved[1])):
            raise ValueError("Bad paid history")
        # Use only aggregate and training fields; grade conflicts separately.
        score=_scores(self._trials,self._cutoff,world.outcomes,payments)
        zs=[world.outcomes[j] for j in self.disputes]
        use=[self.commands[actions[self.fork[j]]]==self._trials[j].target for j in self.disputes]
        hit=[int(z.collected) for z in zs]
        deferred=[z for k,z in enumerate(world.outcomes) if k>=self._cutoff and self.shop[k] is not None]
        score.update(first_a=hit[0],first_b=hit[1],other_a=hit[2],other_b=hit[3],
                     other_both=hit[2]*hit[3],other_cue=fmean(use[2:4]),first_b_cue=int(use[1]),
                     back=fmean(hit[-16:]),late_gain=fmean(z.gain_ticks for z in deferred[-32:])/100)
        score={k:score[k] for k in ("turns",*FIELDS)}
        return dict(tapes=tape,score=score,extra={},probes=[])


def verify_branches(root,plan,key):
    count=steps=0
    for a,i,t,m in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        cases=[]
        for l in LAWS:
            stamp,r=json.loads(gzip.decompress((root/f"{a}-{i}-{t}-{l}-{m}.json.gz").read_bytes()))
            if stamp!=[key,a,i,t,l,m]:
                raise ValueError("Wrong label")
            cases.append((Branches(plan["namespace"],a,i,t,l),r["tapes"][0]))
        for (x,seq),(y,alt) in combinations(cases,2):
            u,v=_World(x.actual),_World(y.actual)
            p,q=x.frame(u.start(),u),y.frame(v.start(),v)
            s=0
            for b,c in zip(seq,alt,strict=True):
                if p!=q:
                    break
                if b!=c:
                    raise ValueError("Before any new evidence")
                p=x.frame(u.step(x.commands[b]),u)
                q=y.frame(v.step(y.commands[c]),v)
                s+=1
            first=next(x.fork[j] for j in x.disputes if x.actual[j]!=y.actual[j])
            if s<=first:
                raise ValueError("Information too early")
            count+=1
            steps+=s
    return dict(count=count,charged_prefix_ticks=steps)
