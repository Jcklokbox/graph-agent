"""Open out-of-codebook replication with a deliberately ambiguous rule.

Two games have the *same* observable inputs up to the first
contradictory purchase. At that one choice the globally optimal
action for one must be wrong in the other. No score combines them.
"""
from dataclasses import replace
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.challenge import Challenge, _Trial, _World, _scores, CUE, WAIT

FIELDS=("mean_payment","direct_tail_aligned_correct","direct_tail_conflict_correct",
        "reserve_tail_collected","first_correct","first_collected","first_gain",
        "cold_aligned_collected","cold_conflict_collected","cold_gain",
        "late_collected","joint_gain","switch_cue","switch_display","switch_claim",
        "second_claim","back_eight","lag","unseen","wrong_after")


class Swap(Challenge):
    """Anonymous readings, randomized actuator semantics and arbitrary meter position."""
    def __init__(self,namespace,area,index,task,law):
        if area not in ("drift","buzz") or law not in ("recall","display") or task!="branch":
            raise ValueError("Unexpected swap plan")
        self.law=law
        self.details=self.probes=()
        self.probe_cpu=0.
        def stream(part):
            return Random(sha256(f"{namespace}/{area}/{index}/{part}".encode()).digest())
        labels=stream("mapping")
        self.k=3
        self.vi=labels.randrange(6)
        self.commands=labels.sample(range(3),3)
        self.translate=dict(zip(product((0,1),repeat=5),labels.sample(list(product((0,1),repeat=5)),32),strict=True))
        self._seed=stream("seed").getrandbits(32)
        p,q=stream("logic"),stream("transit")
        cut=self._cutoff=p.randint(41,50)*8
        tr=[]
        for start in range(0,cut+192,8):
            both=list(product(range(2),repeat=2))
            direct=[(a,b,0) for a,b in both]
            deferred=[(a,b if start>=cut else a,1) for a,b in both]
            pack=direct+deferred
            if start==cut:
                a=index%2
                first=(a,(a^(index//2%2)),1)
                pack.remove(first)
                p.shuffle(pack)
                pack.insert(0,first)
            else:
                p.shuffle(pack)
            for a,b,delay in pack:
                n=q.randint(1,4)
                noise=tuple(q.randrange(2) if area=="drift" else b for _ in range(n))
                tr.append(_Trial(a,b,delay,noise))
        self._trials=tuple(tr)
        self.actual=tuple(replace(t,target=t.echo) if t.deferred and law=="display" else t for t in tr)
        self._turns=sum(3+len(t.transit) for t in tr)
        self.dispute=next(j for j,t in enumerate(tr) if t.deferred and t.target!=t.echo)
        self.fork=sum(3+len(t.transit) for t in tr[:self.dispute])+len(tr[self.dispute].transit)+1

    def frame(self,raw,w):
        # A different payment rule need NOT change the already observed
        # announcement. At the end of a life the next frame wraps normally.
        if w.stage==CUE:
            raw=(*raw[:3],self._trials[w.i%len(self._trials)].target,*raw[4:])
        word=self.translate[raw[:5]]
        return (*word[:self.vi],raw[5],*word[self.vi:])

    def external(self,name,roster,saved=None):
        actor=None if saved is not None else roster[name](6,self.k,self.vi,self._seed)
        world=_World(self.actual)
        actions,payments=[],[]
        decisions=[]
        x=self.frame(world.start(),world)
        for step in range(self._turns):
            a=saved[0][step] if saved is not None else actor.step(x)
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad action")
            if hasattr(actor,'resolution'):
                decisions.append(actor.resolution)
            actions.append(a)
            x=self.frame(world.step(self.commands[a]),world)
            payments.append(x[self.vi])
            if actor is not None:
                actor.learn(x)
        tape=[actions,payments]
        if saved is not None and (tape!=saved or any(type(b) not in (float,int) for b in saved[1])):
            raise ValueError("Bad paid history")
        score=_scores(self._trials,self._cutoff,world.outcomes,payments)
        clash=[o for t,o in zip(self._trials,world.outcomes,strict=True)
               if t.deferred and t.target!=t.echo]
        k=self.dispute
        trial=self._trials[k]
        purchase=self.commands[actions[self.fork]]
        n=len(clash)
        lag=next((i for i,o in enumerate(clash) if o.collected),n)
        score.update(switch_cue=int(purchase==trial.target),switch_display=int(purchase==trial.echo),
                     switch_claim=int(clash[0].collected),second_claim=int(clash[1].collected),
                     back_eight=fmean(o.collected for o in clash[-8:]),lag=lag,unseen=int(lag==n),
                     wrong_after=fmean(not o.correct for o in clash[1:9]))
        info={}
        if decisions:
            if len(decisions)!=self._turns:
                raise ValueError("One decision per payment")
            next_two=[v for v,t in enumerate(self._trials)
                      if t.deferred and t.echo!=t.target][:2]
            for k,j in zip(("first","second"),next_two,strict=True):
                step=sum(3+len(u.transit) for u in self._trials[:j])+len(self._trials[j].transit)+1
                v=decisions[step]
                for reason in ("ordinary","order","borrow","paid","retracted"):
                    info[k+"_"+reason]=int(v.basis==reason)
                info[k+"_change"]=int(v.action!=v.otherwise)
            info["new_actions"]=sum(v.action!=v.otherwise for v in decisions)
            info["used_orders"]=sum(v.basis=="order" for v in decisions)
        return dict(tapes=tape,score=score,extra=info,probes=[])


def verify_swap(root,plan,key):
    cases=ticks=changed=0
    for area,i,t,m in product(*(plan[k] for k in ("areas","calendars","tasks","methods"))):
        both=[]
        for law in ("recall","display"):
            path=root/f"{area}-{i}-{t}-{law}-{m}.json.gz"
            stamp,row=json.loads(gzip.decompress(path.read_bytes()))
            if stamp!=[key,area,i,t,law,m]:
                raise ValueError("Wrong stamp")
            both.append(row)
        x,y=both
        w=Swap(plan["namespace"],area,i,t,"recall")
        # A valid receipt can already differ in the sensory word at the
        # *next* tick, though both purchase bills are still the same.
        j=w.fork
        if any(a[:j+1]!=b[:j+1] for a,b in zip(x["tapes"],y["tapes"],strict=True)):
            raise ValueError("A decision changed before any new evidence")
        u,v=x["score"],y["score"]
        for name in ("switch_cue","switch_display"):
            if u[name]!=v[name]:
                raise ValueError("Inconsistent first conflict")
        if u["switch_claim"]+v["switch_claim"]>u["switch_cue"]+u["switch_display"]:
            raise ValueError("Both sides cannot win")
        vcase=Swap(plan["namespace"],area,i,t,"display")
        left,right=_World(w.actual),_World(vcase.actual)
        obs=w.frame(left.start(),left),vcase.frame(right.start(),right)
        charged=0
        for a,b in zip(x["tapes"][0],y["tapes"][0],strict=True):
            if obs[0]!=obs[1]:
                break
            if a!=b:
                raise ValueError("A choice anticipated a missing receipt")
            obs=(w.frame(left.step(w.commands[a]),left),vcase.frame(right.step(vcase.commands[b]),right))
            charged+=1
        if charged<j+1 or (charged==j+1)!=(w.commands[x["tapes"][0][j]]!=WAIT):
            raise ValueError("Unexpected information time")
        ticks+=charged
        cases+=1
        changed+=u["switch_cue"]+u["switch_display"]
    return dict(count=cases,charged_prefix_ticks=ticks,first_informative=changed)
