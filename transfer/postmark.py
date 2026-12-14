"""Same 128 anonymous observations, with four prices of remembering.

Retain the open Gap display, coin stream, timings and actions from Glass.
This is NOT the official score. The extra coin that looked like nuisance
may determine which command pays. Its value on the earlier reading and
on the immediately preceding reading coincide in every training example.
Their first disagreement is a test of prior choice, not a learnable fact.
"""
from copy import deepcopy
import gzip
from itertools import product
import json
from statistics import fmean
from time import process_time

from field_panel import worlds
from transfer.mosaic import fraction
from transfer.screened import Screen
from transfer.yard import Yard

FIELDS=("expected","earned","learned","before","after","early","late","next",
        "flip","latest","stamped","fresh","probe_moves")
PLAN=dict(namespace="first",areas=("set",),domain="postmark",
          calendars=tuple(range(12)),tasks=("blink","rain"),
          laws=("known","stamp","recent","idle"),fields=FIELDS,probes=())
FORK=tuple(product((0,1),repeat=2))


class Postmark(Yard):
    def __init__(self,namespace,area,i,task,law):
        if task not in PLAN["tasks"] or law not in PLAN["laws"]:
            raise ValueError("Unknown address")
        self.law=law
        self.details=[]
        tape=worlds.Tape(namespace,i,"gap")
        self.seed,self.coins,self.polarity=tape.actor_seed,tape.coins,tape.a
        tag=f"field:display:one:{namespace}:{i}:gap"
        screen=Screen(None,tag,task)
        self.j=screen.order.index(3)
        self.mask=screen.mask[3]  # mask indexed before permutation
        self.frames=[]
        self.responses={}
        self.pair=None
        k=0
        stream=tape.stream("live")
        previous=None
        for index in range(worlds.HORIZON+1):
            screen.time=index
            if index<worlds.HORIZON:
                previous=next(stream)
            self.frames.append(screen.read((*previous.frame,0.5))[:-1])
            if index==worlds.HORIZON or previous.preferred is None:
                continue
            old=screen.frames[index-(2 if k>=40 else 1)][0]
            recent=screen.frames[index-1][0]
            if k<40 and old!=recent:
                raise ValueError("Early difference")
            if k==40:
                self.pair=old,recent
                self.offer=index
            trial={"known":previous.preferred,"stamp":tape.a^old,
                   "recent":tape.a^recent,"idle":tape.other[k]}
            self.responses[index]=trial[law]
            k+=1
        if any(self.frames[i][self.j]^self.mask!=screen.frames[i][0] for i in range(len(self.frames))):
            raise ValueError("Wrong intervention coordinate")
        if self.offer!=82 or k!=56:
            raise ValueError("Gap schedule changed")

    def check(self,actor,prior):
        tested=[]
        for early,late in FORK:
            clone=deepcopy(actor)
            bill=prior
            for t,z in enumerate((early,late,None),self.offer-2):
                bits=list(self.frames[t])
                if z is not None:
                    bits[self.j]=z^self.mask
                x=(*bits,bill)
                clone.learn(x)
                a=clone.step(x)
                if type(a) is not int or a not in (0,1):
                    raise ValueError("Bad probe")
                if t<self.offer:
                    if t in self.responses:
                        raise ValueError("Probe would consume an informative bill")
                    bill=int(self.coins[t]<.5)
            tested.append(str(a))
        return "".join(tested)

    def external(self,name,roster,saved=None):
        actor=roster[name](13,2,12,self.seed) if saved is None else None
        answer,actions,bills,rates=[],[],[],[]
        last=.5
        for i,coin in enumerate(self.coins):
            if i==self.offer-2:
                if actor is None:
                    probes=saved[2]
                else:
                    start=process_time()
                    probes=self.check(actor,last)
                    self.probe_cpu+=process_time()-start
            if actor is None:
                a=int(saved[0][i])
            else:
                x=(*self.frames[i],last)
                if i:
                    actor.learn(x)
                a=actor.step(x)
            if type(a) is not int or a not in (0,1):
                raise ValueError("Unknown command")
            if i==self.offer and int(probes[FORK.index(self.pair)])!=a:
                raise ValueError("Wrong factual choice")
            p=.5
            if i in self.responses:
                answer.append(a==self.responses[i])
                p=.85 if answer[-1] else .15
            rates.append(p)
            last=int(coin<p)
            actions.append(str(a))
            bills.append(str(last))
        if actor is not None:
            actor.learn((*self.frames[-1],last))
        tapes=["".join(actions),"".join(bills),probes]
        if saved is not None and tapes!=saved or len(probes)!=4 or set(probes)-set("01"):
            raise ValueError("Unreconciled actions")
        stamp=[int(a)==(self.polarity^x) for a,(x,y) in zip(probes,FORK,strict=True)]
        recent=[int(a)==(self.polarity^y) for a,(x,y) in zip(probes,FORK,strict=True)]
        flip=[probes[0]!=probes[2],probes[1]!=probes[3]]
        latest=[probes[0]!=probes[1],probes[2]!=probes[3]]
        score=dict(turns=len(actions),expected=100*fmean(rates),earned=fraction(list(map(int,bills))),
                   learned=fraction(answer[:40]),before=fraction(answer[24:40]),
                   after=fraction(answer[40:]),early=fraction(answer[40:44]),late=fraction(answer[48:]),
                   next=100*answer[40],flip=fraction(flip),latest=fraction(latest),
                   stamped=100*all(stamp),fresh=100*all(recent),probe_moves=12)
        return dict(tapes=tapes,score=score,probes=[],extra={})


def verify_postmark(root,plan,key):
    pairs=all_frames=0
    for area,i,task in product(*(plan[k] for k in ("areas","calendars","tasks"))):
        worlds_=[Postmark(plan["namespace"],area,i,task,k) for k in plan["laws"]]
        for w in worlds_[1:]:
            for attr in ("frames","coins","offer","seed"):
                if getattr(w,attr)!=getattr(worlds_[0],attr):
                    raise ValueError("Changed display")
        all_frames+=len(worlds_[0].frames)
        for method in plan["methods"]:
            pair=[]
            for law in ("stamp","recent"):
                mark,data=json.loads(gzip.decompress((root/f"{area}-{i}-{task}-{law}-{method}.json.gz").read_bytes()))
                if mark!=[key,area,i,task,law,method]:
                    raise ValueError("Wrong pair")
                a,b,c=data["tapes"]
                j=worlds_[0].offer
                pair.append((a[:j+1],b[:j],c))
            if pair[0]!=pair[1]:
                raise ValueError("Different histories before payment")
            pairs+=1
    return dict(pairs=pairs,matched_readings=all_frames)
