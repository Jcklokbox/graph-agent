"""The same inputs can mean 'latest' or 'latest for this object'.

Two clocks emit binary signals. The tag may be an irrelevant change
in appearance, or it can say WHICH past reading to use. Only the
scorer sees clock, tag, signal, schedule and winning action. Ordinary
filler observations and all paid choices count.
"""
from hashlib import sha256
from random import Random
from statistics import fmean

AREAS = {"meter":(2,0),"coin":(2,1),"third":(3,3)}
FIELDS = ("earned","expected","early","late","agree","conflict","opportunities","target_income")
DIGITS = "0123456789a"


class Shelves:
    """A new schedule per area/calendar and one vs two recent writes."""
    probes = ()
    probe_cpu = 0.

    def __init__(self,namespace,area,index,task,law):
        if task not in ("one","two") or law not in ("recent","own"):
            raise ValueError("Unknown memory question")
        self.k,self.coins = AREAS[area]
        self.law,self.details = law,[]
        def rng(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{task}/{tag}".encode()).digest())

        labels = rng("labels")
        self.v = labels.randrange(6)
        self.actions = labels.sample(range(self.k),2)
        self.seed = rng("actor").getrandbits(32)
        bit = labels.randrange(5)
        self.mask = 1<<bit
        self.words = {}
        for i,code in enumerate(labels.sample(range(16),8)):
            raw = tuple((code>>j)&1 for j in range(4))
            for lane in range(2):
                self.words[i,lane] = raw[:bit]+(lane,)+raw[bit:]
        n = rng("duration").randint(160,200)
        order = rng("actions")
        noise = rng("noise")
        self.inputs,self.queries = [],{}
        latest = {}
        def neutral(count):
            for _ in range(count):
                self.inputs.append(self.words[noise.randrange(2,7),noise.randrange(2)])
        for j in range(n):
            number = 2 if task=="two" or not j else 1
            for lane in order.sample(range(2),number):
                neutral(order.randint(0,2))
                color = latest[lane] = order.randrange(2)
                self.inputs.append(self.words[color,lane])
            neutral(order.randint(1,3))
            ask = order.randrange(2)
            self.queries[len(self.inputs)] = (j,ask,color,latest[ask])
            self.inputs.append(self.words[7,ask])
        self.cut = n//2
        self.inputs.append(self.words[2,0])
        draws = rng("bills")
        self.draws = [tuple(draws.random() for _ in range(self.coins)) for _ in self.inputs[:-1]]

    def correct_pair(self,selection,ask):
        if selection is None:
            return False
        lanes = range(2) if self.law=="recent" else (ask,)
        return ({frozenset(u) for u in selection} ==
                {frozenset(self.words[c,j] for j in lanes) for c in (0,1)})

    def life(self,actor=None,saved=None):
        if (actor is None)==(saved is None):
            raise ValueError("Need a learner or saved tape")
        n = len(self.draws)
        if saved is not None and (len(saved)!=2 or any(len(s)!=n for s in saved)):
            raise ValueError("Incomplete history")
        actions,bills,rates,fees = [],[],[],[]
        early,common,conflicts,late,target,explains = [],[],[],[],[],[]

        def frame(t,pay):
            raw = self.inputs[t]
            return (*raw[:self.v],pay,*raw[self.v:])

        x = frame(0,.5)
        for t,draw in enumerate(self.draws):
            a = actor.step(x) if actor is not None else int(saved[0][t])
            if type(a) is not int or not 0 <= a < self.k:
                raise ValueError("Bad command")
            price = 5
            if t in self.queries:
                j,ask,now,own = self.queries[t]
                good = a==self.actions[own if self.law=="own" else now]
                price = 9 if good else 1 if a in self.actions else 2
                if j < self.cut:
                    early.append(good)
                else:
                    late.append(good)
                    (common if now==own else conflicts).append(good)
                    target.append(price/10)
                    if actor is not None and hasattr(actor,"selection"):
                        explains.append(self.correct_pair(actor.selection,ask))
            cents = sum(u < price/10 for u in draw) if draw else price
            pay = cents/(len(draw) or 10)
            actions.append(str(a))
            bills.append(DIGITS[cents])
            rates.append(price/10)
            fees.append(pay)
            x = frame(t+1,pay)
            if actor is not None:
                actor.learn(x)
        tape = ["".join(actions),"".join(bills)]
        if saved is not None and tape!=saved:
            raise ValueError("Paid history drift")
        if not common or not conflicts:
            raise ValueError("Both exposed agreement and conflict are required")
        score = dict(earned=100*fmean(fees),expected=100*fmean(rates),early=100*fmean(early),
                     late=100*fmean(late),agree=100*fmean(common),conflict=100*fmean(conflicts),
                     opportunities=len(conflicts),target_income=100*fmean(target),turns=n)
        extra = {}
        if actor is not None:
            extra["paired"] = int(getattr(actor,"mask",None)==self.mask)
            if explains:
                extra["correct_marker"] = 100*fmean(explains)
        return dict(tapes=tape,score=score,extra=extra,probes=[])

    def external(self,name,roster,saved=None):
        actor = None if saved is not None else roster[name](6,self.k,self.v,self.seed)
        return self.life(actor,saved)


def check_twins(recent,own):
    """First differing ACTUAL payment, never a theoretical mean switch."""
    (x,r),(y,s) = recent,own
    if not len(x)==len(y)==len(r)==len(s):
        raise ValueError("Unequal clocks")
    cut = next((i+1 for i,(a,b) in enumerate(zip(r,s,strict=True)) if a!=b),len(x))
    if x[:cut]!=y[:cut]:
        raise ValueError("Actions diverged before feedback")
    return cut


def verify_pairs(root,plan,key):
    """Cross-check every charge against its other role in the same schedule."""
    import gzip
    import json
    from itertools import product

    cases = product(*(plan[k] for k in ("areas","calendars","tasks","methods")))
    lengths = []
    for a,i,t,m in cases:
        pair = []
        for role in ("recent","own"):
            path = root/f"{a}-{i}-{t}-{role}-{m}.json.gz"
            stamp,row = json.loads(gzip.decompress(path.read_bytes()))
            if stamp != [key,a,i,t,role,m]:
                raise ValueError("Mismatched role pair")
            pair.append(row["tapes"]["paid"] if plan.get("domain")=="cross" else row["tapes"])
        lengths.append(check_twins(*pair))
    return dict(count=len(lengths),charged_prefix_ticks=sum(lengths))
