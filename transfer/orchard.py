"""When does buying a worse action today improve a later opportunity?

All task labels, site names, propensity values, latent switch,
continuation optima, pair indicators and unused draws belong to the
scorer. The learner receives a stream of anonymous binary readings,
one actual payment and one action at a time.
"""
from hashlib import sha256
from itertools import product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.shelves import AREAS, check_twins

FIELDS = ("earned","expected","background","before","after","late","fee","late_fee",
          "ready","adopted","both","first","lag","absent","wrong_end","rest","repeat")


def gaps(matrix,start,actions):
    """Per-decision DP losses in integer cents with a stochastic payoff meter.

    The next visit's state is exactly the present command. The oracle
    knows a single phase and its horizon, not future random draws.
    Losses telescope to its advantage over the actual command sequence.
    """
    continuation = [0]*len(matrix)
    losses = []
    realised = 0
    for j in reversed(range(len(actions))):
        previous = start if j==0 else actions[j-1]
        a = actions[j]
        prices = [max(x+v for x,v in zip(row,continuation,strict=True)) for row in matrix]
        reward = matrix[previous][a]
        realised += reward
        losses.append(prices[previous]-reward-continuation[a])
        continuation = prices
    if sum(losses)!=continuation[start]-realised or any(x<0 for x in losses):
        raise ArithmeticError("Finite visit regret did not telescope")
    return losses[::-1]


class Orchard:
    """Three schedule pairs. H=harvest, C=rest. Hidden arbitrary physical commands."""
    details = probes = ()
    probe_cpu = 0.

    def __init__(self,namespace,area,index,task,law):
        if task not in ("onset","release","lure") or law not in ("same","new"):
            raise ValueError("Unknown pair")
        self.task,self.law = task,law
        self.k,self.coins = AREAS[area]
        def stream(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{task}/{tag}".encode()).digest())
        labels = stream("labels")
        self.v = labels.randrange(6)
        self.seed = stream("seed").getrandbits(32)
        self.h,self.c = labels.sample(range(self.k),2)
        self.words = [tuple((n>>b)&1 for b in range(5)) for n in labels.sample(range(32),6)]
        self.favorites = [labels.randrange(self.k) for _ in self.words]
        clock = stream("clock")
        n = clock.randint(160,200)
        self.cut = clock.randint(2*n//5,3*n//5)
        self.words_at,self.sites = [],[]
        for j in range(n):
            self.words_at.extend(clock.randrange(1,len(self.words)) for _ in range(clock.randint(0,4)))
            self.sites.append(len(self.words_at))
            self.words_at.append(0)
        self.words_at.append(2)
        meter = stream("meter")
        self.draws = [tuple(meter.random() for _ in range(self.coins)) for _ in self.words_at[:-1]]
        self.before,self.changed = self.matrix(False),self.matrix(True)

    def matrix(self,changed):
        table = []
        for previous in range(self.k):
            rates = [10]*self.k
            if self.task=="lure":
                harvest = 93 if changed and previous==self.c else 63
                rest = 12
            else:
                restored = (previous==self.c and (self.task=="release" or changed))
                harvest = 95 if restored or (changed and self.task=="release") else 45
                rest = 25
            rates[self.h],rates[self.c] = harvest,rest
            table.append(rates)
        return table

    def bill(self,t,price):
        draw = self.draws[t]
        return sum(x<price/100 for x in draw) if draw else price

    def assess(self,choices):
        """Measure the target site only; all visits including interleaves are charged elsewhere."""
        p,q = self.before,self.changed
        pre,post = choices[:self.cut],choices[self.cut:]
        second = q if self.law=="new" else p
        pre_loss = gaps(p,self.h,pre)
        post_loss = gaps(second,pre[-1],post)
        def pairs(start,actions):
            return list(zip([start,*actions[:-1]],actions,strict=True))

        later = pairs(pre[-1],post)
        first = lag = len(post)
        for j,(u,a) in enumerate(later):
            t=self.sites[self.cut+j]
            if p[u][a]!=q[u][a]:
                first = min(first,j)
            if self.bill(t,p[u][a])!=self.bill(t,q[u][a]):
                lag = min(lag,j)
        early = [p[u][a] for u,a in pairs(self.h,pre)]
        late = [second[u][a] for u,a in later]
        ready = fmean(pre_loss[-16:])<=5
        adopted = fmean(post_loss[-16:])<=5
        return dict(before=fmean(early),after=fmean(late),late=fmean(late[-16:]),
                    fee=fmean(post_loss),late_fee=fmean(post_loss[-16:]),
                    ready=100*ready,adopted=100*adopted,both=100*(ready and adopted),
                    first=first,lag=lag,absent=100*(lag==len(post)),
                    wrong_end=100*fmean(f>0 for f in post_loss[-16:]),
                    rest=100*fmean(a==self.c for a in post),
                    repeat=100*fmean(u==a==self.h for u,a in later))

    def prices(self,j):
        return self.changed if self.law=="new" and j>=self.cut else self.before

    def life(self,actor=None,saved=None):
        if (actor is None)==(saved is None):
            raise ValueError("Need one paid source")
        n = len(self.draws)
        if saved is not None and (len(saved)!=2 or len(saved[0])!=n or len(saved[1])!=2*n):
            raise ValueError("Incomplete visit history")
        actions,bills,fees,rates,bg,targets = [],[],[],[],[],[]
        def frame(t,pay):
            word = self.words[self.words_at[t]]
            return (*word[:self.v],pay,*word[self.v:])
        x = frame(0,.5)
        for t in range(n):
            a = actor.step(x) if actor is not None else int(saved[0][t])
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad command")
            word = self.words_at[t]
            if word:
                price = 80 if a==self.favorites[word] else 30
                bg.append(price)
            else:
                table = self.prices(len(targets))
                price = table[targets[-1] if targets else self.h][a]
                targets.append(a)
            charge = self.bill(t,price)
            pay = charge/(self.coins or 100)
            actions.append(str(a))
            bills.append(charge)
            rates.append(price)
            fees.append(pay)
            x = frame(t+1,pay)
            if actor is not None:
                actor.learn(x)
        tape = ["".join(actions),bytes(bills).hex()]
        if saved is not None and saved!=tape:
            raise ValueError("Paid history drift")
        score = dict(earned=100*fmean(fees),expected=fmean(rates),background=fmean(bg),
                     turns=n,**self.assess(targets))
        return dict(tapes=tape,score=score,extra={},probes=[])

    def external(self,name,roster,saved=None):
        actor = None if saved is not None else roster[name](6,self.k,self.v,self.seed)
        return self.life(actor,saved)


def verify_orchard(root,plan,key,world=Orchard):
    counts = []
    distinguish = 0
    for a,i,t in product(*(plan[k] for k in ("areas","calendars","tasks"))):
        w = world(plan["namespace"],a,i,t,"same")
        for m in plan["methods"]:
            rows,pair = [],[]
            for law in ("same","new"):
                path = root/f"{a}-{i}-{t}-{law}-{m}.json.gz"
                stamp,r = json.loads(gzip.decompress(path.read_bytes()))
                if stamp != [key,a,i,t,law,m]:
                    raise ValueError("Attempt mismatch")
                rows.append(r)
                actions,bills = r["tapes"]
                pair.append((actions,bytes.fromhex(bills)))
            n = check_twins(*pair)
            first = next((j for j,(u,v) in enumerate(zip(pair[0][1],pair[1][1],strict=True)) if u!=v),None)
            if first is not None and first not in w.sites[w.cut:]:
                raise ValueError("Unexpected site of first different bill")
            lag = (len(w.sites) if first is None else w.sites.index(first))-w.cut
            if any(r["score"]["lag"]!=lag for r in rows):
                raise ValueError("Wrong censoring")
            if rows[0]["score"]["first"]!=rows[1]["score"]["first"]:
                raise ValueError("Different initial probes")
            counts.append(n)
            distinguish += first is not None
    return dict(count=len(counts),charged_prefix_ticks=sum(counts),different_bill=distinguish)
