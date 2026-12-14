"""Different explanations of identical history, resolved one address at a time.

There are two kinds of query. On each, latest or presence of a
particular color since the last question determines the right action.
Initially the questions never distinguish those rules. Only after
a matching sequence of actual paid actions can a learner tell them
apart. No color, sequence or tag labels are supplied to a learner.
"""
from hashlib import sha256
from itertools import combinations, product
import gzip
import json
from random import Random
from statistics import fmean

from transfer.shelves import AREAS, DIGITS, Shelves, check_twins

FIELDS = ("earned","expected","initial","lessons","first","other_early",
          "other_late","teacher_late","common","last_common","missed")


def translated(word, order, offset):
    """One fixed invertible xor shear followed by a shift."""
    bits = [word[i] for i in order]
    return tuple(x ^ (bits[0] if j else 0) ^ offset[j] for j,x in enumerate(bits))


def law_wants(rule,cues,focal):
    if rule=="F":
        return focal if focal in cues else 1-focal
    if rule=="L":
        return cues[-1]
    raise ValueError("Unknown law")


class Gate(Shelves):
    """F and L on the teacher and trainee query respectively. A fresh life per law."""

    def __init__(self,namespace,area,index,task,law):
        if task not in ("axis","woven") or law not in ("LL","LF","FL","FF"):
            raise ValueError("Unknown panel")
        self.k,self.coins = AREAS[area]
        self.law,self.details = law,[]
        def stream(tag):
            return Random(sha256(f"{namespace}/{area}/{index}/{tag}".encode()).digest())

        labels = stream("labels")
        self.v = labels.randrange(6)
        self.actions = labels.sample(range(self.k),2)
        self.seed = stream("actor").getrandbits(32)
        self.focal = labels.randrange(2)
        self.teacher = labels.randrange(2)
        bit = labels.randrange(5)
        order = [bit,*labels.sample([i for i in range(5) if i!=bit],4)]
        offset = [labels.randrange(2) for _ in range(5)]
        self.mask = 1<<bit if task=="axis" else 31
        self.words = {}
        for i,code in enumerate(labels.sample(range(16),8)):
            raw = tuple((code>>j)&1 for j in range(4))
            for side in (0,1):
                word = raw[:bit]+(side,)+raw[bit:]
                self.words[i,side] = word if task=="axis" else translated(word,order,offset)

        design = stream("questions")
        timing = stream("timing")
        distractor = stream("fillers")
        self.inputs,self.queries = [],{}
        f,x = self.focal,1-self.focal
        def neutral(count):
            for _ in range(count):
                self.inputs.append(self.words[distractor.randrange(2,7),distractor.randrange(2)])
        def ask(phase,role,colors):
            for side,color in zip(timing.sample((0,1),len(colors)),colors,strict=True):
                neutral(timing.randint(0,2))
                self.inputs.append(self.words[color,side])
            neutral(timing.randint(1,3))
            self.queries[len(self.inputs)] = (phase,role,colors)
            self.inputs.append(self.words[7,self.teacher^role])

        for _ in range(design.randint(100,116)):
            ask("initial",design.randrange(2),(design.randrange(2),))
        def common():
            ask("common",design.randrange(2),design.choice(((f,),(x,),(x,f),(x,x),(f,f))))
        for _ in range(8):
            for _ in range(3):
                common()
            ask("lesson",0,(f,x))
        for j in range(24):
            for role in ((1,0) if j==0 else design.sample((0,1),2)):
                for _ in range(design.randrange(3)):
                    common()
                ask("test",role,(f,x))
        self.inputs.append(self.words[2,0])
        draws = stream("bills")
        self.draws = [tuple(draws.random() for _ in range(self.coins)) for _ in self.inputs[:-1]]

    def wants(self,current):
        phase,role,cues = self.queries[current]
        return self.actions[law_wants(self.law[role],cues,self.focal)]

    def rate(self,current,a):
        if current not in self.queries:
            return 5
        return 9 if a==self.wants(current) else 1 if a in self.actions else 2

    def pay(self,t,price):
        draw = self.draws[t]
        return sum(x<price/10 for x in draw) if draw else price

    def life(self,actor=None,saved=None):
        if (actor is None)==(saved is None):
            raise ValueError("Need actor xor recorded actions")
        n = len(self.draws)
        if saved is not None and (len(saved)!=2 or any(len(x)!=n for x in saved)):
            raise ValueError("Partial history")
        actions,bills,fees,rates = [],[],[],[]
        prefix,common,lessons = [],[],[]
        teacher,other,delays = [],[],[]
        def frame(t,pay):
            raw = self.inputs[t]
            return (*raw[:self.v],pay,*raw[self.v:])

        x = frame(0,.5)
        for t in range(n):
            a = actor.step(x) if actor is not None else int(saved[0][t])
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Bad command")
            price = self.rate(t,a)
            cents = self.pay(t,price)
            value = cents/(self.coins or 10)
            actions.append(str(a))
            bills.append(DIGITS[cents])
            fees.append(value)
            rates.append(price/10)
            if t in self.queries:
                phase,role,_ = self.queries[t]
                target = dict(initial=prefix,common=common,lesson=lessons,test=other if role else teacher)[phase]
                target.append(a==self.wants(t))
                # When would an opposite rule on this query have given a different bill?
                if phase=="test" and role:
                    alternate = 10-price if a in self.actions else price
                    delays.append(self.pay(t,alternate)!=cents)
            x = frame(t+1,value)
            if actor is not None:
                actor.learn(x)
        tape = ["".join(actions),"".join(bills)]
        if saved is not None and tape!=saved:
            raise ValueError("Paid history drift")
        if len(teacher)!=24 or len(other)!=24 or len(lessons)!=8:
            raise ValueError("Incomplete question calendar")
        def pc(values):
            return 100*fmean(values)
        score = dict(earned=pc(fees),expected=pc(rates),initial=pc(prefix),lessons=pc(lessons),
                     first=100*other[0],other_early=pc(other[:4]),other_late=pc(other[-12:]),
                     teacher_late=pc(teacher[-12:]),common=pc(common),last_common=pc(common[-24:]),
                     missed=next((j for j,v in enumerate(delays) if v),len(delays)),turns=n)
        return dict(tapes=tape,score=score,extra={},probes=[])

def validate(worlds,panel):
    """First actual feedback, and exact arithmetic bound on zero-shot answers."""
    counts = []
    for left,right in combinations(panel,2):
        u,v = worlds[left],worlds[right]
        if u.inputs!=v.inputs or u.queries!=v.queries or u.draws!=v.draws:
            raise ValueError("Different sensory or noise calendar")
        n = check_twins(panel[left]["tapes"],panel[right]["tapes"])
        first = next(t for t in u.queries if u.wants(t)!=v.wants(t))
        stage,role,_ = u.queries[first]
        same_teacher = left[0]==right[0]
        if n<=first or (stage,role)!=(("test",1) if same_teacher else ("lesson",0)):
            raise ValueError("Mismatch before the first separating question")
        if same_teacher:
            paired = panel[left]["score"]["first"]+panel[right]["score"]["first"]
            used = int(panel[left]["tapes"][0][first])
            if paired!=100*int(used in u.actions):
                raise ValueError("The first answer cannot be right in both worlds")
        counts.append(n)
    return counts


def verify_gate(root,plan,key):
    first,twins,recodes = {},[],0
    for a,i,t in product(*(plan[k] for k in ("areas","calendars","tasks"))):
        worlds = {law:Gate(plan["namespace"],a,i,t,law) for law in plan["laws"]}
        for name in plan["methods"]:
            panel = {}
            for law in plan["laws"]:
                path = root/f"{a}-{i}-{t}-{law}-{name}.json.gz"
                stamp,row = json.loads(gzip.decompress(path.read_bytes()))
                if stamp != [key,a,i,t,law,name]:
                    raise ValueError("Wrong comparison")
                panel[law] = row
                # Exact trajectory invariance required, not a new independent unit.
                if name in ("mixed","wide","joined","binding","dissent","toll"):
                    sig = (a,i,law,name)
                    if sig in first:
                        if first[sig]!=row["tapes"]:
                            raise ValueError("Affine recoding changed the notebook")
                        recodes += 1
                    else:
                        first[sig] = row["tapes"]
            twins.extend(validate(worlds,panel))
    return dict(count=len(twins),charged_prefix_ticks=sum(twins),identical_rewirings=recodes)
