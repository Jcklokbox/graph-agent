"""Price two bids together on their first meeting.

No direct benefit of the command at a ticket. Activating the additional
service changes a future *joint* decision. What a worker remembers at
that decision can already matter one move earlier. Two laws coincide on
every training example but make opposite first-ticket recommendations.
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


FIELDS=("expected","earned","trained","first","table","all","fresh","held",
        "simple","early","late","accept","decline","cash","loss","tickets")
PLAN=dict(namespace="joint:open:invitation-1",areas=("short","long"),domain="invite",
          calendars=tuple(range(8)),tasks=("free",),laws=("add","cross"),
          fields=FIELDS,probes=())
SIGNS=(-1,1)
# p (purchase direction), k (advance reading), current z, stored t, marker
CHANGES=tuple(product(SIGNS,SIGNS,SIGNS,SIGNS,(0,1)))
ALONE=tuple((p,k,z,1,1) for p,k,z in product(SIGNS,repeat=3))


def fraction(rows):
    return 100*fmean(rows)


def optimum(row,law,both=True):
    p,k,z,t,d=row
    if not both:
        return p
    return p*k*(z if d else t)*(1 if law=="add" else -1)


class Invite(Challenge):
    count=4096
    probes=()

    def __init__(self,namespace,area,i,task,law):
        if task!="free" or area not in PLAN["areas"] or law not in PLAN["laws"]:
            raise ValueError("Unknown condition")
        self.law=law
        self.probe_cpu=0.
        self.delays=(3,11) if area=="short" else (11,3)
        def draw(name):
            return Random(sha256(f"{namespace}/{area}/{i}/{name}".encode()).digest())
        rng=draw("stream")
        self.cut=rng.randrange(2976,3168)
        j=self.cut
        self.tickets=[]
        while j+13<self.count:
            self.tickets.append(j)
            j+=rng.randrange(5,10)
        self.closed={j+s for j in self.tickets for s in (-1,1)}
        self.trades=set(self.tickets)
        self.age=rng.randint(3,8)
        mark=1
        self.stream=[]
        for j in range(self.count+1):
            u=rng.randrange(20)
            r,b=int(u<11),int(11<=u<18)
            if j in self.closed:
                r=b=0
            if j in self.trades:
                r=b=1
            p,k,z=(rng.choice(SIGNS) for _ in range(3))
            d=int(rng.randrange(4)==0)
            if self.cut-self.age<=j<self.cut:
                d=int(j==self.cut-self.age)
            self.stream.append((r,b,p,k,z,mark,d))
            if d:
                mark=z
        if not all((r*b)==(j in self.trades) for j,(r,b,*_) in enumerate(self.stream)):
            raise ValueError("Joint exposure")
        mask=draw("mapping")
        self.order=mask.sample(range(9),9)
        self.signs=[mask.choice(SIGNS) for _ in self.order]
        self.v=mask.randrange(10)
        self.seed=draw("actor").getrandbits(63)
        rng=draw("coins")
        self.rolls=[rng.randrange(100) for j in range(self.count)]

    def sensor(self,state,row,pay):
        g,h,s=state
        r,b,p,k,z,t,d=row
        signs=(2*g-1,2*h-1,s,2*r-1,2*b-1,p,k,z,2*d-1)
        bits=[int(signs[j]*offset>0) for j,offset in zip(self.order,self.signs,strict=True)]
        bits.insert(self.v,pay)
        return tuple(bits)

    def probe(self,actor,state,pay):
        # Old reading changed only in its recorded frame. No edits to
        # past commands, posted income, learned prices or physical map.
        source=self.order.index(7)
        out=[]
        for b,cases in ((1,CHANGES),(0,ALONE)):
            for p,k,z,t,d in cases:
                a=deepcopy(actor)
                recent=a.history.past
                original=list(recent[self.age-1])
                if original[source]!=self.signs[source]*self.stream[self.cut][5]:
                    raise ValueError("Not the recorded mark")
                original[source]=self.signs[source]*t
                x=self.sensor(state,(1,b,p,k,z,t,d),pay)
                a.learn(x)
                recent[self.age-1]=tuple(original)
                out.append(str(a.step(x)))
        return "".join(out)

    def external(self,name,roster,saved=None):
        actor=roster[name](10,2,self.v,self.seed) if saved is None else None
        state=0,0,1
        incoming=[50]*self.count
        actions,bills=[],[]
        last=.5
        trained,hit,accept,refuse,cash=[],[],[],[],[]
        pending=False
        issued=50*self.count
        for j,row in enumerate(self.stream[:-1]):
            g,h,s=state
            r,b,p,k,z,t,d=row
            if j==self.cut:
                if actor is not None:
                    start=process_time()
                    probe=self.probe(actor,state,last)
                    self.probe_cpu+=process_time()-start
                else:
                    probe=saved[2]
                if len(probe)!=len(CHANGES)+len(ALONE) or set(probe)-set("01"):
                    raise ValueError("Bad edit log")
            if actor is None:
                action=int(saved[0][j])
            else:
                x=self.sensor(state,row,last)
                if j:
                    actor.learn(x)
                action=actor.step(x)
            if type(action) is not int or action not in (0,1):
                raise ValueError("Unexpected command")
            actions.append(str(action))
            a=2*action-1
            if j<self.cut and g*h:
                raise ValueError("Joint before invitation")
            if self.cut-512<=j<self.cut and g+h==1:
                trained.append(a==(s if g else t))
            if j in self.trades:
                if g or h or not r*b or self.stream[j+1][0]:
                    raise ValueError("Nonisolated invitation")
                right=optimum(row[2:],self.law)
                hit.append(a==right)
                (accept if p==right else refuse).append(a==right)
                if j==self.cut and int(probe[CHANGES.index(row[2:])])!=action:
                    raise ValueError("The unedited probe disagrees")
            if pending:
                if not h:
                    raise ValueError("Missing second service")
                cash.append(a==t)
            pending=j in self.trades
            sign=-1 if self.law=="cross" and g and h else 1
            for offer,delay in zip((24*g*a*s*sign,26*h*a*t),self.delays,strict=True):
                if j+delay<self.count:
                    incoming[j+delay]+=offer
                    issued+=offer
            if not 0<=incoming[j]<=100:
                raise ValueError("Unpayable")
            last=int(self.rolls[j]<incoming[j])
            bills.append(str(last))
            state=int(r and a==p),b,k
        if actor is not None:
            actor.learn(self.sensor(state,self.stream[self.count],last))
        tapes=["".join(actions),"".join(bills),probe]
        if issued!=sum(incoming) or len(hit)!=len(cash) or (saved is not None and tapes!=saved):
            raise ValueError("Unmatched settlement")
        good=[2*int(probe[i])-1==optimum(row,self.law) for i,row in enumerate(CHANGES)]
        simple=[2*int(a)-1==row[0] for a,row in zip(probe[len(good):],ALONE,strict=True)]
        # Forgone value of opening/declining ONLY, assuming optimal
        # payment choice tomorrow. A distinct measure from taking it.
        result=dict(expected=fmean(incoming),earned=fraction(map(int,bills)),turns=self.count,
                    probe_moves=len(probe),trained=fraction(trained),first=100*hit[0],
                    table=fraction(good),all=100*all(good),fresh=fraction(good[1::2]),
                    held=fraction(good[::2]),simple=fraction(simple),early=fraction(hit[:16]),
                    late=fraction(hit[-64:]),accept=fraction(accept),decline=fraction(refuse),
                    cash=fraction(cash),loss=24*(1-fmean(hit)),tickets=len(hit))
        return dict(tapes=tapes,score=result,probes=[],extra={})


def paired(root,plan,key):
    pairs=span=0
    for area,i,task,m in product(plan["areas"],plan["calendars"],plan["tasks"],plan["methods"]):
        lives=[]
        for law in ("add","cross"):
            raw=(root/f"{area}-{i}-{task}-{law}-{m}.json.gz").read_bytes()
            h,row=json.loads(gzip.decompress(raw))
            if h!=[key,area,i,task,law,m]:
                raise ValueError("Pair mismatch")
            w=Invite(plan["namespace"],area,i,task,law)
            lives.append((w,row["tapes"],row["score"]))
        (u,(x,y,q),sx),(v,(a,b,r),sa)=lives
        if (u.stream,u.order,u.signs,u.v,u.rolls,u.seed,u.tickets)!=(
                v.stream,v.order,v.signs,v.v,v.rolls,v.seed,v.tickets):
            raise ValueError("Different display, schedule or coin")
        # The first possible changed money is for a command one tick
        # after purchase. It settles at delay[0] and is observed next.
        j=next((k for k,(s,t) in enumerate(zip(y,b,strict=True)) if s!=t),u.count)
        if j<u.cut+1+u.delays[0] or x[:j+1]!=a[:j+1] or q!=r:
            raise ValueError("Choice diverged before the bill")
        if any(sx[k]+sa[k]!=100 for k in ("table","fresh","held","first")):
            raise ValueError("First questions are not complementary")
        pairs+=1
        span+=min(j+1,u.count)
    return dict(pairs=pairs,through=span,edits=pairs*(len(CHANGES)+len(ALONE)))
