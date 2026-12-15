"""At the same return, which archived relationships can change sign?

Use the exact existing paid Tour as the root. On entry into its second
market only, branch before any information arrives. The physical wiring,
observation map, chosen-action coins, offer schedules and bill uniforms
do not change. Reverse the monetary response of neither contributor,
one, the other or both, not the inputs. Also erase only the candidate
query store under two price assignments. No learner sees a branch bit.
"""
from copy import deepcopy
from itertools import combinations
from statistics import fmean
from time import process_time

from transfer.arrival import Arrival,PLAN as BASE
from transfer.spread import Spread


SPAN=512
SWITCH={"same":(1,1),"visible":(-1,1),"memory":(1,-1),"both":(-1,-1),
        "clear":(1,1),"clearboth":(-1,-1)}
REAL=("same","visible","memory","both")
ERASE=("clear","clearboth")
COLUMNS=("pay","early","late","single","left","right")
MEASURES=tuple(k+"_"+v for k in SWITCH for v in COLUMNS)+(
    "four","four_late","four_left","four_right","held","changed","causal","reversed")
PLAN=dict(BASE,domain="recall",fields=(*BASE["fields"],*MEASURES))


def fork(w,kind,actor=None,tape=None,signals=None):
    n=SPAN+max(w.delays)
    if n>w.cut or (tape is None)==(actor is None):
        raise ValueError("Need one actual actor or one audit tape, before the joint event")
    first,second=SWITCH[kind]
    prices=[50]*n
    state=w.start
    x,y=w.prices(0)
    moves,bills,results=[],[],[]
    last=.5
    for j in range(n):
        if actor is not None:
            reading=w.sensor(j,state,last)
            if j:
                actor.learn(reading)
            cmd=actor.step(reading)
        else:
            cmd=int(tape[0][j])
        if type(cmd) is not int or cmd not in (0,1):
            raise ValueError("Invalid command")
        a=2*cmd-1
        g,h=state[0],state[4]
        s,t=(w.stream[j][0][0],w.targets[j]) if signals is None else signals[j]
        u,v=x*g*s*first,y*h*t*second
        for lag,z in zip(w.delays,(u,v),strict=True):
            if j+lag<n:
                prices[j+lag]+=a*z
        if not 0<=prices[j]<=100:
            raise ValueError("Out-of-range bill")
        last=int(w.rolls[j]<prices[j])
        moves.append(str(cmd))
        bills.append(str(last))
        if j<SPAN:
            results.append((50+a*(u+v),g,h,a*(u+v)>0))
        state=w.advance(j,a,state)
    if actor is not None:
        actor.learn(w.sensor(n,state,last))
        actor.finish()
    paid=["".join(moves),"".join(bills)]
    if tape is not None and paid!=tape:
        raise ValueError("Branch bill mismatch")
    return paid,results


def hits(flags):
    return 100*fmean(flags)


def summarize(outputs):
    score={}
    for key,(_,data) in outputs.items():
        payments=[r[0] for r in data]
        score[key+"_pay"]=fmean(payments)
        score[key+"_early"]=fmean(payments[:128])
        score[key+"_late"]=fmean(payments[256:])
        score[key+"_single"]=hits(ok for _,g,h,ok in data if g!=h)
        score[key+"_left"]=hits(ok for _,g,h,ok in data if g and not h)
        score[key+"_right"]=hits(ok for _,g,h,ok in data if h and not g)
    common=[]
    held=[]
    changed=[]
    for j in range(SPAN):
        gates={(r[j][1],r[j][2]) for _,r in outputs.values()}
        if len(gates)!=1:
            raise ValueError("Different access: action-independent pricing required")
        g,h=gates.pop()
        if g==h:
            continue
        all_correct=all(outputs[k][1][j][3] for k in REAL)
        common.append((j,g,all_correct))
        held.append(outputs["memory" if g else "visible"][1][j][3])
        changed.append(outputs["visible" if g else "memory"][1][j][3])
    score.update(four=hits(ok for j,g,ok in common),
                 four_late=hits(ok for j,g,ok in common if j>=256),
                 four_left=hits(ok for j,g,ok in common if g),
                 four_right=hits(ok for j,g,ok in common if not g),
                 held=hits(held),changed=hits(changed),
                 causal=score["same_pay"]-score["clear_pay"],
                 reversed=score["both_pay"]-score["clearboth_pay"])
    return score


def check_prefix(outputs,kinds=REAL):
    for x,y in combinations(kinds,2):
        a,b=outputs[x][0],outputs[y][0]
        n=next((i+1 for i,(p,q) in enumerate(zip(a[1],b[1],strict=True)) if p!=q),len(a[1]))
        if a[0][:n]!=b[0][:n]:
            raise ValueError("Different choice before the first informative bill")


class Forked(Spread):
    def external(self,name,roster,saved=None):
        start=process_time()
        root=roster[name](13,2,self.v,self.seed) if saved is None else None
        variants={}
        for kind in SWITCH:
            if kind=="same":
                continue
            if saved is not None:
                variants[kind]=fork(self,kind,tape=saved[3][kind])
            else:
                branch=deepcopy(root)
                if kind in ERASE and hasattr(branch.actor,"saved"):
                    branch.actor.saved.clear()
                    branch.actor.loans=()
                variants[kind]=fork(self,kind,actor=branch)
        self.probe_cpu+=process_time()-start
        r=super().external(name,roster,None if saved is None else saved[:3])
        n=SPAN+max(self.delays)
        variants["same"]=fork(self,"same",tape=[s[:n] for s in r["tapes"][:2]])
        check_prefix(variants)
        if name=="recurrent" and (variants["same"]!=variants["clear"] or variants["both"]!=variants["clearboth"]):
            raise ValueError("Sham erasure is not inert")
        self.answers=summarize(variants)
        r["tapes"].append({key:v[0] for key,v in variants.items() if key!="same"})
        r["score"]["probe_moves"]+=n*(len(SWITCH)-1)
        return r


class Recall(Arrival):
    home_kind=Forked

    def external(self,name,roster,saved=None):
        r=super().external(name,roster,saved)
        r["score"].update(self.home.answers)
        if abs(self.home.answers["same_pay"]-r["score"]["home_early_price"])>1e-8:
            raise ValueError("Attribution mismatch")
        return r
