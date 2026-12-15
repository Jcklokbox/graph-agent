"""Same display, same intervening life. Which sign fills which role now?

Hold fixed every display generator, delay, payment coin, gate and
physical transition. Exchange the payment-bearing signs, both at once
or just one. Include a negative control requiring an argument never
important for payment before. No forced policy decisions.
"""
from copy import deepcopy
from statistics import fmean
from time import process_time

from transfer.arrival import Arrival,PLAN as BASE
from transfer.recall import fork,check_prefix,hits,SPAN
from transfer.spread import Spread


NAMES=("same","reverse","now","earlier","both","unseen")
FIELDS=("income","first","late","single","sole_now","sole_earlier")
METRICS=tuple(k+"_"+v for k in NAMES for v in FIELDS)+(
    "adapt","hold","now_test","earlier_test","both_test","late_test","unseen_test",
    "now_dual","earlier_dual","all_dual")
PLAN=dict(BASE,domain="recast",fields=(*BASE["fields"],*METRICS))


def messages(w):
    # Actual last lit sign, *strictly* before this command. Same
    # arbitrary orientation at birth as the original experiment.
    reported=[]
    last=[1,1,1]
    for j,(args,lit,*_) in enumerate(w.stream):
        if last[1]!=w.targets[j]:
            raise ValueError("Wrong payment history")
        reported.append((args,tuple(last)))
        if lit:
            last=list(args)
    return dict(same=[(a[0],b[1]) for a,b in reported],
                reverse=[(-a[0],-b[1]) for a,b in reported],
                now=[(a[1],b[1]) for a,b in reported],
                earlier=[(a[0],b[0]) for a,b in reported],
                both=[(a[1],b[0]) for a,b in reported],
                unseen=[(a[2],b[2]) for a,b in reported])


def offer(outputs,signs):
    values={}
    for k,(_,rows) in outputs.items():
        paid=[p for p,_,_,_ in rows]
        values.update({k+"_income":fmean(paid),k+"_first":fmean(paid[:128]),k+"_late":fmean(paid[256:]),
                       k+"_single":hits(ok for _,g,h,ok in rows if g!=h),
                       k+"_sole_now":hits(ok for _,g,h,ok in rows if g and not h),
                       k+"_sole_earlier":hits(ok for _,g,h,ok in rows if h and not g)})
    tests={k:[] for k in METRICS[len(NAMES)*len(FIELDS):]}
    for j in range(SPAN):
        gates={(r[j][1],r[j][2]) for _,r in outputs.values()}
        if len(gates)!=1:
            raise ValueError("Action-dependent opportunity")
        g,h=gates.pop()
        if g==h:
            continue
        ok={k:r[j][3] for k,(_,r) in outputs.items()}
        changed,held=("now","earlier") if g else ("earlier","now")
        tests["adapt"].append(ok[changed])
        tests["hold"].append(ok[held])
        if signs["unseen"][j][h]!=signs["same"][j][h]:
            tests["unseen_test"].append(ok["unseen"])
        if signs["both"][j][h]!=signs["same"][j][h]:
            tests[changed+"_test"].append(ok[changed])
            tests["both_test"].append(ok["both"])
            if j>=256:
                tests["late_test"].append(ok["both"])
            tests[changed+"_dual"].append(ok["same"] and ok[changed])
            tests["all_dual"].append(all(ok[k] for k in ("same","now","earlier","both")))
    values.update({k:hits(r) for k,r in tests.items()})
    return values


class Repriced(Spread):
    def external(self,name,roster,saved=None):
        start=process_time()
        root=roster[name](13,2,self.v,self.seed) if saved is None else None
        signs=messages(self)
        variants={}
        for k in NAMES[1:]:
            work=dict(actor=deepcopy(root)) if saved is None else dict(tape=saved[3][k])
            variants[k]=fork(self,"same",signals=signs[k],**work)
        self.probe_cpu+=process_time()-start
        r=super().external(name,roster,None if saved is None else saved[:3])
        n=SPAN+max(self.delays)
        variants["same"]=fork(self,"same",tape=[s[:n] for s in r["tapes"][:2]])
        check_prefix(variants,NAMES)
        self.answers=offer(variants,signs)
        r["tapes"].append({k:variants[k][0] for k in NAMES[1:]})
        r["score"]["probe_moves"]+=n*(len(NAMES)-1)
        return r


class Recast(Arrival):
    home_kind=Repriced

    def external(self,name,roster,saved=None):
        r=super().external(name,roster,saved)
        r["score"].update(self.home.answers)
        return r
