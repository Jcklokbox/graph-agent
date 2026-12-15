"""Can an unpaid physical change alter the FIRST purchase afterwards?

Branch at a paid invitation. Carry all outstanding incoming bills over
the seam. The analyst changes only the physical propagation rule and
suppresses joint offers until the final probe. No conditional payout
is available from the new regime. Probes never enter another history.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
from hashlib import sha256
from itertools import product
import json
from random import Random

from transfer.affine import Parity
from transfer.agency import Agency,Reach
from transfer.exhibit import entry
from transfer.invite import SIGNS
from transfer.switchboard import source
from transfer.witness import canonical


SPAN=96


def recent(frames,d):
    m=Parity(d)
    for bits,a,y in tuple(frames)[-64:]:
        m.add(bits,a,y)
    return m


def forecasts(m,x,a,b):
    pairs=[]
    for j in range(m.d):
        hi,lo=(m.predict(x,u,j) for u in (1,-1))
        pairs.append((a[j],b[j]) if None in (hi,lo) else (hi,lo))
    return tuple(zip(*pairs,strict=True))


def faster(policy,coin,replace=True):
    actor=copy(policy)
    actor.cache={}
    bits,_,address,_=actor.pending
    price=actor.next_price
    if replace:
        rules=recent(actor.map.frames,actor.d)
        actor.next_price=lambda a,b:price(*forecasts(rules,bits,a,b))
    bid=sum(q.quote(address) for q in actor.links)+actor.gain(bits)
    return int(2*coin<1+actor.bonus*((bid>0)-(bid<0)))


def outstanding(world,history,j):
    """Outstanding contributions, including those settled at the fork."""
    due=[50]*SPAN
    for i in range(j-max(world.delays),j):
        r,b,p,k,*_=world.stream[i-1]
        u,c=world.extra[i-1],world.cues[i-1]
        g=int(r and history[i-1]==p)
        t=world.stream[i][5]
        s=source(world.price(i-1),k,u,world.later(c,history[i-1])) if g and b else k
        for amount,lag in zip((24*g*history[i]*s,26*b*history[i]*t),world.delays,strict=True):
            if i+lag>=j:
                due[i+lag-j]+=amount
    return due


def continue_from(w,actor,history,state,last,active):
    at=len(history)
    if at!=w.tickets[383]:
        raise ValueError("Invitation index")
    cash=outstanding(w,history,at)
    commands=[]
    p=deepcopy(actor)
    for offset in range(SPAN):
        j=at+offset
        g,h,s,_,_=state
        r,b,d,k,z,t,mark=w.stream[j]
        if r and b:
            r=0
        if offset==SPAN-1:
            r=b=0
        if g and h or r and b:
            raise ValueError("Conditional price in new history")
        c,u=w.cues[j],w.extra[j]
        x=w.display(state,(r,b,d,k,z,t,mark),u,c,last)
        p.learn(x)
        cmd=2*p.step(x)-1
        commands.append(cmd)
        for amount,lag in zip((24*g*cmd*s,26*h*cmd*t),w.delays,strict=True):
            if offset+lag<SPAN:
                cash[offset+lag]+=amount
        if not 0<=cash[offset]<=100:
            raise ValueError("Invalid bill")
        last=int(w.rolls[j]<cash[offset])
        state=int(r and d==cmd),b,k,u,c*cmd if active else c
    if state[0] or state[1]:
        raise ValueError("Not a free offer")
    j=at+SPAN
    _,_,_,_,z,t,mark=w.stream[j]
    out={}
    for door,k,u,c in product(SIGNS,repeat=4):
        x=w.display(state,(1,1,door,k,z,t,mark),u,c,last)
        q=deepcopy(p)
        q.learn(x)
        rng=Random(0)
        rng.setstate(q.rng.getstate())
        coin=rng.random()
        ordinary=q.step(x)
        if ordinary!=faster(q,coin,False):
            raise ValueError("Readout replay differs")
        quick=faster(q,coin)
        right=int(door*(z if mark else t)*source(w.law,k,u,c*door if active else c)>0)
        out[door,k,u,c]=(right,ordinary,quick)
    return commands,out


def differences(left,right,law):
    result={"agree":Counter(),"dispute":Counter()}
    if set(left)!=set(right) or len(left)!=16:
        raise ValueError("Need all edited invitations")
    for key,(value,*old) in left.items():
        v,*new=right[key]
        door,k,u,c=key
        if (value!=v)!=(law!="same" and door<0 and k!=u):
            raise ValueError("Invalid contrast")
        d=result["dispute" if value!=v else "agree"]
        d["n"]+=1
        for tag,a,b in zip(("reach","quick"),old,new,strict=True):
            d[tag+"_stable"]+=int(a==value)
            d[tag+"_switch"]+=int(b==v)
            d[tag+"_both"]+=int(a==value and b==v)
            d[tag+"_changes"]+=int(a!=b)
    return result


def experiment(case):
    area,index,task,law=case
    key=(*case,"reach")
    report,digest=entry("agency",key)
    results=[]
    commands=[]

    class Tracked:
        def __init__(self,*args):
            self.p=Reach(*args)

        def __deepcopy__(self,memo):
            return deepcopy(self.p,memo)

        def step(self,x):
            choice=self.p.step(x)
            commands.append(2*choice-1)
            return choice

        def learn(self,x):
            self.p.learn(x)

    class Fork(Agency):
        def intervention(self,actor,state,row,last):
            if len(commands)==self.tickets[383]:
                same,d=continue_from(self,actor.p,commands,state,last,self.controlled)
                changed,e=continue_from(self,actor.p,commands,state,last,not self.controlled)
                results.append(dict(branch_sha256=sha256(canonical([same,changed])).hexdigest(),
                                    unequal=sum(a!=b for a,b in zip(same,changed,strict=True)),
                                    **differences(d,e,law)))
            return super().intervention(actor,state,row,last)

    w=Fork(report["plan"]["namespace"],*case)
    data=w.external("reach",{"reach":Tracked})
    if len(results)!=1 or sha256(canonical([[report["key"],*key],data])).hexdigest()!=digest:
        raise ValueError("Source history not reproduced")
    # Check contributions crossing the seam against all original bills.
    at=w.tickets[383]
    due=outstanding(w,commands,at)
    for step in range(at,at+max(w.delays)):
        r,b,d,k,*_=w.stream[step-1]
        u,c=w.extra[step-1],w.cues[step-1]
        g=bool(r and commands[step-1]==d)
        h=w.stream[step][5]
        effective=w.later(c,commands[step-1])
        v=source(w.price(step-1),k,u,effective) if g and b else k
        for lag,bid in zip(w.delays,(24*g*v,26*b*h),strict=True):
            due[step-at+lag]+=bid*commands[step]
        if str(int(w.rolls[step]<due[step-at]))!=data["tapes"][1][step]:
            raise ValueError("Settlement crossing the split differs")
    return dict(area=area,index=index,task=task,law=law,**results[0])


def run():
    cases=list(product(("short","long"),range(8),("active","passive"),("same","positive","negative")))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(experiment,cases))
    return dict(sources=len(cases),original=len(cases)*Agency.count,
                extension=SPAN*2*len(cases),edited=2*16*len(cases),rows=rows)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
