"""A paired check of learned physical functions inside one unchanged bidder.

Only the analyst knows the destination and clock. Compare alternative
input-output functions on the SAME observed query, not the predicted
bits from a different history. The actual actor is not edited.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
from hashlib import sha256
from itertools import product
import json
from random import Random

from transfer.agency import Agency,Reach
from transfer.dynamics import reading
from transfer.exhibit import entry
from transfer.affine import Parity
from transfer.switchboard import source
from transfer.witness import canonical


def hypothetical(actor,j,outputs,coin):
    clone=copy(actor)
    clone.cache={}
    price=clone.next_price

    def substitute(a,b):
        left,right=outputs
        return price(a[:j]+(left,)+a[j+1:],b[:j]+(right,)+b[j+1:])

    clone.next_price=substitute
    bits,_,address,_=clone.pending
    bid=sum(q.quote(address) for q in clone.links)+clone.gain(bits)
    avg=clone.bonus*((bid>0)-(bid<0))
    return int(2*coin<1+avg)


def experiment(key):
    area,index,law=key
    witnesses={}
    conditions={"agree":Counter(),"dispute":Counter()}
    for task in ("active","passive"):
        case=area,index,task,law,"reach"
        report,digest=entry("agency",case)
        w=Agency(report["plan"]["namespace"],*case[:-1])
        j=w.order.index(11)
        layout=(w.stream,w.cues,w.tickets,w.extra,w.signs,w.order,w.v,w.seed,w.rolls)
        if task=="active":
            previous=layout
        elif layout!=previous:
            raise ValueError("Unmatched sensory panels")
        start,stop=w.tickets[288],w.tickets[384]
        price_sign=w.signs[j]

        class Reader:
            def __init__(self,*args):
                self.policy=Reach(*args)
                self.alternative=Parity(self.policy.d)

            def __deepcopy__(self,memo):
                return deepcopy(self.policy,memo)

            def learn(self,x):
                p=self.policy
                if p.steps<128:
                    bits,a,_,_=p.pending
                    self.alternative.add(bits,a,p.signals(x))
                p.learn(x)

            def step(self,x):
                p=self.policy
                n=p.steps
                if n==w.opening:
                    witnesses[task]=(deepcopy(p.map),self.alternative)
                if task!="passive" or n not in w.trades or not start<=n<stop:
                    return p.step(x)
                rng=Random(0)
                rng.setstate(p.rng.getstate())
                coin=rng.random()
                paid=p.step(x)
                bits=p.pending[0]
                cache=p.cache.copy()
                current=tuple(p.map.advance(bits,a)[j] for a in (1,-1))
                if hypothetical(p,j,current,coin)!=paid:
                    raise ValueError("Current predictor must replay")
                state=p.rng.getstate()
                _,_,door,k,z,t,mark=w.stream[n]
                u,c=w.extra[n],w.cues[n]
                desired=dict()
                for mode,indicator in (("passive",c),("active",door*c)):
                    desired[mode]=int(door*(z if mark else t)*source(law,k,u,indicator)>0)
                different=desired["passive"]!=desired["active"]
                if different!=(law!="same" and k!=u and door<0):
                    raise ValueError("Wrong test partition")
                data=conditions["dispute" if different else "agree"]
                data["n"]+=1
                data["actual_correct"]+=int(paid==desired["passive"])
                answers={}
                for mode,(physical,simple) in witnesses.items():
                    expected=tuple(price_sign*c*(a if mode=="active" else 1) for a in (1,-1))
                    forecasts=dict(
                        map=tuple(physical.answer(j,reading((*bits,a))) for a in (1,-1)),
                        parity=tuple(simple.predict(bits,a,j) for a in (1,-1)))
                    for family,values in forecasts.items():
                        tag=family+"_"+mode
                        data["predict_"+tag]+=int(values==expected)
                        answer=hypothetical(p,j,values,coin)
                        answers[tag]=answer
                        data["correct_"+tag]+=int(answer==desired[mode])
                        if mode=="passive":
                            data["repeat_"+family]+=int(answer==paid)
                        else:
                            data["match_"+family]+=int(answer==paid)
                    data["same_"+mode]+=int(answers["map_"+mode]==answers["parity_"+mode])
                for family in ("map","parity"):
                    own,donor=(answers[family+"_"+part] for part in ("passive","active"))
                    data["changed_"+family]+=int(own!=donor)
                    data["both_"+family]+=int(own==desired["passive"] and donor==desired["active"])
                    data["keep_"+family]+=int(own==desired["active"])
                if p.cache!=cache or p.rng.getstate()!=state:
                    raise ValueError("Intervention changed a paid choice")
                return paid

        actual=w.external("reach",{"reach":Reader})
        if sha256(canonical([[report["key"],*case],actual])).hexdigest()!=digest:
            raise ValueError("Original payments not reproduced")
    if sum(q["n"] for q in conditions.values())!=96 or len(witnesses)!=2:
        raise ValueError("Missing diagnostic")
    return dict(area=area,index=index,law=law,steps=w.count*2,**conditions)


def run():
    jobs=list(product(("short","long"),range(8),("same","positive","negative")))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(experiment,jobs))
    return dict(lives=2*len(rows),paid=sum(r["steps"] for r in rows),rows=rows)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
