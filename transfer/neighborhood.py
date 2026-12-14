"""Exposed smoke test, no learning, payment or counterfactual action score."""
from collections import Counter
from itertools import product
from random import Random

from transfer.aliases import partners
from transfer.study import CODES
from transfer.world import Mirror


def prefix(w, size, cycle):
    seq = []
    for leg in w.field.legs[:-1]:
        labels = list(leg.frames)
        action = (len(seq)+leg.fork)%w.field.spec.actions if cycle else 0
        labels[-1] = 12+w.field.routing[action]
        for label in labels:
            seq.append(w.encode(w.field.frames[label],w.side[len(seq)]))
            if len(seq)==size:
                return seq
    raise ValueError("Too short")


def hit(w, matches, label):
    x,y = (w.encode(w.field.frames[label],b) for b in (0,1))
    return "right" if matches.get(x)==y else "wrong" if x in matches or y in matches else "none"


def summary(plan):
    counts = Counter()
    for area,i,task in product(plan["areas"],plan["calendars"],plan["tasks"]):
        w = Mirror(plan["namespace"],area,i,task,"twist_free")
        for size,cycle,permute in product((64,128,256),(False,True),(False,True)):
            words = prefix(w,size,cycle)
            if permute:
                Random(f"open-order-check:{area}:{i}:{task}:{size}:{cycle}").shuffle(words)
            pairs = partners(words)
            for label in (7,0,1):
                key = size,cycle,permute,"fork" if label==7 else "cue"
                counts[(*key,hit(w,pairs,label))] += 1
    print("ticks actions shuffled event right wrong none")
    for args in product((64,128,256),(False,True),(False,True),("fork","cue")):
        print(*args,*(counts[(*args,k)] for k in ("right","wrong","none")))


if __name__=="__main__":
    summary(CODES)
