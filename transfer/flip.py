"""Cross the learned question with the required action mapping.

Each physical timeline has an unmodified and a reversed map. The
secondary query uses the ordinary or opposite command throughout,
including the long unambiguous prefix. Teachers use identical actions.
Which answer maps to which physical action is not given.
"""
import gzip
from itertools import product
import json

from transfer.gate import Gate, validate
from transfer.shelves import check_twins


class Flip(Gate):
    def __init__(self,namespace,area,index,task,law):
        if task not in ("straight","reverse"):
            raise ValueError("Missing command mapping")
        super().__init__(namespace,area,index,"woven",law)
        self.reverse = task=="reverse"

    def wants(self,t):
        action = super().wants(t)
        if self.reverse and self.queries[t][1]:
            return self.actions[1-self.actions.index(action)]
        return action


def verify_flip(root,plan,key):
    laws,maps = [],[]
    for a,i in product(plan["areas"],plan["calendars"]):
        worlds = {(t,law):Flip(plan["namespace"],a,i,t,law) for t,law in product(plan["tasks"],plan["laws"])}
        for name in plan["methods"]:
            paid = {}
            for t in plan["tasks"]:
                panel = {}
                for law in plan["laws"]:
                    path = root/f"{a}-{i}-{t}-{law}-{name}.json.gz"
                    stamp,row = json.loads(gzip.decompress(path.read_bytes()))
                    if stamp != [key,a,i,t,law,name]:
                        raise ValueError("Wrong comparison")
                    panel[law] = row
                    paid[t,law] = row["tapes"]
                laws.extend(validate({law:worlds[t,law] for law in panel},panel))
            for law in plan["laws"]:
                u,v = (worlds[t,law] for t in ("straight","reverse"))
                if (u.inputs!=v.inputs or u.draws!=v.draws or u.queries!=v.queries or
                        any((u.wants(t)!=v.wants(t))!=bool(q[1]) for t,q in u.queries.items())):
                    raise ValueError("Wrong counterfactual response map")
                first = next(t for t,q in u.queries.items() if q[1])
                n = check_twins(paid["straight",law],paid["reverse",law])
                if n<=first:
                    raise ValueError("Difference before the address was seen")
                maps.append(n)
    return dict(count=len(laws),charged_prefix_ticks=sum(laws),map_count=len(maps),map_prefix_ticks=sum(maps))
