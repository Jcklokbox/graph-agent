"""Audit paired actions, feedback, and false/no identification separately."""
from collections import Counter
from pathlib import Path

from transfer.panel import panel
from transfer.study import estimate


def compare(current, ref="axis", candidate="woven"):
    plan, rows = current
    for m in plan["methods"]:
        data = Counter()
        for (area,i,t,law,k), left in rows.items():
            code,_,role=law.partition("_")
            other = area,i,t,f"{candidate}_{role}",k
            if code != ref or k != m or other not in rows:
                continue
            right = rows[other]
            data["cells"] += 1
            same = left["tapes"] == right["tapes"]
            data["same"] += same
            data["probes"] += bool(left["probes"])
            data["same_probes"] += bool(left["probes"]) and left["probes"] == right["probes"]
            data["paid_ticks"] += left["score"]["turns"]
            if not same:
                for x,y in zip(left["tapes"], right["tapes"], strict=True):
                    data["changed_before_64"] += x[0][:64] != y[0][:64]
            if role != "still":
                data["moving"] += 1
                data["correct_mask"] += right["extra"].get("drop_extra",0)
                data["wrong_mask"] += right["extra"].get("drop_any",0) - right["extra"].get("drop_extra",0)
        print(m,dict(data))


def gains(current, m, base):
    plan, rows = current
    for law in plan["laws"]:
        estimates = []
        for field in ("hold","post_use","earned"):
            pairs = {(a,i,t): d["score"][field] - rows[a,i,t,l,base]["score"][field]
                     for (a,i,t,l,k),d in rows.items() if l == law and k == m}
            estimates.append(tuple(round(x,2) for x in estimate(pairs,plan)))
        print(law,m,base,"hold / post_use / earned",*estimates)


if __name__ == "__main__":
    import sys
    current = panel(Path(sys.argv[1]))
    compare(current)
    for m,base in (("fiber","reprice"),("fresh","rebuild"),("patient","fiber")):
        if {m,base} <= set(current[0]["methods"]):
            gains(current,m,base)
