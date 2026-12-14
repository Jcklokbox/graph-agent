"""Unmodified Field Panel on new open cohorts, not new skills.

Preserve the official seven decisions on EACH complete cohort.
Also return a predeclared pooled diagnostic. Its threshold and
direction are the same, but the effective number of paired bundles
is not 12. It is not the official 1.0 score.
"""
from statistics import fmean
import gzip
import json

from field_panel import metrics, worlds
from field_panel.report import inspect
from transfer.yard import Yard


class Repeat(Yard):
    def __init__(self,namespace,area,i,task,law):
        super().__init__(f"{namespace}:{area}",area,i,task,law)


def pooled(blocks,summaries):
    if len(blocks)!=len(summaries)*worlds.BUNDLES:
        raise ValueError("Missing bundle")
    scores={}
    for name in worlds.TASKS:
        sources=[s["scores"][name] for s in summaries]
        row={k:fmean(part[k] for part in sources) for k in ("a","b","first","n","contrast")}
        diffs=[q[name,"live"]["respond"]-q[name,"null"]["respond"] for q in blocks]
        row.update(p=metrics.sign_test(diffs),wins=sum(x>0 for x in diffs),ties=diffs.count(0))
        scores[name]=row
    metrics.decisions(scores)
    return dict(coverage=sum(x["passed"] for x in scores.values()),scores=scores,
                official=[s["coverage"] for s in summaries],
                passed={t:[s["scores"][t]["passed"] for s in summaries] for t in worlds.TASKS},
                expected=fmean(s["expected"][0] for s in summaries),
                rewards=fmean(s["rewards"][0] for s in summaries))


def release(root,plan,key):
    reports={}
    for method in plan["methods"]:
        groups=[]
        trials=[]
        for area in plan["areas"]:
            blocks=[]
            for j in range(worlds.BUNDLES):
                path=root/f"{area}-{j}-field-open-{method}.json.gz"
                header,row=json.loads(gzip.decompress(path.read_bytes()))
                if header!=[key,area,j,"field","open",method]:
                    raise ValueError("Unknown cohort")
                blocks.append(inspect(row["tapes"],f"{plan['namespace']}:{area}",j,method))
            groups.append(metrics.summary(blocks))
            trials.extend(blocks)
        reports[method]=pooled(trials,groups)
    return reports
