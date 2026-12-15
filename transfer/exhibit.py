"""Public replay of the research Worker and its first disputed purchase.

From a clean checkout with the reported dependencies:
PYTHONPATH=development OPENBLAS_NUM_THREADS=1 python -B -m transfer.exhibit
No raw files or private session state. These are spent open cases.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json

from transfer.invite import Invite
from transfer.lesson import Lesson
from transfer.prospect import Pocket
from transfer.retarget import Retarget
from transfer.tide import Tide
from transfer.witness import RESULTS,canonical,index,Market,FoldedBearer
from transfer.worker import Worker


def entry(study,case):
    raw=(RESULTS/(study+".json")).read_bytes()
    costs=json.loads((RESULTS/(study+"-cost.json")).read_bytes())
    if not costs or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in costs):
        raise ValueError("Different summary")
    report=json.loads(raw)
    digest=index(report,json.loads((RESULTS/(study+"-digests.json")).read_bytes()))[case]
    return report,digest


def one(item):
    study,case,batched=item
    report,expected=entry(study,case)
    env,method={"market":(Market,FoldedBearer),"invite":(Invite,Pocket),
                "tide":(Tide,Retarget),"lesson":(Lesson,Worker)}[study]
    w=env(report["plan"]["namespace"],*case[:-1])
    reader=[]
    selected=[]

    class Read:
        """Evaluator instrument around the one-call form; never pass the case."""
        def __init__(self,*args):
            self.worker=Worker(*args,batched=batched)
            self.history=self.worker.history
            self.arrival=None
            reader.append(self)

        def __deepcopy__(self,memo):
            if self.arrival is not None:
                raise ValueError("Probe expected before new input")
            return deepcopy(self.worker,memo)

        def learn(self,x):
            if self.arrival is not None:
                raise ValueError("Extra receipt")
            self.arrival=x

        def step(self,x):
            if self.worker.pending is not None and self.arrival!=x:
                raise ValueError("Mismatched stream")
            self.arrival=None
            choice=self.worker(x)
            record=self.worker.decision()
            if record["action"]!=choice:
                raise ValueError("Decision trace mismatch")
            if record["tick"]==w.cut+1:
                selected.append(record)
            return choice

    if study=="lesson":
        method=Read
    label=case[-1]
    row=w.external(label,{label:method})
    if study=="lesson":
        r,=reader
        r.worker.learn(r.arrival)
        if r.worker.steps!=w.count or len(selected)!=1:
            raise ValueError("Missing payment or decision")
    checked=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if checked!=expected:
        raise ValueError(("Receipt mismatch",study,case,batched))
    result=dict(digest=checked,case=case,study=study,batched=batched,paid=row["score"]["turns"])
    if selected:
        result.update(decision=selected[0],edited_new=row["score"]["new"],
                      withheld_new=row["score"]["masked"],first_correct=bool(row["score"]["first"]))
    return result


def sample(area="short",i=0,prior="same"):
    pair=[one(("lesson",(area,i,prior,l,"longlist"),False)) for l in ("cross","local")]
    a,b=pair
    if (a["decision"]!=b["decision"] or a["edited_new"]+b["edited_new"]!=100
            or a["first_correct"]==b["first_correct"]):
        raise ValueError("Divergence before receipt")
    return pair


def audit():
    jobs=[("market",("ink",0,"later","recall","bearer"),False)]
    jobs.extend(("invite",c,False) for c in (("short",0,"free","add","pocket"),
                                          ("long",3,"free","cross","pocket")))
    jobs.extend(("tide",c,False) for c in (("short",0,"flat","carry","retarget"),
                                          ("long",3,"noise","trick","retarget")))
    plan=json.loads((RESULTS/"lesson.json").read_bytes())["plan"]
    for a in plan["areas"]:
        for i in plan["calendars"]:
            for t in plan["tasks"]:
                for l in plan["laws"]:
                    case=(a,i,t,l,"longlist")
                    jobs.append(("lesson",case,False))
                    if i in (0,3):
                        jobs.append(("lesson",case,True))
    with ProcessPoolExecutor(max_workers=4) as pool:
        answers=list(pool.map(one,jobs))
    return dict(cases=len(answers),paid=sum(z["paid"] for z in answers),
                batched=sum(z["batched"] for z in answers),
                vector=sha256(canonical(answers)).hexdigest(),
                first=[z for z in answers if z["study"]=="lesson" and not z["batched"]
                       and z["case"][:3]==("short",0,"same")])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--area",choices=("short","long"),default="short")
    p.add_argument("--index",choices=range(8),type=int,default=0)
    p.add_argument("--prior",choices=("same","opposed"),default="same")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit() if a.audit else sample(a.area,a.index,a.prior),sort_keys=True))
