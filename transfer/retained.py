"""Instrument one stated paid life per policy, never a machine RSS claim."""
from argparse import ArgumentParser
from gc import get_referents
from pathlib import Path
import sys
from time import process_time
from types import FunctionType, ModuleType, MethodType

from transfer.panel import panel
from transfer.study import METHODS,WORLDS


def size(root):
    """Visible Python graph at this instant. Exclude code and shared modules."""
    seen=set()
    queue=[root]
    total=0
    while queue:
        v=queue.pop()
        if id(v) in seen or isinstance(v,(ModuleType,FunctionType,type,MethodType)):
            continue
        seen.add(id(v))
        total+=sys.getsizeof(v)
        queue.extend(get_referents(v))
    return total


def sample(path,area="four",index=0,task="stream",law="joint"):
    started=process_time()
    p,tapes=panel(path)
    def campaign(m,factory):
        w=WORLDS[p["domain"]](p["namespace"],area,index,task,law)
        a=factory(6,w.k,w.v,w.seed)
        row=tapes[area,index,task,law,m]
        actions,charges=row["tapes"][:2]
        bills=bytes.fromhex(charges)
        markers=[0,127,128,256,len(actions)//2,len(actions)]
        snapshots={}
        s=w.frame(w.inputs[0],.5)
        snapshots[0]=size(a)
        for j,(bid,bill) in enumerate(zip(actions,bills,strict=True)):
            if a.step(s)!=int(bid):
                raise ValueError("Incorrect action")
            s=w.frame(w.inputs[j+1],bill/(w.coins or 100))
            a.learn(s)
            if j+1 in markers:
                snapshots[j+1]=size(a)
        return snapshots
    for m in p["methods"]:
        print(m,campaign(m,METHODS[m]))
    print(round(process_time()-started,3),"CPU seconds; bytes visible to Python")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("--area",default="four")
    cli.add_argument("--index",type=int,default=0)
    cli.add_argument("--task",default="stream")
    cli.add_argument("--law",default="joint")
    sample(**vars(cli.parse_args()))
