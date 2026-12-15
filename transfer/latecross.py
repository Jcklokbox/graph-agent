"""Cross an earlier saved bit with a competitor at a late opening.

The observer, never the target policy, knows which two readings to
modify. No payment and no decision from any branch is used in training.
"""
from copy import copy
from itertools import product
from time import process_time

from transfer.mail import decision


def shadow(actor,cls,x,world,source,s,t,q,sham,project):
    """Freeze all past actions, earlier fits and the random draw."""
    m=copy(actor)
    m.rng=copy(actor.rng)
    m.history=copy(actor.history)
    m.history.past=actor.history.past.copy()
    m.cache={}
    if not project:
        m.map=copy(m.map)
        m.map.edges=()
    j=world.order.index(1)
    old=list(m.history.past[source-1])
    old[j]=t*(1-2*world.offset[1])
    m.history.past[source-1]=tuple(old)
    if sham:
        recent=list(m.history.past[0])
        recent[j]=-recent[j]
        m.history.past[0]=tuple(recent)
    case=list(x)
    for raw,v in ((0,(1+s)//2),(4,(1+s*world.sign)//2),(10,q)):
        k=world.order.index(raw)
        case[k+int(k>=world.v)]=v^world.offset[raw]
    return 2*cls.step(m,tuple(case))-1


def inspect(actor,cls,x,w,k):
    calls=0
    both=flat=idle=True
    source=source_only=right=0
    for s in (-1,1):
        a={}
        for t,q in product((-1,1),(0,1)):
            want=decision(s,t,s*w.sign,q,w.sign)
            if want!=(t if q else s):
                raise ValueError("Wrong reference")
            def run(sham=False,project=True):
                return shadow(actor,cls,x,w,k,s,t,q,sham,project)
            a[t,q]=run()
            calls+=3
            both&=a[t,q]==want
            right+=a[t,q]==want
            flat&=run(project=False)==want
            idle&=run(sham=True)==a[t,q]
        source+=a[-1,1]!=a[1,1]
        source_only+=a[-1,0]!=a[1,0]
    return dict(whole=int(both),flat=int(flat),clean=int(idle),right=right,
                open_flip=source,closed_flip=source_only,calls=calls)


def crossed(world,name,cls):
    if world.task!="letter" or world.__class__.__name__!="Mail":
        raise ValueError("Only the original marked cases")
    # First qualifying joint opening in each of four late windows.
    slots={}
    for i in sorted(world.events):
        k=world.duration[i]
        if i>=world.count-640 and 2<=k<=16:
            slots.setdefault((i-world.count+640)//160,i)
    if len(slots)!=4:
        raise ValueError("Insufficient eligible late openings")
    hits=[]

    class Audit(cls):
        def step(self,x):
            if self.steps in slots.values():
                k=world.duration[self.steps]
                j=world.order.index(6)
                if self.history.past[0][j]!=2*world.offset[6]-1:
                    raise ValueError("Sham must be unlit")
                start=process_time()
                hits.append(inspect(self,cls,x,world,k))
                world.probe_cpu+=process_time()-start
            return super().step(x)

    result=world.external(name,{name:Audit})
    if len(hits)!=4 or sum(x["calls"] for x in hits)!=96:
        raise ValueError("Missing cross")
    result["extra"]={k:sum(x[k] for x in hits) for k in hits[0]}
    return result
