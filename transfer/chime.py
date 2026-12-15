"""Same bit, same display, four monetary uses. No supplied labels.

Its current or last marked reading or both or neither can start to
matter after an unannounced payment change. Distinguish exact influence
from the mere usefulness of destroying that address in a table.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations,product
from random import Random
from statistics import fmean
from time import process_time
import gzip
import json

from transfer.harbor import Harbor,LIMIT,PLAN as OLD


ROLES=("none","now","then","both")
PLAN=dict(OLD,namespace="junction:open:chime-1",domain="chime",
          tasks=tuple(a+"_"+b for a,b in product(("free","beat"),ROLES)))


class Chime(Harbor):
    def __init__(self,namespace,area,i,task,law):
        rhythm,function=task.split("_")
        super().__init__(namespace,area,i,"flat",law)
        if task not in PLAN["tasks"]:
            raise ValueError("Unknown clock")
        self.function=function
        rng=Random(sha256(f"{namespace}/{area}/{i}/bell".encode()).digest())
        sign=rng.choice((-1,1))
        if rhythm=="beat":
            for j in range(self.on,self.off):
                self.extra_bit[j]=self.extra_bit[j-1]^int(rng.randrange(16)>0)
        past=1
        twin=[]
        for j,bit in enumerate(self.extra_bit):
            value=sign*(2*bit-1)
            twin.append((value,past))
            if self.on<=j<self.off:
                if function in ("now","both"):
                    (_,z,p),*tail=self.stream[j]
                    self.stream[j]=((value,z,p),*tail)
                if function in ("then","both"):
                    self.targets[j]=past
            if self.stream[j][1]:
                past=value
        self.wires["both"]=twin

    def questions(self):
        # Visible and remembered comparisons before any action-dependent
        # gate. Require a distinct, nearer unused frame for the control.
        slots=[[],[]]
        state=self.start
        for j in range(self.off):
            g,h=state[0],state[4]
            if (j>=self.off-512 and g!=h and 1<self.duration[j]<=16
                    and self.wires["same"][j][h]!=self.wires["both"][j][h]):
                slots[h].append(j)
            state=self.advance(j,1,state)
        if min(map(len,slots))<4:
            raise ValueError("Insufficient opportunities")
        return {j:h for h,rows in enumerate(slots) for j in rows[:4]}

    def external(self,name,roster,saved=None):
        if saved is not None:
            return super().external(name,roster,saved)
        w=self
        selected=self.questions()
        probes=[]
        class Observe:
            def __init__(self,*args):
                self.actor=roster[name](*args)
                self.j=0

            def learn(self,x):
                if self.j in selected:
                    # An altered current bit goes through BOTH learn and
                    # step. The previous cash and all other bits are held.
                    t=process_time()
                    other=deepcopy(self.actor)
                    k=w.port+int(w.port>=w.v)
                    changed=(*x[:k],1-x[k],*x[k+1:])
                    other.learn(changed)
                    self.visible=other.step(changed)
                    w.probe_cpu+=process_time()-t
                self.actor.learn(x)

            def step(self,x):
                j=self.j
                self.j+=1
                if j not in selected:
                    return self.actor.step(x)
                t=process_time()
                def internal(age):
                    # Change one *stored coordinate*, not an earlier world.
                    clone=deepcopy(self.actor)
                    if age:
                        past=clone.history.past
                        row=list(past[age-1])
                        row[w.port]*=-1
                        past[age-1]=tuple(row)
                    return clone.step(x)
                copy=internal(0)
                remembered=internal(w.duration[j])
                nearby=internal(1)
                w.probe_cpu+=process_time()-t
                actual=self.actor.step(x)
                if actual!=copy:
                    raise ValueError("Clone intervention shifted an action")
                probes.append((j,selected[j],actual,self.visible,remembered,nearby))
                return actual
        row=super().external(name,{name:Observe})
        if len(probes)!=8:
            raise ValueError("Missing intervention")
        row["checks"]=probes
        row["extra"]=readout(self,probes)
        return row


def readout(w,probes):
    data={}
    for side,k in enumerate(("now","then")):
        rows=[]
        for j,h,a,current,marked,near in probes:
            if h!=side:
                continue
            live=w.function in (k,"both")
            goal=int(w.wires["both" if live else "same"][j][h]>0)
            linked,other=(marked,current) if h else (current,marked)
            rows.append((a==goal,a!=linked,a!=other,a!=near,
                         a==goal and linked==(goal^int(live)) and a==near==other))
        for j,metric in enumerate(("factual","linked","other","nearby","joint")):
            data[k+"_"+metric]=100*fmean(r[j] for r in rows)
    return data


def paired(root,plan,key):
    nt=nc=0
    for area,i,m,rhythm in product(plan["areas"],plan["calendars"],plan["methods"],("free","beat")):
        paths=[]
        for mode in ROLES:
            t=rhythm+"_"+mode
            h,r=json.loads(gzip.decompress((root/f"{area}-{i}-{t}-carry-{m}.json.gz").read_bytes()))
            if h!=[key,area,i,t,"carry",m]:
                raise ValueError("Registration mismatch")
            w=Chime(plan["namespace"],area,i,t,"carry")
            state=w.start
            proof=sha256()
            for j in range(LIMIT):
                proof.update(bytes(w.sensor(j,state,0)))
                state=w.advance(j,1,state)
            fingerprint=proof.digest(),w.v,w.rolls,w.wires["same"],w.wires["both"]
            if paths and fingerprint!=display:
                raise ValueError("Unequal displays under prescribed actions")
            display=fingerprint
            checks=r["checks"]
            if ([(v[0],v[1]) for v in checks]!=sorted(w.questions().items())
                    or any(b not in (0,1) for v in checks for b in v[2:])
                    or any(v[2]!=int(r["tapes"][0][v[0]]) for v in checks)
                    or r["extra"]!=readout(w,checks)):
                raise ValueError("Intervention mismatch")
            paths.append(r["tapes"])
            nc+=len(checks)
        for (x,y),(u,v) in combinations(paths,2):
            j=next((k for k,(a,b) in enumerate(zip(y,v,strict=True)) if a!=b),LIMIT)
            if not w.on+min(w.delays)<=j<w.off or x[:j+1]!=u[:j+1]:
                raise ValueError("Choice differed before the bill")
            nt+=1
    return dict(first_bill=nt,interventions=nc)
