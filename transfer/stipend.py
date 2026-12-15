"""An unlabelled windfall can make a bad command look expensive to give up.

Unchanged displays. During the middle interval, shrink the actual
action contrast to about a third, and independently add a fixed tip
or fee on every open offer. Also include the full-contrast schedules.
Each tip, fee and price follows the contracted settlement clock.
"""
from itertools import combinations,product
import gzip
import json

from transfer.harbor import Harbor,LIMIT,PLAN as CONTROL


MODES=("full","small","tip","fee")
PLAN=dict(CONTROL,domain="stipend",namespace="junction:open:stipend-1",
          tasks=tuple(x+"_"+y for x,y in product(("keep","swap"),MODES)))


def split(price,mode):
    if mode=="full":
        return price,0
    current=(price+1)//3
    return current,(price-current)*{"small":0,"tip":1,"fee":-1}[mode]


class Stipend(Harbor):
    def __init__(self,namespace,area,i,task,law):
        direction,self.mode=task.split("_")
        super().__init__(namespace,area,i,{"keep":"flat","swap":"silent"}[direction],law)

    def parts(self,j):
        mode=self.mode if self.on<=j<self.off else "full"
        return tuple(split(p,mode) for p in self.prices(j))

    def units(self,j,signed,g,h):
        p,q=self.parts(j)
        return g*(p[0]*signed*self.stream[j][0][0]+p[1]),h*(q[0]*signed*self.targets[j]+q[1])

    def issued(self,j,a,g,h,value):
        return 50+sum(self.units(j,a,g,h))

    def reprice(self,tapes):
        # Check the settlement by looking backwards from the bill
        # rather than pushing issued amounts into a price queue.
        actual=opposite=self.start
        visits=[]
        for j,cmd in enumerate(tapes[0]):
            g,h=actual[0],actual[4]
            if (g,h)!=(opposite[0],opposite[4]):
                raise ValueError("Unexpected action-dependent opportunity")
            a=2*int(cmd)-1
            visits.append((a,g,h))
            expected=50
            for side,delay in enumerate(self.delays):
                i=j-delay
                if i<0 or not visits[i][side+1]:
                    continue
                arg=self.targets[i] if side else self.stream[i][0][0]
                weight,offset=self.parts(i)[side]
                expected+=offset+weight*visits[i][0]*arg
            if not 0<=expected<=100 or int(tapes[1][j])!=int(self.rolls[j]<expected):
                raise ValueError("Impossible or different payment")
            actual=self.advance(j,a,actual)
            opposite=self.advance(j,-a,opposite)


def paired(root,plan,key):
    count=0
    for area,i,m in product(plan["areas"],plan["calendars"],plan["methods"]):
        w=Stipend(plan["namespace"],area,i,"keep_full","carry")
        paths=[]
        for t in plan["tasks"]:
            raw=(root/f"{area}-{i}-{t}-carry-{m}.json.gz").read_bytes()
            header,r=json.loads(gzip.decompress(raw))
            if header!=[key,area,i,t,"carry",m]:
                raise ValueError("Wrong registration")
            paths.append(r["tapes"])
        for (x,y),(u,v) in combinations(paths,2):
            j=next((k for k,(a,b) in enumerate(zip(y,v,strict=True)) if a!=b),LIMIT)
            if not w.on+min(w.delays)<=j<w.off or x[:j+1]!=u[:j+1]:
                raise ValueError("Agency anticipated the payment change")
            count+=1
    return dict(first_bill=count)
