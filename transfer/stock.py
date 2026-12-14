"""What depletes: the role of a command, or its physical identity?

A raw stock is depleted only for an immediate repeat of the command.
A common stock is depleted for either harvest after any non-rest.
Only the scorer knows which; both yield the same observations before
a real transaction can make a difference.
"""
from itertools import product
from statistics import fmean

from transfer.rotation import Rotation

LAWS=("shared","raw","split","merge")
FIELDS=("earned","expected","other","target","warm","after","early","late","rest","miss","differ",
        "absent","opposite","switched","spent","ready","two_sides","full","found","probe_moves")


class Stock(Rotation):
    def __init__(self,namespace,area,index,task,law):
        if law not in LAWS:
            raise ValueError("Unknown stock law")
        super().__init__(namespace,area,index,task,"live")
        self.law=law
        self.initial_raw=law in ("raw","merge")
        self.final_raw=law in ("raw","split")

    def probe_state(self,last):
        return last

    def affordable(self,j,last,good):
        raw=self.initial_raw if j<self.cut else self.final_raw
        return last==self.c or (raw and last is not None and last!=good)

    def charge(self,t,a,last):
        if self.inputs[t]!=0:
            return super().charge(t,a,last)
        j=self.at[t]
        if a==self.c:
            return 25
        if a!=self.wants(self.cycles[j][2]):
            return 5
        return 95 if self.affordable(j,last,a) else 45

    def probe(self,probes,actions):
        """Correct for each of the two previous harvests, and after a rest."""
        count=0
        answers={}
        target={}
        for j,branches in probes:
            cue,stop,_=self.cycles[j]
            _,a,b=self.pairs[j]
            origin=actions[cue:stop+1]
            if len(branches)!=4 or branches[2*a+b]!=origin:
                raise ValueError("Sham changed")
            p=int(actions[self.cycles[j-1][1]])
            if p in answers:
                raise ValueError("Duplicated state")
            hits=[]
            reversed_hits=[]
            for (x,y),path in zip(product(range(2),repeat=2),branches,strict=True):
                if len(path)!=len(origin) or any(c not in "0123456789" or int(c)>=self.k for c in path):
                    raise ValueError("Invalid branch")
                good=self.wants(x if self.first else y)
                want=good if self.affordable(j,p,good) else self.c
                hits.append(int(path[-1])==want)
                if p!=good:
                    reversed_hits.append(hits[-1])
                count+=len(path)
            answers[p]=all(hits)
            target[p]=all(reversed_hits)
        ready=answers.get(self.c,False)
        two=all(answers.get(a,False) for a in self.harvest)
        return dict(ready=100*ready,two_sides=100*two,full=100*(ready and two),
                    switched=100*all(target.get(a,False) for a in self.harvest),
                    found=100*all(a in answers for a in (self.c,*self.harvest)),probe_moves=count)

    def assess(self,choices,prices):
        different=len(choices)-self.cut
        other=won=miss=0
        for j in range(self.cut,len(choices)):
            _,t,z=self.cycles[j]
            good=self.wants(z)
            p=choices[j-1]
            a=choices[j]
            if p!=self.c and p!=good and a==good and self.bill(t,45)!=self.bill(t,95):
                different=min(different,j-self.cut)
            if j>=len(choices)-64:
                miss+=a not in (self.c,good)
                if p in self.harvest and p!=good:
                    other+=1
                    won+=a==(good if self.final_raw else self.c)
        return dict(target=fmean(prices),warm=fmean(prices[self.cut-64:self.cut]),
                    after=fmean(prices[self.cut:]),early=fmean(prices[self.cut:self.cut+32]),
                    late=fmean(prices[-64:]),rest=100*fmean(a==self.c for a in choices[-64:]),
                    miss=100*miss/64,differ=different,absent=100*(different==len(choices)-self.cut),
                    opposite=other,spent=100*won/other if other else 0.)
