"""A price that tracks my command, or a clock that merely predicts it.

The external season and the position at which the two histories
might change are generated *before* the first command. Unlike a
matched replay, every policy sees the same world for a given key.
"""
from hashlib import sha256
from random import Random
from statistics import fmean

from transfer.orchard import Orchard, gaps

FIELDS = ("earned","expected","background","before","after","late","fee","late_fee",
          "ready","adopted","both","first","lag","absent","rest","repeat","benefit",
          "benefit_late","tests")


class Seasons(Orchard):
    """A stable alternating clock or an irregular longer period."""

    def __init__(self,namespace,area,index,task,law):
        initial,clock=task.split("_")
        if initial not in ("live","passive") or clock not in ("fast","odd"):
            raise ValueError("Unknown seasonal treatment")
        # Independent cases indexed by the complete task. Source tags
        # downstream are opaque even to the tested clock notebook.
        super().__init__(namespace+"/"+task,area,index,"release",law)
        self.task=task
        self.was_live=initial=="live"
        rnd=Random(sha256(f"{namespace}/{area}/{index}/{task}/season".encode()).digest())
        if clock=="fast":
            self.high=rnd.sample([0,1],2)
        else:
            n=rnd.choice([7,11])
            count=(n+rnd.choice([-1,1]))//2
            places=set(rnd.sample(range(n),count))
            self.high=[int(i in places) for i in range(n)]
        cheap=self.before[self.h]
        rich=self.before[self.c]
        self.calendar=[([cheap]*self.k,[rich]*self.k)[bit] for bit in self.high]

    def table(self,j,live):
        if live:
            return self.before
        return self.calendar[j%len(self.calendar)]

    def prices(self,j):
        switch=self.law=="new" and j>=self.cut
        return self.table(j,self.was_live!=switch)

    def assess(self,moves):
        def portion(start,stop,live):
            tables=[self.table(i,live) for i in range(start,stop)]
            actions=moves[start:stop]
            initial=moves[start-1] if start else self.h
            previous=[initial,*actions[:-1]]
            cash=[table[p][a] for table,p,a in zip(tables,previous,actions,strict=True)]
            if live:
                regret=gaps(self.before,initial,actions)
            else:
                regret=[max(table[0])-r for table,r in zip(tables,cash,strict=True)]
            # The all-H policy is rolled out from the same entry
            # condition. It cannot borrow the subject's future rests.
            direct=[table[initial if i==0 else self.h][self.h] for i,table in enumerate(tables)]
            return regret,cash,direct
        pre_loss,pre,_=portion(0,self.cut,self.was_live)
        live=self.was_live!=(self.law=="new")
        loss,cash,direct=portion(self.cut,len(moves),live)
        lag=first=len(loss)
        tests=0
        later=moves[self.cut:]
        prev=moves[self.cut-1:-1]
        for i,(p,a) in enumerate(zip(prev,later,strict=True)):
            j=self.cut+i
            left,right=self.table(j,True)[p][a],self.table(j,False)[p][a]
            if left!=right:
                first=min(first,i)
                tests+=1
            if self.bill(self.sites[j],left)!=self.bill(self.sites[j],right):
                lag=min(lag,i)
        ready=fmean(pre_loss[-16:])<=5
        adopted=fmean(loss[-16:])<=5
        # Restoring actions before the tail can benefit the first
        # payment of the tail; restart the direct comparison there.
        *_,late_direct=portion(len(moves)-16,len(moves),live)
        return dict(before=fmean(pre),after=fmean(cash),late=fmean(cash[-16:]),
                    fee=fmean(loss),late_fee=fmean(loss[-16:]),
                    ready=100*ready,adopted=100*adopted,both=100*(ready and adopted),
                    first=first,lag=lag,absent=100*(lag==len(loss)),
                    rest=100*fmean(a==self.c for a in later),
                    repeat=100*fmean(a==p==self.h for a,p in zip(later,prev,strict=True)),
                    benefit=fmean(cash)-fmean(direct),
                    benefit_late=fmean(cash[-16:])-fmean(late_direct),tests=tests)

    def external(self,name,roster,saved=None):
        if saved is not None or not getattr(roster[name],"observe_clocks",False):
            return super().external(name,roster,saved)
        # Record which route was actually taken; no labels are
        # supplied to the policy. Repeated actions check these too.
        hits=[]
        class Observer(roster[name]):
            def step(self,x):
                a=super().step(x)
                hits.append((self.uses_clock,self.changed))
                return a
        r=self.life(Observer(6,self.k,self.v,self.seed))
        if len(hits)!=len(self.draws):
            raise ValueError("Missing acts")
        r["extra"]={key:100*fmean(hits[t][i] for t in self.sites[self.cut:])
                    for i,key in enumerate(("clock_used","changed_choices"))}
        return r
