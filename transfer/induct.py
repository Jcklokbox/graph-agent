"""Past event, actual price and a conditional instruction are distinct objects.

Receipt time is still a strong simplifying prior: exactly two ticks.
One page per raw reading; no cue, fork, phase or mode identity.
"""
from collections import deque
from math import sqrt

from transfer.twobills import TwoBills
from transfer.race import Page


def highest(amounts):
    order=sorted(range(len(amounts)),key=lambda u:-amounts[u])
    top=order[0]
    gap=amounts[top]-amounts[order[1]] if len(order)>1 else 0.
    return top,gap


class Offers:
    """No transition or lookahead planning. Keep up to 128 purchases."""
    def __init__(self,k,n):
        self.k=k
        self.test=Page(k,n)
        self.paid=deque(maxlen=128)

    def observe(self,signs,a,x,y):
        self.test.learn(signs,a,x)
        mask=sum(int(b)<<i for i,b in enumerate(signs))
        self.paid.append((mask,a,x+y))

    def tab(self,column=None,b=False):
        count,amount,latest=[0]*self.k,[0.]*self.k,[0]*self.k
        n=0
        for mask,a,v in self.paid:
            if column is None or bool(mask & (1<<column))==b:
                n+=1
                count[a]+=1
                amount[a]+=v
                latest[a]=n
        # One neutral pair for each command.
        prices=[(s+1)/(c+1) for s,c in zip(amount,count,strict=True)]
        age=[n-t for t in latest]
        return prices,age,count

    def proposal(self):
        j=self.test.best
        if j is None:
            return None
        u,v=self.test.rows[j]
        score=u.active+v.active-max(self.test.pooled.active,u.passive+v.passive)
        a,win=highest(u.values())
        b,lead=highest(v.values())
        if a==b or min(win,lead)<=0:
            return None
        return (score,j,(a,b))


class DirectOrder(TwoBills):
    """Order is learned on the actual immediate, not diluted, bill."""
    sharing="local"

    def account(self,key):
        if key not in self.pages:
            self.pages[key]=Offers(self.k,len(self.pairs))
        return self.pages[key]

    def settle(self,key,a,pay,signs):
        if self.outstanding is not None:
            q,b,x,s=self.outstanding
            self.account(q).observe(s,b,x,pay)
        self.outstanding=key,a,pay,signs
        self.last[key]=self.tick
        self.tick+=1

    def consult(self,page,signs):
        # Borrow only when local prequential choice abstains.
        self.imported=False
        column=page.test.best
        if column is not None or self.sharing=="local":
            return None,column
        votes=[t for source in self.pages.values() if source is not page
               and (t:=source.proposal()) is not None]
        if not votes:
            return None,None
        _,j,arms=max(votes,key=lambda t:t[0])
        current=signs[j]
        if self.sharing=="always":
            self.imported=True
            return arms[current],j
        # A directional claim: on the prevalent side there is evidence
        # that following this donor has already been worth doing.
        rows=page.test.rows[j]
        old=rows[1].total>rows[0].total
        if old==current:
            return None,None
        amounts,_,counts=page.tab(j,old)
        a,gap=highest(amounts)
        if a!=arms[old] or gap<=0 or min(counts)<1:
            return None,None
        self.imported=True
        if self.sharing=="question":
            return None,j
        # A borrowed instruction has the first word only. Local bills
        # override it after the proposed command has actually been bought.
        if page.tab(j,current)[2][arms[current]]:
            return None,j
        return arms[current],j

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Unsettled step")
        key=tuple(x[:self.v])+tuple(x[self.v+1:])
        page,signs=self.account(key),self.signs(key)
        a,column=self.consult(page,signs)
        self.selected=None if column is None else self.pairs[column]
        self.directed=a is not None
        self.rng.random()
        self.rng.randrange(self.k)
        coin=self.rng.random()
        if a is None:
            values,age,_=page.tab(column,False if column is None else signs[column])
            score=[x+.04*sqrt(t) for x,t in zip(values,age,strict=True)]
            best=max(score)
            ties=[i for i,v in enumerate(score) if best-v<1e-12]
            a=ties[int(coin*len(ties))]
        self.pending=key,a,signs
        return a


class Induct(DirectOrder):
    """Import a conditional command, subject to actual local evidence."""
    sharing="instruction"


class ReuseQuestion(DirectOrder):
    """Same proposal and local checks, never import the answer."""
    sharing="question"


class Dictate(DirectOrder):
    """A strong but unsafe baseline: apply the best donor everywhere."""
    sharing="always"
