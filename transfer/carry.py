"""Does a missed command at this particular transition deserve two discounts?

Keep all adaptive learning, order selection and optimism as in Stamp.
Read the *conditional* transition at face value until another real
purchase updates it. Unvisited cells retain one pooled pseudo-bill.
"""
from math import sqrt

from transfer.weave import Account
from transfer.stamp import Stamp


def matrix(site,baseline):
    def rate(row,a):
        return (row.wins[a]+baseline[a])/(row.trials[a]+1)
    return [[rate(row,a) for a in site.arms] for row in site.rows]


class Quotes(Account):
    immediate=future=True

    def quote(self,signs,connected,forecast):
        if not connected or not forecast:
            raise ValueError("Use a single predecessor and forecast")
        w=self.trial.best
        if w is None:
            cases,prob,now=(self.plain,),(1.,),0
        else:
            cases,now=self.slots,int(signs[w])
            n=[row.total-.5 for row in self.trial.rows[w]]
            prob=[x/sum(n) for x in n]
        prices=[site.rates() for site in cases]
        held=[matrix(site,v[0]) for site,v in zip(cases,prices,strict=True)]
        p=self.plain.previous
        current=held[now] if self.immediate else prices[now][1]
        values=prices[now][0] if p is None else current[p]
        ages=cases[now].pooled.missed
        rows=held if self.future else [r[1] for r in prices]
        def ahead(a):
            return sum(q*max(r[a]) for q,r in zip(prob,rows,strict=True))
        return [min(1.,x+.04*sqrt(age))+.9*ahead(a)
                for a,(x,age) in enumerate(zip(values,ages,strict=True))]


class Today(Quotes):
    future=False


class Tomorrow(Quotes):
    immediate=False


class Hold(Stamp):
    factory=Quotes


class HoldNow(Stamp):
    factory=Today


class HoldNext(Stamp):
    factory=Tomorrow
