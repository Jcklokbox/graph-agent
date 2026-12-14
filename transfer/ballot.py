"""A plain cross-address competitor; no transitions, planning or action loans."""
from graph_agent.revisit import _ties
from transfer.agreement import strength
from transfer.compact import Signs,CombinedBills
from transfer.stamp import Stamp


class Prices:
    def __init__(self,n,count):
        self.trial=Signs(n,count)

    def observe(self,signs,a,pay,connected):
        self.trial.learn(signs,a,pay)


class Ballot(Stamp):
    """Sum all positive order gains, retaining local prices."""
    factory=Prices
    letter=CombinedBills
    copy_command=False
    pooled=True

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding purchase")
        key=(*x[:self.v],*x[self.v+1:])
        page,bits=self.open(key)
        q=page.ledger[page.origin].trial
        j=q.best
        if j is None:
            values=q.pooled.values()
        else:
            trials=[p.ledger[p.origin].trial for p in self.pages.values()
                    if p.ledger[p.origin].trial.best is not None]
            if self.pooled:
                j=max(range(len(bits)),key=lambda r:sum(strength(t,r) for t in trials))
            if self.copy_command:
                voters=[t.rows[j][bits[j]] for t in trials if strength(t,j)>0]
                # One shared neutral paid count per arm, not per witness.
                values=[(.5+sum(row.pay[a]-.5 for row in voters))/
                        (1+sum(row.n[a]-1 for row in voters)) for a in range(self.k)]
            else:
                values=q.rows[j][bits[j]].values()
        self.selected=None if j is None else self.pairs[j%len(self.pairs)]
        options=_ties(values)
        u=self.rng.random()
        a=options[int(u*len(options))]
        self.pending=key,a,bits
        return a


class SharedAnswer(Ballot):
    copy_command=True


class PrivateBallot(Ballot):
    pooled=False
