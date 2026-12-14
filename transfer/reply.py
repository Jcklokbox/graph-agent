"""A transferable answer can be wrong. Does paying once revoke it elsewhere?

No labels for which action is a purchase, which information source
to copy, where to collect or how a change should appear.
"""
from transfer.induct import Induct


class Loan(Induct):
    """Only the asymmetric one-try rule, no local agreement check."""
    def consult(self,page,signs):
        self.imported=False
        if page.test.best is not None:
            return None,page.test.best
        votes=[v for donor in self.pages.values() if donor is not page
               and (v:=donor.proposal()) is not None]
        if not votes:
            return None,None
        _,j,arms=max(votes,key=lambda v:v[0])
        old=page.test.rows[j][1].total>page.test.rows[j][0].total
        current=signs[j]
        if old==current:
            return None,None
        self.imported=True
        return (None if page.tab(j,current)[2][arms[current]] else arms[current]),j


class Reply(Induct):
    """Test whether the price ordering reverses on the rare side of a marker.

    If it does, borrowing the donor's conditional command has support.
    If it does not, revert to the local pooled tab. One receipt may
    change prescribed actions elsewhere before they have seen a conflict.
    """
    private=False
    latest=False

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.opinions={}
        self.awaiting=None
        self.blocked=False

    def consult(self,page,signs):
        self.blocked=False
        self.check=None
        a,j=super().consult(page,signs)
        if not self.imported:
            return a,j
        # Recover the same donor as in the parent; do not use a
        # second source only because the first has already been tried.
        votes=[r for donor in self.pages.values() if donor is not page
               and (r:=donor.proposal()) is not None]
        _,column,arms=max(votes,key=lambda t:t[0])
        if column!=j:
            raise ValueError("Changed donor")
        key=(column,arms,self.address if self.private else None)
        rare=arms[signs[j]]
        old=arms[not signs[j]]
        prices,_,_=page.tab(j,not signs[j])
        self.check=key,rare,old,(prices[rare]+prices[old])/2
        if self.opinions.get(key,0)<0:
            self.blocked=True
            return None,None
        return a,j

    def step(self,x):
        self.address=tuple(x[:self.v])+tuple(x[self.v+1:])
        return super().step(x)

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing action")
        _,a,_=self.pending
        if self.awaiting is not None:
            key,signed,receipt=self.awaiting
            vote=signed*(receipt+y[self.v])
            past=0. if self.latest else .95*self.opinions.get(key,0.)
            if not self.latest or abs(vote)>1e-12:
                self.opinions[key]=past+vote
        self.awaiting=None
        if self.check is not None:
            key,rare,old,midpoint=self.check
            if a in (rare,old):
                self.awaiting=key,(1 if a==rare else -1),y[self.v]-midpoint
        super().learn(y)


class LocalReply(Reply):
    """Identical readout, no sharing of the evidence across raw addresses."""
    private=True


class LastReply(Reply):
    """No accumulation: keep only the last non-tie."""
    latest=True
