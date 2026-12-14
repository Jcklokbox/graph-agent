"""Only a genuinely new question is eligible to change other addresses."""
from transfer.reply import Reply


class Vow(Reply):
    """The first appearance of a new side counts. No later votes."""
    def consult(self,page,signs):
        a,j=super().consult(page,signs)
        if self.check is not None:
            mark=self.check[0][0]
            if page.test.rows[mark][signs[mark]].total!=1:
                self.check=None
        return a,j


class LastVow(Vow):
    latest=True


class PrivateVow(Vow):
    private=True


class Neighborhood(Vow):
    """Only addresses with a common observed successor share a vote."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.edges={}

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing departure")
        q=self.pending[0]
        z=tuple(y[:self.v])+tuple(y[self.v+1:])
        self.edges.setdefault(q,set()).add(z)
        super().learn(y)

    def consult(self,page,signs):
        a,j=super().consult(page,signs)
        # Reconsider only the support scope, leaving the donor and
        # action eligibility identical to Vow.
        if not self.imported:
            return a,j
        votes=[v for donor in self.pages.values() if donor is not page
               and (v:=donor.proposal()) is not None]
        _,column,arms=max(votes,key=lambda t:t[0])
        if column!=j or self.blocked:
            raise ValueError("Unexpected global veto")
        key=(column,arms,self.address)
        if self.check is not None:
            self.check=(key,*self.check[1:])
        # A site can withdraw its own help without a common successor.
        def near(w):
            return w==self.address or bool(self.edges.get(w,set()) & self.edges.get(self.address,set()))
        evidence=sum(r for (i,p,w),r in self.opinions.items() if i==column and p==arms and near(w))
        if evidence<0:
            self.blocked=True
            return None,None
        self.blocked=False
        rare=arms[signs[column]]
        return (None if page.tab(column,signs[column])[2][rare] else rare),column
