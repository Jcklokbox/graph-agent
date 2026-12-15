"""A common observation, transition and pricing loop for the open studies.

Each next bit is priced through one active table of up to four inputs.
A qualified old table can override the newly fitted one while it lasts. Neither
the addresses, nor the affected bits, nor the command's delayed price
are selected by task. Read the two hypothetical menus through the
same tables. An optional correction concerns one missed transition
in one narrow part of a table. This is a binary research controller.
"""
from transfer.dynamics import qualifier
from transfer.forecast import Forecast
from transfer.fragments import predict,reading
from transfer.lagbook import LagBook
from transfer.subset import tables


def addressed(base,note,word):
    result=predict(base,word)
    if note is None or result is None:
        return result
    term,ready=note
    if word&term:
        return -result if ready else None
    opposite=1<<((term.bit_length()-1)^1)
    return result if word&opposite else None


class Menu(Forecast):
    degree=4
    window=1024
    refresh=128
    correct=False
    minimum=1

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.notes={}

    def read(self):
        LagBook.read(self)
        self.columns=tuple(sorted({q.column for q in self.links}|
                                  {q.gate for q in self.links if q.polarity}))
        self.prices={}
        if self.steps%self.refresh==0 and len(self.frames)>=self.refresh:
            self.edges=tables(self.frames,self.degree)
            self.notes={j:(table,note) for j,(table,_) in self.notes.items()
                        if (note:=qualifier(self.frames,table,j,self.minimum)) is not None}

    def answer(self,j,word):
        if j in self.notes:
            root,note=self.notes[j]
            return addressed(root,note,word)
        return predict(self.edges[j],word)

    def learn(self,y):
        failures={}
        if self.correct and self.edges and self.pending is not None:
            x,a=self.prev
            word=reading((*x,a))
            current=tuple(2*z-1 for z in (*y[:self.v],*y[self.v+1:]))
            for j,actual in enumerate(current):
                v=self.answer(j,word)
                if v is not None and v!=actual:
                    failures[j]=self.notes.get(j,(self.edges[j],None))[0]
                elif v is None and j in self.notes:
                    root,(term,ready)=self.notes[j]
                    if not ready and term&word and predict(root,word) is not None:
                        failures[j]=root
        super().learn(y)
        for j,table in failures.items():
            # Expunge a disproved patch, even between refits.
            self.notes.pop(j,None)
            m=qualifier(self.frames,table,j,self.minimum)
            if m:
                self.notes[j]=(table,m)

    def gain(self,bits):
        if not self.edges:
            return 0.
        plus=minus=bits
        extra=0.
        for lag in range(1,self.look+1):
            a=reading((*plus,1 if lag==1 else None))
            b=reading((*minus,-1 if lag==1 else None))
            plus=tuple(self.answer(j,a) for j in range(self.d))
            minus=tuple(self.answer(j,b) for j in range(self.d))
            if plus==minus:
                break
            extra+=self.difference(plus,minus)*self.credit**lag/2
        return extra


class Footnote(Menu):
    correct=True


class Cautious(Footnote):
    """Withhold the old conclusion on the first clash. Invert after two."""
    minimum=2
