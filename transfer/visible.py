"""Shortlist facts that were already predictable before the choice.

The learned physical tables are from the PREVIOUS ordinary refresh;
a quote update never asks the evaluator what will be known. Keep only
complete, nonconstant maps from observations, not from the command.
This is a prior on conditional **exceptions**. It is not a mask on
the old prices or a permanent ban on learning any other reading.
"""
from transfer.dynamics import scope
from transfer.joint import describe
from transfer.overlay import consider,LogOverride
from transfer.reassign import Search


def preview(mapping,unary=False,action=False):
    result=[]
    for j,table in enumerate(mapping.edges):
        if not table or j in mapping.notes:
            continue
        word=table[0][0]
        if unary and word.bit_count()!=1:
            continue
        if not word or (not action and word>>(2*mapping.width)):
            continue
        if len(table)!=1<<word.bit_count() or len({value for _,value in table})!=2:
            continue
        if any(scope(x)!=scope(word) for x,_ in table) or len({x for x,_ in table})!=len(table):
            continue
        result.append(j)
    return tuple(result)


class PreviewSearch(Search):
    action=False
    unary=False
    budget_only=False

    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        data=describe(self.rows,self.horizon)
        return consider(data,pair,self.width,True,preview(self.mapping,self.unary,self.action),self.budget_only)


class CheapSearch(PreviewSearch):
    budget_only=True


class Preview(LogOverride):
    bank=PreviewSearch

    def __init__(self,*args):
        super().__init__(*args)
        self.ledger.mapping=self.map


class Cheap(Preview):
    bank=CheapSearch


class ReachSearch(PreviewSearch):
    action=True


class Reach(Preview):
    bank=ReachSearch
