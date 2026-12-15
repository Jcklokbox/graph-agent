"""A new address need not mean no previous visits.

A compressed address may change as visits accumulate. Reindex only
the local memories from a bounded segment of their raw observations.
Keep global forecasts and their evaluation at the time they were made.
"""
from collections import deque
from math import log

from graph_agent.routes import log_marginal
from transfer.form import PatternBook,projection
from transfer.together import ShortBook


def conditional(word,n):
    """Savings versus independent fair signs, using two predecessors."""
    whole=(1<<(n-2))-1
    answer=0.
    for i in (word,~word):
        for j in (word>>1,~(word>>1)):
            mask=i&j&whole
            count=mask.bit_count()
            observed=(mask&(word>>2)).bit_count()
            answer+=log_marginal(observed,count)+count*log(2)
    return answer-log(2)


class ReplayBook(PatternBook):
    extra=None
    reindex=True

    def __init__(self,d,n):
        super().__init__(d,n)
        self.archive=deque(maxlen=128)

    def name(self,word):
        if self.subset is None:
            return word
        return tuple((i,word[i]) for i in self.subset)

    def restore(self):
        # The selected direct forecast has a logging weight. As with
        # every other forecast, no prior loss is undone. Do not feed a
        # second payment to the global, passive or single-bit accounts.
        self.cache.clear()
        self.recent.clear()
        for word,a,reward in self.archive:
            key=self.name(word)
            site,prev,marks,_=self.settle(key)
            site.direct.visit(a,reward,self.retention)
            site.last=a,reward,prev,marks
            self.recent.append((key,reward))

    def identity(self,word):
        self.current_word=word
        if self.t and not self.t%8:
            change=projection(self.samples,self.weak,self.extra)
            if change!=self.subset:
                self.subset=change
                if self.reindex:
                    self.restore()
        self.samples.append(word)
        self.t+=1
        return self.name(word)

    def pay(self,a,r):
        super().pay(a,r)
        self.archive.append((self.current_word,a,r))


class Refile(ShortBook):
    book_type=ReplayBook


class SerialBook(ReplayBook):
    extra=staticmethod(conditional)


class Serial(ShortBook):
    book_type=SerialBook


class ForwardBook(SerialBook):
    reindex=False


class NextKey(ShortBook):
    book_type=ForwardBook
