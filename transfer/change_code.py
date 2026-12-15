"""A small change detector on raw, anonymous binary observations.

Might there be a cheaper description with one switch, common to all
visible channels? Four source models per channel: fair, biased, biased
flips, or a conditional price for each two-bit context. Jeffreys priors;
the first one or two unavailable predecessor bits cost their fair rate.
This is a predictive code, not an assumption that real channels are
independent or a calibrated alarm. There are no labels or payouts here.
"""
from math import exp,log

from graph_agent.routes import log_marginal


LIMIT=128
# Bayes factor vs fair on a given ordered string, not a count likelihood.
ODDS=tuple(tuple(exp(log_marginal(k,n)+n*log(2)) for k in range(n+1))
           for n in range(LIMIT+1))


def savings(word,n):
    """Newest bit at the low end; return log marginal odds vs fair."""
    a=ODDS[n][word.bit_count()]
    flips=(word^(word>>1))&((1<<(n-1))-1)
    b=ODDS[n-1][flips.bit_count()]
    older=(1<<(n-2))-1
    c=1.
    for x in (word>>1,~(word>>1)):
        for y in (word>>2,~(word>>2)):
            which=x&y&older
            c*=ODDS[which.bit_count()][(which&word).bit_count()]
    return log((1+a+b+c)/4)


def balance(words,n,suffix):
    full=sum(savings(a,n) for a in words)
    for k in suffix:
        if k+16>n:
            continue
        mask=(1<<k)-1
        charge=sum(savings(a>>k,n-k)+savings(a&mask,k) for a in words)
        yield charge-full,k


class Alarm:
    period=4
    widths=(8,16,32)
    fee=log(1024*len(widths)/period)

    def __init__(self,d):
        self.words=[0]*d
        self.n=self.t=0

    def read(self,bits):
        mask=(1<<LIMIT)-1
        self.t+=1
        self.n=min(LIMIT,self.n+1)
        self.words=[((a<<1)|b)&mask for a,b in zip(self.words,bits,strict=True)]
        if self.t%self.period or self.n<16+self.widths[0]:
            return None
        margin,k=max(balance(self.words,self.n,self.widths))
        if margin<=self.fee:
            return None
        self.n=k
        self.words=[j&((1<<k)-1) for j in self.words]
        return k,margin-self.fee
