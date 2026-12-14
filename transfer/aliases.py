"""Identify mutually exchangeable event candidates from the order of the words.

A heuristic coding gain, not a significance test. Adjacent pairs, the
two directions, competing matches and successive prefixes overlap.
No knowledge of the value channel or which next action will pay.
"""
from collections import Counter
from itertools import combinations
from math import lgamma


def code(row, size):
    alpha = 1/size
    return sum(lgamma(alpha+n)-lgamma(alpha) for n in row.values()) - lgamma(1+sum(row.values()))


def adjacency(words):
    nodes = dict.fromkeys(words)
    counts = {w:(Counter(),Counter()) for w in nodes}
    for x,y in zip(words,words[1:]):
        counts[x][0][y] += 1
        counts[y][1][x] += 1
    return counts


def affinities(words):
    counts = adjacency(words)
    n = len(counts)
    scores = {w:{} for w in counts}
    lengths = {w:sum(code(row,n) for row in rows) for w,rows in counts.items()}
    for x,y in combinations(counts,2):
        together = sum(code(a+b,n) for a,b in zip(counts[x],counts[y],strict=True))
        scores[x][y] = scores[y][x] = together-(lengths[x]+lengths[y])
    return scores


def partners(words):
    best = {}
    for symbol,row in affinities(words).items():
        if not row:
            continue
        peak = max(row.values())
        tie = [other for other,s in row.items() if peak-s<1e-10]
        if len(tie)==1 and peak > 0:
            best[symbol] = tie[0]
    return {x:y for x,y in best.items() if best.get(y)==x}
