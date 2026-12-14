"""Small explicit non-replacement check on already seen mixed-service examples."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import fmean

from journey.linked import LinkedAgent
from journey.town import GROUPS, REGIONS, exercise
from occasion.agent import OccasionAgent


def comparison(job):
    region, i = job
    totals = {}
    for name, actor in (("linked", LinkedAgent), ("occasion", OccasionAgent)):
        _, row = exercise(region, i, make=actor)
        totals[name] = {k: fmean(row[s]["earned"] for s in cases) for k, cases in GROUPS.items()}
    return totals


def main():
    # Those nine bundles have already been used to evaluate LinkedAgent.
    # This can reject an immediate substitution, not certify one.
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(comparison, product(REGIONS, range(3))))
    print("Previously seen service test. First 3 bundles per region. Reward per 100.")
    stop = False
    for group in GROUPS:
        old = fmean(r["linked"][group] for r in rows)
        new = fmean(r["occasion"][group] for r in rows)
        print(f"{group}: linked {old:.3f}, occasion {new:.3f}, delta {new - old:+.3f}")
        stop |= new - old < -1
    print("Do not substitute." if stop else "No exclusion here; not certified.")


if __name__ == "__main__":
    main()
