"""One worked example, separate from the scored worlds. No dependency beyond Python."""

from collections import Counter
from random import Random

from occasion.agent import OccasionAgent

BOUNDARY = 90
ROUNDS = 200
WORDS = tuple(tuple(map(int, format(j, "03b"))) for j in range(8))


def demonstration(improve, build=OccasionAgent):
    rng = Random(7)
    plans = [(rng.randrange(2), rng.randint(1, 4), rng.randint(1, 3)) for _ in range(ROUNDS + 1)]
    actor = build(n_inputs=4, n_actions=3, value_index=3, seed=7)
    old = 0.5
    log = []
    turns = 0
    for t, (mark, before, after) in enumerate(plans[:-1]):
        path = [mark] + [2] * before + [3] + [4] * after + [None, plans[t + 1][0]]
        for j in range(len(path) - 1):
            a = actor.step(WORDS[path[j]] + (old,))
            if path[j] == 3:
                choice = a
                why = actor.last_decision
                path[-2] = 5 + a
            old = 0.5
            if j == len(path) - 2:
                old = 0.62 if choice == mark else 0.2
                if improve and t >= BOUNDARY and mark == 0 and choice == 2:
                    old = 0.96
                log.append((t + 1, mark, choice, old, why))
            actor.learn(WORDS[path[j + 1]] + (old,))
            turns += 1
    return turns, log


def breakdown(log):
    for m in (0, 1):
        orders = [a for _, s, a, _, _ in log if s == m][-12:]
        print(f"  Lamp {m}, last 12: {dict(sorted(Counter(orders).items()))}")


def main(build=OccasionAgent):
    n, control = demonstration(False, build)
    m, better = demonstration(True, build)
    print(f"{n} / {m} real ticks. Three roads; the fork always looks the same.")
    print("Lamp 0 or 1 precedes a pause. Road with that number pays .62. Other roads pay .20.")
    print("After 90 encounters only road 2 under lamp 0 might pay .96. The old payment did not drop.")
    print("Before the cut:")
    breakdown(control[:BOUNDARY])
    print("Unchanged:")
    breakdown(control)
    print("Improved:")
    breakdown(better)
    first = next((j for j, (a, b) in enumerate(zip(control, better, strict=True)) if a[3] != b[3]), None)
    if first is None:
        print("The new opportunity was never sampled.")
        return
    if control[:first] != better[:first] or control[first][4] != better[first][4]:
        raise ValueError("Early divergence")
    print(f"First different payment on trip {first + 1}. Same decision before either world paid:")
    eligible = sum(s == 0 for _, s, *_ in control[BOUNDARY:first])
    print(f"Earlier eligible chances missed after the cut: {eligible}")
    print(control[first][4].explain())


if __name__ == "__main__":
    main()
