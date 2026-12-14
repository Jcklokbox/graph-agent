"""Open cost of re-testing a previously bad transition; no release command is observed."""

from random import Random
from statistics import mean

from revisit.pilot import seed


def pair(i, sim, make, n=160):
    rng = Random(seed(f"release-dev|{i}"))
    main = rng.randrange(2)
    a, b = rng.sample([(i >> 2, i >> 1 & 1, i & 1) for i in range(8)], 2)
    start = rng.randint(3 * n // 8, 5 * n // 8)
    high = rng.uniform(0.84, 0.98)
    resting = rng.uniform(0.18, 0.31)
    low = rng.uniform(0.29, min(0.49, (high + resting) / 2 - 0.08))
    plain = rng.uniform(0.60, 0.80)
    rep = make(rng.getrandbits(32))
    data = []
    for j in range(n):
        if j >= start and rng.randrange(3):
            data.append((False, b, rng.random()))
        data.append((True, a, rng.random()))
    pre = []
    post = []
    earn = []
    rates = []
    after = []
    age = n - start
    old = 1 - main
    h = 0
    x = (*data[0][1], 0.5)
    for k, (active, z, u) in enumerate(data):
        choice = rep.step(x)
        rate = 0.5
        if active:
            future = h >= start
            rich = old != main
            if future and sim == "release":
                rich = True
            price = high if rich else low
            if future and sim == "flat":
                price = plain
            rate = price if choice == main else resting
            win = choice == (main if future and sim != "hold" else 1 - old)
            if future:
                if old == choice == main:
                    age = min(age, h - start)
                post.append(win)
                after.append(rate)
            else:
                pre.append(win)
            old = choice
            h += 1
        reward = int(u < rate)
        earn.append(reward)
        rates.append(rate)
        x = (*(data[k + 1][1] if k + 1 < len(data) else z), reward)
        rep.learn(x)
    return mean(earn), mean(rates), mean(pre[-16:]), mean(post), mean(after), age


def test(actors, n=64):
    print(
        "actor       earned    expected   pre     hold   release  flat    post.exp.(hold;release;flat) wait"
    )
    for label, make in actors.items():
        out = []
        for i in range(n):
            rows = [pair(i, s, make) for s in ("hold", "release", "flat")]
            assert len({m[2] for m in rows}) == 1 and rows[0][-1] == rows[1][-1]
            out.append(
                (
                    mean(r[0] for r in rows[:2]),
                    mean(r[1] for r in rows[:2]),
                    rows[0][2],
                    *[r[3] for r in rows],
                    *[r[4] for r in rows],
                    rows[0][-1],
                )
            )
        print(
            f"{label:12}",
            *[f"{mean(r) * (100 if j < 9 else 1):6.2f}" for j, r in enumerate(zip(*out))],
            flush=True,
        )


if __name__ == "__main__":
    from functools import partial

    from research.revisit_agent import RevisitAgent

    from revisit.notebooks import Transitions

    test(
        {
            "transitions": Transitions,
            "revisit": partial(RevisitAgent, 3),
            "unaged-mark": partial(RevisitAgent, 3, renew_history=False),
        }
    )
