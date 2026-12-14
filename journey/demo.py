"""A small transparent story, not a row from the confirmation panel."""

from random import Random

from journey.linked import LinkedAgent
from journey.rivals import FACTORY

CHANGE = 60
LENGTH = 120
HOME = (0, 0, 0)
WALL = (0, 0, 1)
WAIT = (0, 1, 1)


def play(make, improved):
    actor = make(4, 2, 3, 0)
    weather = Random(497)
    tape = []
    decisions = []
    choices = []
    x = (*HOME, 0.5)
    for i in range(LENGTH):
        # The agent is never passed i, the road labels or the bill calendar.
        a = actor.step(x)
        choices.append(a)
        decisions.append(getattr(actor, "last_decision", None))

        # Both directions look identical for 1..4 further paid turns.
        # An arrival has its own reading, not its own action label.
        goal = (1, a, 0)
        bill = 0.65 if a == 0 else 0.95 if improved and i >= CHANGE else 0.15
        readings = [WALL] * weather.randint(1, 4) + [goal] + [WAIT] * weather.randrange(4)
        amount = 0.5
        for where in readings:
            x = (*where, amount)
            tape.append(amount)
            actor.learn(x)
            actor.step(x)
            amount = bill if where == goal else 0.5
        x = (*HOME, amount)
        actor.learn(x)
        tape.append(amount)
    return choices, decisions, tape


def main():
    print("A journey takes 3 to 9 paid actions. Only its destination pays other than 0.5.")
    print("Old route 0.65. Other route 0.15, then either still 0.15 or 0.95 after 60 trips.")
    for name in ("route", "linked", "parent", "excess"):
        make = LinkedAgent if name == "linked" else FACTORY[name]
        left, _, steady = play(make, False)
        right, choices, live = play(make, True)
        probe = next((i for i in range(CHANGE, LENGTH) if right[i]), None)
        stop = LENGTH if probe is None else probe + 1
        if left[:stop] != right[:stop] or len(live) != len(steady):
            raise ValueError("The two roads diverged before a changed price could be observed")
        cost = len(live)
        print(
            f"\n{name}: {cost} paid steps per world; other direction before change {sum(right[:CHANGE])}/{CHANGE}."
        )
        when = "none" if probe is None else str(probe + 1)
        print(
            f"First recheck trip after the switch: {when}. Other direction in last 12 trips: "
            f"{sum(left[-12:])} stable vs {sum(right[-12:])} improved."
        )
        print(
            f"Reward per 100 steps: {100 * sum(steady) / cost:.2f} stable, {100 * sum(live) / cost:.2f} improved."
        )
        if probe is not None and name in ("route", "linked"):
            print("The agent compared these scores before seeing that first changed bill:")
            print(choices[probe].explain())


if __name__ == "__main__":
    main()
