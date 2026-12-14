# Graph Agent

**What can an agent learn to control when none of its sensors have names?**
It sees a vector in [0, 1], knows which coordinate reports reward and
chooses an action. It learns from the next vector, not from task labels,
latent state or future observations.

## See a decision

From this checkout, using Python 3.11 in a virtual environment:

```sh
python -m pip install .
python -m graph_agent
```

The first run compiles numerical kernels. The example is a three-position
world with two blinking cues. At **seed 7, step 37**, why choose action 2
if action 1 looks better both now and one step ahead?

| Action | Now | Next | First-action pull | Final score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.13437 | 0.60644 | 0.06966 | 0.81047 |
| 1 | 0.57779 | 0.61165 | 0.01184 | 1.20128 |
| **2** | 0.56659 | 0.60257 | **0.04233** | **1.21149** |

From the current position the agent tried action 2 once and action 1
seven times. The policy pulls each estimate towards the best witnessed
destination, more strongly for a less-tried transition. Here the pull
reverses the ranking. Remove just that term and **1 wins**. The resulting
reward was 0.45, not 1.21149: the score compares two-step plans, not rewards.

`python -m graph_agent --step 0` shows an exact tie. Add `--json` for
unrounded numbers, destination probabilities, cue laws and the other
route (fixed estimate plus value of information). The routes compete;
their bonuses are never summed.

## Use it

```python
from graph_agent import Agent

agent = Agent(n_inputs=6, n_actions=3, value_index=5, seed=7)
x = [1., 0., 0., 0., 0., .5]
action = agent.step(x)            # choose once, then carry it out
y = [0., 1., 0., 1., 1., .5]     # example outcome of this first action
agent.learn(y)                    # y[5] is the reward, recorded exactly once
print(agent.last_decision.explain())
```

Repeat with `x = y`. Keep the input unchanged until `learn`. A second
`step` before learning or a second `learn` for one choice raises an error.
The decision record is captured **before** the outcome; it never consults
the subsequently updated model.

### Experimental revisits

The default above is unchanged. For a small world with one to sixteen **binary** sensors,
a scalar reward in [0, 1] and two to sixteen action labels, you can instead
run `python -m graph_agent --policy revisit --step 37` or construct:

```python
from graph_agent.revisit import RevisitAgent

agent = RevisitAgent(n_inputs=6, n_actions=3, value_index=5, seed=7)
```

Use the same `step(x)`, `learn(y)` sequence. A choice can differ from
the one with the highest immediate forecast. `agent.last_decision.explain()`
separates the payoff forecast, effects on return, movement to another
situation, disagreement between predictions and the premium for missed
opportunities. Add `--json` for the individual terms. `recheck` is true
only if removing the **age** premium in this state, leaving disagreement
and all learned forecasts intact, reverses the ranking with no shared tie.

The [optional controller](development/graph_agent/revisit.py) gets no
task or change labels. It does have explicit priors: group by anonymous
subsets, contrast two readings, or link a reading to a candidate action.
Compare these forecasts with an earlier cue and the consequences of the
last action here. A gap is not a win or a loss. On a paid retest, an
unexpected result weakens the influence of the older sample. The
defaults `price=0.04` and `retention=0.95` tune exploration and decay;
they do not change the price charged by the environment.

A graded reading can be more repeatable than a coin toss of the same
mean. The controller estimates this from variation **within** actions
and weakens its neutral prior for reliable readings. This makes no
change on binary rewards. Different noise levels for different choices
can still mislead it because the estimate is shared within a group.

<details>
<summary>Try a hidden improvement with no drop in the old payoff</summary>

```python
from graph_agent.revisit import RevisitAgent

def life(change):
    agent = RevisitAgent(4, 2, 3, seed=14)
    result = []
    pay = 0.0
    x = (0, 0, 0, 0.5)
    for t in range(384):
        action = agent.step(x)
        # Only this environment knows which outcome has changed.
        reward = 0.85 if action == 1 else 0.95 if change and t >= 118 else 0.15
        x = (0, 0, 0, reward)
        agent.learn(x)
        pay += reward
        result.append(action)
    return result.index(0, 118), result[-12:].count(0), round(pay, 2)

print(life(False), life(True))
```

Both lives first test the alternative after the hidden boundary on
turn 160 (zero-based). It is chosen 0 versus 12 times in the last
12 turns. Total reward: 322.9 versus 347.3. The equal first test
is intentional: before paying for it there is no way to tell which
world this is. This is a reproducible example, not a benchmark.

</details>

This is an experimental alternative, not a general upgrade. It cannot
observe a hidden improvement before taking a paid action. Exploration can
waste choices in stable worlds, and the one-step motion estimate cannot
reliably price a route through an indistinguishable intermediate stop.
Storage grows with distinct frames and quadratically in sensors and
actions per frame. Evaluating all action matches can take cubic time in
the action count. Use the default `Agent` for non-binary sensors; keep
one instance per uninterrupted life.

### Experimental memory on a route

For the same binary-sensor format, run
`python -m graph_agent --policy context --step 59` or use
`from graph_agent.routes import ContextAgent` with the same constructor.
The default policy is unchanged. At seed 7 the sensory proposal is 0.
A learned path favors 1: the price of leaving it unchecked adds .083 to
a score of .443. The next reward is .45, not the forecast or the score.

[The controller](development/graph_agent/routes.py) compares reaching
an observation, leaving it, and immediate payment. On return within
32 steps it can ask whether a marker on the preceding trip changes
which action pays; [the bill](development/graph_agent/_bills.py) must
beat both an unsplit account and a passive explanation. Evidence from
another context can prompt a *test*, never book a local success.
`last_decision` records the selected comparison before payment. Here
`recheck` removes the explicit search bonus of the selected account,
not every effect of older evidence. Optional and experimental: repeated
checks can waste pay and a good late choice can hide slow adaptation.
See [comparison and failures](context/README.md).

## Read the code in decision order

1. [Agent.step](development/graph_agent/agent.py) draws randomness, asks for a plan and chooses among exact maxima. Only the chosen action prepares a real prediction.
2. [plan](development/graph_agent/planning.py) compares actions. Can the agent distinguish payoffs without moving? Otherwise, where can it get, what might it learn there, and what would it do next?
3. [Decision](development/graph_agent/decision.py) retains the numbers that were actually compared. The [decision tests](development/tests/test_decisions.py) reconstruct the scores and show **two different ways** the preferred action can change.
4. [RewardMemory.learn_joint](development/graph_agent/reward.py) records the real transition using the old history. [FactorModel.learn_sensory](development/graph_agent/world.py) then updates the sensory model and advances that history.

The [algorithm](docs/ALGORITHM.md) is the single mathematical reference.
Use [evidence and limitations](docs/EVIDENCE.md) to distinguish current
behavior, historical measurements and untested claims. The installable
package contains only `graph_agent`. You do not need a numbered agent,
experiment runner or results directory to use it.

## Check a change

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
(cd development && python -m unittest discover -s tests -p test_decisions.py)
(cd development && python -m unittest discover -s tests)
bash tools/check_evidence.sh
```

The last command checks saved results, **not** the current policy's quality.
For a [cross-checkout comparison](docs/EVIDENCE.md#compare-two-implementations),
use `python tools/compare_controller.py /path/to/previous/checkout`.
