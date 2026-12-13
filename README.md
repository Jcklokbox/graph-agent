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
