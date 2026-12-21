# Counterfactual DSU risk-study extension

## Activation-indexed workload randomness

Periodic-task release jitter and execution demand are generated from independent
random streams keyed by trial seed, task priority, activation index, and draw
type. A strategy that suppresses an activation no longer consumes fewer draws
from a shared sequential task RNG and therefore cannot shift the later
activation's workload values. This is necessary for common-random-number
pairing, but it is not sufficient to establish that the entire simulator is a
causally valid counterfactual: all other exogenous inputs and initial states
must also be shared and documented.

## Configurable plant drift

The optional YAML setting `plant.drift_rate_per_ms` controls the open-loop
plant drift rate. It defaults to 0.02 to preserve the previous configuration.
Non-negative values are accepted; negative values are rejected. Researchers
should define and justify a range of drift rates before examining outcomes.

## Remaining model limitation

The simulator still uses SimPy `PriorityResource`, which is a
priority-ordered, non-preemptive resource. It is not a fixed-priority
preemptive CPU. Therefore this change does not validate comparisons with
preemptive fixed-priority response-time analysis. A preemptive CPU model with
remaining execution, resumption, deadline accounting, and update overhead is
still required before making that claim.

## Test

Run `python -m pytest tests/test_counterfactual_random.py -q` for the
dependency-light random-stream tests. The complete simulator test suite
requires the packages listed in `requirements.txt`.
