# Counterfactual DSU risk analysis

## Purpose

This extension adds seed-paired statistical analysis for comparing a DSU
treatment against a no-update baseline. The estimands are treatment-minus-
baseline differences in per-trial hard-deadline misses and plant-invariant
breaches. It deliberately reports the two outcomes separately; a weighted
composite score is not a substitute for an explicit safety outcome.

## Input contract

Each CSV has one row per trial, a unique `seed` column, and the requested
outcome columns. Baseline and treatment must contain exactly the same seed
set. The tool rejects duplicate or unmatched seeds instead of silently
dropping observations.

For a continuous/count outcome, it reports the mean and median paired
difference, a percentile bootstrap 95% interval for the mean difference, and
a two-sided Wilcoxon signed-rank p-value. The test is a rank-based test of
paired differences; it should not be described as a direct test of equality
of means.

For a binary outcome coded 0/1, it reports marginal Wilson intervals and the
exact two-sided McNemar test from discordant pairs. The marginal Wilson
intervals are not an interval for the paired risk difference; the bootstrap
interval is reported separately for that difference.

## Critical validity condition

Matching integer seeds alone does **not** establish common random numbers.
In the current simulator, each task consumes sequential random draws, and
strategy-dependent activation suppression can change how many draws are
consumed. This shifts subsequent jitter and execution-time draws. Therefore,
until the simulator is changed to generate activation-indexed variates (or
otherwise isolate each exogenous draw by task and activation), the paired
output is exploratory and must not be presented as a causal update-attributable
effect.

A valid implementation should pre-generate each task's jitter and execution
time for every activation using stable keys such as (trial seed, task id,
activation index, draw type). Treatment and baseline runs then reuse those
same exogenous values even if one run suppresses an activation.

## Reproduction

```bash
python analysis/counterfactual.py \
  --baseline results/no_update/trials.csv \
  --treatment results/versioned/trials.csv \
  --outcomes hard_deadline_misses control_value_violations \
  --output results/paired_analysis.json
```

For a binary breach indicator, pass its column name with
`--binary-outcomes`. The simulator's `control_value_violations` field is a
count; to analyse whether a trial experienced at least one breach, derive a
0/1 column explicitly before invoking the binary analysis.

## Scope

This module is a statistical-analysis extension. It does not itself implement
a no-update simulator mode, preemptive CPU scheduling, activation-indexed
random streams, or update-aware response-time analysis. Those are required
engineering changes before the proposed counterfactual experiment can be
claimed as a validated end-to-end benchmark.
