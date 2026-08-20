# Shift-RCA Status

Updated: 2026-08-18

## Current Task

The primary scenario is fault-aware `load_dependent_propagation`. It keeps the
root cause and exact target metric fixed while changing downstream
latency/socket/error symptoms according to load. Online evaluation uses 15
adaptation cases in batches of five and an independent 10-case shifted holdout.

```text
Avg@5 = (Top@1 + Top@2 + Top@3 + Top@4 + Top@5) / 5
```

## Current Recommendation

Use the hierarchical exact-metric ranker with candidate shortcut,
service-local context, and full pairwise fine-tuning with 60 original replay
cases. It currently gives the strongest combined result without requiring
trace edges. Keep the frozen pairwise selector plus MLP residual as the
conservative adaptation baseline.

GraphSAGE, manual propagation features, autoencoder ranking, and advanced
score fusion remain ablations because their gains were not stable across
datasets and seeds. Full results are in
[shift_method_comparison.md](shift_method_comparison.md).

The label-free topology branch is also an ablation. It adds directional degree,
latency-excess, call-rate-change, and propagation-severity features to the
candidate and service representations. Across RE2-OB and RE2-TT it improves
Avg@5 by `+0.034` after 5 shifted labels, but falls behind by `-0.030` after 15
labels. It is therefore an early-adaptation prior, not the current final model.
Because the synthetic shift does not regenerate traces, this run evaluates a
fixed observed-topology prior rather than adaptation to a changing graph.

## Scope

The repository retains only the active shift builders, ranking/adaptation
models, experiment runners represented in the official table, focused tests,
and optional RCAEval adapters. Paper bundles, duplicate legacy code, learned
service-ranker prototypes, agent-loop experiments, and superseded reports were
removed.

## Verification

The focused suite currently passes `50` tests. Editable installation, all 61
retained module imports, and the `shift-rca-shift` command were also verified.

## Next Work

1. Reproduce the selected configuration on additional datasets and seeds.
2. Replace synthetic assumptions with measured high/low-load and version-change data.
3. Obtain complete real service call graphs and test a gated or frozen topology
   branch before drawing stronger conclusions.
4. Add trace-level shifts before adapting trace-only baselines.
