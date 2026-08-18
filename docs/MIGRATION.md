# Standalone Package Boundary

`shift_rca/` is a standard `src`-layout Python project and can be moved to a
separate repository without copying RCAEval source code.

| Responsibility | Location |
|---|---|
| shift construction and case loading | `src/shift_rca/data` |
| metric, propagation, topology, trace features | `src/shift_rca/features` |
| ranking models | `src/shift_rca/models` |
| online adaptation | `src/shift_rca/adaptation` |
| experiment runners | `src/shift_rca/experiments` |
| metrics and cross-validation | `src/shift_rca/evaluation` |
| RCAEval-specific glue | `src/shift_rca/integrations` |

Only `integrations/` imports RCAEval. Run those modules with the benchmark
checkout on `PYTHONPATH`, for example:

```bash
PYTHONPATH=/path/to/RCAEval python -m shift_rca.integrations.rcaeval_baselines --help
```

Datasets and large raw outputs remain external. The compact official result is
stored in `results/official_avg5_summary.csv`; its `source` column records the
original artifact location.
