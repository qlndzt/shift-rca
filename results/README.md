# Results

`official_avg5_summary.csv` is the consolidated machine-readable result table.
It contains 175 experiment records across 12 protocols and 71 method
configurations. `metric_avg5` is always the arithmetic mean of exact-metric
Top@1 through Top@5.

`topology_branch_independent.csv` contains the independent seeds 45-49
comparison between the trace-free hierarchy and the candidate/service topology
branch on RE2-OB and RE2-TT.

The `source` column records the original raw artifact path. Those raw artifacts
remain outside this repository because the current experiment directory is
approximately 2.7 GB. Before publishing this project separately, archive those
artifacts in versioned object storage and replace local paths with stable IDs or
URLs.
