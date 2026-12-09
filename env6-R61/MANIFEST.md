# Results of environment revision 6-R61

Started 2026-11-09 13:12:03 (first run, the direct pose-selector smoke) at code commit e5ac50f.

Corrected 2026-11-10: the folder was first created on 2026-11-07 17:44 by an offline check (check_eval_snapshots.py), which also wrote four RUNS.log lines that were not runs (2026-11-07 17:44, 2026-11-10 13:59). Those lines were removed; offline checks can no longer write here (paths.log_run).

Everything in this folder was produced by the pipeline at environment revision 6-R61 (orange_rl/env_revision.py; definition and history: docs/RESULTS_LEDGER.md). Results of earlier environments stay in the flat experiment_results/ folder and are never mixed with these. RUNS.log lists every run.
