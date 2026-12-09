# experiment_results backup (nh-248/orange-rl-results)

Started 2026-12-09. Code: nh-248/orange-rl. Perception: nh-248/orange-perception.

## Kept
- Result summaries of every environment revision: eval curves / partial JSON, CSV, text reports, analysis scripts,
  figures, chain scripts and chain logs, RUNS.log (the run register). The results ledger in orange-rl cites these.
- Trained models (final / selected .zip + meta JSON) of every env-v6 revision (env6-*/), including 6-R88, whose
  full-knowledge selectors the current camera runs load (--policies-from 6-R88).

## Left out (on the lab PC only, by design)
| What | Why |
|---|---|
| Gazebo / MoveIt / job logs (gazebo_*.log, moveit_*.log, job.log) | debugging output, ~1.5 GB |
| ROS bag recordings (diag_r121/logs/*.mcap) | the R121 diagnosis is closed, ~1.1 GB |
| Replay buffers and training checkpoints (*_ckpt*, *.pkl) | only needed to resume a training run |
| Per-decision option logs (option_logs/, *.npz) | ~220 MB in ~17,500 files; optional separate archive |
| TensorBoard logs (tb_*/) | training curves; the summaries above carry the results |
| Pre-v6 models in the top-level folder (*.zip there) | env-v5 and older record; optional separate archive |
| Smoke-test models | pipeline checks only |
