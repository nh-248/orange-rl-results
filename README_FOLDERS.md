# What is where (2026-11-07; updated 2026-11-16)

- **`env6-R88/`** (from 2026-11-16) holds everything produced by the current pipeline at environment revision 6-R88 (ledger R88: 6-R61 + catch net, release rule, stepped net, gripper-validity fix). `MANIFEST.md` + `RUNS.log` inside it record when it started and every run since.
- **`env6-R85/`, `env6-R79/`** (2026-11-15 → 16): intermediate revisions, smokes and offline geometry only (ledger Part A1).
- **`env6-R61/`** holds the results of revision 6-R61 (2026-11-07 → 11-15: R59 + the fruit-to-fruit escape back-out, R61): ledger R61–R78. Previous revision; it differs from 6-R79 only by the catch net.
- **`env6-R59/`** holds the two pose-selector smoke runs of 2026-11-07 at revision 6-R59 (65 mm fruit, clusters, one-currency learners).
- **A later environment revision** gets its own `env<revision>/` folder, so definitions are never mixed.
- **Everything else in this folder is OLDER:** env-v1 … env-v5, the NILES paper, and the invalid first env-v6 run (`*_INVALID_minsep`). It is kept as the record and is not read by the current scripts.

Details: `~/agri_ws/src/orange_rl/docs/PIPELINE.md` and `docs/RESULTS_LEDGER.md` (R59, R60).
