
## 2026-12-09 (agri-ws-17, noted 14:20): train_c1_ll_d auto-restart, no action needed
- 02:01 GazeboLinkLost in train_c1_ll_d: the Gazebo spawn service was unreachable 3 times; "simulation not processing" at step 1437/5000. Infrastructure, not code.
- supervise.sh restarted Gazebo and MoveIt (attempt 1 of 6). The trainer resumed from its checkpoint at 1003/5000 (tree 147), so about 434 steps (~1.5 h) were redone.
- Earlier, on 2026-12-08 at ~16:25: a machine crash. train_c1_ll_b resumed at 4003/5000; agri-ws-54 relaunched the chain.
- For R149: note BOTH resumes (b from 4003, d from 1003). Both reload the checkpoint zip and replay buffer.
- 2026-12-11 15:17:01 [watchdog] chain_o1.sh ended: 2026-12-11 14:58:54 HOLD: merge_order_c1.sh stopped (agri-ws-17 / the user decides)
- 2026-12-11 15:19:57 [watchdog] chain_o1.sh ended: 2026-12-11 15:19:56 HOLD: paused by the user before the calibration run ("confer with the other session about the mathematics and logic of this"); relaunch only on the user's go (agri-ws-17 / the user decides)
- 2026-12-12 19:17:01 [watchdog] chain_o2.sh ended: 2026-12-12 19:04:18 HOLD: o1_cal_d: HEALTH LIMITS: FAIL: arms ['lam1.0', 'nearest'] != expected ['nearest'] (agri-ws-17 / the user decides)

## 2026-12-13 (agri-ws-17, 10:00): chain_o2 HOLD at 19:04 on 2026-12-12, a health-check setup slip, not a result problem
- o1_cal_d finished cleanly (exit 0; 0 settle failures, 0 fallbacks, 0 onsets, every contact stop reversed ok).
  cam_check.py held it because its expected-arm table had no entry for the new run name: it defaulted to {nearest},
  while the calibration run has nearest + lam1.0 by design.
- Fix (env6-R124/analysis/cam_check.py, limits unchanged): o1_cal_* / o1_calshort_* expect {nearest, lam1.0}; o1_val_*
  expects the learned-model arms (s<seed>@<step> required, + learned<seed> / final<seed>); runs named *_x are checked on
  trees 9400-9459. Old runs re-checked: c1_rules_d / c1_ll_d / c1_sel_d still PASS.
- About 15 h lost overnight (19:04 -> 10:00). chain_o2 relaunched at 10:0x; it skips finished runs.

## 2026-12-14 (agri-ws-17, 09:35): o1_train_d, two supervise auto-restarts (infrastructure, no action needed)
- 2026-12-13 19:52 GazeboLinkLost (spawn service unreachable 3 times, not available after 30 s) -> restart attempt 1; resumed at 500/5000.
- 2026-12-14 08:58 GazeboLinkLost (no reply within 15 s) -> restart attempt 2; resumed at 3250/5000.
- Each resume reloads the last checkpoint (every 250 decisions) + replay buffer; up to 250 decisions re-run each time. Note both in the Rule A ledger entry.
- R151 (calibration + Q10) was not written on 2026-12-13 as planned: the session's hourly check did not fire for ~23 h. Written 2026-12-14 morning; the chain was not blocked (one-time exception).
- 2026-12-14 22:17:01 [watchdog] chain_o2.sh ended: 2026-12-14 22:08:31 HOLD: o1_val_d failed (agri-ws-17 / the user decides)

## 2026-12-15 (agri-ws-17, 07:55): chain_o2 HOLD 22:08 -> 07:55, a setup bug in the chain's flags (no result affected)
- o1_val_d ran `--arms learned` only. The shared evaluator always calibrates a time budget from the rule arms; with none,
  max() of an empty sequence -> crash, 7 attempts, supervise gave up. The trained model and selection (s0@4000) are fine.
- Fix (539d033, run_order_contact_eval.py only; the shared evaluator unchanged): learned-only runs skip that calibration;
  the learned arms' safety cap = the training cap from the constants file (312 s). The cap had been the imported 6-R88 value
  (232 s); it NEVER bound in o1_sel_d (longest learned episode 183 s), so selection is unaffected.
- check_order_c1 ALL PASS (check 11 added), rebuilt, smoke smoke_valfix_d (the exact o1_val_d flags, --smoke) PASS.
- ~9.5 h lost overnight: the session's hourly check did not fire. New standard (user 2026-12-15): every distinct chain
  command is smoke-tested in the daytime before a long chain is launched.
- 2026-12-15 10:17:41 [push] user OK 2026-12-15 ("Now + again tomorrow"): orange-rl master 2e5c24b + order-v2 + order-v3; orange-rl-results main 5266d3f (≈ 50 MB; o1_val_d curves are a PARTIAL snapshot). Second push due 16 Dec after chain_o3 ends.
- 2026-12-15 15:47:04 [post_rule_a] wording table written (/home/eue/agri_ws/experiment_results/env6-R137/analysis/c1_order_rule_a_wording_d.txt); rule_a verdict line: '  VERDICT [direct] (seed 0): does NOT win (one training seed; MDE80 11.5)'; wording WIN_lam1.0 = False -> agree
- 2026-12-17 08:38:20 [agri-ws-17] chain_o3 HELD 2026-12-15 16:23 at smoke_vs_d: CODE BUG order_c1_env._fc_rows_compute (shortest executing + live forecast: the rule pose is computed after _fc_live restored the target -> orange_position None at reset). Not seen for ~45 h (the session cron did not fire). R153-R156 NOT run; the user is on leave (no run permission carries over). R152 logged (adfa917); the fix is described in HANDOVER §1. Nothing running; watch.conf empty.
- 2026-12-17 08:45:59 [agri-ws-17] order-v4 5aa181d (the shortest+live forecast fix) APPROVED by agri-ws-54 (diff, selector path unchanged, no other callers, check_order_c1 14/14 rerun by the reviewer). NOT merged: waits for the user's go (merge script + suite, then smoke_vs_d and smoke_ns_d).

## 2026-12-17 (agri-ws-54, ~09:20): order-v4 MERGED on the user's go (no run)
- User, in agri-ws-54's session: "Give the go to merge it, merge it now and make a log of this, we'll run when im back".
- Merged order-v4 (5aa181d: shortest's pose computed inside the live replay; both sites; _fc_exec_pose refuses shortest) into orange_rl master as **f86a192**. Nothing was running (watch.conf empty).
- colcon build OK; install == src. Offline suite: 82 checks + check_supervise.sh PASS. check_imitation.py fails ONLY with OMP/OPENBLAS/MKL_NUM_THREADS=1 (agreement 0.90 vs strict > 0.9, twice) and PASSES with the default threads (the chains' setting). It doesn't import order_c1_env: a borderline threshold, not the fix.
- HANDOVER §1 updated (e.g. "MERGED f86a192, do not re-merge"). NO RUN launched. On return: smoke_vs_d + smoke_ns_d, then R153-R156 (a failed smoke should skip only its own run).
- 2026-12-17 09:16:44 [push] user OK 2026-12-17 ("Push both now"): orange-rl master 3df3582 + order-v3 + order-v4; orange-rl-results main (this commit). GitHub now matches this PC.
- 2026-12-17 09:34:10 [push] user OK 2026-12-17 ("push", agri-ws-54's session): orange-rl master 840e579 (STATUS_2026-12-17 flags 13-15 marked fixed). All three repos level with GitHub before the leave.
