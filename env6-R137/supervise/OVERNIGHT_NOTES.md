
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
