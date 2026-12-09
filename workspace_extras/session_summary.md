# PhD Session Summary — UR5e Orange Harvesting RL Pipeline

## Context
First-paper deadline: **NILES2026, submission July 15, 2026**.
Plan: 1 week trials, 2 weeks writing only.
Decision: pursue the stronger, riskier path (cluster MDP + branch obstacles + γ-sweep), with an explicit fallback to the simpler single-orange obstacle-masking paper if the cluster work isn't stable ~5 days before the deadline.

---

## 1. Major conceptual pivot: bandit → MDP

**Critique received and accepted:** the original single-orange environment (even after fixing joint carry-over) was still a *contextual bandit*, not a true MDP — because every successful pick set `terminated=True`, so the Bellman backup never propagated value across picks. A supervised classifier could match a DQN trained this way. This undercuts the core justification for using RL (vs. a classifier) for pre-grasp pose selection.

**Fix (the single lever):** redesign so **success is non-terminal**. One episode = one *cluster* of N oranges. A successful pick removes that orange, leaves the arm wherever it ended, advances to the next nearest target, and the episode continues. Now the pose chosen for orange *i* causally determines reachability of orange *i+1* within the same episode — genuine sequential credit assignment.

**Planned validation:** a γ-sweep (γ = 0, 0.5, 0.9, 0.99, 1.0) — performance should rise with γ if the MDP structure is doing real work. γ=0 is the bandit/classifier-equivalent baseline; γ=1 is "indifferent to speed" (predicted, not a bug).

**Reward design decision:** kept **flat** (+10 per pick, no step-count decay), deliberately, so γ remains the sole independent variable in the sweep. A per-step penalty would confound the sweep by adding a γ-independent pressure toward speed.

---

## 2. Architecture corrections made during the session

- **"Dueling Double DQN" → corrected to plain Double DQN.** SB3's `net_arch=[128,128]` does NOT implement a Dueling architecture (separate V(s)/A(s,a) streams); that requires a custom network class never actually built. All prior/future references should say "Double DQN, 128×128 MLP."
- **Discussed but explicitly deferred (not built):** a candidate-conditioned/action-conditional DQN (shared MLP scores one candidate at a time instead of 13 independent output heads) — a known technique in the literature (cited examples found), not a novel contribution on its own; flagged as future work only, contingent on whether obstacle-driven results show it's actually needed.

---

## 3. Single-orange environment lineage (history, now superseded for the main result but kept as evidence)

- `OrangeApproachEnv`: 15-dim obs (orange xyz + 6 joints + 6 collision flags, originally all zeros), 13 actions (12 poses + skip), Double DQN.
- Trial 1 (1000 steps) / Trial 2 (5000 steps): converged to `ep_rew_mean≈9.9`, `ep_len_mean≈1.0`; policy collapsed almost entirely onto 2 of 13 actions (Lo-180°, Lo-270°).
- **Diagnosed root cause of the 2-action collapse:** every episode hard-reset to home, so joints were frozen at decision time for the entire run — only orange-xyz (3 of 15 dims) ever varied. Fixed later by removing the hard reset between episodes (continue-from-last-pose, 3-strike-then-reset-home logic) — confirmed via logs that joint values now genuinely vary across episodes.
- Random-policy baseline: 90% success vs masked-DQN's 100%, ep_len 1.24 vs 1.04 — masking's main measurable benefit in this obstacle-free, low-stakes setting was sample efficiency/training stability, not final policy quality (Ablation A: standard DQN matched masked DQN's final eval numbers at equal 1000-step budget, but had a visible mid-training stability dip masked DQN didn't show).
- Single-orange **obstacle** variant (`ObstacleOrangeApproachEnv`): one randomized-azimuth thin branch cylinder per episode; masking cleanly excluded the 3 blocked actions every time (validated 10/10 in sanity checks); final masked+obstacle eval: 96% success, 0/55 blocked-azimuth attempts — clean, citable evidence that masking does what it claims.
- **Base-spin problem diagnosed and fixed:** Cartesian-goal IK let MoveIt pick any of up to 8 IK solutions, including ones requiring ~180° base rotation. Fixed by switching to **seeded IK** (`/compute_ik` seeded from current joint state) and sending the result as a **joint-space goal** instead of a Cartesian pose — eliminates the spin, makes motion short/deterministic. Tightened orientation/position tolerances were tried, caused a near-infinite hang due to a missing timeout on the result future (fixed: added `timeout_sec=20.0` everywhere `spin_until_future_complete` is used on a result future); tolerances partially walked back afterward.
- **Side effect of seeded IK + `avoid_collisions=True`:** collisions now mostly surface as IK returning `None` (→ `-0.1` planning-failure reward) rather than the `-12`/`-10.0` collision branch — collision-rate statistics from here on are expected to be near-zero by construction; this is documented as a known limitation, not a bug.

---

## 4. Current environment: `ClusterOrangeApproachEnv`

**Design:**
- `n_oranges` (start: 4) spawned in a genuine spatial cluster (`cluster_radius`, default 0.18m) around a random in-workspace centre, with minimum 0.08m separation.
- Hard-reset-to-home **once per episode** (cluster start) only; arm carries over naturally between picks within the episode.
- **Nearest-by-distance target selection**, using live `tool0` position via **TF lookup** (not orange-to-orange proxy) — validated via direct PASS/FAIL checks in sanity scripts.
- Seeded-IK joint-space goals (as above).
- **`resolved` flag (distinct from `picked`)** — critical deadlock fix. Originally, give-up-after-4-strikes called `_advance_after_resolved()` → `_select_next_target()`, which only filtered on `picked`; since the arm hadn't moved, it kept re-selecting the *same* orange it had just given up on → infinite 60-step deadlock (confirmed in logs: `cluster remaining: 4/4` for all 60 steps, 3 episodes running). Fix: a separate `resolved` flag (set on pick OR skip OR 4-strike give-up) that `_select_next_target()` filters on instead of `picked`.
- **IK-aware action masking**, added on top of the original workspace-bounds-only mask:
  - `_compute_ik_feasibility_mask()`: sweeps all 12 candidates via seeded IK (shorter 0.3–0.6s timeout) for the current target, returns a 12-bool array.
  - **Caching strategy (final, correct version):** mask is cached and tagged with the joint configuration (`_mask_config`) it was computed from. `action_masks()` only re-triggers the expensive 12-call sweep if `self._joint_positions` has actually drifted from `_mask_config` (`np.allclose` check) — i.e., lazy recompute only when the arm has genuinely moved (after a pick), not every step and not on a fixed "once per target" schedule alone. This was a user-driven improvement over two cruder options (recompute-every-step vs. cache-only-at-target-selection) and is confirmed correct: failed attempts never move the arm, so the cache legitimately survives repeated retries on the same orange.
- **Timing instrumentation:** `_ik_mask_timings` (list of per-sweep durations) and `_episode_masking_overhead` (running per-episode total), exposed via `get_episode_masking_overhead()` — intended to let the paper report masking's deployment-time cost explicitly, alongside the argument that it's partially self-funding (avoids wasted full plan/execute attempts on unreachable poses).

**Bugs found and fixed today, in order:**
1. `_solve_ik_seeded` accidentally **truncated mid-method** during an edit (cut off right after building `ik.timeout`, fell straight into the next method's `def`) — caused universal silent `return None` (implicit), masquerading as "every IK call fails instantly with no logged response." Fixed by restoring the full method body (seed, pose, request dispatch, response handling, return).
2. Sanity-check script artifact (not an env bug): `sanity_cluster.py` originally hammered a single fixed action (10) every step regardless of which orange was targeted — explains "arm never moves" in that run; not representative once targets vary.
3. **Deadlock bug** (resolved-flag fix, above) — confirmed via logs showing 0 progress across 60 steps in 3 separate episodes before the fix; confirmed fixed afterward (target_idx now genuinely advances after every pick).
4. **Tester-induced under-picking** (most recent, diagnosed via external analysis, verified against logs): `sanity_cluster2.py`'s random action draw included `action=12` (skip) in the uniform pool over all legal actions. Because masking sometimes shrinks the feasible set, skip became relatively likely, and the tester skipped perfectly pickable oranges (confirmed: episode showed `picked=[False,True,False,False]` but `resolved=[True,True,True,True]` — 3 of 4 oranges abandoned via skip, never attempted). This is a **test-script artifact, not an environment bug** — identified fix (not yet applied): draw only from `masks[:12]` (pose actions), reserve skip strictly for when no pose is feasible.
5. Separately diagnosed (and now established as **not currently live**, due to the lazy-recompute fix above): mask staleness across a target's lifetime — analysis showed it self-cancels in the current flow because failures never move the arm, so the cache is only ever stale at exactly the moment a fresh target/mask gets selected anyway. Documented as a latent correctness concern to watch if the flow changes (e.g., branch obstacles that could change reachability without a pick happening).

**IK behaviour observed empirically (important for paper framing):**
- IK solver (KDL, seeded) is **not perfectly deterministic** — identical pose+seed can succeed once and fail (`error_code=-31`, NO_IK_SOLUTION) on a later call. This means a masked-legal action can still occasionally fail at real execution time. Framed as a measurable property to report ("mask reliability": masked-legal actions attempted vs. succeeded), not a code bug.
- Typical 12-candidate sweep timing observed: ~0.04–0.14s per sweep (once the truncation bug was fixed) — cheap per-sweep, but combined with `time.sleep(0.7)`-class waits in `_update_planning_scene()` and per-target frequency, flagged as a real, non-trivial cumulative cost across a full γ-sweep (thousands of episodes) — worth budgeting for before committing to the full-scale run.

---

## 5. Scoping decisions still pending / next steps (as of session end)

1. **Immediate next fix (not yet applied):** rewrite `sanity_cluster2.py` so the random action is drawn only from `masks[:12]`, with skip reserved for when no pose is feasible — needed to get a clean, honest read on actual pick rate before trusting any further diagnostics.
2. **Branch obstacles in the cluster env** — user chose option (b): add deliberate branch obstacles on top of orange-on-orange occlusion, specifically for a *separate* masked-vs-unmasked-in-cluster experiment (kept apart from the clean γ-sweep, which should stay obstacle-minimal to isolate γ as the sole variable).
3. **Conditional fallback explicitly agreed:** if the cluster+branches+γ-sweep program isn't cleanly working ~5 days before July 15, drop branches and ship the simpler, already-largely-validated single-orange obstacle-masking result (Section 3 above) as the NILES paper instead.
4. **Not yet built:** the actual γ-sweep training script; the masked-vs-unmasked-with-branches training script; any of the real (non-sanity-check) cluster training runs.
5. **Performance budgeting still open:** given the cumulative IK-sweep + scene-update sleep costs flagged above, total wall-clock budget for a multi-seed γ-sweep across thousands of episodes has not yet been estimated/confirmed feasible within the 1-week trial window.

---

## 6. Other standing items from earlier in the session (still valid, not yet revisited)

- Real-robot validation and full obstacle/branch geometry are explicitly **out of scope for NILES**, reserved for the final/full paper.
- DepthAttn's role is split: **orientation vector** (rough, feeds DQN observation) belongs conceptually to "Paper 1 final version" scope (not NILES); precise **cut-point segmentation** (YOLOv8s-seg, fine boundary, export-compliance precision) is Paper 2 only.
- Literature search already produced citable, recent (2023–2025), software-focused references for: discrete/candidate-conditioned DQN grasp selection, action masking in RL, citrus/fruit harvesting RL (including occlusion-aware work), suitable for the Related Work section — full citation details (volume/pages) still need to be pulled before final submission.
