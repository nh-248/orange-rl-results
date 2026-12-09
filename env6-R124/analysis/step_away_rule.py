"""The PRE-SET step-away rule for revision 6-R137 (agri-ws-e1's smoke rule, 2026-12-03, ROBUSTNESS_PLAN "STUCK-ARM FIX
AT GATE 1"), applied by chain_gate1_r137.sh to the first full camera runs of 6-R137 (g1_sel_b, g1_sel_d).
Usage: step_away_rule.py <curves.json> basket|direct. PASS (exit 0) if:
  1. the step away was TRIED on tree 9054 (a fruit / touch counter, not only step_away_other): proves MoveIt's
     contact list is read live (bodies parsed), since 9054's first look always maps a fruit against the arm;
  2. step_away_*_failed <= step_away_*_ok over the trees OTHER than 9054 (touch + detected; 0 <= 0 passes): 9054's
     step is EXPECTED to fail (upper arm at the singular HOME pose; agri-ws-e1 review 2026-12-03);
  3. direct only: no tree outside 9054 with >= 2 failed park moves (escape / final look / end stow).
Otherwise exit 1 -> the chain HOLDS for the user (no further fixes within the gate)."""
import json, sys
path, cyc = sys.argv[1], sys.argv[2]
C = json.load(open(path))['curves']['nearest']
H = lambda e, k: (e.get('health') or {}).get(k, 0)
t = {e['seed']: e for e in C}
sa = {k: v for k, v in (t[9054].get('health') or {}).items() if k.startswith('step_away')} if 9054 in t else {}
tried = any(k != 'step_away_other' and v > 0 for k, v in sa.items())
keys = ('step_away_touch_ok', 'step_away_touch_failed', 'step_away_detected_ok', 'step_away_detected_failed', 'step_away_other')
tot = {k: sum(H(e, k) for e in C) for k in keys}
rest = {k: sum(H(e, k) for e in C if e['seed'] != 9054) for k in keys}   # criterion 2: without 9054
ok_f = rest['step_away_touch_failed'] + rest['step_away_detected_failed'] <= rest['step_away_touch_ok'] + rest['step_away_detected_ok']
stuck = [e['seed'] for e in C if e['seed'] != 9054
         and H(e, 'escape_failed') + H(e, 'final_look_failed') + H(e, 'end_stow_failed') >= 2] if cyc == 'direct' else []
print(f"step-away rule [{cyc}]: tree 9054 {sa} (tried: {tried}); totals {tot}; without 9054 {rest}; failed <= ok (without 9054): {ok_f}; "
      f"stuck trees outside 9054: {stuck}")
good = tried and ok_f and not stuck
print("STEP-AWAY RULE: " + ("PASS" if good else "FAIL"))
sys.exit(0 if good else 1)
