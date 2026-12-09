"""contact_rescore.py v2 = DEFINITION FIX (agri-ws-e1, 2026-12-06, found while reading the code for the logging patch;
NOT a new rule). v1 (sha 80656a3a710b8737) counted the held fruit's firm FRUIT contacts on the carry TWICE: they are
already in percept.contact_log (cluster_full_tree_perception_env._after_pick -> _classify_contacts(held=True) ->
_backed(src="path"); Q20 detected: _classify_detected(held=True) -> _severity(src="path")), and v1 added
percept.carry_contacts (which counts those fruit events AND carry-wood events) on top.
Correct non-overlapping F = contact_log firm=True (approach + grasp envelope + carry into fruit) + carry_wood_contacts
(the held fruit hits unseen wood; in wood_contact_log where='carry', not in contact_log). W and B unchanged.
Everything else (weights, rule U >= 10 at mid weights, bootstrap) is v1, unchanged."""
src = open('contact_rescore.py').read()
old = "    F = sum(1 for x in cl if x['firm']) + p.get('carry_contacts', 0)\n"
new = "    F = sum(1 for x in cl if x['firm']) + p.get('carry_wood_contacts', 0)   # v2: carry-into-fruit already in cl\n"
assert src.count(old) == 1
exec(compile(src.replace(old, new), 'contact_rescore_v2', 'exec'))
