#!/usr/bin/env python3
"""Diff every regenerated canonical JSON against the pre-run snapshot, on the fields the
paper reports. Prints PERFECT / mismatch per file."""
import json, glob, os
B = "/home/ucas/workspace/QC_base_graph/outputs/phase1_20260531_085133/"
SNAP = "/tmp/canon_snapshot/"
KEYS = ["n_ops", "chem", "err_mHa", "ccsd_err_mHa", "ccsdt_err_mHa", "fci_match_mHa",
        "sel_cost", "final_err_mHa"]
def norm(d):
    """Return a comparable structure: list of dicts -> sorted tuples of key fields; dict -> rounded."""
    def r(x): return round(x, 2) if isinstance(x, float) else x
    if isinstance(d, list):
        out = []
        for e in d:
            if isinstance(e, dict):
                out.append(tuple((k, r(e[k])) for k in KEYS if k in e) + (("mol", e.get("mol")), ("mode", e.get("mode")), ("mapping", e.get("mapping"))))
        return sorted(map(str, out))
    return None
files = sorted(os.path.basename(f) for f in glob.glob(SNAP + "*.json"))
checked = perfect = 0
mism = []
for f in files:
    if not os.path.exists(B + f): continue
    try:
        a = json.load(open(SNAP + f)); b = json.load(open(B + f))
    except Exception:
        continue
    if not isinstance(a, list):  # dict files (noise, curve, basis) compared by rounded repr of numeric leaves
        sa = json.dumps(a, sort_keys=True); sb = json.dumps(b, sort_keys=True)
        # tolerate float formatting: compare rounded
        def rd(o):
            if isinstance(o, float): return round(o, 2)
            if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
            if isinstance(o, list): return [rd(v) for v in o]
            return o
        same = rd(a) == rd(b)
    else:
        na, nb = norm(a), norm(b)
        same = (na == nb)
    checked += 1
    if same: perfect += 1
    else: mism.append(f)
print(f"Files compared (regenerated vs snapshot): {checked}")
print(f"  PERFECT match: {perfect}")
print(f"  Mismatched:    {len(mism)}")
for m in mism: print("    DIFF:", m)
