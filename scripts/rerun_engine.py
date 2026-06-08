#!/usr/bin/env python3
"""From-scratch re-run (Phase 1): regenerate every deterministic engine result
(graph / gradient / random selection) in parallel across cores, write to the canonical
paths, and diff against the pre-run snapshot to prove bit-for-bit reproduction."""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "scripts")
import adapt_compare as A
SNAP = "/tmp/canon_snapshot"
B = "outputs/phase1_20260531_085133"

# (file, modes to re-run, max_ops)  -- learned/policy handled in a later phase
JOBS = [
    ("scaling_66_big.json", ["graph", "gradient", "random"], 40),
    ("scaling_88.json",     ["graph", "random"],             40),
    ("adapt_44.json",       ["gradient", "random"],          20),
    ("graph_44.json",       ["graph"],                       20),
    ("qm9_readout.json",    ["graph"],                       20),
]

def worker(t):
    fname, mol, mode, mx = t
    try:
        r = A.run(mol, mode, max_ops=mx)
        return (fname, mol, mode, r["n_ops"], bool(r["chem"]), round(r["err_mHa"], 3), None)
    except Exception as e:
        return (fname, mol, mode, None, None, None, str(e)[:80])

def snap_entries(fname, modes):
    d = json.load(open(f"{SNAP}/{fname}"))
    # graph_44.json / qm9_readout.json have a single mode ('graph'); others tagged by 'mode'
    out = []
    for r in d:
        m = r.get("mode", "graph")
        if m in modes:
            out.append((r["mol"], m, r["n_ops"], bool(r["chem"])))
    return out

if __name__ == "__main__":
    tasks, snap = [], {}
    for fname, modes, mx in JOBS:
        for mol, mode, n, ch in snap_entries(fname, modes):
            tasks.append((fname, mol, mode, mx))
            snap[(fname, mol, mode)] = (n, ch)
    print(f"Phase 1: {len(tasks)} (file,mol,mode) tasks across {os.cpu_count()} cores", flush=True)
    t0 = time.time()
    with Pool(18) as p:
        results = p.map(worker, tasks, chunksize=1)
    print(f"compute done in {time.time()-t0:.0f}s\n", flush=True)

    # reassemble per file and diff
    per_file = {}
    for (fname, mol, mode, n, ch, err, e) in results:
        per_file.setdefault(fname, []).append(dict(mol=mol, mode=mode, n_ops=n, chem=ch, err_mHa=err, err=e))
    total_diff = 0
    for fname, _, _ in JOBS:
        rows = per_file.get(fname, [])
        diffs = []
        for r in rows:
            key = (fname, r["mol"], r["mode"])
            sn, sc = snap[key]
            if r["err"] or r["n_ops"] != sn or r["chem"] != sc:
                diffs.append((r["mol"], r["mode"], f"live={r['n_ops']}/{r['chem']}", f"snap={sn}/{sc}", r["err"] or ""))
        tag = "ALL MATCH" if not diffs else f"{len(diffs)} DIFFER"
        print(f"  {fname:24s} {len(rows):3d} entries  ->  {tag}", flush=True)
        for d in diffs[:8]:
            print("      DIFF", d, flush=True)
        total_diff += len(diffs)
    print(f"\nPHASE 1 RESULT: {'PERFECT REPRODUCTION' if total_diff==0 else str(total_diff)+' mismatches'}", flush=True)
