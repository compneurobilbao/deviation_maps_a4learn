#!/usr/bin/env python3
"""Check a deviation-map run: finished / missing participants and reference counts.
Usage (login node): python3 check_run.py <config.json>"""
import json, os, sys

cfg_path = os.path.abspath(sys.argv[1])
cfg = json.load(open(cfg_path))
r = lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(os.path.dirname(cfg_path), p))
bids = [l.strip() for l in open(r(cfg["clinical_list"])) if l.strip()]
out = r(cfg["out_dir"])
done, missing, n_ref, skipped = [], [], {}, {}
for b in bids:
    p = os.path.join(out, b, f"{b}_summary.json")
    if not os.path.exists(p):
        missing.append(b)
        continue
    s = json.load(open(p))
    done.append(b)
    n_ref[s["n_reference_used"]] = n_ref.get(s["n_reference_used"], 0) + 1
    for k in s["reference_skipped"]:
        skipped[k["bid"]] = k["reason"]
print(f"done {len(done)}/{len(bids)} | reference participants used per task: {n_ref}")
if skipped:
    print("reference participants skipped in some task:", skipped)
if missing:
    print(f"missing {len(missing)} (see {out}/logs/*.err; resubmitting skips the finished ones):")
    print(" ".join(f"{bids.index(b) + 1}:{b}" for b in missing))
