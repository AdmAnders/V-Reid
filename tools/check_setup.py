"""Check images, split lists and weights before a long run (a few seconds).

python tools/check_setup.py --dataset vehicleid --data_dir /content/data/vehicleid [--weights model.pth]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opvreid.config import get_config            # noqa: E402
from opvreid.data import get_dataset             # noqa: E402
from opvreid.evaluation import overlap
from opvreid.evaluation.profiles import default_profile, evaluation_label, profile_config_name, resolve_test_profile           # noqa: E402

OK, FAIL = "[ OK ]", "[FAIL]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru", "vehiclex"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--eval-profile", choices=["standard", "gasnet1200"], default=None)
    a = ap.parse_args()
    profile = default_profile(a.dataset, a.eval_profile)
    try:
        cfg, _ = resolve_test_profile(a.dataset, None, get_config(profile_config_name(a.dataset, None, profile)), profile)
    except ValueError as exc:
        ap.error(str(exc))
    errors = 0
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"{OK if gpu else FAIL} GPU: {gpu or 'none'}" + ("" if not gpu or "A100" in gpu else "  (the paper used an A100)"))
    errors += gpu is None
    try:
        ds = get_dataset(a.dataset, a.data_dir)
        print(f"{OK} dataset found: {getattr(ds, 'root', None) or getattr(ds, 'split_dir', '')}")
    except Exception as e:                                       # noqa: BLE001
        print(f"{FAIL} dataset: {e}")
        return 1

    def check(name, recs):
        nonlocal errors
        miss = sum(not os.path.isfile(r["path"]) for r in recs)
        ok = recs and not miss
        print(f"{OK if ok else FAIL} {name}: {len(recs)} images, {len({r['pid'] for r in recs})} identities"
              + (f", {miss} image files missing (e.g. {next(r['path'] for r in recs if not os.path.isfile(r['path']))})" if miss else ""))
        errors += not ok

    train = ds.train()
    check("train", train)
    for s in cfg["test_sets"] if a.dataset != "vehiclex" else []:
        label = evaluation_label(s, profile) if profile == "gasnet1200" else f"test-{s}"
        t = ds.test(s)
        if isinstance(t, tuple):
            check("query", t[0])
            check("gallery", t[1])
            t = t[0] + t[1]
        else:
            check(label, t)
        if profile == "gasnet1200" and len({r["pid"] for r in t}) != 1200:
            print(f"{FAIL} VRU evaluation requires exactly 1200 identities")
            errors += 1
        ov = overlap(train, t)
        bad = ov["images"] or ov["ids"]
        print(f"{FAIL if bad else OK} train / {label} disjoint: {ov['images']} shared images, {ov['ids']} shared identities")
        errors += bool(bad)
    if a.weights:
        if os.path.isfile(a.weights):
            print(f"{OK} weights: {a.weights} ({os.path.getsize(a.weights) / 2**20:.0f} MB)")
        else:
            print(f"{FAIL} weights not found: {a.weights}")
            errors += 1
    print("\nAll checks passed." if not errors else f"\n{errors} problem(s) - see README, 'Google Drive layout'.")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
