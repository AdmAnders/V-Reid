"""Evaluate OpV-ReID weights.

python tools/test.py --dataset vehicleid --data_dir /content/data/vehicleid --weights model_final.pth --out_dir results

Cross-domain (paper Table 8): weights trained on VehicleID / VehicleX, tested on VeRi-776:
python tools/test.py --dataset veri776 --data_dir /content/data/veri776 --weights vehicleid/model_final.pth --opts rerank=None
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opvreid.config import get_config, parse_opts                                # noqa: E402
from opvreid.data import build_transforms, get_dataset                           # noqa: E402
from opvreid.evaluation import evaluate_test_set, extract_features, format_result  # noqa: E402
from opvreid.evaluation.profiles import (default_profile, evaluation_label, profile_config_name,
                                         resolve_test_profile)                  # noqa: E402
from opvreid.models import load_weights                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--config", help="YAML file (default: configs/<dataset>.yml)")
    ap.add_argument("--sizes", nargs="*", help="explicit test sets (VRU default profile accepts only 1200)")
    ap.add_argument("--eval-profile", choices=["standard", "gasnet1200"], default=None,
                    help="VRU defaults to gasnet1200 (feature-based Gallery1, GASNet CMC/AP); standard selects legacy Query1")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args()

    a.eval_profile = default_profile(a.dataset, a.eval_profile)
    try:
        cfg = get_config(profile_config_name(a.dataset, a.config, a.eval_profile), a.opts)
        cfg, sizes = resolve_test_profile(a.dataset, a.sizes, cfg, a.eval_profile, parse_opts(a.opts))
    except (ValueError, TypeError, KeyError) as exc:
        ap.error(str(exc))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset(a.dataset, a.data_dir)
    print(f"Loading weights: {a.weights}", flush=True)
    model = load_weights(a.weights, cfg).to(dev).eval()
    if cfg["channels_last"] and dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    _, test_tf = build_transforms(cfg)
    if a.eval_profile == "standard":
        print(f"weights: {a.weights} | dataset: {a.dataset} | protocol: {cfg['protocol']} | test sets: {sizes}", flush=True)
    else:
        print(f"weights: {a.weights} | dataset: {a.dataset} | protocol: {cfg['protocol']} | profile: {a.eval_profile}", flush=True)
        print(f"Actual evaluated subsets: {sizes}", flush=True)

    def feats(recs):
        return extract_features(model, recs, test_tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"],
                                cfg["flip_test"])

    def selection_feats(recs):
        return extract_features(model, recs, test_tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"], False)

    results = {}
    for s in sizes:
        name = evaluation_label(s, a.eval_profile)
        heading = f"{a.dataset} {name}" if a.eval_profile == "standard" else name
        print(f"\n== {heading}", flush=True)
        select_fn = selection_feats if a.eval_profile == "gasnet1200" and cfg["flip_test"] else None
        res = evaluate_test_set(feats, ds, s, cfg,
                                log=(lambda msg: None) if a.eval_profile == "gasnet1200" else print,
                                selection_feat_fn=select_fn)
        results[str(s)] = res
        if a.eval_profile != "gasnet1200":
            print(format_result(name, res), flush=True)

    print("\n================ RESULTS ================")
    for s in sizes:
        name = evaluation_label(s, a.eval_profile)
        print(format_result(name, results[str(s)]))
    os.makedirs(a.out_dir, exist_ok=True)
    suffix = "" if a.eval_profile == "standard" else f"_{a.eval_profile}"
    out = os.path.join(a.out_dir, f"results_{a.dataset}_{os.path.splitext(os.path.basename(a.weights))[0]}{suffix}.json")
    with open(out, "w") as f:
        json.dump({"weights": a.weights, "dataset": a.dataset, "protocol": cfg["protocol"],
                   "eval_profile": a.eval_profile, "requested_sizes": a.sizes,
                   "evaluated_sizes": sizes, "metric_mode": cfg.get("metric_mode", "standard"),
                   "trials": cfg["trials"], "rerank": cfg["rerank"], "flip_test": cfg["flip_test"],
                   "results": results}, f, indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()
