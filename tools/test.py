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
from opvreid.evaluation.profiles import resolve_test_profile                  # noqa: E402
from opvreid.models import load_weights                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--config", help="YAML file (default: configs/<dataset>.yml)")
    ap.add_argument("--sizes", nargs="*", help="test sets, e.g. 800 1600 2400 (default: all)")
    ap.add_argument("--eval-profile", choices=["standard", "gasnet1200"], default="standard",
                    help="gasnet1200: VRU test-1200, feature-based Gallery1, GASNet CMC/AP (not original Query1)")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args()

    cfg = get_config(a.config or a.dataset, a.opts)
    try:
        if a.eval_profile == "gasnet1200":
            opts = parse_opts(a.opts)
            for key, expected in (("test_sets", [1200]), ("protocol", "feature_gallery1"), ("trials", 1)):
                if key in opts and opts[key] != expected:
                    raise ValueError(f"gasnet1200 requires {key}={expected!r}; remove the conflicting --opts value")
        cfg, sizes = resolve_test_profile(a.dataset, a.sizes, cfg, a.eval_profile)
    except (ValueError, TypeError) as exc:
        ap.error(str(exc))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset(a.dataset, a.data_dir)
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
        name = "Evaluation" if a.eval_profile == "gasnet1200" else ("test" if s == "default" else f"test-{s}")
        heading = f"{a.dataset} {name}" if a.eval_profile == "standard" else name
        print(f"\n== {heading}", flush=True)
        select_fn = selection_feats if a.eval_profile == "gasnet1200" and cfg["flip_test"] else None
        res = evaluate_test_set(feats, ds, s, cfg, selection_feat_fn=select_fn)
        results[str(s)] = res
        print(format_result(name, res), flush=True)

    print("\n================ RESULTS ================")
    for s in sizes:
        name = "Evaluation" if a.eval_profile == "gasnet1200" else ("test" if s == "default" else f"test-{s}")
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
