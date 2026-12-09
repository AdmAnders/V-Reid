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
from opvreid.config import get_config                                            # noqa: E402
from opvreid.data import build_transforms, get_dataset                           # noqa: E402
from opvreid.evaluation import evaluate_test_set, extract_features, format_result  # noqa: E402
from opvreid.models import load_weights                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--config", help="YAML file (default: configs/<dataset>.yml)")
    ap.add_argument("--sizes", nargs="*", help="test sets, e.g. 800 1600 2400 (default: all)")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args()

    cfg = get_config(a.config or a.dataset, a.opts)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset(a.dataset, a.data_dir)
    model = load_weights(a.weights, cfg).to(dev).eval()
    if cfg["channels_last"] and dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    _, test_tf = build_transforms(cfg)
    sizes = [s if s == "default" else int(s) for s in (a.sizes or cfg["test_sets"])]
    print(f"weights: {a.weights} | dataset: {a.dataset} | protocol: {cfg['protocol']} | test sets: {sizes}", flush=True)

    def feats(recs):
        return extract_features(model, recs, test_tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"],
                                cfg["flip_test"])

    results = {}
    for s in sizes:
        name = "test" if s == "default" else f"test-{s}"
        print(f"\n== {a.dataset} {name}", flush=True)
        res = evaluate_test_set(feats, ds, s, cfg)
        results[str(s)] = res
        print(format_result(name, res), flush=True)

    print("\n================ RESULTS ================")
    for s in sizes:
        print(format_result("test" if s == "default" else f"test-{s}", results[str(s)]))
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"results_{a.dataset}_{os.path.splitext(os.path.basename(a.weights))[0]}.json")
    with open(out, "w") as f:
        json.dump({"weights": a.weights, "dataset": a.dataset, "protocol": cfg["protocol"],
                   "trials": cfg["trials"], "rerank": cfg["rerank"], "results": results}, f, indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()
