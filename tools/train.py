"""Train OpV-ReID (ConvNeXt-L + OT-GFAM + GLPE) on VeRi-776, VehicleID, VRU or VehicleX.

python tools/train.py --dataset veri776 --data_dir /content/data/veri776 --out_dir /content/drive/MyDrive/OpV-ReID/outputs/veri776

The recipe is configs/<dataset>.yml (on top of configs/base.yml); override with --opts key=value.
Re-running the same command resumes from <out_dir>/last_checkpoint.pth.
Outputs: last_checkpoint.pth, model_final.pth, (best_model.pth with --opts val_ids=N), train_log.jsonl, eval_log.jsonl.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opvreid.config import get_config, parse_opts                                                    # noqa: E402
from opvreid.data import ImageDataset, RandomIdentitySampler, build_transforms, get_dataset  # noqa: E402
from opvreid.evaluation import (evaluate_test_set, extract_features, format_result,       # noqa: E402
                                overlap, split_query_gallery)
from opvreid.evaluation.profiles import (default_profile, evaluation_label, profile_config_name,
                                         resolve_test_profile)                                  # noqa: E402
from opvreid.evaluation.metrics import evaluate                                          # noqa: E402
from opvreid.losses import ReIDLoss                                                      # noqa: E402
from opvreid.models import build_model                                                   # noqa: E402

RUN_KEYS = ("backbone", "use_gfam", "use_glpe", "epochs", "batch_size", "num_instances", "lr", "amp", "val_ids")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(cfg, iters_per_epoch):
    warm = cfg["warmup_epochs"] * iters_per_epoch
    total = cfg["epochs"] * iters_per_epoch
    floor = cfg["min_lr"] / cfg["lr"]

    def f(it):
        if it < warm:
            return cfg["warmup_factor"] + (1 - cfg["warmup_factor"]) * it / max(warm, 1)
        if cfg["scheduler"] == "step":
            e = it // iters_per_epoch
            return 0.1 ** sum(e >= s for s in cfg["steps"])
        p = (it - warm) / max(total - warm, 1)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return f


def param_groups(model, cfg):
    groups = defaultdict(list)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = cfg["lr"] * (cfg["backbone_lr_mult"] if n.startswith("backbone.") else 1.0)
        wd = 0.0 if (p.ndim <= 1 or n.endswith(".bias")) else cfg["weight_decay"]   # no decay on norms / biases
        groups[(lr, wd)].append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def hold_out(records, n_ids, seed):
    ids = sorted({r["pid"] for r in records})
    if n_ids <= 0:
        return records, []
    val_ids = set(random.Random(seed).sample(ids, min(n_ids, len(ids) // 5)))
    return [r for r in records if r["pid"] not in val_ids], [r for r in records if r["pid"] in val_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru", "vehiclex"])
    ap.add_argument("--data_dir", required=True, help="extracted dataset (any nesting)")
    ap.add_argument("--test_data_dir", help="VeRi-776 folder for the VehicleX -> VeRi-776 evaluation")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--config", help="YAML file (default: configs/<dataset>.yml)")
    ap.add_argument("--eval-profile", choices=["standard", "gasnet1200"], default=None,
                    help="VRU defaults to feature-based Gallery1; standard selects legacy Query1")
    ap.add_argument("--opts", nargs="*", default=[], help="config overrides, e.g. --opts epochs=60 amp=off")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_iters", type=int, default=0, help=">0: truncate every epoch (pipeline test only)")
    a = ap.parse_args()

    profile = default_profile(a.dataset, a.eval_profile)
    try:
        cfg = get_config(profile_config_name(a.dataset, a.config, profile), a.opts)
        cfg, sizes = resolve_test_profile(a.dataset, None, cfg, profile, parse_opts(a.opts))
    except (ValueError, TypeError, KeyError) as exc:
        ap.error(str(exc))
    if profile == "gasnet1200":
        print(f"VRU | protocol: {cfg['protocol']} | evaluated identities: {sizes[0]} | metric: {cfg['metric_mode']}",
              flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {torch.__version__} | GPU {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'none'}", flush=True)

    # ---------------- data ----------------
    ds = get_dataset(a.dataset, a.data_dir)
    train_recs, val_recs = hold_out(ds.train(), cfg["val_ids"], a.seed)
    test_name = cfg.get("test_dataset", a.dataset)
    if profile == "gasnet1200" and test_name != "vru":
        ap.error("gasnet1200 requires VRU as the evaluation dataset")
    test_ds = ds if test_name == a.dataset else (
        get_dataset(test_name, a.test_data_dir) if a.test_data_dir else None)
    if test_name == a.dataset:                                   # train / test must be disjoint
        for s in cfg["test_sets"]:
            t = ds.test(s)
            t = t[0] + t[1] if isinstance(t, tuple) else t
            if profile == "gasnet1200" and len({r["pid"] for r in t}) != 1200:
                ap.error("VRU evaluation requires exactly 1200 vehicle identities")
            ov = overlap(train_recs, t)
            label = evaluation_label(s, profile) if profile == "gasnet1200" else f"test-{s}"
            print(f"train / {label} overlap: {ov['images']} images, {ov['ids']} identities", flush=True)
            if ov["images"] or ov["ids"]:
                sys.exit(f"the training split shares images or identities with {label}: use the official split lists")
    pids = sorted({r["pid"] for r in train_recs})
    pid2label = {p: i for i, p in enumerate(pids)}
    print(f"train: {len(train_recs)} images, {len(pids)} identities"
          + (f" | validation: {len(val_recs)} images, {len({r['pid'] for r in val_recs})} identities" if val_recs else ""),
          flush=True)
    train_tf, test_tf = build_transforms(cfg)
    sampler = RandomIdentitySampler([pid2label[r["pid"]] for r in train_recs], cfg["batch_size"], cfg["num_instances"])
    loader = DataLoader(ImageDataset(train_recs, train_tf, pid2label), batch_size=cfg["batch_size"], sampler=sampler,
                        num_workers=a.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.num_workers > 0)
    iters = len(loader) if not a.max_iters else min(len(loader), a.max_iters)
    if iters == 0:
        sys.exit("no training batch: batch_size is larger than the training set")

    # ---------------- model / optimisation ----------------
    model = build_model(cfg, len(pids)).to(dev)
    if cfg["channels_last"] and dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {cfg['backbone']} | OT-GFAM {cfg['use_gfam']} | GLPE {cfg['use_glpe']} | {n_par:.1f}M parameters", flush=True)
    opt_cls = torch.optim.Adam if cfg["optimizer"] == "adam" else torch.optim.AdamW
    optimizer = opt_cls(param_groups(model, cfg))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(cfg, iters))
    criterion = ReIDLoss(cfg)
    use_amp = cfg["amp"] == "bf16" and dev.type == "cuda"

    run = {k: cfg[k] for k in RUN_KEYS}
    last, final, best = (os.path.join(a.out_dir, n) for n in ("last_checkpoint.pth", "model_final.pth", "best_model.pth"))
    start_epoch, best_map = 0, -1.0
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        for k, v in run.items():
            if k in ck.get("run", {}) and ck["run"][k] != v:
                sys.exit(f"{last} was written with {k}={ck['run'][k]}, now {k}={v}: use a new --out_dir")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        start_epoch, best_map = ck["epoch"] + 1, ck.get("best_map", -1.0)
        print(f"resuming from epoch {start_epoch + 1}", flush=True)
    with open(os.path.join(a.out_dir, "config.json"), "w") as f:
        json.dump({**cfg, "dataset": a.dataset, "num_classes": len(pids)}, f, indent=2)

    def feats(recs):
        return extract_features(model, recs, test_tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"],
                                cfg["flip_test"])

    def selection_feats(recs):
        return extract_features(model, recs, test_tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"], False)

    # ---------------- training ----------------
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, sums, n = time.time(), defaultdict(float), 0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        pbar = tqdm(loader, total=iters, desc=f"Epoch {epoch + 1}/{cfg['epochs']}", mininterval=30)
        for it, (img, lbl, _) in enumerate(pbar):
            if it >= iters:
                break
            img, lbl = img.to(dev, non_blocking=True), lbl.to(dev, non_blocking=True)
            if cfg["channels_last"] and dev.type == "cuda":
                img = img.to(memory_format=torch.channels_last)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, embs = model(img)
            loss, parts = criterion(logits, embs, lbl)
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at epoch {epoch + 1}, iteration {it + 1}: "
                         f"ce {parts['ce'].item()} triplet {parts['tri'].item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            n += 1
            sums["loss"] += loss.item()
            sums["ce"] += parts["ce"].item()
            sums["triplet"] += parts["tri"].item()
            sums["acc"] += (logits[0].argmax(1) == lbl).float().mean().item()
            if it % 20 == 0:
                pbar.set_postfix({k: f"{v / n:.3f}" for k, v in sums.items()})
        rec = {"epoch": epoch + 1, **{k: v / n for k, v in sums.items()}, "lr": optimizer.param_groups[0]["lr"],
               "minutes": (time.time() - t0) / 60,
               "peak_gpu_GB": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0}
        print(f"[epoch {epoch + 1}] loss {rec['loss']:.4f} | CE {rec['ce']:.4f} | triplet {rec['triplet']:.4f} | "
              f"train acc {rec['acc']:.2%} | lr {rec['lr']:.2e} | {rec['minutes']:.1f} min", flush=True)
        with open(os.path.join(a.out_dir, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

        log = {"epoch": epoch + 1}
        if val_recs and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]):
            qi, gi = split_query_gallery(val_recs, "query1", seed=0)
            f = feats(val_recs)
            r = evaluate(f[qi], f[gi], [val_recs[i] for i in qi], [val_recs[i] for i in gi], None)
            log["validation"] = r["without_reranking"]
            print(f"[epoch {epoch + 1}] validation mAP {r['without_reranking']['mAP']:.2%} "
                  f"R1 {r['without_reranking']['rank1']:.2%}", flush=True)
            if r["without_reranking"]["mAP"] > best_map:
                best_map = r["without_reranking"]["mAP"]
                torch.save(model.state_dict(), best)
                print(f">> best_model.pth (validation mAP {best_map:.2%})", flush=True)
        if test_ds is not None and cfg["eval_every"] and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]):
            mon = {**cfg, "trials": 1}
            select_fn = selection_feats if profile == "gasnet1200" and cfg["flip_test"] else None
            res = evaluate_test_set(feats, test_ds, cfg["eval_set"], mon, log=lambda s: None,
                                    selection_feat_fn=select_fn)
            if profile == "gasnet1200":
                log["evaluation"] = {"dataset": test_name, "evaluated_subset": cfg["eval_set"],
                                     "protocol": cfg["protocol"], "metric_mode": cfg["metric_mode"],
                                     "eval_profile": profile, "rerank": cfg["rerank"],
                                     "flip_test": cfg["flip_test"], "results": res}
            else:
                log[f"test_{cfg['eval_set']}"] = res["mean"]
            label = evaluation_label(cfg["eval_set"], profile) if profile == "gasnet1200" else f"test-{cfg['eval_set']}"
            print(format_result(label, res), flush=True)
        if len(log) > 1:
            with open(os.path.join(a.out_dir, "eval_log.jsonl"), "a") as f:
                f.write(json.dumps(log) + "\n")

        if (epoch + 1) % cfg["checkpoint_every"] == 0 or epoch + 1 == cfg["epochs"]:
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "best_map": best_map, "run": run,
                        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                "torch": torch.get_rng_state()}}, last + ".tmp")
            os.replace(last + ".tmp", last)
    if start_epoch < cfg["epochs"] or not os.path.exists(final):
        torch.save(model.state_dict(), final)
    print(f"done. final model: {final}", flush=True)


if __name__ == "__main__":
    main()
