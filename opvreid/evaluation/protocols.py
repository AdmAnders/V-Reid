"""Query / gallery construction of each benchmark.

veri776   : official image_query vs image_test, same-camera matches of the same vehicle ignored.
vehicleid : standard VehicleID protocol - for each vehicle one random image forms the gallery,
            all its other images are queries; repeated over `trials` random draws (mean, std).
            With a single true match per query, mAP >= Rank-1 by construction.
vru       : protocol of the VRU / GASNet release - for each vehicle with >= 2 images one random
            image is the query, the remaining images form the gallery; repeated over `trials`.
"""
import random
from collections import defaultdict

import numpy as np


from .metrics import evaluate


def split_query_gallery(records, protocol, seed):
    rng = random.Random(seed)
    by_id = defaultdict(list)
    for i, r in enumerate(records):
        by_id[r["pid"]].append(i)
    q, g = [], []
    for pid in sorted(by_id):
        idx = by_id[pid]
        if protocol == "gallery1":                          # VehicleID
            j = rng.choice(idx)
            g.append(j)
            q += [k for k in idx if k != j]
        elif protocol == "query1":                          # VRU
            if len(idx) < 2:
                continue
            j = rng.choice(idx)
            q.append(j)
            g += [k for k in idx if k != j]
        else:
            raise ValueError(protocol)
    return q, g


def evaluate_test_set(feat_fn, dataset, size, cfg, log=print):
    """feat_fn(records) -> L2-normalised features. Returns {"trials": [...], "mean": {...}, "std": {...}}."""
    rerank = tuple(cfg["rerank"]) if cfg.get("rerank") else None
    if dataset.name in ("veri776",):
        q, g = dataset.test(size)
        feats = feat_fn(q + g)
        res = evaluate(feats[:len(q)], feats[len(q):], q, g, rerank, cfg["max_rerank"])
        res["query_images"], res["gallery_images"] = len(q), len(g)
        return {"trials": [res], "mean": res, "std": None}
    records = dataset.test(size)
    feats = feat_fn(records)
    trials = []
    for t in range(cfg["trials"]):
        qi, gi = split_query_gallery(records, cfg["protocol"], seed=t)
        r = evaluate(feats[qi], feats[gi], [records[i] for i in qi], [records[i] for i in gi],
                     rerank, cfg["max_rerank"])
        r["query_images"], r["gallery_images"] = len(qi), len(gi)
        trials.append(r)
        log(f"   trial {t + 1}/{cfg['trials']}: " + short(r))
    return {"trials": trials, "mean": _agg(trials, np.mean), "std": _agg(trials, np.std)}


def _agg(trials, fn):
    out = {}
    for mode in ("without_reranking", "with_reranking"):
        if trials[0][mode] is None:
            out[mode] = None
            continue
        out[mode] = {m: float(fn([t[mode][m] for t in trials])) for m in ("mAP", "rank1", "rank5", "rank10")}
    return out


def short(r):
    s = []
    for mode, tag in (("with_reranking", "RR"), ("without_reranking", "noRR")):
        if r.get(mode):
            x = r[mode]
            s.append(f"{tag} mAP {x['mAP']:.2%} R1 {x['rank1']:.2%} R5 {x['rank5']:.2%}")
    return " | ".join(s)


def format_result(name, res):
    lines = []
    for mode in ("with_reranking", "without_reranking"):
        m = res["mean"].get(mode)
        if not m:
            continue
        sd = res["std"][mode] if res.get("std") else None
        pm = (lambda k: f" ± {sd[k]:.2%}") if sd else (lambda k: "")
        lines.append(f"{name:>14} | {mode:>18}: mAP {m['mAP']:.2%}{pm('mAP')} | R1 {m['rank1']:.2%}{pm('rank1')}"
                     f" | R5 {m['rank5']:.2%} | R10 {m['rank10']:.2%}")
    return "\n".join(lines)


def overlap(train_recs, test_recs):
    """Images / identities shared by a training and a test split (must both be 0)."""
    tn = {r["name"] for r in train_recs}
    tp = {r["pid"] for r in train_recs}
    return {"images": len(tn & {r["name"] for r in test_recs}), "ids": len(tp & {r["pid"] for r in test_recs})}


