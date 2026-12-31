"""Explicit VRU evaluation profiles and GASNet-compatible metrics.

The gasnet1200 profile fixes the evaluated subset to test_list_1200.txt, uses
feature-based Gallery1 (not GASNet's original Query1 split), and computes the
unfiltered CMC/AP used by GASNet's active evaluation() function.
"""
import numpy as np


def default_profile(dataset_name, profile=None):
    """VRU uses the experimental Gallery1 profile by default; other datasets are unchanged."""
    return profile if profile is not None else ("gasnet1200" if dataset_name == "vru" else "standard")


def profile_config_name(dataset_name, config, profile):
    """Keep the historical VRU Query1 recipe as an explicit comparison option."""
    return config or ("vru_legacy" if dataset_name == "vru" and profile == "standard" else dataset_name)


def evaluation_label(size, profile):
    return "Evaluation" if profile == "gasnet1200" else ("test" if size == "default" else f"test-{size}")


def resolve_test_profile(dataset_name, requested_sizes, cfg, profile=None, overrides=None):
    """Resolve sizes before loading model weights; never silently substitute a subset."""
    cfg = dict(cfg)
    profile = default_profile(dataset_name, profile)
    if profile == "standard":
        sizes = [s if s == "default" else int(s) for s in (requested_sizes or cfg["test_sets"])]
        cfg.update(eval_profile="standard", metric_mode="standard")
        return cfg, sizes
    if profile != "gasnet1200":
        raise ValueError(f"Unknown evaluation profile: {profile}")
    if dataset_name != "vru":
        raise ValueError("gasnet1200 is a VRU-only evaluation profile")
    if requested_sizes is not None and [int(s) for s in requested_sizes] != [1200]:
        raise ValueError("gasnet1200 requires --sizes 1200 (or no --sizes); no other subset is evaluated")
    required = dict(eval_profile="gasnet1200", protocol="feature_gallery1",
                    metric_mode="gasnet", test_sets=[1200], eval_set=1200, trials=1)
    for key, expected in required.items():
        if key in (overrides or {}) and overrides[key] != expected:
            raise ValueError(f"gasnet1200 requires {key}={expected!r}; remove the conflicting override")
    cfg.update(required)
    return cfg, [1200]


def feature_gallery1(records, features):
    """Use the image nearest each ID's normalized feature center as its sole gallery.

    Ties are resolved by the first record index. All other records are queries.
    No query/gallery image or identity is removed by the metric.
    """
    pids = np.asarray([r["pid"] for r in records])
    f = np.asarray(features, dtype=np.float32)
    if f.ndim != 2 or len(f) != len(pids) or len(f) == 0:
        raise ValueError("Feature matrix must contain one row per record")
    if not np.isfinite(f).all():
        raise ValueError("Non-finite feature matrix")
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    ids, inv = np.unique(pids, return_inverse=True)
    centers = np.zeros((len(ids), f.shape[1]), dtype=np.float32)
    np.add.at(centers, inv, f)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    similarities = (f * centers[inv]).sum(axis=1)
    order = np.lexsort((np.arange(len(pids)), -similarities, inv))
    gallery = order[np.unique(inv[order], return_index=True)[1]]
    query = np.setdiff1d(np.arange(len(pids)), gallery)
    if len(query) == 0 or len(np.unique(pids[gallery])) != len(ids):
        raise ValueError("Feature-based Gallery1 requires queries and exactly one gallery per ID")
    return query.tolist(), gallery.tolist()


def gasnet_accumulate(distmat, q, g, st):
    """GASNet evaluation() CMC/AP (no camera, filename or same-ID mask).

    Source: https://github.com/GeoX-Lab/ReID/blob/main/GASNet/reid/evaluation_metrics/evaluate.py
    Ranking covers the full gallery. Queries without a relevant item are skipped
    and counted for auditing. The separate query/gallery construction guarantees
    no shared record indices in the profile.
    """
    d = np.asarray(distmat)
    if d.shape != (len(q["pid"]), len(g["pid"])):
        raise ValueError("Distance matrix and PID arrays do not agree")
    if not np.isfinite(d).all():
        raise ValueError("Non-finite distances")
    indices = np.argsort(d, axis=1)
    matches = (g["pid"][indices] == q["pid"][:, None]).astype(np.int32)
    num_rel = matches.sum(axis=1)
    valid = num_rel > 0
    st["invalid"] = st.get("invalid", 0) + int((~valid).sum())
    st["valid"] += int(valid.sum())
    if not valid.any():
        return
    matches = matches[valid]
    cumulative = matches.cumsum(axis=1)
    st["cmc"] += np.minimum(cumulative, 1).sum(axis=0)
    ranks = np.arange(1, len(g["pid"]) + 1, dtype=np.float64)
    st["ap"] += float((((cumulative / ranks) * matches).sum(axis=1) / num_rel[valid]).sum())
