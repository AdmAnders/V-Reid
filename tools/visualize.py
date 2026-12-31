"""Qualitative figures of the paper.

ranking : top-5 retrievals for random queries, true matches green / false red (Fig. 9). The
          matching the active protocol: VRU feature-based Gallery1 uses no filename/camera filter.
gradcam : Grad-CAM on the OT-GFAM output for the global-branch identity logit (Fig. 6).
tsne    : t-SNE of the descriptors of random test identities (Fig. 7).

python tools/visualize.py ranking --dataset veri776 --data_dir ... --weights ... --output ranking.png
"""
import argparse
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                    # noqa: E402
import numpy as np                                                                 # noqa: E402
import torch                                                                       # noqa: E402
import torch.nn.functional as F                                                    # noqa: E402
from PIL import Image                                                              # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opvreid.config import get_config                                              # noqa: E402
from opvreid.data import build_transforms, get_dataset                             # noqa: E402
from opvreid.evaluation import extract_features, split_query_gallery
from opvreid.evaluation.profiles import feature_gallery1               # noqa: E402
from opvreid.models import load_weights                                            # noqa: E402


def query_gallery(ds, cfg, model, tf, dev, a):
    if ds.name == "veri776":
        return ds.test("default")
    recs = ds.test(cfg["test_sets"][0])
    if cfg["protocol"] == "feature_gallery1":
        if len({r["pid"] for r in recs}) != 1200:
            raise ValueError("VRU Gallery1 expects 1200 identities")
        f = extract_features(model, recs, tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"], flip=False)
        qi, gi = feature_gallery1(recs, f)
    else:
        qi, gi = split_query_gallery(recs, cfg["protocol"], seed=0)
    return [recs[i] for i in qi], [recs[i] for i in gi]


def ranking(model, ds, cfg, tf, dev, a):
    q, g = query_gallery(ds, cfg, model, tf, dev, a)
    rnd = random.Random(a.seed)
    qs = rnd.sample(q, min(a.num, len(q)))
    gf = extract_features(model, g, tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"])
    qf = extract_features(model, qs, tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"])
    fig, ax = plt.subplots(len(qs), 6, figsize=(12, 2.2 * len(qs)))
    ax = np.atleast_2d(ax)
    for i, r in enumerate(qs):
        d = (2 - 2 * qf[i:i + 1] @ gf.t())[0].numpy()
        order = np.argsort(d)
        keep = (order[:5] if cfg.get("metric_mode") == "gasnet" else
                [j for j in order if g[j]["name"] != r["name"] and not
                 (r["camid"] >= 0 and g[j]["pid"] == r["pid"] and g[j]["camid"] == r["camid"])][:5])
        ax[i, 0].imshow(Image.open(r["path"]).convert("RGB"))
        ax[i, 0].set_title(f"query {r['pid']}", color="blue", fontsize=8)
        for k, j in enumerate(keep):
            ok = g[j]["pid"] == r["pid"]
            ax[i, k + 1].imshow(Image.open(g[j]["path"]).convert("RGB"))
            ax[i, k + 1].set_title(f"{k + 1}: {g[j]['pid']}", color="green" if ok else "red", fontsize=8)
            for sp in ax[i, k + 1].spines.values():
                sp.set_edgecolor("green" if ok else "red")
                sp.set_linewidth(3)
        for x in ax[i]:
            x.set_xticks([])
            x.set_yticks([])
    return fig


def gradcam(model, ds, cfg, tf, dev, a):
    q, _ = query_gallery(ds, cfg, model, tf, dev, a)
    recs = random.Random(a.seed).sample(q, min(a.num, len(q)))
    acts = {}
    target = model.ot_gfam if cfg.get("use_gfam", True) else model.backbone
    h1 = target.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target.register_full_backward_hook(lambda m, gi, go: acts.__setitem__("g", go[0]))
    model.eval()
    model.glpe.train()                                  # GLPE returns the classifier logits in train mode
    fig, ax = plt.subplots(2, len(recs), figsize=(2.4 * len(recs), 5))
    ax = np.array(ax).reshape(2, -1)
    for i, r in enumerate(recs):
        pil = Image.open(r["path"]).convert("RGB")
        x = tf(pil).unsqueeze(0).to(dev).requires_grad_(True)
        logits, _ = model(x)
        model.zero_grad()
        logits[0][0, logits[0].argmax()].backward()     # global branch, predicted training identity
        w = acts["g"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        img = np.asarray(pil.resize(x.shape[-2:][::-1]))
        ax[0, i].imshow(img)
        ax[1, i].imshow(img)
        ax[1, i].imshow(cam, cmap="jet", alpha=0.45)
        for k in (0, 1):
            ax[k, i].axis("off")
    h1.remove()
    h2.remove()
    model.eval()
    return fig


def tsne(model, ds, cfg, tf, dev, a):
    from sklearn.manifold import TSNE
    q, g = query_gallery(ds, cfg, model, tf, dev, a)
    recs = q + g
    ids = sorted({r["pid"] for r in recs})
    keep = set(random.Random(a.seed).sample(ids, min(a.num, len(ids))))
    recs = [r for r in recs if r["pid"] in keep]
    f = extract_features(model, recs, tf, dev, cfg["eval_batch"], a.num_workers, cfg["amp"]).numpy()
    e = TSNE(2, perplexity=min(30, len(recs) - 1), init="pca", random_state=a.seed).fit_transform(f)
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("tab20")
    for i, p in enumerate(sorted(keep)):
        m = [j for j, r in enumerate(recs) if r["pid"] == p]
        ax.scatter(e[m, 0], e[m, 1], s=12, color=cmap(i % 20))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"t-SNE of {len(keep)} identities ({len(recs)} images)")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["ranking", "gradcam", "tsne"])
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "vru"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--num", type=int, default=None, help="queries (ranking, gradcam) or identities (tsne)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--opts", nargs="*", default=[])
    a = ap.parse_args()
    a.num = a.num or {"ranking": 8, "gradcam": 6, "tsne": 50}[a.kind]
    cfg = get_config(a.dataset, a.opts)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(a.weights, cfg).to(dev).eval()
    _, tf = build_transforms(cfg)
    fig = {"ranking": ranking, "gradcam": gradcam, "tsne": tsne}[a.kind](model, get_dataset(a.dataset, a.data_dir),
                                                                         cfg, tf, dev, a)
    out = a.output or f"{a.kind}_{a.dataset}.png"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    main()
