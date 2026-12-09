"""mAP / CMC with the standard re-ID rules.

For every query, gallery entries are ignored if they are the same image (same file name) or,
when cameras are known (VeRi-776), the same vehicle seen by the same camera. Queries without any
remaining true match are not counted (num_valid_q), as in the standard VeRi / Market evaluation.
"""
import numpy as np

from .reranking import re_ranking


def _accumulate(distmat, q, g, st):
    for i in range(distmat.shape[0]):
        order = np.argsort(distmat[i], kind="stable")
        junk = g["name"][order] == q["name"][i]
        if q["cam"][i] >= 0:
            junk |= (g["pid"][order] == q["pid"][i]) & (g["cam"][order] == q["cam"][i])
        matches = (g["pid"][order][~junk] == q["pid"][i]).astype(np.int32)
        if not matches.any():
            continue
        st["valid"] += 1
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        st["cmc"][:len(cmc)] += cmc
        pos = np.flatnonzero(matches)
        st["ap"] += float(np.mean((np.arange(len(pos)) + 1) / (pos + 1)))


def _arrays(recs):
    return {"pid": np.array([r["pid"] for r in recs]), "cam": np.array([r["camid"] for r in recs]),
            "name": np.array([r["name"] for r in recs])}


def _summary(st):
    n = max(st["valid"], 1)
    c = st["cmc"] / n
    r = lambda k: float(c[min(k, len(c)) - 1])
    return {"mAP": st["ap"] / n, "rank1": r(1), "rank5": r(5), "rank10": r(10), "valid_queries": st["valid"]}


def evaluate(q_f, g_f, q_recs, g_recs, rerank=(20, 6, 0.3), max_rerank=45000, chunk=2000):
    q, g = _arrays(q_recs), _arrays(g_recs)
    st = {"ap": 0.0, "cmc": np.zeros(len(g_recs)), "valid": 0}
    for s in range(0, len(q_recs), chunk):
        d = (2 - 2 * q_f[s:s + chunk] @ g_f.t()).numpy()
        _accumulate(d, {k: v[s:s + chunk] for k, v in q.items()}, g, st)
    out = {"without_reranking": _summary(st), "with_reranking": None}
    if rerank and len(q_recs) + len(g_recs) <= max_rerank:
        k1, k2, lam = rerank
        rr = re_ranking((2 - 2 * q_f @ g_f.t()).numpy(), (2 - 2 * q_f @ q_f.t()).numpy(),
                        (2 - 2 * g_f @ g_f.t()).numpy(), int(k1), int(k2), float(lam))
        st = {"ap": 0.0, "cmc": np.zeros(len(g_recs)), "valid": 0}
        _accumulate(rr, q, g, st)
        out["with_reranking"] = _summary(st)
    elif rerank:
        print(f"   re-ranking skipped: {len(q_recs) + len(g_recs)} images > max_rerank {max_rerank} (RAM)",
              flush=True)
    return out
