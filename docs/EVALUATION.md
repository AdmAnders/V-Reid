# Evaluation

`tools/test.py --dataset {veri776|vehicleid|vru} --data_dir DIR --weights FILE [--sizes ...] [--opts ...]`

* Descriptor: mean of the six L2-normalised GLPE embeddings (Eq. 21), re-normalised; Euclidean distance.
* For each query, the gallery image with the same file name and (VeRi-776) gallery images of the same vehicle from the
  same camera are ignored; queries without any remaining true match are not counted.
* mAP and CMC Rank-1/5/10, with and without k-reciprocal re-ranking (k1 = 20, k2 = 6, λ = 0.3).

| Dataset | Query / gallery |
|---|---|
| VeRi-776 | `image_query` (1 678) vs `image_test` (11 579) |
| VehicleID | for each vehicle one random image is the gallery, its other images are queries; 10 random draws, mean ± std. With one true match per query, mAP ≥ Rank-1 by construction. |
| VRU | for each vehicle with ≥ 2 images one random image is the query, the others are the gallery (protocol of the VRU release); 10 draws, mean ± std |

Cross-domain (Table 8): train on VehicleID or VehicleX and test on VeRi-776 with `--opts rerank=None`; the classifier
size of the weights does not matter.

Results are saved to `results_<dataset>_<weights>.json` with every draw.

## Explicit experimental VRU-1200 profile

```bash
python tools/test.py --dataset vru --data_dir /path/to/VRU --weights model_final.pth --eval-profile gasnet1200
```

This opt-in profile reads **only** `test_list_1200.txt` and verifies that it contains 1,200 vehicle identities. An omitted `--sizes` selects 1200; an explicit conflicting size (for example `--sizes 8000`) is rejected **before** loading the model. The ordinary test profiles remain available and unchanged.

* For each vehicle, its image nearest the normalized feature center is gallery; the remaining records are query (one deterministic draw). With flip testing, gallery selection uses the unflipped features.
* CMC and AP implement the active unfiltered [GASNet evaluation](https://github.com/GeoX-Lab/ReID/blob/main/GASNet/reid/evaluation_metrics/evaluate.py) using cosine distance. Same-ID positives, same-camera samples and filenames are **not** removed by the metric. Queries without positives are excluded from the mean and explicitly counted.
* This **is not the original GASNet Query1 protocol**: selecting one gallery per ID using test features is a separate experimental setting. Report it as feature-based Gallery1, not as standard random Gallery1 or Query1. RR and flip options remain separately configurable; use `--opts rerank=None flip_test=False` for plain cosine evaluation.
* Actual subset size, identity count, protocol, metric mode, valid/invalid queries and every draw are retained in the JSON. The profile has a separate output filename and does not replace standard results.
