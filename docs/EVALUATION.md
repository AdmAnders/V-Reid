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
