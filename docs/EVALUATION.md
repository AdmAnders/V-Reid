# Evaluation

`tools/test.py --dataset {veri776|vehicleid|vru} --data_dir DIR --weights FILE [--sizes ...] [--eval-profile ...] [--opts ...]`

* Descriptor: mean of the six L2-normalised GLPE embeddings (Eq. 21), re-normalised.
* Standard evaluation excludes the same file name and (VeRi-776) same-camera positives; the VRU default below instead uses unfiltered GASNet CMC/AP.
* mAP and CMC Rank-1/5/10, optionally with k-reciprocal re-ranking (k1 = 20, k2 = 6, λ = 0.3).

| Dataset | Query / gallery |
|---|---|
| VeRi-776 | official query vs gallery |
| VehicleID | one random gallery per vehicle, remaining images as queries; 10 draws |
| VRU (experimental default) | feature-based Gallery1 on the official 1200-identity subset, deterministic |

## Experimental VRU default (training monitoring and standalone testing)

```bash
python tools/test.py --dataset vru --data_dir /path/to/VRU --weights model_final.pth
python tools/train.py --dataset vru --data_dir /path/to/VRU --out_dir outputs/vru
```

The VRU default is equivalently `--eval-profile gasnet1200`. The profile reads only `test_list_1200.txt`, verifies its 1200 vehicle identities and rejects conflicting requested sizes or evaluation overrides. Every vehicle contributes its most central image (nearest to the normalized mean of its L2-normalized features) to gallery; the other records are queries. With flip testing the selection uses unflipped features. The split is deterministic and query/gallery record indices are disjoint.

The unfiltered CMC/AP implementation follows the active [GASNet evaluation](https://github.com/GeoX-Lab/ReID/blob/main/GASNet/reid/evaluation_metrics/evaluate.py), using cosine distance. Same-ID positives, same-camera samples and filenames are not removed by that metric. Queries without positives are excluded and counted. This is **not** the original GASNet Query1 split or random Gallery1 protocol. Report it as feature-based Gallery1, not as standard GASNet Query1.

The console uses a concise “Evaluation” heading and reports the evaluated identity count at startup. Test JSON and training evaluation logs preserve the actual subset, protocol, metric mode, query/gallery sizes and valid/invalid query counts. The deterministic evaluation is not averaged across 10 draws. Use `--opts rerank=None flip_test=False` for plain cosine evaluation.

## Historical comparison

Use `--eval-profile standard` to explicitly select the historical VRU Query1 configuration; standalone testing can then select the 1200, 2400 or 8000 identity subsets with `--sizes`. The original Query1 protocol uses one randomly selected query per identity, all other images in its gallery, and 10 random draws for standalone testing. Other datasets retain their original defaults. Optional held-out validation in training is separate from test monitoring and retains its original validation protocol. Cross-domain VeRi-776 evaluation can use `--opts rerank=None`.
