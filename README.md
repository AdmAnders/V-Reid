# OpV-ReID: Adaptive Vehicle Re-Identification via Operational Attention and Multi-Part Embedding

[![Paper](https://img.shields.io/badge/CVIU-2026-blue)](https://doi.org/10.1016/j.cviu.2026.104743)
[![Train in Colab](https://img.shields.io/badge/Colab-Train-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AdmAnders/V-Reid/blob/gasnet1200-evaluation/notebooks/OpV-ReID_Train.ipynb)
[![Test in Colab](https://img.shields.io/badge/Colab-Test-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AdmAnders/V-Reid/blob/gasnet1200-evaluation/notebooks/OpV-ReID_Test.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)](https://github.com/huggingface/pytorch-image-models)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)

PyTorch implementation of

> **Adaptive vehicle re-identification via operational attention and multi-part embedding**<br>
> Hidayet Ergin, Ali Seydi Keçeli<br>
> *Computer Vision and Image Understanding*, vol. 267, 104743, 2026. DOI: [10.1016/j.cviu.2026.104743](https://doi.org/10.1016/j.cviu.2026.104743)

The model couples an **Operational Transformer with a Global Fusion Attention Module (OT-GFAM)**, whose query / key /
value projections are operational (Taylor-polynomial) neurons instead of linear layers, with a **Global–Local Multi-Part
Embedding (GLPE)** that learns global, two-stripe and three-stripe descriptors on top of a ConvNeXt-Large backbone.

```mermaid
flowchart LR
    I[Image 224x224] --> B[ConvNeXt-L<br/>last stride 1<br/>14x14x1536]
    B --> W[W-GFAM<br/>7x7 windows<br/>ONN Q/K/V + channel gate]
    W --> S[SW-GFAM<br/>shift 3<br/>ONN Q/K/V + channel gate]
    S --> G1[global stripe]
    S --> G2[2 stripes]
    S --> G3[3 stripes]
    G1 & G2 & G3 --> L[6 x  CE + 0.5 x triplet]
    G1 & G2 & G3 --> E[mean of 6 unit embeddings<br/>= retrieval descriptor]
```

## Contents

1. [Quick start (Google Colab)](#quick-start-google-colab)
2. [Data preparation](#data-preparation)
3. [Google Drive layout](#google-drive-layout)
4. [Training](#training)
5. [Testing](#testing)
6. [Results reported in the paper](#results-reported-in-the-paper)
7. [Implementation notes](#implementation-notes)
8. [Repository structure](#repository-structure)
9. [Citation](#citation) · [License](#license) · [Contact](#contact)

## Quick start (Google Colab)

| Notebook | What it does | Open |
|---|---|---|
| [`OpV-ReID_Train.ipynb`](notebooks/OpV-ReID_Train.ipynb) | Trains with the paper's recipe on VeRi-776, VehicleID, VRU or VehicleX; resumes automatically | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdmAnders/V-Reid/blob/gasnet1200-evaluation/notebooks/OpV-ReID_Train.ipynb) |
| [`OpV-ReID_Test.ipynb`](notebooks/OpV-ReID_Test.ipynb) | Evaluates weights (also cross-domain) and draws retrieval / Grad-CAM / t-SNE figures | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdmAnders/V-Reid/blob/gasnet1200-evaluation/notebooks/OpV-ReID_Test.ipynb) |

Both open with an **A100 / High-RAM** runtime preselected (Colab Pro / Pro+ or pay-as-you-go). Put the dataset archive
on Google Drive ([layout](#google-drive-layout)), set `DATASET` in the *Settings* cell and choose *Runtime → Run all*.

The same scripts run on any machine with an NVIDIA GPU:

```bash
pip install torch torchvision && pip install -r requirements.txt
python tools/train.py --dataset veri776 --data_dir /data/VeRi --out_dir outputs/veri776
python tools/test.py  --dataset veri776 --data_dir /data/VeRi --weights outputs/veri776/model_final.pth
```

## Data preparation

> This repository does **not** contain or redistribute vehicle images. Obtain the datasets from their owners and use
> them under their licences.

| Dataset | Source | Expected content (any nesting) |
|---|---|---|
| VeRi-776 | <https://vehiclereid.github.io/VeRi/> | `image_train/`, `image_query/`, `image_test/` |
| VehicleID | <https://www.pkuml.org/resources/pku-vehicleid.html> | `image/`, `train_test_split/train_list.txt`, `test_list_{800,1600,2400}.txt` |
| VRU | <https://github.com/GeoX-Lab/ReID> | `Pic/`, `train_test_split/train_list.txt`, `test_list_{1200,2400,8000}.txt` |
| VehicleX | <https://github.com/yorkeyao/VehicleX> | images named `0001_c001_33.jpg` (id, camera, number) |

Use the **official** split lists. `tools/check_setup.py` and `tools/train.py` verify that training and test identities
are disjoint and refuse to train otherwise.

## Google Drive layout

```text
MyDrive/OpV-ReID/
├── datasets/
│   ├── VeRi.zip
│   ├── VehicleID_V1.0.zip
│   ├── VRU.zip
│   └── VehicleX.zip
├── weights/            # optional: weights to test, e.g. opv_veri776.pth
├── outputs/<dataset>/  # written by the training notebook
└── results/            # written by the test notebook
```

Other archive names: change `ARCHIVES` in the *Settings* cell (an extracted folder on Drive also works, but is slow).

## Training

Recipe of the paper (Sec. 4.2), stored in [`configs/`](configs):

| | |
|---|---|
| Backbone | ConvNeXt-Large, ImageNet-22K (`convnext_large.fb_in22k`), last stride 1 |
| Input | 224 × 224, pad + random crop, flip, colour jitter, random erasing |
| OT-GFAM | W-GFAM + SW-GFAM, 7 × 7 windows, shift 3, ONN order 3, 12 heads, channel gate, MLP ratio 4 |
| GLPE | global + 2 stripes + 3 stripes, 6 classifiers, descriptor = mean of the 6 unit embeddings |
| Loss | Σ over the 6 branches of 1.0 × label-smoothing CE (ε = 0.1) + 0.5 × triplet (margin 0.3) |
| Optimiser | Adam, lr 3.5e-4, weight decay 5e-4, 10 warm-up epochs, then cosine decay |
| Schedule | 120 epochs, batch 32 = 8 identities × 4 images |
| Precision | bf16 autocast on A100 (operational neurons always in fp32); `--opts amp=off` for fp32 |

```bash
python tools/train.py --dataset vehicleid --data_dir /content/data/vehicleid --out_dir outputs/vehicleid
python tools/train.py --dataset vru       --data_dir /content/data/vru       --out_dir outputs/vru
python tools/train.py --dataset vehiclex  --data_dir /content/data/vehiclex  --out_dir outputs/vehiclex \
       --test_data_dir /content/data/veri776                # VehicleX -> VeRi-776 (Table 8)
```

- **Resuming:** re-running the same command continues from `last_checkpoint.pth`; a checkpoint written with other
  settings is refused.
- **Model selection:** the final model is the last epoch (`model_final.pth`). The test set is evaluated every 10 epochs
  for monitoring only (`eval_log.jsonl`). `--opts val_ids=200` holds out 200 training identities and additionally keeps
  `best_model.pth` by validation mAP.
- **Logs:** `train_log.jsonl` (loss, CE, triplet, training accuracy, lr, minutes, GPU memory per epoch).
- **Variants:** `--opts backbone=resnet50.tv_in1k gfam_dim=1024` (ResNet-50 rows), `use_gfam=false` / `use_glpe=false`
  (ablations, Tables 5–6), `last_stride=2` (stock 7 × 7 feature map, see notes), any other key of `configs/base.yml`.

## Testing

```bash
python tools/test.py --dataset vehicleid --data_dir /content/data/vehicleid --weights outputs/vehicleid/model_final.pth
python tools/test.py --dataset veri776 --data_dir /content/data/veri776 \
       --weights outputs/vehicleid/model_final.pth --opts rerank=None      # cross-domain VehicleID -> VeRi-776
```

| Dataset | Test sets | Protocol |
|---|---|---|
| VeRi-776 | query / test | official lists; same-camera images of the same vehicle are ignored |
| VehicleID | 800 / 1600 / 2400 | per vehicle one random gallery image, all others are queries; mean ± std over 10 draws |
| VRU (this experimental branch) | 1200 identities | per vehicle the image nearest the normalized feature center is the single gallery image; all remaining images are queries; one deterministic evaluation |

Metrics: mAP and Rank-1/5/10 on L2-normalised descriptors, with and without k-reciprocal
re-ranking (k1 = 20, k2 = 6, λ = 0.3). The VRU default uses cosine distance and GASNet-style unfiltered CMC/AP;
it is **feature-based Gallery1, not GASNet's original Query1 protocol**. Both training monitoring and standalone testing
use only the official 1200-identity list, with its identity count and protocol saved in the logs. For the historical VRU
Query1 configuration use the explicit `--eval-profile standard` option (and `--sizes 1200 2400 8000` if desired in testing).
To run plain cosine evaluation use `--opts rerank=None flip_test=False`. See [evaluation details](docs/EVALUATION.md).
Re-ranking is skipped above 45 000 query + gallery images for RAM.

Complexity (Table 7) is measured, not estimated: `python tools/profile_model.py --sizes 224 384 480`.
Figures: `python tools/visualize.py {ranking|gradcam|tsne} --dataset ... --weights ...`.

## Results reported in the paper

**Table 4 – VRU (%)**

| Model | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| GASNet (Lu et al., 2022) | 93.93 | 90.29 | 98.40 |
| DpA (Guo et al., 2024) | 95.29 | 92.30 | 98.96 |
| **Proposed method** | **97.62** | **94.30** | **99.12** |

> **Note on Table 1.** Table 1 of the published article lists VRU as mAP 94.30 / Rank-1 99.12 / Rank-5 97.62, i.e. the
> three values of Table 4 in a different order (Rank-5 cannot be lower than Rank-1). The values of **Table 4** are the
> correct ones; the abstract's "94.30% mAP on VRU" refers to Rank-1.

**VeRi-776 (Table 2) and VehicleID Large (Table 3), with re-ranking (%)**

| Backbone | VeRi-776 mAP | R1 | R5 | VehicleID-2400 mAP | R1 | R5 |
|---|---|---|---|---|---|---|
| ResNet-50 | 89.95 | 96.10 | 98.20 | 89.11 | 85.42 | 97.00 |
| ConvNeXt-L | 91.41 | 97.91 | 99.11 | 90.27 | 88.37 | 97.80 |

These are the numbers published in the article, not results of the experimental Gallery1 configuration. They have not yet been re-derived with this repository; results of
retraining with the code here will be added when available.

## Implementation notes

Where the article leaves a detail open or describes it in two ways, this code makes the following choice
(each can be changed in `configs/base.yml` or with `--opts`):

| Topic | Article | This code |
|---|---|---|
| Feature-map size | Sec. 3.2: h₂ = H/2 = 7, i.e. 14 × 14; Table 7 FLOPs (34.4 G baseline) match the stock 7 × 7 map | `last_stride: 1` (14 × 14, 2 × 2 windows, so the shifted window is effective); `last_stride: 2` gives the stock 7 × 7 map, where the shift has no effect |
| Residual in OT-GFAM | Eq. 3–4 without, Sec. 4.4 mentions a residual design | `gfam_residual: true` |
| Pooling | Eq. 1 / Alg. 1 GeM, Eqs. 18–20 GAP | `pooling: avg` (`gem` available) |
| Descriptor | Eq. 21 mean, text "concatenating" | `descriptor: mean` (`concat` available) |
| Triplet mining | Fig. 1 "batch-all", Alg. 1 unspecified | `triplet_mining: hard` (`all` available) |
| ONN order Q | not stated | `onn_order: 3`, higher-order weights initialised ×0.1 (Sec. 5) |
| Shifted windows | cyclic shift ±3 | cyclic shift ±3 with the standard shifted-window attention mask |
| LR after warm-up | not stated | cosine decay to 1e-6 (`scheduler: step` available) |

The parameter count of this implementation (`tools/profile_model.py`) is higher than the 234.3 M of Table 7, because the
operational Q/K/V projections and the MLP of each GFAM sub-block act on the full 1536 channels; FLOPs at
`last_stride: 1` are higher than Table 7 because the last stage runs at 14 × 14.

## Repository structure

```text
├── notebooks/            OpV-ReID_Train.ipynb, OpV-ReID_Test.ipynb (Colab, A100)
├── configs/              base.yml + veri776.yml, vehicleid.yml, vru.yml, vehiclex.yml
├── opvreid/
│   ├── models/           onn.py (operational neuron), gfam.py (W-/SW-GFAM), glpe.py, backbone.py, opv_reid.py
│   ├── losses/           label-smoothing CE, triplet (hard / all), Eq. 2
│   ├── data/             dataset readers, P x K sampler, augmentation
│   └── evaluation/       features, mAP / CMC, protocols, k-reciprocal re-ranking
├── tools/                train.py, test.py, check_setup.py, profile_model.py, visualize.py
├── docs/                 TRAINING.md, EVALUATION.md
├── requirements.txt, CITATION.cff, LICENSE
```

## Citation

```bibtex
@article{ergin2026opvreid,
  title   = {Adaptive vehicle re-identification via operational attention and multi-part embedding},
  author  = {Ergin, Hidayet and Ke{\c{c}}eli, Ali Seydi},
  journal = {Computer Vision and Image Understanding},
  volume  = {267},
  pages   = {104743},
  year    = {2026},
  doi     = {10.1016/j.cviu.2026.104743}
}
```

Please also cite VeRi-776, VehicleID, VRU and VehicleX when you use them.

## License

Code: MIT ([LICENSE](LICENSE)). Vehicle images are not included and remain under the licences of their datasets.

## Contact

Hidayet Ergin – <hidayetergin@hacettepe.edu.tr>

