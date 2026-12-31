# Training

`tools/train.py --dataset {veri776|vehicleid|vru|vehiclex} --data_dir DIR --out_dir OUT [--opts key=value ...]`

## Files written to `--out_dir`

| File | Content |
|---|---|
| `config.json` | full configuration, dataset and number of classes |
| `last_checkpoint.pth` | model, optimiser, scheduler, RNG state; written every epoch (atomic) |
| `model_final.pth` | weights after the last epoch - the model to report |
| `best_model.pth` | only with `val_ids > 0`: best validation mAP on held-out training identities |
| `train_log.jsonl` | per epoch: loss, CE, triplet, training accuracy (global branch), lr, minutes, peak GPU memory |
| `eval_log.jsonl` | monitoring evaluation every `eval_every` epochs (one random draw for VehicleID; deterministic feature-based Gallery1 for the VRU default, with subset and protocol metadata) |

## Useful overrides

| Goal | `--opts` |
|---|---|
| ResNet-50 rows of Tables 2, 3, 5, 6 | `backbone=resnet50.tv_in1k gfam_dim=1024` |
| Ablation "Baseline" | `use_gfam=false use_glpe=false` |
| Ablation "Baseline + OT-GFAM" | `use_glpe=false` |
| Ablation "Baseline + GLPE" | `use_gfam=false` |
| Stock 7 x 7 feature map (Table 7 setting) | `last_stride=2` |
| fp32 instead of bf16 | `amp=off` |
| Lower backbone learning rate | `backbone_lr_mult=0.1` |
| Validation-based model selection | `val_ids=200` |
| Shorter run | `epochs=60 warmup_epochs=5` |

## Memory and time

On one A100-40GB with the default recipe (bf16, batch 32, 224 px, last stride 1) a VeRi-776 epoch has about 1 180
iterations. If you run out of memory, use `amp=bf16` (default), `last_stride=2`, or a smaller `batch_size`
(a multiple of `num_instances`), noting that the batch size changes triplet mining.

## Train / test separation

Before the first iteration the script compares every evaluated test list with the training split and stops if an image or an identity is shared. Use the official split files. The VRU default on this branch evaluates only the official 1200-identity subset with feature-based Gallery1 and GASNet-style CMC/AP; the historical Query1 setting is available explicitly via `--eval-profile standard`. This changes evaluation, not training loss, model structure or optimisation.

