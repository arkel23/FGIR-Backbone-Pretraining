# Equivalence with the code that produced the paper

This repository is derived from arkel23/Hierarchical at commit e2145d6, the code that ran the paper's serials. Two
checks compare the two code bases on one RTX 3090 with the `fgir_timm912` environment (torch 2.5.1+cu121, timm
0.9.12). "Old" is a `git archive` of e2145d6; "new" is this repository.

## A. Model construction: bit-identical

For each of the 21 backbones and each class count of the main grid (100, 196 and 200 classes), a separate process
per repository parsed the arguments as `tools/train.py` does (`--image_size 448 --resize_size 550`, the dataset's
config), set `torch.manual_seed(0)` and called `build_model` with the pretrained weights. It compared:

- the state dict: same keys in the same order, same shapes and dtypes, and the same SHA-256 of every tensor;
- the logits of the model in eval mode, fp32 on the CPU, for a fixed 2 x 3 x 448 x 448 input (`torch.equal`);
- with `--freeze_backbone`, the names and number of trainable parameters.

All 63 settings matched exactly. The build logs (pretrained-weight missing and unexpected keys included) are
identical except for one message the old argument parser printed ("Needs at least one crop ...").

| Backbones | Tensors | Parameters (100 / 196 / 200 classes) | Trainable when frozen | Trainable modules |
|---|---|---|---|---|
| 11 ResNet-50 | 327 | 24,798,732 / 24,856,428 / 24,858,832 | 1,290,700 / 1,348,396 / 1,350,800 | `pre_classifier`, `head1` |
| ViT-B/16 (orig_in21k, MAE, MoCo v3, DINO), DeiT | 159 | 86,772,940 / 86,830,636 / 86,833,040 | 522,700 / 580,396 / 582,800 | `pre_classifier`, `head1` |
| ViT-B/16 MIIL | 147 | 86,745,292 / 86,802,988 / 86,805,392 | same as above | `pre_classifier`, `head1` |
| DeiT III (in1k, in22k_ft_in1k) | 183 | 86,790,604 / 86,848,300 / 86,850,704 | same as above | `pre_classifier`, `head1` |
| CLIP (LAION-2B) | 160 | 86,773,708 / 86,831,404 / 86,833,808 | same as above | `pre_classifier`, `head1` |
| SigLIP 2 | 171 | 93,858,508 / 93,916,204 / 93,918,608 | same as above | `pre_classifier`, `head1` (`attn_pool` frozen) |

## B. Training: bit-identical where the GPU kernels are deterministic

Each run used seed 0, `--epochs 1 --log_freq 1 --cpu_workers 4 --resize_size 550 --image_size 448`, wandb in
offline mode, and the paper's other defaults (batch 8, fp16 AMP, clipping at norm 1, cosine schedule with 500 warmup
steps). A wrapper recorded every `wandb.log` call at full float precision and the run kept its last checkpoint.

| Case | Model | Regime | Data | Optimizer |
|---|---|---|---|---|
| 1 | `hiresnet50.tv_in1k` | fine-tuned | Cotton (240 train, 240 test) | SGD 0.03 |
| 2 | `hivit_base_patch16_siglip_224.v2_webli` | frozen | SoyLocal (600 train, 600 test) | AdamW 1e-3, wd 0.05 |
| 3 | `hideit3_base_patch16_224.fb_in1k` | fine-tuned, `--dataset_in_memory` | CUB, 1 image per class (200 train, 5,794 test) | AdamW 5e-5, wd 0.05 |

**Deterministic pass** (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True, warn_only=True)`,
`cudnn.benchmark` held at False):

| Case | Logged steps | Per-step loss and LR | Final val_acc_level1 / val_loss | Last checkpoint |
|---|---|---|---|---|
| 1 | 30 | identical | 1.6667 / 4.4026, identical | 327 tensors, bitwise equal |
| 2 | 75 | identical | 1.3333 / 5.2604, identical | 171 tensors, bitwise equal |
| 3 | 25 | 11 of 26 rows differ (largest loss gap 0.001) | 0.4142 / 5.3415, identical | max weight gap 1.2e-4 |
| 3, `--try_fused_attn` | 25 | identical, old vs new and old vs old | 0.4142 / 5.3415, identical | 183 tensors, bitwise equal |

Case 3 differs because the backward pass of PyTorch's fused (flash) attention has no deterministic kernel; torch
warns "Flash Attention defaults to a non-deterministic algorithm" in both repositories. Passing `--try_fused_attn`
turns fused attention off (the flag is `store_false`) in both, and then two old runs and the new run agree bit for
bit. Case 2 trains only the head, so no gradient reaches the attention and it is deterministic as run.

**Default pass** (the settings of the paper's runs: cudnn.benchmark on, fused attention on), old run twice for the
noise floor:

| Case | Old vs old | Old vs new |
|---|---|---|
| 1 | bitwise equal (losses, accuracy, weights) | bitwise equal |
| 2 | bitwise equal | bitwise equal |
| 3 | largest loss gap 0.0015, weight gap 1.2e-4, val_acc 0.4142 both | largest loss gap 0.0010, weight gap 1.5e-4, val_acc 0.4142 both |

Old and new differ by no more than two old runs differ from each other.

**Printed output.** The printed transforms, the total and trainable parameter counts (24.7867 M / 24.7867 M,
93.9186 M / 0.5828 M, 86.8507 M / 86.8507 M) and the FLOPs (16.3943, 79.3281 and 78.5245 G; 78.5317 G with fused
attention off) are the same in both. The only printed differences are the run times and the dataset summary,
which now prints `K=<classes>` instead of `K1` to `K7`.

## What differs between the two code bases

- The training CSVs are read through `class_id`; the old code read `class_id_species` when that column existed.
  No CSV of the study has it.
- `train_acc_level1`, `val_acc_level1` and the checkpoint's `accuracy` are scalars instead of one-element lists in
  memory; the logged values are the same. `test_acc` from `--test_only` is logged as a number, not a list.
- The wandb config no longer lists the removed options (hierarchy, adapters, augmentations, DDP), and the default
  project and entity are `BackbonePretraining` and wandb's default entity.

## Reproduce

The comparison scripts are not part of this repository. Both tests need the two trees and the cached pretrained
weights; test A runs on the CPU and test B on one GPU.
