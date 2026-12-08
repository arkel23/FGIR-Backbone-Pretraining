# FGIR-Backbone-Pretraining

Code for "Evaluating Hyperparameter Robustness of Backbone and Pretraining Strategies in Fine-Grained Image
Recognition", Augusto Christian Surya, Edwin Arkel Rios, Kevin Tandian, Bo-Cheng Lai and Min-Chun Hu, CV4DC
workshop at ACCV 2026.

The study fine-tunes or freezes 21 pretrained backbones (11 ResNet-50s and 10 ViT-B/16s) on fine-grained datasets
over a fixed grid of optimizers and learning rates. This repository trains one backbone at one setting per run.

## Setup

```bash
conda create -n fgir_timm912 python=3.10
conda activate fgir_timm912
pip install -r requirements.txt
```

`requirements.txt` pins torch 2.5.1+cu121, timm 0.9.12 and every other package training imports. The repository
needs no install: run scripts as modules from the repository root, `python -m tools.train ...`.

## Data

Each dataset folder holds its images and CSV files with two columns, `class_id` (0 to K-1) and `dir` (the image
path relative to the image folder). Training reads `train_val.csv` and evaluation reads `test.csv`, because
`--train_trainval` is on by default. A dataset config in `configs/datasets/` names the CSVs, the image folders and
`dataset_root_path`, which is `../../data/<dataset>` relative to the repository root; pass `--dataset_root_path` to
point elsewhere.

| Config | Dataset | Train images | Test images | Classes |
|---|---|---|---|---|
| `aircraft_baseline.yaml` | FGVC-Aircraft (variants) | 6,667 | 3,333 | 100 |
| `cars_baseline.yaml` | Stanford Cars | 8,144 | 8,041 | 196 |
| `cub_baseline.yaml` | CUB-200-2011 | 5,994 | 5,794 | 200 |
| `cotton.yaml` | Cotton (Ultra-FGVC) | 240 | 240 | 80 |
| `soylocal.yaml` | SoyLocal (Ultra-FGVC) | 600 | 600 | 200 |
| `soygene.yaml` | SoyGene (Ultra-FGVC) | 12,763 | 11,143 | 1,110 |
| `soyglobal.yaml` | SoyGlobal (Ultra-FGVC) | 5,814 | 5,814 | 1,938 |
| `soyageing_r{1,3,4,5,6}.yaml` | SoyAgeing R1, R3-R6 (Ultra-FGVC) | 990 each | 990 each | 198 |

The Ultra-FGVC datasets are from Yu et al., "Benchmark Platform for Ultra-Fine-Grained Visual Categorization Beyond
Human Performance", ICCV 2021 (https://github.com/XiaohanYu-GU/Ultra-FGVC).

### Few-image splits

The few-image runs train on 1, 3 or 5 images per class of Aircraft, Cars and CUB and evaluate on the full test
set. Their training CSVs are in `splits/<dataset>/train_val_<N>img.csv`; copy them into the dataset folder next to
`train_val.csv`. The configs `configs/datasets/<dataset>/<dataset>_baseline_<N>img.yaml` read them and log
`img_per_class`.

Each split keeps the first N rows of every class of `train_val.csv`, in file order. To regenerate one:

```bash
python tools/preprocess/data_split.py --df_path <dataset_root>/train_val.csv --class_col_name class_id \
    --train_percent 1.0 --max_images_per_class <N> --save_name_train train_val_<N>img --save_name_test rest_<N>img
```

The script writes both outputs into the folder of `--df_path`. The second output (`rest_<N>img.csv`) is empty with
`--train_percent 1.0`; always pass `--save_name_test`, since its default, `val`, overwrites `val.csv`. These
commands reproduce the nine files in `splits/` byte for byte.

## Backbones

`--model_name` takes one of these names. Each loads the listed weights, keeps the backbone and replaces its
classifier with a pre-classifier (Linear to 600, BatchNorm1d, ELU) and a linear head.

| `--model_name` | Pretraining | Weights |
|---|---|---|
| `hiresnet50.tv_in1k` | ImageNet-1k, supervised (torchvision v1) | `timm/resnet50.tv_in1k` |
| `hiresnet50.tv2_in1k` | ImageNet-1k, supervised (torchvision v2) | `timm/resnet50.tv2_in1k` |
| `hiresnet50.gluon_in1k` | ImageNet-1k, supervised (Gluon) | `timm/resnet50.gluon_in1k` |
| `hiresnet50.a1_in1k` | ImageNet-1k, supervised (ResNet strikes back A1) | `timm/resnet50.a1_in1k` |
| `hiresnet50.in21k_miil` | ImageNet-21k-P, supervised (MIIL) | Alibaba-MIIL ImageNet21K release |
| `hiresnet50.fb_swsl_ig1b_ft_in1k` | IG-1B semi-weakly supervised, fine-tuned on ImageNet-1k | `timm/resnet50.fb_swsl_ig1b_ft_in1k` |
| `hiresnet50.fb_ssl_yfcc100m_ft_in1k` | YFCC100M semi-supervised, fine-tuned on ImageNet-1k | `timm/resnet50.fb_ssl_yfcc100m_ft_in1k` |
| `hiresnet50.in1k_supcon` | ImageNet-1k, SupCon | `RexGusto/resnet50_supcon` (Hugging Face) |
| `hiresnet50.in1k_swav` | ImageNet-1k, SwAV | facebookresearch/swav release |
| `hiresnet50.in1k_mocov3` | ImageNet-1k, MoCo v3 | facebookresearch/moco-v3 release |
| `hiresnet50.in1k_spark` | ImageNet-1k, SparK | `RexGusto/resnet50_spark` (Hugging Face) |
| `hivit_base_patch16_224.orig_in21k` | ImageNet-21k, supervised (original ViT) | `timm/vit_base_patch16_224.orig_in21k` |
| `hivit_base_patch16_224_miil.in21k` | ImageNet-21k-P, supervised (MIIL) | `timm/vit_base_patch16_224_miil.in21k` |
| `hideit_base_patch16_224.fb_in1k` | ImageNet-1k, supervised (DeiT) | `timm/deit_base_patch16_224.fb_in1k` |
| `hideit3_base_patch16_224.fb_in1k` | ImageNet-1k, supervised (DeiT III) | `timm/deit3_base_patch16_224.fb_in1k` |
| `hideit3_base_patch16_224.fb_in22k_ft_in1k` | ImageNet-21k, fine-tuned on ImageNet-1k (DeiT III) | `timm/deit3_base_patch16_224.fb_in22k_ft_in1k` |
| `hivit_base_patch16_224.mae` | ImageNet-1k, MAE | `timm/vit_base_patch16_224.mae` |
| `hivit_base_patch16_224.in1k_mocov3` | ImageNet-1k, MoCo v3 | facebookresearch/moco-v3 release |
| `hivit_base_patch16_224.dino` | ImageNet-1k, DINO | `timm/vit_base_patch16_224.dino` |
| `hivit_base_patch16_clip_224.laion2b` | LAION-2B, CLIP | `laion/CLIP-ViT-B-16-laion2B-s34B-b88K` |
| `hivit_base_patch16_siglip_224.v2_webli` | WebLI, SigLIP 2 | `timm/vit_base_patch16_siglip_224.v2_webli` |

The exact URLs are in the `default_cfgs` of `backbone_pretraining/model_utils/resnet.py` and `vit.py`. Weights download on
first use into the Hugging Face and torch hub caches.

## Grid and fixed settings

Every run trains for 200 epochs at batch size 8, resizes to 550 px and crops 448 px, and evaluates once, after the
last epoch. The learning rates per optimizer were:

| Regime | SGD (momentum 0.9, weight decay 0) | AdamW (weight decay 0.05) |
|---|---|---|
| Fine-tuned | 0.1, 0.03, 0.01, 0.003 | 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6 |
| Frozen (`--freeze_backbone`) | 0.3, 0.1, 0.03, 0.01 | 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5 |

The defaults fix the rest: cosine schedule with 500 warmup steps from 1e-6 and a floor of 1e-5, gradient clipping
at norm 1, fp16 mixed precision, seed 0, training augmentation of a square resize, a random crop and a horizontal
flip, and ImageNet mean and standard deviation. With `--freeze_backbone` only the pre-classifier and the head
train; the frozen backbone stays in train mode, so a ResNet's BatchNorm statistics still update, and SigLIP's
attention pooling stays frozen.

The paper's runs:

| Study | Datasets | Regime |
|---|---|---|
| Main grid | Aircraft, Cars, CUB | fine-tuned and frozen |
| Agriculture datasets | Cotton, SoyLocal | fine-tuned and frozen |
| Few images | Aircraft, Cars, CUB at 1, 3 and 5 images per class (`--dataset_in_memory`) | fine-tuned |
| Seed variation | Cotton, SoyAgeing R1 and R3-R6, SoyGene, SoyGlobal; seeds 1, 10 and 100 (`--dataset_in_memory`) | fine-tuned, DeiT and ViT (orig_in21k) at one setting each; 50 epochs on SoyGene and SoyGlobal |

## Train

A fine-tuned run:

```bash
python -m tools.train --serial 1 --epochs 200 --resize_size 550 --image_size 448 \
    --opt sgd --lr 0.03 --weight_decay 0 --model_name hiresnet50.tv_in1k \
    --cfg configs/datasets/cub_baseline.yaml --cpu_workers 8
```

A frozen run:

```bash
python -m tools.train --serial 2 --freeze_backbone --epochs 200 --resize_size 550 --image_size 448 \
    --opt adamw --lr 1e-3 --weight_decay 5e-2 --model_name hivit_base_patch16_siglip_224.v2_webli \
    --cfg configs/datasets/cub_baseline.yaml --cpu_workers 8
```

`--cfg` takes one or more YAML files, merged left to right; an option given on the command line wins over every
config. Checkpoints and per-class results go to `results_train/<dataset>_<model>[_fz]_<serial>/`. Runs log to the
wandb project `BackbonePretraining` under your default entity (`--project_name`, `--entity`); `--offline` turns
wandb off. `--test_only --ckpt_path <file>` evaluates a saved checkpoint on the test split.

## Logged metrics

| Key | Meaning |
|---|---|
| `val_acc_level1` | top-1 accuracy (%) on `test.csv` after the last epoch; the accuracy the paper reports |
| `train_acc_level1` | top-1 accuracy (%) on the training images over the last epoch, with augmentation |
| `ap_w` | equal to `val_acc_level1` (the weighted average over label levels, here one level) |
| `time_total` | wall-clock minutes of the run, including evaluation |
| `no_params`, `no_params_trainable` | parameters and trainable parameters, in millions |
| `flops` | GMACs per image at `--image_size`, counted by torchprofile |
| `max_memory`, `class_deviation` | peak reserved GPU memory (GB); standard deviation of the per-class accuracy |

The paper's training cost (minutes per run on an H100, parameters) comes from `time_total`, `no_params` and
`no_params_trainable` of these runs. Its inference cost (throughput on an RTX 5060 Ti GPU and a Core Ultra 5 225F
CPU, plain ResNet-50 and ViT-B/16 at 224 and 448 px) was measured with the FGIR-ViT code
(https://github.com/arkel23/FGIR-ViT), not with this repository; the paper's analysis keeps those results as a
frozen snapshot, `cost_inference_380_383.csv`.

The companion hierarchical-classification study (CVGIP 2025) released its checkpoints on the Hugging Face Hub as
`ERISLab/Hierarchical-Backbones`.

## Tests

CPU-only, no downloads, seconds to run:

```bash
python -m unittest discover tests
```

`docs/EQUIVALENCE.md` reports the check that this repository builds the same models and trains the same way as the
code that produced the paper.

## Citation

```bibtex
@inproceedings{surya2026backbonepretraining,
  title     = {Evaluating Hyperparameter Robustness of Backbone and Pretraining Strategies in Fine-Grained Image Recognition},
  author    = {Surya, Augusto Christian and Rios, Edwin Arkel and Tandian, Kevin and Lai, Bo-Cheng and Hu, Min-Chun},
  booktitle = {Asian Conference on Computer Vision (ACCV) Workshops, CV4DC},
  year      = {2026}
}
```

## Acknowledgements

The backbones and training scaffolding build on [timm](https://github.com/huggingface/pytorch-image-models/)
(Apache-2.0; see `NOTICE`). This research was funded by the National Science and Technology Council (NSTC), Taiwan,
and used the resources of the National Center for High-Performance Computing (NCHC), Taiwan.
