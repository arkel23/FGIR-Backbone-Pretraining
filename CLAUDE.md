# FGIR-Backbone-Pretraining — conventions

Training code for the CV4DC/ACCV 2026 study of 21 pretrained backbones over a learning-rate and optimizer grid on
fine-grained datasets, flat classification only. Derived from arkel23/Hierarchical @ e2145d6 with the hierarchical
code removed; `docs/EQUIVALENCE.md` records that it builds bit-identical models and trains bit-identically.

## Environment and running

- Env `fgir_timm912` (torch 2.5.1+cu121, timm 0.9.12); `requirements.txt` pins it. Do not upgrade torch or timm.
- Run from the repo root as modules: `python -m tools.train --cfg configs/datasets/<ds>.yaml ...`.
- Tests: `python -m unittest discover tests` (CPU, no downloads). `tests/test_exemplar.py` is the bar for new tests.
- `--cfg` files merge left to right; anything on the command line wins (`backbone_pretraining/other_utils/config.py`).

## Invariants that produced the paper's numbers (keep as-is)

- Head: `pre_classifier` (Linear to 600, BatchNorm1d, ELU) then `head1`; built in that order so initialization
  draws the same random numbers. The forward returns one logit tensor.
- `--freeze_backbone` unfreezes parameters whose names contain `head` or `classifier` (`pre_classifier`, `head1`);
  SigLIP's `attn_pool` stays frozen, and the model stays in train mode, so frozen ResNet BatchNorm statistics update.
- `TIMM` passes `img_size=args.image_size` only when the model name contains `vit` or `deit`.
- ImageNet mean and std; square resize, random crop, horizontal flip; resize then center crop at test.
- `computation_stats` profiles twice with torchprofile on `torch.rand` inputs (consumes the RNG), then
  `set_seed_all_before_train_loop` reseeds; `cudnn.benchmark` is on; evaluation runs only at the last epoch
  (`eval_freq` 200 = epochs).
- wandb keys the analysis reads: `val_acc_level1`, `train_acc_level1`, `ap_w`, `time_total`, `no_params`,
  `no_params_trainable`.
- Model names keep the `hiresnet50.*`, `hivit_*`, `hideit*` prefixes and dataset names the `*_baseline` suffix, so
  runs match the published results.
