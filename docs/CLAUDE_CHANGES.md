# Changes

## 2026-12-08 — Derived from arkel23/Hierarchical @ e2145d6

Built as the step commits below, then squashed into one commit. Each line: subject, then its diffstat.

- Import the files the flat pretraining study needs, unchanged (57 files changed, 10240 insertions(+))
- Normalize line endings to LF (38 files changed, 5102 insertions(+), 5102 deletions(-))
- Flat head: pre-classifier and one linear classifier, one logit tensor (5 files changed, 33 insertions(+), 268 deletions(-))
- Remove the adapters, prompts and the HIFA head (9 files changed, 8 insertions(+), 2399 deletions(-))
- Datasets: one class_id target per image, flat configs only (10 files changed, 31 insertions(+), 251 deletions(-))
- Trainer and loss: one level, cross-entropy, no mixing or gradient logging (9 files changed, 60 insertions(+), 701 deletions(-))
- Args: wandb project BackbonePretraining with the default entity, no inference parser (2 files changed, 11 insertions(+), 78 deletions(-))
- Transforms and single GPU: the study's crop and flip, no DDP (10 files changed, 47 insertions(+), 549 deletions(-))
- Registry: the 21 backbones of the study and nothing else (2 files changed, 1 insertion(+), 1395 deletions(-))
- Tests: the registry holds the 21 study backbones; flat head shape; frozen-backbone invariants (1 file changed, 87 insertions(+))
- README, LICENSE (Apache-2.0), NOTICE for the timm-derived files, CLAUDE.md, few-image splits (14 files changed, 4910 insertions(+), 172 deletions(-))
- Equivalence report and this change log (docs/EQUIVALENCE.md, docs/CLAUDE_CHANGES.md)
- Rename the package `hierarchical/` to `backbone_pretraining/`; imports, test mocks, NOTICE, README and CLAUDE.md follow. Runs stay `python -m tools.train` from the repo root, no install.
