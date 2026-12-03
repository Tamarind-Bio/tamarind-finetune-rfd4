# RFD4-Proteina Finetuning

Finetune a LoRA adapter on [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) with your own structures on Tamarind,
watch the training loss live, compare runs in Experiments, and generate designs with the adapter. Open source; fork it to change
the training. It is a port of Tamarind's built-in RFD4-Proteina Finetuning tool, with the reporting the built-in driver lacks, and
a **partial** predictor (two of the built-in tool's 13 tasks, below).

## What it trains

A PEFT LoRA adapter on the denoiser of RFD4-Proteina's released model (the release with its LoRA merged, the autoencoder it was
trained against alongside), with upstream's `rfd4-train` and its `tutorial/finetune_test_dataset` experiment: one structure per
step, epochs of at most 50 steps, every structure cropped to 256 tokens, batch size 1, attention backend `torch` (the fused kernel refuses an
adapter). The adapter is trained on exactly the structures you upload.

Input: **Training Structures** (`trainingDataFile`, a `.zip`, required): `.pdb`, `.cif` or `.mmcif` files in any folders, one
structure per file, up to 5,000. Use protein-ligand complexes for the ligand-pocket task mix, or protein-protein complexes (a binder
and its target as separate chains) for protein binders; 10 to a few hundred structures that share the kind of interface you want
designs to follow. Each file is normalised to CIF (residue numbers going down or sharing an insertion code are renumbered; another
design run's conditioning annotations are stripped); a file that cannot be read, has no atoms or has more than 5,000 tokens is
skipped and listed in the job log.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `numSteps` | int, 10 to 2000 | 500 | Optimizer steps, rounded up to a whole number of epochs of at most 50 steps (75 runs 76: two epochs of 38) |
| `learningRate` | float, 1e-6 to 1e-3 | 5e-5 | Learning rate of the adapter (the released recipe uses 5e-5) |
| `loraRank` | choice 4, 8, 16, 32 | 8 | Adapter rank; `lora_alpha` is twice the rank |
| `designTaskPreset` | choice `ligand-pocket`, `protein-binder` | `ligand-pocket` | The training task mix: `plinder_tasks` or `ppi_motif_scaffold_with_tip_atom` |

Names, defaults, bounds and options are those of the built-in form (`designTaskPreset` is a dropdown input there; it selects the
training task mix, so it is a hyperparameter here and can be swept).

## What it reports

* **Live**: every `train/*` value the Proteina module logs, reported without Lightning's `_step` suffix (`train/loss`,
  `train/loss_<component>`), one point per optimizer step; at the end of every epoch `train/loss_epoch` (the mean of the epoch's
  `train/loss`) and `epoch`.
* **Objective: `train/loss_epoch`, lower is better. This tool has no held-out validation: ranked on the training signal.** The
  built-in driver deletes the validation dataset (`~datasets.val.unconditional`: validation is generation on monomers, about 90 s per
  epoch on an L4 and not something the customer asked for) and every structure goes into training, so there is no held-out loss. A
  lower training loss is not evidence of a better adapter, and more steps on few structures overfit them.
* **Checkpoints**: at the end of every epoch whose `train/loss_epoch` beats the best so far, one directory holding the complete
  adapter (below). The platform registers the best one as the model.
* **Datasets**: the training structures as the `train` set (fingerprint of the normalised files). No validation or test set.
* **Final**: `final/train/loss_epoch` and `final/best_step`, also logged at the best checkpoint's step.

Artifact (one directory, about 8 MB): `adapter_model.safetensors` and `adapter_config.json` (PEFT, of the RAW weights, not the
EMA copy) and `finetune_meta.json` (the base bundle revision `a06e2509...`, rank, steps, learning rate, preset, structure count). The
adapter is valid only on that base bundle.

## Serving the model (PARTIAL)

`predictor.py:Rfd4AdapterPredictor`, same image, runs `rfd4-generate` on the baked base bundle plus the adapter
(`hf_ckpt_path`, `adapter_path`, `nn.attention_type=torch`, `compile_lengths=null`, as the built-in does). It refuses an adapter whose
`bundleRevision` differs or whose files are missing; it never falls back to the base model.

| Input | Meaning |
|---|---|
| `designTask` | `unconditional` or `annotated-cif` |
| `numDesigns` | 1 to 100 (the built-in website splits larger requests into several jobs) |
| `minLength`, `maxLength` | `unconditional`: chain length range, 20 to 1024 residues |
| `annotatedCif` | `annotated-cif`: an annotated CIF run as supplied, no conditions added |

Outputs: `designs/rfd4_design_NNN.cif` and `.pdb` (PDBs declared as `producedOutputs` in `config.json`) and `predictions.csv`
with `design_id, task, output_pdb, output_cif, sequence, length` (`sequence`: every chain of the design joined by `:`).

**Not ported, so it stays on the built-in RFD4-Proteina tool** (which also runs without a finetuned model, so base runs are not served
here): the tasks binder-design, nanobody-design, antibody-design, tcr-design, motif-scaffolding, enzyme-design, small-molecule-binder,
dna-binder, rna-secondary-structure, existing-structure (diversify, inverse folding, structure prediction, side-chain packing),
custom-conditions and score-structures; the refolding oracle with every `pass_*`/`passed` column and designability metric; the
`antibody-2026-10-30` checkpoint; foldseek clustering, interface energy, developability and specificity extras; the other 80 sampling
settings (temperatures, search presets, seeds, trajectories, ...); and the built-in README writer and delivery verification.
The built-in inference driver is 15,594 lines in 21 files; this is about 250.

## Differences from the built-in Tamarind tool

Only changes the platform forces or that tracking needs:

* **cpu 8** (the built-in asks for 12, above the custom-tool maximum of 8; the effect on throughput is unmeasured). Memory 64Gi and
  GPU L40S as built-in. Run time is capped at 24 h (the built-in tool has no limit); scratch disk is the 50 GiB maximum.
* **Base model from the public Hub**: the built-in stages the merged bundle from a Tamarind bucket. The bytes are the public
  `nvidia/RFD4-Proteina` root files `model.safetensors` (sha256 `5b549dd6...`) and `config.json` at revision `a06e2509...`, baked at build.
  The autoencoder comes from the same bundle for training and for serving: `rfd4-train` with `hf_ckpt_path` sets
  `autoencoder_ckpt_path` to null and builds the autoencoder from the bundle (`train.py:183` upstream), as `rfd4-generate` does.
* **Upstream source**: the public repo at `db115afc` (2026-11-25), whose `configs/` compose with the built-in's overrides unchanged
  (checked with Hydra). The built-in image is built from a Tamarind branch (tag `0.1.2-919455a-ptxas13.4`); that build is not
  reproduced here.
* **Upstream checkpointing is off** (`log.checkpoint=false`): the built-in keeps a full `last.ckpt` per epoch only to export the
  adapter afterwards. The adapter is written by `tm_hooks.py` from the live weights at each improving epoch, and the registered adapter
  is the epoch with the lowest mean training loss, not the last epoch.
* **Reporting**: `+callbacks.tamarind._target_=tm_hooks.TamarindCallback` is added to the trainer's callbacks (upstream's
  `instantiate_callbacks` takes any added key); the built-in driver gave the trainer no logger.
* The predictor's dropdown is `designTask` (`task` is a reserved name for a tool with a predictor); `numDesigns` is capped at 100.

## Why no `@tm` decorators

The predictor returns structure files, which the SDK's `@tm.predictor` cannot declare. They are declared by hand in `config.json`
(`finetune.predictor.producedOutputs`), and the build refuses a hand-written `finetune` block that differs from the one derived from
decorators (`custom_tool_finetune_compile.reconcile`, `FinetuneBlockStale`). So this repo carries the whole block in `config.json` and
no decorators; `train.py` switches itself to the predictor on `TAMARIND_MODE=predict`. `tests/test_config.py` keeps the two consistent.

## Upstream and licences

* Code: [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) @ `db115afc6ebd9e00157e22151dda3dea94b8f183`,
  **BSD-3-Clause**, cloned in the image. `rfd4_finetune.py` and `rfd4_predict.py` are vendored from Tamarind's `tamarind-utils`.
* Weights: [nvidia/RFD4-Proteina](https://huggingface.co/nvidia/RFD4-Proteina) at `a06e2509c7033b010fc43614e9fd840303588502`; the
  repository's `LICENSE` file at that revision is BSD 3-Clause (Institute for Protein Design, University of Washington) and its card
  says `license: bsd-3-clause`.

## Develop locally (CPU, no Docker)

```bash
uv run --python 3.12 --with pytest --with pandas --with "pyarrow==18.1.0" --with "numpy<2" \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests -q
```

Add `--with torch --with lightning --with biotite` to also run `tests/test_smoke.py` (the docstring lists exactly what is stubbed),
which is followed by `python dev/check_conformance.py <run dir> --objective train/loss_epoch:min --require-file finetune_meta.json
--require-file adapter_model.safetensors --require-file adapter_config.json`. `tm_track.py` and `dev/check_conformance.py` are
shared across the Tamarind finetuning repos and identical in each.
