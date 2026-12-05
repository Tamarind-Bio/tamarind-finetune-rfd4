"""RFD4-Proteina LoRA finetuning, reporting through tm_track.

Port of the built-in rfd4-finetune (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: tool_scripts/run-rfd4-finetune.sh,
run_scripts/run_rfd4_finetune.py, get_inputs.py `rfd4_finetune`) over the upstream trainer (RosettaCommons/RFD4-Proteina, BSD-3-Clause):
`rfd4-train` with the tutorial/finetune_test_dataset experiment on the merged bundle, a PEFT LoRA adapter on the denoiser,
one structure per step, 50-step epochs. The input handling lives in rfd4_finetune.py, the reporting in tm_hooks.py.

This repo has no @tm decorators on purpose: the predictor hands structure files back, which can only be declared in a hand-written
`finetune` block in config.json (README, "Why no decorators"). `python train.py` therefore switches itself on TAMARIND_MODE=predict.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import rfd4_common as ckpt
import rfd4_finetune as ft
import tm_track
from platform_io import input_value, single_path

ROOT = Path(__file__).resolve().parent
# The hyperparameters as declared in config.json (finetune.hyperparameters); tests/test_config.py keeps them equal.
DEFAULTS = {"numSteps": 500, "learningRate": 5e-5, "loraRank": "8", "designTaskPreset": "ligand-pocket"}


def read_hyperparameters() -> dict:
    """The platform's typed file, then the environment variable of the same name, then the default (no @tm decorator supplies one)."""
    loaded = {}
    try:
        loaded = tm.hyperparameters() or {}
    except Exception as exc:  # noqa: BLE001
        print(f"[rfd4-finetune] could not read the hyperparameter file: {exc}", file=sys.stderr)
    values = {}
    for name, default in DEFAULTS.items():
        raw = loaded.get(name)
        if raw in (None, "", "None"):
            raw = os.environ.get(name)
        values[name] = default if raw in (None, "", "None") else raw
    return values


def main() -> None:
    hp = read_hyperparameters()
    settings = ft.settings_from_values(lambda name: hp.get(name))
    problem = ckpt.bundle_problem()
    if problem:
        raise ckpt.Rfd4ToolFailure(problem)
    tm.base_model(ckpt.BUNDLE_REPO)  # the baked bundle the adapter is trained on

    zip_path = single_path(input_value("trainingDataFile"), "trainingDataFile", ft.FinetuneInputError)
    if not zip_path or not os.path.isfile(str(zip_path)):
        raise ft.FinetuneInputError("No training data uploaded. Upload a zip of PDB or CIF structures.")
    work = Path(os.environ.get("RFD4_WORK_DIR") or tempfile.mkdtemp(prefix="rfd4-work-"))
    work.mkdir(parents=True, exist_ok=True)
    rows, skipped, parquet, cif_dir, n_stripped = ft.prepare_training_set(str(zip_path), str(work / "prep"))

    # No held-out data exists in this tool (the built-in deletes the validation set): only the training structures are recorded.
    recorded = [{**r, "sha256": hashlib.sha256((Path(cif_dir) / r["path"]).read_bytes()).hexdigest()} for r in rows]
    tm_track.log_dataset_safe(recorded, "train", name="training structures", key=["example_id", "sha256"])
    ft.log("training on %d structures, %d steps, rank %d, design tasks %s" % (
        len(rows), settings["numSteps"], settings["loraRank"], settings["designTaskPreset"]))

    env = dict(os.environ, HF_HUB_OFFLINE="1", DATA_PATH=os.environ.get("DATA_PATH", str(ckpt.RFD4_ROOT / "data_path")))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH", "")) if p)
    env["RFD4_TM_META"] = json.dumps(ft.finetune_meta(settings, len(rows), skipped, n_stripped))
    env["RFD4_TM_TOTAL_STEPS"] = str(settings["numSteps"])
    ft.run_training(settings, parquet, cif_dir, str(work / "run"), env)

    if not recorded_checkpoints():
        raise ckpt.Rfd4ToolFailure("Training finished but recorded no adapter checkpoint.")
    ft.log("done")


def recorded_checkpoints() -> list[dict]:
    try:
        lines = (tm.run_dir() / "checkpoints.jsonl").read_text().splitlines()
    except OSError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


def run() -> None:
    """Entry point with the built-in's error contract: input problems print the TamarindInputError marker the platform surfaces."""
    try:
        main()
    except ckpt.Rfd4InputError as exc:
        print(f"TamarindInputError: {exc}", flush=True)
        sys.exit(2)
    except ckpt.Rfd4ToolFailure as exc:
        print(f"TamarindToolFailure: {exc}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    if tm.is_predicting():
        # What @tm.training_run does in prediction mode: serve the predictor class named by TAMARIND_PREDICTOR.
        from tamarind.finetune import predict as _predict

        _predict.run_from_environment()
    else:
        run()


__all__ = ["main", "read_hyperparameters", "run"]
