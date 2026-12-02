"""The tm_track callback `rfd4-train` instantiates through Hydra (`+callbacks.tamarind._target_=tm_hooks.TamarindCallback`).

The built-in driver gave the trainer no logger (`log.log_wandb=false`, no `nolog`), so nothing was persisted; the values live in
trainer.callback_metrics. RFD4 imports `lightning.pytorch`, so the callback subclasses that namespace's Callback.

Per batch (decimated to under the UI's 20,000-point cap, once per optimizer step): every `train/<name>_step` value the
Proteina module logs is reported as `train/<name>` (`train/loss`, `train/loss_<component>`). Lightning logs these with
on_step AND on_epoch, which adds the `_step` / `_epoch` suffixes that tm_track.lightning_callback's prefix rules cannot undo (it
would report the stale previous-epoch aggregate under every step), hence this callback.

At the end of every epoch (the built-in tool's epoch is at most 50 optimizer steps: numSteps is split into whole epochs): `train/loss_epoch`, the mean of that epoch's
`train/loss`, and, when it beats the best so far, a checkpoint directory holding the COMPLETE artifact: the PEFT adapter of the
RAW weights (adapter_model.safetensors + adapter_config.json, as `save_lora_adapter` writes them) and finetune_meta.json (the base
bundle revision the predictor refuses to run without). The built-in tool shipped the LAST epoch's adapter; this one ships the epoch
with the lowest mean training loss. There is no held-out validation (the driver deletes the validation set), so that is the only
signal and the README says so.

Configuration reaches the process through the environment (set by train.py): RFD4_TM_META (the finetune_meta.json content) and
RFD4_TM_TOTAL_STEPS (optimizer steps, for decimation).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import lightning.pytorch as pl

import tm_track

OBJECTIVE = ("train/loss_epoch", "min")
META_FILE = "finetune_meta.json"
ENV_META = "RFD4_TM_META"
ENV_TOTAL_STEPS = "RFD4_TM_TOTAL_STEPS"


def save_adapter(trainer: Any, pl_module: Any, path: Path) -> None:
    """The adapter of the live (raw, not EMA) weights, in the layout `adapter_path` reads."""
    from rfproteina.utils.lora import save_lora_adapter

    save_lora_adapter(pl_module, str(path))


class OncePerOptimizerStep:
    """A Stride that reports a given optimizer step once (several batches share a global_step under gradient accumulation)."""

    def __init__(self, total_steps: int | None = None, max_points: int = 2000) -> None:
        self._stride = tm_track.Stride(total_steps, max_points)
        self._last: int | None = None

    def __call__(self, step: int) -> bool:
        if step == self._last:
            return False
        self._last = step
        return self._stride(step)


def _meta() -> dict[str, Any]:
    try:
        value = json.loads(os.environ.get(ENV_META, "") or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class TamarindCallback(pl.Callback):
    def __init__(self) -> None:
        super().__init__()
        total = os.environ.get(ENV_TOTAL_STEPS, "")
        self.stride = OncePerOptimizerStep(int(total) if total.isdigit() else None)
        self.clock = tm_track.StepClock()
        self.best = tm_track.Best(*OBJECTIVE)
        self.meta = _meta()
        self._losses: list[float] = []

    @staticmethod
    def _step_metrics(trainer: Any) -> dict[str, Any]:
        out = {}
        for raw, value in dict(trainer.callback_metrics).items():
            raw = str(raw)
            if raw.startswith("train/") and raw.endswith("_step"):
                out[raw[: -len("_step")]] = value
            elif raw.startswith("train/") and not raw.endswith("_epoch"):
                out[raw] = value
        return out

    def on_train_epoch_start(self, trainer, pl_module):
        self._losses = []

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        metrics = self._step_metrics(trainer)
        loss = tm_track.numeric({"loss": metrics.get("train/loss")}).get("loss")
        if loss is not None:
            self._losses.append(loss)
        step = int(trainer.global_step)
        if self.stride(step):
            tm_track.log(metrics, step=self.clock.step(step))

    def on_train_epoch_end(self, trainer, pl_module):
        if not self._losses:
            return
        mean = sum(self._losses) / len(self._losses)
        step = self.clock.step(int(trainer.global_step))
        metrics = {OBJECTIVE[0]: mean}
        tm_track.log({**metrics, "epoch": int(trainer.current_epoch) + 1}, step=step)
        if self.best.update(metrics, step):
            tm_track.save_checkpoint(
                step, metrics, lambda path: save_adapter(trainer, pl_module, path),
                sidecar=self.meta, sidecar_name=META_FILE,
            )

    def on_train_end(self, trainer, pl_module):
        if self.best.value is not None:
            tm_track.log_final({OBJECTIVE[0]: self.best.value}, best_step=self.best.step)
