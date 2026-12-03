"""CPU stand-in for `rfd4-train`, used ONLY by the smoke test (tests/test_smoke.py).

It takes the same Hydra-style overrides train.py hands the real trainer, instantiates the callback named by
`+callbacks.<key>._target_=` the way upstream's `instantiate_callbacks` does, and trains a tiny LightningModule (lightning.pytorch,
as RFD4 imports) that logs `train/loss` with on_step AND on_epoch like Proteina, a component loss and `train_loss`, for
`opt.max_epochs` epochs of `opt.steps_per_epoch` steps. The real trainer needs a GPU, the 1.7 GB bundle and upstream's environment.
"""

import importlib
import sys

import lightning.pytorch as pl
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class Samples(Dataset):
    def __init__(self, n):
        self.x = torch.randn(n, 4)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


class Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        loss = self.net(batch).pow(2).mean()
        self.log("train/loss_bb_ca", loss.detach(), on_step=True, on_epoch=True, batch_size=1)
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=1)
        self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=1, prog_bar=False)
        self.log("scaling/nparams", 5.0, on_step=True, on_epoch=False, batch_size=1)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def parse(args):
    out = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            out[k.lstrip("+~")] = v
    return out


if __name__ == "__main__":
    opts = parse(sys.argv[1:])
    assert opts["hf_ckpt_path"] and opts["log.checkpoint"] == "false" and opts["nn.attention_type"] == "torch"
    assert opts["experiment"] == "tutorial/finetune_test_dataset" and opts["+single"] == "true" if "+single" in opts else True
    rows = pd.read_parquet(opts["datasets.train.test_dataset.dataset.data"])
    assert len(rows) > 0 and {"example_id", "path", "n_tokens"} <= set(rows.columns)
    module_name, _, cls = opts["callbacks.tamarind._target_"].rpartition(".")
    callbacks = [getattr(importlib.import_module(module_name), cls)()]
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=int(opts["opt.max_epochs"]), limit_train_batches=int(opts["opt.steps_per_epoch"]),
        callbacks=callbacks, logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        log_every_n_steps=1,
    )
    trainer.fit(Tiny(), DataLoader(Samples(64), batch_size=None))
