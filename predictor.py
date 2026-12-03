"""Predictor for adapters trained by this tool: RFD4-Proteina design generation (PARTIAL, see rfd4_predict.py).

Serves two tasks, `unconditional` (a de-novo chain of minLength-maxLength residues) and `annotated-cif` (the user's annotated CIF
run as supplied), on the merged base bundle baked into the image plus the registered adapter. The designs are written under
designs/ (rfd4_design_NNN.cif and .pdb, declared as producedOutputs in config.json) and predictions.csv lists them. Models trained by
this tool only: base-model runs, the antibody checkpoint and every other task stay on the built-in RFD4-Proteina tool.

There is no refolding oracle here, so no `passed` column and no designability metrics: the rows say what the model generated.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import tamarind as tm

import rfd4_predict as rp
from platform_io import input_value, inputs_json, single_path, whole_number
from rfd4_common import RFD4_ROOT, Rfd4InputError


class Rfd4AdapterPredictor:
    def load(self, artifact_dir) -> None:
        """artifact_dir is the ONE registered directory: adapter_model.safetensors, adapter_config.json, finetune_meta.json."""
        self.adapter_dir = Path(artifact_dir)
        self.overrides = rp.adapter_overrides(self.adapter_dir)  # raises on a missing file or a base-revision mismatch

    def predict(self, inputs):
        inputs = {**inputs_json(), **(inputs or {})}
        task = str(input_value("designTask", inputs, "unconditional")).strip()
        num_designs = whole_number(input_value("numDesigns", inputs, 8), "Number of designs", Rfd4InputError)
        if not 1 <= num_designs <= rp.MAX_DESIGNS:
            raise Rfd4InputError("Number of designs must be between 1 and %d (got %d)." % (rp.MAX_DESIGNS, num_designs))
        work = Path(os.environ.get("RFD4_WORK_DIR") or tempfile.mkdtemp(prefix="rfd4-predict-"))
        work.mkdir(parents=True, exist_ok=True)
        inputs_path, tags = rp.prepare_input(
            task, str(work), annotated_cif=single_path(input_value("annotatedCif", inputs), "annotatedCif", Rfd4InputError),
            min_length=input_value("minLength", inputs, 100), max_length=input_value("maxLength", inputs, 100),
        )
        run_dir = work / "run"
        env = dict(os.environ, HF_HUB_OFFLINE="1", DATA_PATH=os.environ.get("DATA_PATH", str(RFD4_ROOT / "data_path")))
        cmd = [rp.GENERATE_BIN] + rp.build_overrides(
            inputs_path, run_dir, num_designs, rp.choose_batch_size(num_designs), tags) + self.overrides
        print("[rfd4-predict] running: " + " ".join(cmd), flush=True)
        code, _tail = rp.run_generate(cmd, str(RFD4_ROOT), env)
        if code != 0:
            raise RuntimeError(f"rfd4-generate exited {code}")
        return rp.collect(str(run_dir), str(tm.run_dir()), task)
