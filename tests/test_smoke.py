"""CPU smoke: the REAL train.py main() (structure preparation with biotite, the parquet, the Hydra overrides, the tm_hooks callback
inside a real lightning.pytorch Trainer), the REAL predictor class through the SDK's predict() runner, then the conformance checker.

What is real: the zip handling, the PDB -> CIF normalisation, systems.parquet, `train_overrides` exactly as the built-in passes them
plus the two tracking overrides, the callback instantiated by `_target_` as upstream's instantiate_callbacks does, metrics.jsonl,
checkpoints.jsonl, datasets.jsonl, the checkpoint directory the platform would register (adapter files + finetune_meta.json), the
predictor's adapter checks, input building, the `rfd4-generate` command line, design collection and the PDB conversion.
What is stubbed (needs a GPU, the 1.7 GB bundle and upstream's environment): `rfd4-train` (dev/stub_rfd4_train.py: a tiny
LightningModule logging train/loss the way Proteina does), rfproteina's save_lora_adapter (writes the two PEFT files), the baked
bundle (a sparse file of the right size), and `rfd4-generate` (a fake executable that checks its overrides and writes
*_generated.cif files).
Skipped when torch / lightning / biotite / pyarrow are not installed (CI installs none of them).
"""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, pdb_text

pytest.importorskip("torch")
pytest.importorskip("lightning")
pytest.importorskip("biotite")
pytest.importorskip("pyarrow")

import pandas as pd

import predictor
import rfd4_common as ckpt
import rfd4_finetune as ft
import train

FAKE_LORA = '''import json
from pathlib import Path


def save_lora_adapter(model, directory):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"adapter")
    (d / "adapter_config.json").write_text(json.dumps({"r": 8}))
'''

FAKE_GENERATE = """#!{python}
import shutil, sys
from pathlib import Path
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
assert opt["hf_ckpt_path"] == "{bundle}" and opt["nn.attention_type"] == "torch" and opt["compile_lengths"] == "null"
assert Path(opt["adapter_path"], "adapter_model.safetensors").is_file() and opt["prevalidate_inputs"] == "true"
assert Path(opt["inputs"]).is_file() and opt["batch_size"] == "1" and opt["metrics_tags"] == "[design]"
Path(opt["out_dir"] + ".inputs_seen").write_text(opt["inputs"])
out = Path(opt["out_dir"]) / "inference_samples"
out.mkdir(parents=True)
for i in range(int(opt["num_replicates"])):
    shutil.copy("{design}", out / f"design_{{i}}_generated.cif")
shutil.copy("{design}", out / "design_0_chain.cif")  # a companion, not a design
"""


def load_checker():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trained(tmp_path, monkeypatch, structures_zip):
    run = tmp_path / "run"
    fake = tmp_path / "fake-site" / "rfproteina" / "utils"
    fake.mkdir(parents=True)
    (fake.parent / "__init__.py").write_text("")
    (fake / "__init__.py").write_text("")
    (fake / "lora.py").write_text(FAKE_LORA)
    stub = tmp_path / "rfd4-train"
    stub.write_text(f"#!{sys.executable}\nimport runpy, sys\nrunpy.run_path({str(ROOT / 'dev' / 'stub_rfd4_train.py')!r}, run_name='__main__')\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "config.json").write_text("{}")
    with open(bundle / "model.safetensors", "wb") as handle:
        handle.truncate(ckpt.BUNDLE_WEIGHTS_SIZE)

    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.setenv("TAMARIND_INPUTS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setenv("RFD4_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("trainingDataFile", json.dumps([str(structures_zip)]))  # a one-element array: the list shape must be unwrapped
    monkeypatch.setenv("numSteps", "100")
    monkeypatch.setenv("loraRank", "16")
    monkeypatch.setenv("designTaskPreset", "protein-binder")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake-site"))
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(ckpt, "BUNDLE_DIR", bundle)
    monkeypatch.setattr(ft, "TRAIN_BIN", str(stub))
    monkeypatch.setattr(ft, "RFD4_ROOT", str(tmp_path))
    train.main()
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
    chosen, _ = load_checker().chosen_checkpoint(records, ("train/loss_epoch", "min"), run)
    return run, Path(chosen), records, bundle


def test_training_run_reports_what_the_platform_reads(trained, tmp_path):
    run, chosen, records, _ = trained
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    names = {k for m in metrics for k in m if k not in ("step", "time")}
    assert {"train/loss", "train/loss_bb_ca", "train/loss_epoch", "epoch"} <= names
    assert not any(n.endswith("_step") or n.startswith("scaling/") or n == "train_loss" for n in names - {"final/best_step"})
    stepped = [m["step"] for m in metrics if "train/loss" in m]
    assert len(stepped) == len(set(stepped))  # one point per optimizer step
    assert len([m for m in metrics if "train/loss_epoch" in m and "step" in m]) >= 2  # two epochs of 50 steps (+ log_final's duplicate)
    assert any(n.startswith("final/") for n in names)
    assert records and all("train/loss_epoch" in r["metrics"] for r in records)

    datasets = [json.loads(line) for line in (run / "datasets.jsonl").read_text().splitlines()]
    assert [(d["role"], d["rows"]) for d in datasets] == [("train", 12)]  # 12 pdb files; readme.txt and broken.pdb are not structures

    assert sorted(p.name for p in chosen.iterdir()) == ["adapter_config.json", "adapter_model.safetensors", "finetune_meta.json"]
    meta = json.loads((chosen / "finetune_meta.json").read_text())
    assert meta["bundleRevision"] == ckpt.BUNDLE_REVISION and meta["loraRank"] == 16 and meta["numSteps"] == 100
    assert meta["designTaskPreset"] == "protein-binder" and meta["numStructures"] == 12

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "train/loss_epoch:min",
         "--require-file", "finetune_meta.json", "--require-file", "adapter_model.safetensors",
         "--require-file", "adapter_config.json"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    prepared = pd.read_parquet(tmp_path / "work" / "prep" / "systems.parquet")
    assert len(prepared) == 12 and set(prepared["path"]) == {f"s{i:02d}.cif" for i in range(12)}


def test_predictor_generates_with_the_registered_adapter(trained, tmp_path, monkeypatch):
    _, chosen, _, bundle = trained
    # a real mmCIF for the fake model to "generate": the training pipeline's own normaliser output
    design = next((tmp_path / "work" / "prep" / "cifs").glob("s00.cif"))
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    exe = fake_bin / "rfd4-generate"
    exe.write_text(FAKE_GENERATE.format(python=sys.executable, bundle=bundle, design=design))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "predict-run"))
    monkeypatch.setenv("RFD4_WORK_DIR", str(tmp_path / "predict-work"))
    monkeypatch.setattr(predictor, "RFD4_ROOT", tmp_path)

    from tamarind.finetune import predict as sdk_predict

    out = tmp_path / "predictions.csv"
    sdk_predict.run(predictor.Rfd4AdapterPredictor, weights_dir=chosen, out=out, inputs={
        "designTask": "unconditional", "numDesigns": 3, "minLength": 60, "maxLength": 90})
    df = pd.read_csv(out)
    assert list(df.columns) == ["design_id", "task", "output_pdb", "output_cif", "sequence", "length"]
    assert list(df["design_id"]) == ["rfd4_design_001", "rfd4_design_002", "rfd4_design_003"]  # the _chain.cif companion is not a design
    assert set(df["task"]) == {"unconditional"} and df["sequence"].str.startswith("A").all() and (df["length"] > 0).all()
    designs = tmp_path / "predict-run" / "designs"
    assert sorted(p.name for p in designs.glob("*.pdb")) == [f"rfd4_design_{i:03d}.pdb" for i in (1, 2, 3)]
    assert (designs / "rfd4_design_001.cif").is_file()

    # annotated-cif: the input file arrives as a one-element array (the list shape) and must reach rfd4-generate as its path
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "predict-run-2"))
    monkeypatch.setenv("RFD4_WORK_DIR", str(tmp_path / "predict-work-2"))
    annotated = tmp_path / "annotated.cif"
    annotated.write_text(design.read_text())
    out2 = tmp_path / "predictions-2.csv"
    sdk_predict.run(predictor.Rfd4AdapterPredictor, weights_dir=chosen, out=out2, inputs={
        "designTask": "annotated-cif", "numDesigns": 2, "annotatedCif": json.dumps([str(annotated)])})
    assert (tmp_path / "predict-work-2" / "run.inputs_seen").read_text() == str(annotated)
    assert list(pd.read_csv(out2)["task"]) == ["annotated-cif", "annotated-cif"]

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(tmp_path / "run"), "--objective", "train/loss_epoch:min",
         "--predictions", str(out), "--columns", "design_id,sequence"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert "FAIL  predictions" not in done.stdout


def test_predictor_refuses_an_adapter_from_another_base_and_unported_tasks(trained, tmp_path, monkeypatch):
    _, chosen, _, _ = trained
    other = tmp_path / "other"
    other.mkdir()
    for name in chosen.iterdir():
        (other / name.name).write_text(name.read_text() if name.suffix == ".json" else "x")
    meta = json.loads((other / "finetune_meta.json").read_text())
    meta["bundleRevision"] = "0" * 40
    (other / "finetune_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ckpt.Rfd4InputError, match="different version of the base model"):
        predictor.Rfd4AdapterPredictor().load(other)
    model = predictor.Rfd4AdapterPredictor()
    model.load(chosen)
    monkeypatch.setenv("RFD4_WORK_DIR", str(tmp_path / "w"))
    with pytest.raises(ckpt.Rfd4InputError, match="built-in RFD4-Proteina tool"):
        model.predict({"designTask": "binder-design", "numDesigns": 1})
    with pytest.raises(ckpt.Rfd4InputError, match="between 1 and 100"):
        model.predict({"designTask": "unconditional", "numDesigns": 500})
    for fractional in (2.9, "2.9", 100.5):
        with pytest.raises(ckpt.Rfd4InputError, match="Number of designs must be a whole number"):
            model.predict({"designTask": "unconditional", "numDesigns": fractional})


def test_pdb_fixture_is_a_readable_structure():
    atoms = ft._read_atoms
    assert atoms is not None and "ATOM" in pdb_text()
