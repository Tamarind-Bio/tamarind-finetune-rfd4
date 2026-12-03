"""The ported driver logic that needs neither torch nor a GPU (settings, zip handling, overrides, the adapter checks)."""

import json
import zipfile
from pathlib import Path

import pytest

import rfd4_common as ckpt
import rfd4_finetune as ft
import rfd4_predict as rp


def settings(**kw):
    return ft.settings_from_values(lambda name: kw.get(name))


def test_settings_default_and_round_up_to_whole_epochs():
    s = settings()
    assert (s["numSteps"], s["stepsPerEpoch"], s["maxEpochs"], s["loraRank"], s["loraAlpha"]) == (500, 50, 10, 8, 16)
    assert s["designTaskConfig"] == "plinder_tasks" and s["learningRate"] == 5e-5
    assert settings(numSteps="75")["numSteps"] == 76  # a multiple of the epoch length, as the built-in rounds it
    assert settings(designTaskPreset="protein-binder")["designTaskConfig"] == "ppi_motif_scaffold_with_tip_atom"


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"loraRank": "5"}, "LoRA Rank must be one of 4, 8, 16, 32"),
        ({"numSteps": "5"}, "Training Steps must be between 10 and 2000"),
        ({"numSteps": "10.5"}, "must be a whole number"),
        ({"learningRate": "1"}, "Learning Rate must be between"),
        ({"designTaskPreset": "ig_design"}, "Design Tasks must be one of"),
    ],
)
def test_bad_settings_are_refused_with_the_built_in_messages(kw, message):
    with pytest.raises(ft.FinetuneInputError, match=message):
        settings(**kw)


def test_overrides_keep_every_built_in_override_and_add_the_two_tracking_ones():
    s = settings()
    ov = ft.train_overrides(s, "/w/systems.parquet", "/w/cifs", "/w/run")
    # the built-in list (run_rfd4_finetune.py:313-328), key by key
    for expected in ("experiment=tutorial/finetune_test_dataset", "pretrain_ckpt_path=null", "lora.r=8", "lora.lora_alpha=16",
                     "nn.attention_type=torch", "dataloaders.batch_size=1", "opt.lr=5e-05", "opt.steps_per_epoch=50",
                     "opt.max_epochs=10", "~datasets.val.unconditional", "+single=true", "log.log_wandb=false",
                     "out_dir=/w/run", "run_name_=rfd4_finetune", "datasets.train.test_dataset.dataset.data=/w/systems.parquet",
                     "datasets.train.test_dataset.dataset.loader.base_path=/w/cifs",
                     "design_tasks/presets@datasets.train.test_dataset.dataset.transform.design_tasks=plinder_tasks"):
        assert expected in ov, expected
    assert f"hf_ckpt_path={ckpt.BUNDLE_DIR}" in ov
    assert "+callbacks.tamarind._target_=tm_hooks.TamarindCallback" in ov and "log.checkpoint=false" in ov


def test_zip_extraction_refuses_traversal_and_non_zips(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.pdb", "x")
    with pytest.raises(ft.FinetuneInputError, match="unsafe path"):
        ft.safe_extract(bad, tmp_path / "out")
    notzip = tmp_path / "x.zip"
    notzip.write_text("nope")
    with pytest.raises(ft.FinetuneInputError, match="not a readable zip"):
        ft.safe_extract(notzip, tmp_path / "out2")


def adapter_dir(tmp_path, revision=ckpt.BUNDLE_REVISION, files=ckpt.ADAPTER_FILES):
    d = tmp_path / "adapter"
    d.mkdir(exist_ok=True)
    for name in files:
        (d / name).write_text("x")
    (d / ckpt.ADAPTER_META).write_text(json.dumps({"bundleRevision": revision}))
    return d


def bundle(tmp_path, monkeypatch, size=ckpt.BUNDLE_WEIGHTS_SIZE):
    b = tmp_path / "bundle"
    b.mkdir(exist_ok=True)
    (b / "config.json").write_text("{}")
    with (b / "model.safetensors").open("wb") as f:
        f.truncate(size)  # sparse: the real file is 1.7 GB
    monkeypatch.setattr(ckpt, "BUNDLE_DIR", b)
    return b


def test_adapter_overrides_run_on_the_bundle_and_refuse_to_fall_back(tmp_path, monkeypatch):
    b = bundle(tmp_path, monkeypatch)
    d = adapter_dir(tmp_path)
    assert rp.adapter_overrides(d) == [f"hf_ckpt_path={b}", f"adapter_path={d}", "nn.attention_type=torch", "compile_lengths=null"]
    with pytest.raises(rp.Rfd4InputError, match="different version of the base model"):
        rp.adapter_overrides(adapter_dir(tmp_path, revision="deadbeef"))
    (d / "adapter_model.safetensors").unlink()
    with pytest.raises(rp.Rfd4InputError, match="no adapter files"):
        rp.adapter_overrides(d)
    bundle(tmp_path, monkeypatch, size=10)
    with pytest.raises(rp.Rfd4ToolFailure, match="base model"):
        rp.adapter_overrides(adapter_dir(tmp_path))


def test_unconditional_input_is_the_templated_placeholder_and_lengths_are_checked(tmp_path):
    path, tags = rp.prepare_input("unconditional", str(tmp_path), min_length=80, max_length=120)
    text = Path(path).read_text()
    assert tags == ["design"] and "80-120" in text and "_entity_poly.pdbx_strand_id" in text
    with pytest.raises(rp.Rfd4InputError, match="greater than or equal"):
        rp.prepare_input("unconditional", str(tmp_path), min_length=120, max_length=80)
    with pytest.raises(rp.Rfd4InputError, match="between 20 and 1024"):
        rp.prepare_input("unconditional", str(tmp_path), min_length=5, max_length=50)
    with pytest.raises(rp.Rfd4InputError, match="needs an input file"):
        rp.prepare_input("annotated-cif", str(tmp_path))
    with pytest.raises(rp.Rfd4InputError, match="built-in RFD4-Proteina tool"):
        rp.prepare_input("binder-design", str(tmp_path))


def test_generate_overrides():
    assert rp.build_overrides("/i.cif", "/o", 8, 1, ["design"]) == [
        "inputs=/i.cif", "out_dir=/o", "num_replicates=8", "batch_size=1", "metrics_tags=[design]", "prevalidate_inputs=true"]
    assert rp.choose_batch_size(8) == 1


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(100.9, 120), (100, 120.5), (100, 1024.9), ("100.5", "120"), (19.9, 30), (100, "nan")],
)
def test_fractional_lengths_are_refused_not_truncated(tmp_path, lo, hi):
    with pytest.raises(rp.Rfd4InputError, match="must be a whole number"):
        rp.prepare_input("unconditional", str(tmp_path), min_length=lo, max_length=hi)


@pytest.mark.parametrize(("lo", "hi"), [(100.9, 120), (100, 120.5), ("100.5", 120)])
def test_the_cif_builder_refuses_fractional_lengths_too(lo, hi):
    with pytest.raises(rp.Rfd4InputError, match="must be a whole number"):
        rp.build_unconditional_cif(lo, hi)


@pytest.mark.parametrize(("lo", "hi"), [(100.0, "120"), ("100", 120.0), (20, 1024)])
def test_whole_valued_lengths_in_any_spelling_still_run(tmp_path, lo, hi):
    path, _ = rp.prepare_input("unconditional", str(tmp_path), min_length=lo, max_length=hi)
    assert f"{int(float(lo))}-{int(float(hi))}" in Path(path).read_text()
