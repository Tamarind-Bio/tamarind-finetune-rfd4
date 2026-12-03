"""config.json is the only declaration of this tool (no @tm decorators, see README): keep it consistent with the code and with the
limits the platform enforces (tamarind-website custom_tool_finetune.py at the contract pin)."""

import ast
import json
import re
from pathlib import Path

import train

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
FINETUNE = CONFIG["finetune"]
MEMORY = {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi", "96Gi", "180Gi"}
GPUS = {"T4", "L4", "L40S", "A100"}
RESERVED = {"model", "modelId", "baseModel", "trainingJob", "task"}
NAME_OK = re.compile(r"^[A-Za-z0-9_./:-]{1,100}$")


def test_resources_are_platform_valid():
    assert CONFIG["gpuType"] in GPUS and CONFIG["memory"] in MEMORY and 1 <= CONFIG["cpu"] <= 8  # the built-in's cpu 12 is not valid
    assert CONFIG["homeDiskGi"] <= 50 and 0 < FINETUNE["timeoutHours"] <= 24
    assert FINETUNE["predictor"]["gpuType"] in GPUS and FINETUNE["predictor"]["memory"] in MEMORY


def test_hyperparameters_match_the_built_in_form_and_the_code_defaults():
    hp = FINETUNE["hyperparameters"]
    assert {k: v["default"] for k, v in hp.items()} == train.DEFAULTS
    assert (hp["numSteps"]["min"], hp["numSteps"]["max"]) == (10, 2000)
    assert (hp["learningRate"]["min"], hp["learningRate"]["max"]) == (1e-6, 1e-3)
    assert hp["loraRank"]["options"] == ["4", "8", "16", "32"]
    assert hp["designTaskPreset"]["options"] == ["ligand-pocket", "protein-binder"]
    assert not RESERVED & set(hp) and len(hp) <= 50


def hooks_objective():
    """tm_hooks.OBJECTIVE, read from the source: importing tm_hooks needs lightning, which CI does not install."""
    for node in ast.parse((ROOT / "tm_hooks.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "OBJECTIVE":
            return ast.literal_eval(node.value)
    raise AssertionError("tm_hooks.OBJECTIVE not found")


def test_objective_and_plots():
    assert (FINETUNE["objective"]["metric"], FINETUNE["objective"]["mode"]) == hooks_objective()
    assert len(FINETUNE["plots"]) <= 12
    for plot in FINETUNE["plots"]:
        assert NAME_OK.match(plot["metric"])
        if plot["type"] == "scatter":
            assert plot["x"] in FINETUNE["hyperparameters"]


def test_predictor_inputs_and_outputs():
    inputs = FINETUNE["predictor"]["inputs"]
    names = [i["name"] for i in inputs]
    assert len(names) == len(set(names)) and not RESERVED & set(names)  # `task` is reserved: the dropdown is `designTask`
    assert {i["name"] for i in CONFIG["inputs"]} == {"trainingDataFile"}
    pattern = re.compile(r"^[A-Za-z0-9_\-*?][A-Za-z0-9._\-*?]*(?:/[A-Za-z0-9_\-*?][A-Za-z0-9._\-*?]*)*$")
    outputs = FINETUNE["predictor"]["producedOutputs"]
    assert all(pattern.match(o["path"]) for o in outputs)
    primary = [o for o in outputs if o.get("primary")]
    assert [o["path"] for o in primary] == ["predictions.csv"]
    import rfd4_predict

    assert rfd4_predict.TASKS == tuple(inputs[0]["options"])


def test_no_tm_decorators_so_the_build_does_not_compare_the_block_with_them():
    for path in ROOT.glob("*.py"):
        assert not re.search(r"^\s*@(tm|tamarind)\.(training_run|predictor|evaluator|splitter)\b", path.read_text(), re.MULTILINE), path.name
