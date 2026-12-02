"""RFD4-Proteina LoRA finetune driver: settings, training-zip handling, structure normalisation, Hydra overrides.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, run_scripts/run_rfd4_finetune.py (467 lines). Copied
unchanged: the settings validation (`settings_from_env`, now also `settings_from_values`), `safe_extract`, `find_structures`,
`example_ids`, the structure readers and `prepare_structures`, `write_parquet`, `training_failure`, `finetune_meta`.
Changed (each marked "Tamarind port"): `train_overrides` (bundle path, the tm_hooks callback, upstream checkpointing off),
`main` (now `run`, driven by train.py), and the adapter export (the callback writes it from the live model every epoch that
improves, so export_adapter and find_last_checkpoint are gone).
"""

import errno
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import rfd4_common as ckpt
from rfd4_common import Rfd4InputError

# Fixed, never read from the environment: a submission's settings are exported as env vars, and these name what gets executed.
RFD4_ROOT = str(ckpt.RFD4_ROOT)
TRAIN_BIN = "rfd4-train"  # Tamarind port: the image installs upstream system-wide (the built-in used /opt/rfd4/.venv)
# The native walkthrough's experiment: it supplies the training dataset slot and the optimizer. The model config comes from the
# merged bundle (hf_ckpt_path), which is why the same experiment cannot be pointed at the baked native checkpoint.
EXPERIMENT = "tutorial/finetune_test_dataset"

# Form choice -> native design-task preset. Every entry was run on plain structures; `ig_design` needs per-atom `ig_region` labels no plain upload has.
PRESETS = {
    "ligand-pocket": "plinder_tasks",
    "protein-binder": "ppi_motif_scaffold_with_tip_atom",
}
PRESET_LABELS = {"ligand-pocket": "Ligand pockets", "protein-binder": "Protein binders"}
DEFAULT_PRESET = "ligand-pocket"
RANKS = (4, 8, 16, 32)
DEFAULT_RANK = 8
STEPS_RANGE = (10, 2000)
DEFAULT_STEPS = 500
LR_RANGE = (1e-6, 1e-3)
DEFAULT_LR = 5e-5
STEPS_PER_EPOCH = 50
RECOMMENDED_MIN_STRUCTURES = 10

STRUCTURE_SUFFIXES = (".cif", ".mmcif", ".pdb")
MAX_MEMBERS = 20000
MAX_UNZIPPED_BYTES = 4 * 1024 ** 3
MAX_STRUCTURES = 5000
MAX_TOKENS = 5000  # the trainer crops every example to 256 tokens; this only turns away complexes too big to read in reasonable time


class FinetuneInputError(Rfd4InputError):
    """An input-owned refusal: the message reaches the customer through the TamarindInputError marker."""


def log(msg):
    print(f"[rfd4-finetune] {msg}", flush=True)


# ---- settings -----------------------------------------------------------------------------------------------------------

def _blank(raw):
    return raw is None or str(raw).strip().lower() in ("", "none", "null")


def _to_int(raw, label, lo, hi, default):
    if _blank(raw):
        return default
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise FinetuneInputError("%s must be a whole number (got %r)." % (label, str(raw).strip())) from None
    if not math.isfinite(value) or value != int(value):
        raise FinetuneInputError("%s must be a whole number (got %s)." % (label, str(raw).strip()))
    value = int(value)
    if not lo <= value <= hi:
        raise FinetuneInputError("%s must be between %d and %d (got %d)." % (label, lo, hi, value))
    return value


def _to_float(raw, label, lo, hi, default):
    if _blank(raw):
        return default
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise FinetuneInputError("%s must be a number (got %r)." % (label, str(raw).strip())) from None
    if not (lo <= value <= hi) or math.isnan(value):
        raise FinetuneInputError("%s must be between %g and %g (got %g)." % (label, lo, hi, value))
    return value


def settings_from_env(env=None):
    """Validated settings plus the schedule derived from them. Every refusal names the setting and the allowed range."""
    return settings_from_values((env if env is not None else os.environ).get)


def settings_from_values(g):
    """`settings_from_env` over any getter (name -> raw value or None); Tamarind port: train.py passes the platform's typed values."""
    # A fixed menu, so the refusal lists the choices; the wide range only keeps a typo like 1e9 from reaching the menu check.
    rank = _to_int(g("loraRank"), "LoRA Rank", 1, 4096, DEFAULT_RANK)
    if rank not in RANKS:
        raise FinetuneInputError("LoRA Rank must be one of %s (got %d)." % (", ".join(map(str, RANKS)), rank))
    steps = _to_int(g("numSteps"), "Training Steps", STEPS_RANGE[0], STEPS_RANGE[1], DEFAULT_STEPS)
    lr = _to_float(g("learningRate"), "Learning Rate", LR_RANGE[0], LR_RANGE[1], DEFAULT_LR)
    preset = ("" if _blank(g("designTaskPreset")) else str(g("designTaskPreset")).strip()) or DEFAULT_PRESET
    if preset not in PRESETS:
        raise FinetuneInputError("Design Tasks must be one of %s (got %r)." % (", ".join(PRESETS), preset))
    epochs = math.ceil(steps / STEPS_PER_EPOCH)
    steps_per_epoch = math.ceil(steps / epochs)
    return {
        "loraRank": rank, "loraAlpha": 2 * rank, "learningRate": lr, "designTaskPreset": preset,
        "designTaskConfig": PRESETS[preset], "numSteps": steps_per_epoch * epochs,
        "stepsPerEpoch": steps_per_epoch, "maxEpochs": epochs,
    }


# ---- the training zip ----------------------------------------------------------------------------------------------------

def _hidden(name):
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return any(p == "__MACOSX" or p.startswith("._") or p.startswith(".") for p in parts)


def safe_extract(zip_path, dest, max_members=MAX_MEMBERS, max_bytes=MAX_UNZIPPED_BYTES):
    """Unzip into `dest`, refusing absolute paths, `..` traversal, a zip bomb or something that is not a zip."""
    dest = os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    try:
        archive = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise FinetuneInputError("The training data is not a readable zip file (%s). Upload a .zip of PDB or CIF "
                                 "structures." % type(exc).__name__) from None
    with archive:
        members = archive.infolist()
        if len(members) > max_members:
            raise FinetuneInputError("The training zip holds %d entries; the limit is %d." % (len(members), max_members))
        if sum(m.file_size for m in members) > max_bytes:
            raise FinetuneInputError("The training zip expands to more than %d GB." % (max_bytes // 1024 ** 3))
        for member in members:
            name = member.filename
            if not name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
                raise FinetuneInputError("The training zip has an unsafe path (%r)." % name)
            target = os.path.normpath(os.path.join(dest, name))
            if not (target == dest or target.startswith(dest + os.sep)):
                raise FinetuneInputError("The training zip has an unsafe path (%r)." % name)
        try:
            for member in members:
                if member.is_dir() or _hidden(member.filename):
                    continue
                archive.extract(member, dest)
        except (RuntimeError, zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as exc:
            # an encrypted member, a bad CRC or an unsupported compression: the upload's problem, not the tool's
            raise FinetuneInputError("The training zip could not be extracted (%s). It may be encrypted or damaged: "
                                     "re-create it and upload again." % str(exc)[:120]) from None
        except OSError as exc:
            if exc.errno != errno.ENAMETOOLONG:
                raise  # a full disk or a permission fault is the platform's, not the upload's
            raise FinetuneInputError("A file or folder name in the training zip is too long for the filesystem. Shorten "
                                     "the names, re-create the zip and upload again.") from None
    return dest


def find_structures(root):
    found = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in STRUCTURE_SUFFIXES and not _hidden(str(path.relative_to(root))):
            found.append(path)
    return found


def example_ids(paths):
    """One safe, unique id per structure: its file stem, with a counter when two files share one."""
    seen, out = {}, []
    for path in paths:
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("._") or "structure"
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else "%s_%d" % (base, seen[base]))
    return out


# ---- reading structures (biotite is only in the rfd4 venv, so it is imported here and tests pass their own) -------------

_EXTRA_FIELDS = ["b_factor", "occupancy", "charge"]
# Conditioning columns another design run writes into a CIF; left in they fail training. `atom_array_index` is not one (every AtomWorks CIF has it).
_ANNOTATION_PREFIXES = ("mask_", "condition_", "annotation_")


def annotation_columns(columns):
    return [c for c in columns if c.startswith(_ANNOTATION_PREFIXES)]


def has_annotations(path):
    """True for a CIF whose atom_site carries conditioning annotations from another design run."""
    if Path(path).suffix.lower() == ".pdb":
        return False
    from biotite.structure.io import pdbx

    return bool(annotation_columns(list(pdbx.CIFFile.read(str(path)).block["atom_site"].keys())))


def _read_atoms(path):
    from biotite.structure.io import pdb, pdbx

    if Path(path).suffix.lower() == ".pdb":
        return pdb.PDBFile.read(str(path)).get_structure(model=1, include_bonds=True, extra_fields=_EXTRA_FIELDS)
    return pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1, include_bonds=True, extra_fields=_EXTRA_FIELDS)


def count_tokens(atoms):
    """Polymer residues plus ligand atoms, the unit the model tokenizes in; waters do not count."""
    import biotite.structure as struc

    atoms = atoms[atoms.res_name != "HOH"]
    if atoms.array_length() == 0:
        return 0
    starts = struc.get_residue_starts(atoms)
    polymer = int((~atoms.hetero[starts]).sum())
    return polymer + int(atoms.hetero.sum())


def normalize_residue_numbers(atoms):
    """Give the residues of a chain the numbering the trainer's loader needs; returns (atoms, residues renumbered).

    The loader refuses a chain whose residue numbers go down (waters aside), and merges two residues that share a number, which
    is what an insertion code (184 and 184A) becomes. It then trains on another structure instead. PDB entries do both: an ion
    or ligand is listed after higher-numbered residues (calcium 480, then a ligand numbered 1), and antibody, thrombin and
    protease numbering carries insertion codes. Such a chain is renumbered in file order, each residue taking the previous
    number plus the step it had (at least 1), so polymer gaps survive: the loader reads a gap as a missing stretch and two
    residues numbered side by side as bonded. A chain without either problem is left as given.
    """
    import biotite.structure as struc
    import numpy as np

    atoms = atoms.copy()
    changed = 0
    for chain in dict.fromkeys(atoms.chain_id.tolist()):
        mask = atoms.chain_id == chain
        part = atoms[mask]
        starts = struc.get_residue_starts(part)
        ids = part.res_id[starts]
        if not (np.diff(ids[part.res_name[starts] != "HOH"]) <= 0).any():
            continue
        new = ids.copy()
        for k in range(1, len(ids)):
            new[k] = new[k - 1] + max(1, ids[k] - ids[k - 1])
        sizes = np.diff(np.append(starts, part.array_length()))
        atoms.res_id[mask] = np.repeat(new, sizes)
        if "ins_code" in atoms.get_annotation_categories():
            atoms.ins_code[mask] = ""
        changed += int(((new != ids) & (part.res_name[starts] != "HOH")).sum())
    return atoms, changed


def write_cif(atoms, dest, name):
    from biotite.structure.io import pdbx

    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, atoms, data_block=name, include_bonds=True)
    cif.write(str(dest))


def prepare_structures(paths, ids, cif_dir, read=_read_atoms, tokens=count_tokens, write=write_cif, annotated=has_annotations,
                       normalize=normalize_residue_numbers):
    """Normalize every structure to a CIF in `cif_dir`. Returns (rows, skipped) with a plain-words reason per skip.

    A PDB is converted, a CIF carrying another run's conditioning annotations is rewritten without them, a CIF with residue
    numbers the trainer cannot read (going down, or shared through insertion codes) is rewritten renumbered, and any other CIF
    is copied as given. A row's `stripped` says the annotations were removed (the parquet takes only its own columns).
    """
    os.makedirs(cif_dir, exist_ok=True)
    rows, skipped = [], []
    for path, ident in zip(paths, ids):
        try:
            atoms, renumbered = normalize(read(path))
            n_tokens = tokens(atoms)
            strip = annotated(path)
        except Exception as exc:  # a malformed file is the customer's to fix, one bad file must not sink the job
            skipped.append({"file": path.name, "reason": "could not be read (%s)" % type(exc).__name__})
            continue
        if n_tokens == 0:
            skipped.append({"file": path.name, "reason": "has no atoms"})
            continue
        if n_tokens > MAX_TOKENS:
            skipped.append({"file": path.name, "reason": "has %d tokens; the limit is %d" % (n_tokens, MAX_TOKENS)})
            continue
        dest = Path(cif_dir) / (ident + ".cif")
        if renumbered:
            log("%s: renumbered %d residue(s) listed out of order or sharing a number, which the trainer cannot read" % (path.name, renumbered))
        if path.suffix.lower() == ".pdb" or strip or renumbered:
            write(atoms, dest, ident)
        else:
            shutil.copyfile(path, dest)
        rows.append({"example_id": ident, "path": dest.name, "n_tokens": n_tokens, "stripped": bool(strip)})
    return rows, skipped


def write_parquet(rows, dest):
    import pandas as pd

    pd.DataFrame(rows, columns=["example_id", "path", "n_tokens"]).to_parquet(str(dest), index=False)
    return str(dest)


# ---- training ------------------------------------------------------------------------------------------------------------

def train_overrides(s, parquet, cif_dir, out_dir):
    """Hydra overrides for `rfd4-train`. Every key was composed (`--cfg job`) and run in the pinned image."""
    return [
        "experiment=" + EXPERIMENT,
        "hf_ckpt_path=%s" % ckpt.BUNDLE_DIR, "pretrain_ckpt_path=null",
        "lora.r=%d" % s["loraRank"], "lora.lora_alpha=%d" % s["loraAlpha"],
        # The fused kernel refuses an adapter; batch 1 is what fits a 24 GB card at the 256-token crop (4 did not).
        "nn.attention_type=torch", "dataloaders.batch_size=1",
        "opt.lr=%r" % s["learningRate"], "opt.steps_per_epoch=%d" % s["stepsPerEpoch"], "opt.max_epochs=%d" % s["maxEpochs"],
        "design_tasks/presets@datasets.train.test_dataset.dataset.transform.design_tasks=%s" % s["designTaskConfig"],
        "datasets.train.test_dataset.dataset.data=%s" % parquet,
        "datasets.train.test_dataset.dataset.loader.base_path=%s" % cif_dir,
        # Validation is generation on the tutorial's monomers: about 90 s per epoch on an L4 and nothing the customer asked for.
        "~datasets.val.unconditional",
        "+single=true", "log.log_wandb=false", "out_dir=%s" % out_dir, "run_name_=rfd4_finetune",
        # Tamarind port: the driver gave the trainer no logger, so nothing was persisted. This callback (tm_hooks.py, /app on
        # PYTHONPATH) reports train/* and writes the adapter checkpoints; `instantiate_callbacks` takes any added key.
        "+callbacks.tamarind._target_=tm_hooks.TamarindCallback",
        # Tamarind port: upstream's own checkpointing is off. The built-in kept a full last.ckpt (denoiser, autoencoder, optimizer)
        # only to export the adapter after the run; tm_hooks writes the adapter itself, so the 1.7 GB file is never needed.
        "log.checkpoint=false",
    ]


def run_streaming(cmd, cwd, env=None):
    import collections

    tail = collections.deque(maxlen=400)
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                            bufsize=1, errors="replace", env=env)
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
    proc.stdout.close()
    return proc.wait(), "".join(tail)


_STAGE_FAILURE = re.compile(r"Transforms failed at stage `([^`]+)`: ([^\n|]+)")


def training_failure(tail, preset):
    """An input-owned message when the run's TERMINAL failure is a structure that could not be prepared for the design tasks, else None.

    Only the final failure counts: a healthy run logs the same stage line for every sample it retries with another draw, so a
    later out-of-memory or model error must keep its place in the log for the worker's retry ladder.
    """
    text = tail or ""
    start = text.rfind("Error executing job")
    if start < 0:
        start = text.rfind("Traceback (most recent call last)")
    terminal = text[start:] if start >= 0 else ""
    if re.search(r"OutOfMemoryError|CUDA out of memory", terminal):
        return None
    found = _STAGE_FAILURE.findall(terminal)
    if not found:
        return None
    stage, detail = found[-1]
    return ("Training stopped because a structure could not be prepared for the %s design tasks (%s: %s). Check that every "
            "structure suits them, or choose another Design Tasks option." % (
                PRESET_LABELS.get(preset, preset), stage.strip(), detail.strip().rstrip(".")))


def finetune_meta(s, n_structures, skipped, n_stripped=0):
    return {
        "bundleRevision": ckpt.BUNDLE_REVISION, "baseCheckpoint": ckpt.GENERAL, "trainer": "rfd4-train",
        "loraRank": s["loraRank"], "loraAlpha": s["loraAlpha"], "numSteps": s["numSteps"],
        "learningRate": s["learningRate"], "designTaskPreset": s["designTaskPreset"],
        "designTaskConfig": s["designTaskConfig"], "numStructures": n_structures, "strippedAnnotations": n_stripped,
        "skipped": skipped[:50],
    }


def prepare_training_set(zip_path, work):
    """The built-in main() up to the trainer: unzip, find structures, normalise to CIF, write the parquet.

    Returns (settings-independent) rows, skipped, parquet path, cif dir, n_stripped."""
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    stage = safe_extract(zip_path, os.path.join(work, "stage"))
    structures = find_structures(stage)
    if not structures:
        raise FinetuneInputError("The training zip holds no .pdb, .cif or .mmcif files. Upload a zip of structures.")
    if len(structures) > MAX_STRUCTURES:
        raise FinetuneInputError("The training zip holds %d structures; the limit is %d." % (len(structures), MAX_STRUCTURES))
    cif_dir = os.path.join(work, "cifs")
    rows, skipped = prepare_structures(structures, example_ids(structures), cif_dir)
    for item in skipped:
        log("skipped %s: %s" % (item["file"], item["reason"]))
    n_stripped = sum(1 for r in rows if r.get("stripped"))
    if n_stripped:
        log("removed the conditioning annotations another design run left in %d of %d structures" % (n_stripped, len(rows)))
    if not rows:
        raise FinetuneInputError("No structure in the zip could be used: %s." % "; ".join(
            "%s %s" % (i["file"], i["reason"]) for i in skipped[:5]))
    if len(rows) < RECOMMENDED_MIN_STRUCTURES:
        log("only %d usable structures (%d or more is recommended); the adapter may overfit them" % (
            len(rows), RECOMMENDED_MIN_STRUCTURES))
    parquet = write_parquet(rows, os.path.join(work, "systems.parquet"))
    return rows, skipped, parquet, cif_dir, n_stripped


def run_training(settings, parquet, cif_dir, run_dir, env):
    """`rfd4-train` on the baked bundle; raises FinetuneInputError for an input-owned failure, RuntimeError otherwise."""
    code, tail = run_streaming([TRAIN_BIN] + train_overrides(settings, parquet, cif_dir, run_dir), RFD4_ROOT, env)
    if code != 0:
        friendly = training_failure(tail, settings["designTaskPreset"])
        if friendly:
            raise FinetuneInputError(friendly)
        # No input marker otherwise: an out-of-memory or a model error keeps its place in the log.
        raise RuntimeError("rfd4-train exited %d" % code)
