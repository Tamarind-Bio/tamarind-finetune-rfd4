"""RFD4-Proteina design generation with a finetuned adapter: the PARTIAL port of the built-in rfd4-proteina tool.

The built-in inference driver is 15,594 lines in 21 files (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8,
run_scripts/run_rfd4_proteina.py, rfd4_proteina_*.py) with 91 settings and 13 tasks. This module ports TWO tasks and nothing else:

  unconditional   de-novo chain of minLength-maxLength residues   (build_unconditional_cif, rfd4_proteina_utils.py:188; prepare(),
                  run_rfd4_proteina.py:423)
  annotated-cif   the user's annotated CIF run as supplied, no conditions added   (run_rfd4_proteina.py:441-455)

and the adapter plumbing of rfd4_proteina_checkpoints.adapter_overrides (:66-99): the adapter runs on the merged bundle with
`nn.attention_type=torch` and `compile_lengths=null`, the `bundleRevision` in finetune_meta.json must equal the bundle's, and a
missing file or a mismatch raises (never a silent fall back to the base model). Every other task (binder-design, nanobody-design,
antibody-design, tcr-design, motif-scaffolding, enzyme-design, small-molecule-binder, dna-binder, rna-secondary-structure,
existing-structure/partial-diffusion/inverse-folding/structure-prediction/sidechain-packing, custom-conditions, score-structures),
the refolding oracle and every pass column, clustering, interface energy, developability, specificity extras, the 80 sampling
settings and the README writer are NOT ported: the model runs on the built-in tool.
"""

import glob
import os
import shutil
import subprocess
import sys

import rfd4_common as ckpt
from platform_io import whole_number
from rfd4_common import Rfd4InputError, Rfd4ToolFailure

GENERATE_BIN = "rfd4-generate"
TASKS = ("unconditional", "annotated-cif")
LENGTH_RANGE = (20, 1024)  # job_settings.js rfd4-proteina minLength / maxLength bounds
MAX_DESIGNS = 100  # the built-in website splits larger requests into several jobs; one call here is one job


def log(msg):
    print(f"[rfd4-predict] {msg}", flush=True)


# ---- ported unchanged from rfd4_proteina_utils.py (:62-206) ---------------------------------------------------------------

# Upstream ships unconditional generation as a placeholder CIF holding a single expandable
# segment and no real atoms: the length range is the only thing that varies between the three
# shipped monomer benchmarks. Templating it is how de-novo generation is reached, since a
# condition spec always requires an `input:` file.
UNCONDITIONAL_CIF_TEMPLATE = """data_{name}
#
_entry.id       {name}
_entry.author   tamarind
_entry.date     {date}
_entry.time     00:00:00
#
_entity.id                 0
_entity.type               polymer
_entity.pdbx_description   .
#
_entity_poly.entity_id                      0
_entity_poly.type                           polypeptide(L)
_entity_poly.nstd_linkage                   no
_entity_poly.nstd_monomer                   yes
_entity_poly.pdbx_seq_one_letter_code       X
_entity_poly.pdbx_seq_one_letter_code_can   X
_entity_poly.pdbx_strand_id                 A
_entity_poly.pdbx_target_identifier         ?
#
_entity_poly_seq.entity_id   0
_entity_poly_seq.hetero      n
_entity_poly_seq.mon_id      {label}
_entity_poly_seq.num         1
#
_chem_comp.id                        {label}
_chem_comp.name                      {label}
_chem_comp.type                      NON-POLYMER
_chem_comp.formula                   ?
_chem_comp.mon_nstd_parent_comp_id   ?
_chem_comp.pdbx_synonyms             ?
_chem_comp.formula_weight            ?
#
_atom_site.group_PDB                         HETATM
_atom_site.type_symbol                       X
_atom_site.label_atom_id                     UNK
_atom_site.label_alt_id                      .
_atom_site.label_comp_id                     {label}
_atom_site.label_asym_id                     A
_atom_site.label_entity_id                   0
_atom_site.label_seq_id                      1
_atom_site.pdbx_PDB_ins_code                 .
_atom_site.auth_seq_id                       1
_atom_site.auth_comp_id                      {label}
_atom_site.auth_asym_id                      A
_atom_site.auth_atom_id                      UNK
_atom_site.B_iso_or_equiv                    nan
_atom_site.occupancy                         0.0
_atom_site.pdbx_formal_charge                ?
_atom_site.annotation_expsegmax_1_residue    {hi}
_atom_site.mask_expsegmin_1_residue          True
_atom_site.mask_expsegmax_1_residue          True
_atom_site.annotation_expsegmin_1_residue    {lo}
_atom_site.condition_hbond_1_atom            0
_atom_site.condition_index-group_1_token     0
_atom_site.mask_index_1_residue              True
_atom_site.mask_coordinate_1_atom            False
_atom_site.mask_sequence_1_residue           False
_atom_site.annotation_src-component_1_atom   .
_atom_site.atom_array_index                  0
_atom_site.Cartn_x                           nan
_atom_site.Cartn_y                           nan
_atom_site.Cartn_z                           nan
_atom_site.pdbx_PDB_model_num                1
_atom_site.id                                1
#
_rfd_design.sampled_contig   {label}
#
_chem_comp_atom.comp_id                    {label}
_chem_comp_atom.atom_id                    UNK
_chem_comp_atom.type_symbol                X
_chem_comp_atom.charge                     0
_chem_comp_atom.pdbx_aromatic_flag         N
_chem_comp_atom.pdbx_leaving_atom_flag     N
_chem_comp_atom.pdbx_model_Cartn_x_ideal   nan
_chem_comp_atom.pdbx_model_Cartn_y_ideal   nan
_chem_comp_atom.pdbx_model_Cartn_z_ideal   nan
#
"""


def build_unconditional_cif(lo, hi, name="design", date="2026-01-01"):
    """Placeholder annotated CIF for de-novo generation of a chain `lo`-`hi` residues long.

    A range is resampled per design; lo == hi pins one length.
    """
    lo = whole_number(lo, "Minimum length", Rfd4InputError)
    hi = whole_number(hi, "Maximum length", Rfd4InputError)
    if lo < 1:
        raise Rfd4InputError("Minimum length must be at least 1 residue.")
    if hi < lo:
        raise Rfd4InputError(
            f"Maximum length ({hi}) must be greater than or equal to minimum length ({lo})."
        )
    return UNCONDITIONAL_CIF_TEMPLATE.format(
        name=name,
        date=date,
        label=f"{lo}-{hi}",
        lo=lo,
        hi=hi,
    )



# ---- the adapter (rfd4_proteina_checkpoints.adapter_overrides, :66-99, reading the staged adapter directory) -------------------

def adapter_overrides(adapter_dir):
    """Overrides that generate on the merged bundle with the adapter in `adapter_dir`. A selected model never falls back to the
    base silently: a missing adapter, a base mismatch or a missing bundle raises."""
    import json
    from pathlib import Path

    adapter_dir = Path(adapter_dir)
    missing = [name for name in ckpt.ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise Rfd4InputError("The selected model has no adapter files (%s missing). Pick a model from a finished "
                             "fine-tuning job." % ", ".join(missing))
    try:
        meta = json.loads((adapter_dir / ckpt.ADAPTER_META).read_text())
    except (OSError, ValueError):
        meta = None
    if not isinstance(meta, dict) or not meta.get("bundleRevision"):
        raise Rfd4InputError("The selected model does not say which base model it was trained on, so it cannot be used. "
                             "Retrain it.")
    if meta["bundleRevision"] != ckpt.BUNDLE_REVISION:
        raise Rfd4InputError("The selected model was trained on a different version of the base model than the one this "
                             "tool runs, so it cannot be used. Retrain it.")
    problem = ckpt.bundle_problem()
    if problem:
        raise Rfd4ToolFailure(problem)
    return [f"hf_ckpt_path={ckpt.BUNDLE_DIR}", f"adapter_path={adapter_dir}", "nn.attention_type=torch", "compile_lengths=null"]


# ---- the run (rfd4_proteina_utils.build_overrides, :756-790, reduced to what these two tasks use) -------------------------------

def hydra_list(values):
    """Hydra wants a bracketed list as one token."""
    return "[" + ",".join(str(v) for v in values) + "]"


def build_overrides(inputs_path, out_dir, num_designs, batch_size, tags):
    """Hydra override tokens. The grammar is key=value, never --key value."""
    return [
        f"inputs={inputs_path}",
        f"out_dir={out_dir}",
        f"num_replicates={int(num_designs)}",
        f"batch_size={int(batch_size)}",
        f"metrics_tags={hydra_list(tags)}",
        "prevalidate_inputs=true",
    ]


def choose_batch_size(num_designs, cap=1):
    """Batch size is a throughput knob, not a result knob: one design at a time, which is upstream's default (a batch of 8 at about
    1,000 tokens held about 92 GiB for generation alone and ran large targets out of memory)."""
    n = max(1, int(num_designs))
    return max(1, min(cap, n))


def prepare_input(task, workdir, annotated_cif=None, min_length=100, max_length=100):
    """The model input for the task and its metrics tags (run_rfd4_proteina.prepare, :423-455)."""
    if task == "unconditional":
        lo = whole_number(min_length, "Minimum length", Rfd4InputError)
        hi = whole_number(max_length, "Maximum length", Rfd4InputError)
        if not (LENGTH_RANGE[0] <= lo <= LENGTH_RANGE[1] and LENGTH_RANGE[0] <= hi <= LENGTH_RANGE[1]):
            raise Rfd4InputError("Minimum and maximum length must be between %d and %d residues." % LENGTH_RANGE)
        path = os.path.join(workdir, "input.cif")
        with open(path, "w") as handle:
            handle.write(build_unconditional_cif(lo, hi, name="design"))
        log(f"de-novo input: one chain of {lo}-{hi} residues")
        return path, ["design"]
    if task == "annotated-cif":
        if not annotated_cif or not os.path.isfile(annotated_cif):
            raise Rfd4InputError("The annotated-cif task needs an input file.")
        log("annotated-cif: running the uploaded file as supplied, with no conditions added")
        return str(annotated_cif), ["design"]
    raise Rfd4InputError("Task %r is not available here (this predictor serves: %s). Use the built-in RFD4-Proteina tool "
                         "for the other tasks." % (task, ", ".join(TASKS)))


def run_generate(cmd, cwd, env=None):
    """rfd4-generate, streaming; returns (exit code, the tail of its output)."""
    import collections

    tail = collections.deque(maxlen=400)
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                            bufsize=1, errors="replace", env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
    proc.stdout.close()
    return proc.wait(), "".join(tail)


def cif_to_pdb(cif_path, pdb_path):
    """Best-effort PDB companion (run_rfd4_proteina._cif_to_pdb, :1167): the CIF stays the canonical output. Returns True if written."""
    try:
        import numpy as np
        from biotite.structure.io.pdb import PDBFile
        from biotite.structure.io.pdbx import CIFFile, get_structure

        arr = get_structure(CIFFile.read(cif_path), model=1)
        # Atoms with no coordinate (hydrogens and the terminal OXT the loader adds as placeholders) cannot go in a PDB.
        unplaced = ~np.isfinite(arr.coord).all(axis=1)
        placeholder = np.isin(np.char.upper(np.asarray(arr.element, dtype=str)), ("H", "D")) | (np.asarray(arr.atom_name) == "OXT")
        if unplaced.any() and placeholder[unplaced].all():
            arr = arr[~unplaced]
        # PDB holds ONE character of chain id: renumber multi-character ids.
        ids = list(dict.fromkeys(arr.chain_id.tolist()))
        if any(len(i) > 1 for i in ids):
            import string

            pool = [c for c in string.ascii_uppercase + string.ascii_lowercase + string.digits]
            mapping = {old: pool[i % len(pool)] for i, old in enumerate(ids)}
            arr.chain_id = np.array([mapping[c] for c in arr.chain_id.tolist()])
        pdb = PDBFile()
        pdb.set_structure(arr)
        pdb.write(pdb_path)
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"collect: no .pdb copy of {os.path.basename(cif_path)} ({type(exc).__name__}: {exc})")
        return False


def sequence_of(cif_path):
    """One-letter sequence of every polymer chain, joined by ':' (the built-in's own column marks the designed chain through the
    per-atom conditioning annotation; this port reports every chain, which is the designed one for these two tasks)."""
    try:
        from biotite.sequence import ProteinSequence
        from biotite.structure import get_chains
        from biotite.structure.io.pdbx import CIFFile, get_structure

        arr = get_structure(CIFFile.read(cif_path), model=1)
        seqs = []
        for chain in get_chains(arr):
            part = arr[(arr.chain_id == chain) & (arr.atom_name == "CA") & ~arr.hetero]
            letters = []
            for res in part.res_name:
                try:
                    letters.append(ProteinSequence.convert_letter_3to1(res))
                except KeyError:
                    letters.append("X")
            if letters:
                seqs.append("".join(letters))
        return ":".join(seqs)
    except Exception as exc:  # noqa: BLE001
        log(f"collect: no sequence read from {os.path.basename(cif_path)} ({type(exc).__name__}: {exc})")
        return ""


def collect(run_dir, out_dir, task):
    """Copy the designs into out_dir/designs as rfd4_design_NNN.cif/.pdb (run_rfd4_proteina.collect, :625-665) and return one row each."""
    designs_dir = os.path.join(out_dir, "designs")
    os.makedirs(designs_dir, exist_ok=True)
    all_cifs = sorted(glob.glob(os.path.join(run_dir, "**", "*.cif"), recursive=True))
    companions = [c for c in all_cifs if "foldseek_input_chains" in c or c.endswith("_chain.cif")]
    cifs = [c for c in all_cifs if c.endswith("_generated.cif") and c not in companions]
    if not cifs:
        cifs = [c for c in all_cifs if "samples" in c and c not in companions]
        if cifs:
            log("collect: no *_generated.cif found, fell back to the broader sample filter")
    if not cifs:
        # NOT an input error: a stochastic yield outcome that a retry may fix.
        raise Rfd4ToolFailure("The model returned no structures. Try again, or run more designs.")
    rows = []
    for i, src in enumerate(cifs, start=1):
        stem = f"rfd4_design_{i:03d}"
        dst = os.path.join(designs_dir, stem + ".cif")
        shutil.copy(src, dst)
        wrote_pdb = cif_to_pdb(dst, os.path.join(designs_dir, stem + ".pdb"))
        seq = sequence_of(dst)
        rows.append({
            "design_id": stem,
            "task": task,
            "output_pdb": f"designs/{stem}.pdb" if wrote_pdb else "",
            "output_cif": f"designs/{stem}.cif",
            "sequence": seq,
            "length": len(seq.replace(":", "")),
        })
    log(f"collected {len(rows)} designs")
    return rows

