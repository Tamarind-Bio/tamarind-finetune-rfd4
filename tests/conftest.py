"""Fixtures are generated here, in code: example and test data files are never committed to this repo."""

import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ATOMS = (" N  ", " CA ", " C  ", " O  ")


def pdb_text(n_residues=8, shift=0.0, ligand=True):
    """A synthetic poly-alanine chain along x (not a real protein) plus one two-atom HETATM ligand, in PDB format."""
    lines, serial = [], 0
    for r in range(n_residues):
        for k, name in enumerate(ATOMS):
            serial += 1
            x, y, z = 3.8 * r + 0.4 * k, shift + 0.3 * k, 0.5 * (r % 2)
            lines.append(f"ATOM  {serial:5d} {name} ALA A{r + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name.strip()[0]:>2s}")
    if ligand:
        for k, name in enumerate((" C1 ", " C2 ")):
            serial += 1
            lines.append(f"HETATM{serial:5d} {name} LIG B{1:4d}    {3.8 * n_residues + 2 + 1.5 * k:8.3f}{shift:8.3f}{0.0:8.3f}  1.00  0.00           C")
    lines.append("END")
    return "\n".join(lines) + "\n"


@pytest.fixture
def structures_zip(tmp_path):
    path = tmp_path / "structures.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i in range(12):
            z.writestr(f"set/s{i:02d}.pdb", pdb_text(8 + i % 3, shift=0.1 * i))
        z.writestr("set/readme.txt", "not a structure")
        z.writestr("set/broken.pdb", "this is not a pdb file\n")
    return path
