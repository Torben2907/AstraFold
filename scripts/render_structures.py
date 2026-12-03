"""
Ray-traced renders of predicted RNA structures against their native, in the style of
the ARES figures (Townshend et al., Science 2021): see astrafold/render.py.

    # each prediction (blue) superposed on the native (green), one panel per sample
    python3 scripts/render_structures.py \\
        --native results/<run>/natives/3skt_B/<label>.pdb \\
        --pred results/<run>/structures/flow/3skt_B/Sample_{0,1,2}.pdb \\
        --out 3skt_B.png

    # native and predictions in grey, nucleotides coloured by base-pair status:
    # green = native pair formed, red = non-native pair
    python3 scripts/render_structures.py --color-by pairs --native ... --pred ... --out ...

Predictions and native are matched by residue number (both numbered 1..N, as written
by `inference.py` and `compare_samplers.py --write-structures`) and superposed on
their C1' atoms. Each panel is labelled with the C1' RMSD and TM-score. All panels
share the camera, oriented on the native.

Needs PyMOL: conda install -c conda-forge pymol-open-source=3.1.0
"""

import argparse
import sys
from pathlib import Path

import gemmi
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from astrafold import render
from astrafold.data import base_constants as rc
from astrafold.metrics import _superpose, tm_score

try:  # on feat/base-pair-tokens
    from astrafold.data.base_pairs import annotate_base_pairs
except ImportError:  # same rule, kept with the notebooks until then
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
    from contact_token_utils import annotate_base_pairs

C1 = rc.atom_order["C1'"]


def read_atoms(pdb: str, n: int | None = None):
    """Sequence, atoms [N, 28, 3] and atom mask [N, 28] of the first chain, residue
    number k at index k - 1 (unresolved residues: 'N', all atoms masked)."""
    chain = gemmi.read_pdb_string(pdb)[0][0]
    n = n or max(r.seqid.num for r in chain)
    sequence = ["N"] * n
    atoms = np.zeros((n, 28, 3))
    mask = np.zeros((n, 28), bool)
    for residue in chain:
        i = residue.seqid.num - 1
        name = residue.name.strip()
        if not 0 <= i < n or name not in "ACGU":
            continue
        sequence[i] = name
        for atom in residue:
            if atom.name in rc.atom_order:
                atoms[i, rc.atom_order[atom.name]] = atom.pos.tolist()
                mask[i, rc.atom_order[atom.name]] = True
    return "".join(sequence), atoms, mask


def pairs_of(sequence, atoms, mask):
    """Base-pair partners [N] (-1 = unpaired); unknown residues never pair."""
    known = np.array([nt != "N" for nt in sequence])
    seq = "".join(nt if nt != "N" else "A" for nt in sequence)
    pairs = annotate_base_pairs(seq, atoms, mask & known[:, None])
    pairs[~known] = -1
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--native", required=True, help="native PDB, residues 1..N")
    parser.add_argument("--pred", nargs="+", required=True, help="predicted PDB files")
    parser.add_argument("--out", required=True, help="output image (.png)")
    parser.add_argument("--color-by", choices=("overlay", "pairs"), default="overlay")
    parser.add_argument("--size", nargs=2, type=int, default=(800, 600),
                        metavar=("W", "H"), help="pixels per panel")
    parser.add_argument("--fill", type=float, default=0.92,
                        help="share of the panel the structures fill (default 0.92)")
    parser.add_argument("--scale", type=int, default=2,
                        help="ray-trace at this multiple of --size and downsample (default 2)")
    parser.add_argument("--no-labels", action="store_true")
    args = parser.parse_args()

    native = Path(args.native).read_text()
    seq, nat_atoms, nat_mask = read_atoms(native)
    nat_c1_mask = nat_mask[:, C1]
    preds = []
    for path in args.pred:
        pdb = render.superpose_pdb(Path(path).read_text(), native)
        _, atoms, mask = read_atoms(pdb, len(seq))
        common = nat_c1_mask & mask[:, C1]
        x, y = atoms[common, C1], nat_atoms[common, C1]
        rot, shift = _superpose(x, y)
        rmsd = float(np.sqrt((((x @ rot.T + shift) - y) ** 2).sum(-1).mean()))
        preds.append((Path(path).stem, pdb, atoms, mask, rmsd, tm_score(x, y)))

    size = tuple(args.size)
    view = render.view_of([native] + [p[1] for p in preds], size, fill=args.fill)
    panels = []
    if args.color_by == "overlay":
        for name, pdb, *_, rmsd, tm in preds:
            image = render.render([render.Layer(native, render.NATIVE_COLOR),
                                   render.Layer(pdb, render.PRED_COLOR)], view, size,
                                  scale=args.scale)
            panels.append((image, f"{name}\nRMSD {rmsd:.1f} Å, TM {tm:.2f}"))
    else:
        true_pairs = pairs_of(seq, nat_atoms, nat_mask)
        colors = render.pair_colors(true_pairs, true_pairs)
        image = render.render([render.Layer(native, render.GREY, colors, rings=True)],
                              view, size, scale=args.scale)
        panels.append((image, f"native\n{(true_pairs >= 0).sum() // 2} base pairs"))
        for name, pdb, atoms, mask, rmsd, tm in preds:
            pred_pairs = pairs_of(seq, atoms, mask)
            colors = render.pair_colors(pred_pairs, true_pairs)
            n_right = sum(c == render.CORRECT_COLOR for c in colors.values()) // 2
            n_wrong = sum(c == render.WRONG_COLOR for c in colors.values()) // 2
            image = render.render([render.Layer(pdb, render.GREY, colors, rings=True)],
                                  view, size, scale=args.scale)
            text = (f"{name}\nRMSD {rmsd:.1f} Å, TM {tm:.2f}\n"
                    f"pairs: {n_right} native, {n_wrong} non-native")
            panels.append((image, text))

    images = [im if args.no_labels else render.label(im, text) for im, text in panels]
    Image.fromarray(render.hstack(images)).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
