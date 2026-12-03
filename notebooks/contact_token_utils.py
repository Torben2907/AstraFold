"""
Helpers for 1.0-th-contact-token-exploration.ipynb: loading targets with their native
structure, recording sampler trajectories, base-pair annotation and plotting.
"""

from dataclasses import dataclass
from pathlib import Path

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from astrafold.data import base_constants as rc
from astrafold.data.all_atom import to_atom28_rna
from astrafold.data.contacts import CONTACT, MASK, NO_CONTACT, make_contact_tokens
from astrafold.data.nucleic_acid import to_pdb
from astrafold.data.sequence import normalize_sequence, read_fasta, sequence_features
from astrafold.metrics import _superpose, tm_score
from astrafold.native_targets import find_native_files, map_native

C1 = rc.atom_order["C1'"]

# Colours shared by all figures: grey = masked, green = correct, red = wrong.
MASKED_COLOR = "#d9d9d9"
CORRECT_COLOR = "#4daf4a"
WRONG_COLOR = "#e41a1c"
MISSED_COLOR = "#bdbdbd"


# --------------------------------------------------------------------------- targets


@dataclass
class Target:
    """One RNA with its native structure, on the indices of `sequence`."""

    name: str
    split: str
    sequence: str
    c1: np.ndarray  # [N, 3] native C1' coordinates
    mask: np.ndarray  # [N] True where the native residue is resolved
    atoms: np.ndarray  # [N, 28, 3] native atoms (atom order of base_constants)
    atom_mask: np.ndarray  # [N, 28]
    tokens: np.ndarray  # [N] native contact tokens
    pairs: np.ndarray  # [N] native base-pair partner, -1 = unpaired


def _native_atoms(native, sequence: str) -> tuple[np.ndarray, np.ndarray]:
    """[N, 28, 3] atoms of a mapped native (see astrafold.native_targets)."""
    structure = gemmi.read_structure(str(native.path))
    structure.remove_hydrogens()
    structure.remove_alternative_conformations()
    by_id = {(r.seqid.num, r.seqid.icode): r for r in structure[0][native.chain]}
    n = len(sequence)
    atoms = np.zeros((n, 28, 3), dtype=np.float32)
    atom_mask = np.zeros((n, 28), dtype=bool)
    for i, seqid in native.residues.items():
        for atom in by_id[seqid]:
            if atom.name in rc.atom_order:
                k = rc.atom_order[atom.name]
                atoms[i, k] = (atom.pos.x, atom.pos.y, atom.pos.z)
                atom_mask[i, k] = True
    return atoms, atom_mask


def load_fasta_target(fasta, natives_dir, name, split, data_cfg) -> Target:
    """A benchmark target (FASTA record + native file), scored on its first native."""
    sequence = normalize_sequence(dict(read_fasta(fasta))[name])
    native = map_native(sequence, find_native_files(Path(natives_dir), name)[0])
    atoms, atom_mask = _native_atoms(native, sequence)
    return _make_target(name, split, sequence, native.c1, native.mask, atoms,
                        atom_mask, data_cfg)


def load_csv_target(dataset, name, split, data_cfg) -> Target:
    """A processed training/validation example; atoms are rebuilt from the frames."""
    idx = int(np.flatnonzero(dataset.csv.pdb_name.values == name)[0])
    ex = dataset[idx]
    sequence = "".join(rc.restypes[a] for a in np.asarray(ex["aatype"]))
    feats = sequence_features(sequence)
    atoms = to_atom28_rna(
        torch.as_tensor(ex["trans_1"]).float(),
        torch.as_tensor(ex["rotmats_1"]).float(),
        feats["aatype"],
        torch.as_tensor(ex["torsion_angles_sin_cos"])[:, :9].float(),
        feats["atom28_to_atom23"],
        feats["atom28_mask"],
    ).numpy()
    mask = np.asarray(ex["res_mask"]).astype(bool)
    atom_mask = feats["atom28_mask"].numpy().astype(bool) & mask[:, None]
    c1 = np.asarray(ex["trans_1"], dtype=np.float32)
    return _make_target(name, split, sequence, c1, mask, atoms, atom_mask, data_cfg)


def _make_target(name, split, sequence, c1, mask, atoms, atom_mask, data_cfg):
    tokens = make_contact_tokens(
        torch.from_numpy(c1),
        torch.from_numpy(mask),
        data_cfg.contact_distance_threshold,
        data_cfg.contact_minimum_sequence_separation,
    ).numpy()
    pairs = annotate_base_pairs(sequence, atoms, atom_mask)
    return Target(name, split, sequence, c1, mask, atoms, atom_mask, tokens, pairs)


# ------------------------------------------------------------------ base pairs (2D)

# Same rule and constants as astrafold/data/base_pairs.py on feat/base-pair-tokens:
# canonical pairs whose C1' atoms are a base-pair distance apart and whose purine N1
# faces the pyrimidine N3.
CANONICAL_PAIRS = ("AU", "UA", "GC", "CG", "GU", "UG")
MIN_PAIR_SEPARATION = 4
MAX_WC_N1_N3_DISTANCE = 3.6
MAX_GU_N1_N3_DISTANCE = 5.0
C1_DISTANCE_RANGE = (9.0, 12.0)


def annotate_base_pairs(sequence, atoms, atom_mask) -> np.ndarray:
    """Partner index per nucleotide [N] (-1 = unpaired), greedy by N1-N3 distance."""
    n = len(sequence)
    idx = np.arange(n)
    codes = np.array(["ACGU".index(nt) for nt in sequence])
    is_purine = np.isin(codes, [0, 2])
    key_atom = np.where(is_purine, rc.atom_order["N1"], rc.atom_order["N3"])
    key = atoms[idx, key_atom]
    c1 = atoms[:, C1]
    resolved = atom_mask[idx, key_atom].astype(bool) & atom_mask[:, C1].astype(bool)

    key_dist = np.linalg.norm(key[:, None] - key[None], axis=-1)
    c1_dist = np.linalg.norm(c1[:, None] - c1[None], axis=-1)
    pair_names = np.char.add(np.array(list(sequence))[:, None], np.array(list(sequence))[None])
    canonical = np.isin(pair_names, CANONICAL_PAIRS)
    is_gu = np.isin(pair_names, ("GU", "UG"))
    max_key = np.where(is_gu, MAX_GU_N1_N3_DISTANCE, MAX_WC_N1_N3_DISTANCE)
    candidate = (
        canonical
        & (np.abs(idx[:, None] - idx[None]) >= MIN_PAIR_SEPARATION)
        & resolved[:, None]
        & resolved[None]
        & (c1_dist > C1_DISTANCE_RANGE[0])
        & (c1_dist < C1_DISTANCE_RANGE[1])
        & (key_dist < max_key)
    )
    pairs = np.full(n, -1)
    ii, jj = np.nonzero(np.triu(candidate, 1))
    for k in np.argsort(key_dist[ii, jj], kind="stable"):
        i, j = ii[k], jj[k]
        if pairs[i] < 0 and pairs[j] < 0:
            pairs[i], pairs[j] = j, i
    return pairs


def pair_set(pairs, mask) -> set[tuple[int, int]]:
    return {(i, int(j)) for i, j in enumerate(pairs) if j > i and mask[i] and mask[j]}


def pair_f1(pred, true, mask) -> float:
    p, t = pair_set(pred, mask), pair_set(true, mask)
    return 2 * len(p & t) / (len(p) + len(t)) if p or t else np.nan


# ------------------------------------------------------------------- trajectories


class TrajectoryRecorder(torch.nn.Module):
    """
    Stands in for the model in `Interpolant.sample`: forwards every call and keeps
    its inputs and outputs. `forced_tokens` [N] replaces the tokens the model sees.
    """

    def __init__(self, model, forced_tokens=None):
        super().__init__()
        self.model = model
        self.forced_tokens = forced_tokens
        self.calls = []

    def forward(self, batch):
        if self.forced_tokens is not None:
            tokens = batch["contact_tokens"]
            forced = torch.as_tensor(self.forced_tokens, device=tokens.device)
            batch = {**batch, "contact_tokens": forced.expand_as(tokens)}
        out = self.model(batch)
        self.calls.append(
            {
                "t": float(batch["t"][0, 0]),
                "trans_t": batch["trans_t"].float().cpu().numpy(),
                "tokens_in": batch["contact_tokens"].cpu().numpy(),
                "pred_trans": out["pred_trans"].float().cpu().numpy(),
                "pred_rotmats": out["pred_rotmats"].float().cpu().numpy(),
                "pred_torsions": out["pred_torsions"].float().cpu().numpy(),
                "p_contact": torch.softmax(out["token_logits"].float(), -1)[..., CONTACT]
                .cpu()
                .numpy(),
            }
        )
        return out


def run_trajectory(module, sequence, seeds, forced_tokens=None, num_timesteps=None):
    """
    Runs the unchanged flow sampler and returns the recorded trajectory, arrays
    [B, S, ...] for S model calls. `tokens` [B, S, N] are the tokens after the
    reveals of each step (the last row holds the final tokens).
    """
    device = next(module.model.parameters()).device
    onehot = sequence_features(sequence)["onehot"].to(device)
    recorder = TrajectoryRecorder(module.model, forced_tokens)
    out = module.interpolant.sample(recorder, onehot, seeds=seeds,
                                    num_timesteps=num_timesteps)
    keys = ("trans_t", "tokens_in", "pred_trans", "pred_rotmats", "pred_torsions",
            "p_contact")
    traj = {k: np.stack([c[k] for c in recorder.calls], axis=1) for k in keys}
    traj["t"] = np.array([c["t"] for c in recorder.calls])
    tok = traj["tokens_in"]
    traj["tokens"] = np.concatenate([tok[:, 1:], tok[:, -1:]], axis=1)
    traj["final_xyz"] = out["trans"].float().cpu().numpy()
    traj["final_tokens"] = out["contact_tokens"].cpu().numpy()
    return traj


def predicted_atoms(traj, b, sequence) -> tuple[np.ndarray, np.ndarray]:
    """All atoms [S, N, 28, 3] of the predicted clean structure x1_hat at every step,
    and the atom mask [N, 28]."""
    feats = sequence_features(sequence)
    S = len(traj["t"])
    atoms = to_atom28_rna(
        torch.from_numpy(traj["pred_trans"][b]),
        torch.from_numpy(traj["pred_rotmats"][b]),
        feats["aatype"].expand(S, -1),
        torch.from_numpy(traj["pred_torsions"][b]).reshape(S, len(sequence), 9, 2),
        feats["atom28_to_atom23"].expand(S, -1, -1),
        feats["atom28_mask"].expand(S, -1, -1),
    ).numpy()
    return atoms, feats["atom28_mask"].numpy().astype(bool)


def predicted_pairs(traj, b, sequence) -> np.ndarray:
    """[S, N] base pairs of the predicted clean structure x1_hat at every step."""
    atoms, atom_mask = predicted_atoms(traj, b, sequence)
    return np.stack([annotate_base_pairs(sequence, a, atom_mask) for a in atoms])


# ------------------------------------------------------------- structures for renders


def native_pdb(target: Target) -> str:
    """The native as PDB text (resolved residues only), for `astrafold.render`."""
    aatype = sequence_features(target.sequence)["aatype"].numpy()
    return to_pdb(aatype, target.atoms, target.atom_mask & target.mask[:, None])


def aligned_pdb(atoms, atom_mask, target: Target) -> str:
    """Predicted atoms [N, 28, 3] superposed on the native by C1' as PDB text."""
    rot, shift = _superpose(atoms[target.mask, C1], target.c1[target.mask])
    aatype = sequence_features(target.sequence)["aatype"].numpy()
    return to_pdb(aatype, atoms @ rot.T + shift, atom_mask)


# ------------------------------------------------------------------------ metrics


def superpose(x, target: Target):
    rot, shift = _superpose(x[target.mask], target.c1[target.mask])
    return x @ rot.T + shift


def rmsd(x, target: Target) -> float:
    d = superpose(x, target) - target.c1
    return float(np.sqrt((d[target.mask] ** 2).sum(-1).mean()))


def tm(x, target: Target) -> float:
    return tm_score(x[target.mask], target.c1[target.mask])


def token_accuracy(tokens, target: Target) -> float:
    return float((tokens == target.tokens)[target.mask].mean())


# ---------------------------------------------------------------------- results


def load_results(root="results/contact_exploration", splits=("train", "val", "test", "casp15")):
    """Per-sample rows of `compare_samplers.py run`, one `split` column."""
    frames = []
    for split in splits:
        files = sorted(Path(root, split).glob("samples_*.csv"))
        if files:
            frames.append(pd.concat(pd.read_csv(f) for f in files).assign(split=split))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------- plotting


def token_raster(ax, target: Target, tokens, t, upto=None, title=None):
    """
    The discrete denoising of the contact tokens in one image: nucleotide i along x,
    flow time t down y, one row per sampler step ([S, N] `tokens` after each step).
    Grey = still masked; once revealed a token keeps its colour: green if it matches
    the native, red if not (dark = CONTACT, light = NO_CONTACT). The strip below the
    raster holds the native tokens (black = CONTACT). Rows after step `upto` are left
    blank (for animations).
    """
    S, n = tokens.shape
    correct = tokens == target.tokens
    rgb = np.empty((S, n, 3))
    rgb[:] = to_rgb(MASKED_COLOR)
    for value, shade in ((CONTACT, 0), (NO_CONTACT, 1)):
        rgb[(tokens == value) & correct] = RASTER_COLORS["correct"][shade]
        rgb[(tokens == value) & ~correct] = RASTER_COLORS["wrong"][shade]
    rgb[:, ~target.mask] = 1.0
    if upto is not None:
        rgb[upto + 1 :] = 1.0
    ax.imshow(rgb, aspect="auto", interpolation="nearest",
              extent=(0, n, t[-1], t[0]))
    native = np.where(target.tokens == CONTACT, 0.0, 1.0)[None, :, None].repeat(3, -1)
    native[:, ~target.mask] = to_rgb(MASKED_COLOR)
    ax.imshow(native, aspect="auto", interpolation="nearest",
              extent=(0, n, t[-1] + 0.1, t[-1] + 0.04))
    ax.set(xlim=(0, n), ylim=(t[-1] + 0.1, t[0]), xlabel="nucleotide",
           ylabel="flow time t")
    ax.text(n + 0.5, t[-1] + 0.07, "native", fontsize=7, va="center")
    if title:
        ax.set_title(title, fontsize=9)


# dark / light shade for CONTACT / NO_CONTACT
RASTER_COLORS = {
    "correct": (to_rgb("#238b45"), to_rgb("#a1d99b")),
    "wrong": (to_rgb("#cb181d"), to_rgb("#fc9272")),
}


def pair_board(ax, sequence, pred, true, mask, title=None):
    """
    The L x L "Sudoku board" of base pairs: cell (i, j) is filled if i and j pair.
    Light beige = pairs that are possible at all (canonical, |i - j| >= 4); grey =
    native pairs not (yet) formed; green = formed and native; red = formed but not
    native.
    """
    n = len(sequence)
    names = np.char.add(np.array(list(sequence))[:, None], np.array(list(sequence))[None])
    idx = np.arange(n)
    possible = np.isin(names, CANONICAL_PAIRS) & (
        np.abs(idx[:, None] - idx[None]) >= MIN_PAIR_SEPARATION
    )
    rgb = np.ones((n, n, 3))
    rgb[possible] = to_rgb("#f8f3ea")
    p_mat = np.zeros((n, n), bool)
    t_mat = np.zeros((n, n), bool)
    for i, j in pair_set(pred, mask):
        p_mat[i, j] = p_mat[j, i] = True
    for i, j in pair_set(true, mask):
        t_mat[i, j] = t_mat[j, i] = True
    rgb[t_mat & ~p_mat] = to_rgb(MISSED_COLOR)
    rgb[p_mat & t_mat] = to_rgb(CORRECT_COLOR)
    rgb[p_mat & ~t_mat] = to_rgb(WRONG_COLOR)
    ax.imshow(rgb, interpolation="nearest", extent=(0, n, n, 0))
    ax.plot([0, n], [0, n], color="black", lw=0.4)
    ax.set(xlabel="nucleotide j", ylabel="nucleotide i")
    if title:
        ax.set_title(title, fontsize=9)


def trace_3d(ax, xyz, native=None, title=None):
    """C1' trace coloured 5' -> 3' (viridis), the native in grey."""
    if native is not None:
        ax.plot(*native.T, color="lightgrey", lw=1)
    colors = plt.cm.viridis(np.linspace(0, 1, len(xyz) - 1))
    for k in range(len(xyz) - 1):
        ax.plot(*xyz[k : k + 2].T, color=colors[k], lw=1.2)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


# ------------------------------------------------------------------ summaries


def trajectory_table(traj, b, target: Target, pairs=None) -> pd.DataFrame:
    """Per step of sample b: structure quality of x_t and x1_hat, token state."""
    rows = []
    m = target.mask
    for k, t in enumerate(traj["t"]):
        tokens = traj["tokens"][b, k]
        revealed = (tokens != MASK) & m
        belief = (traj["p_contact"][b, k] > 0.5).astype(int)
        row = {
            "t": t,
            "rmsd_xt": rmsd(traj["trans_t"][b, k], target),
            "rmsd_x1": rmsd(traj["pred_trans"][b, k], target),
            "tm_x1": tm(traj["pred_trans"][b, k], target),
            "revealed": revealed.sum() / m.sum(),
            "revealed_acc": (tokens == target.tokens)[revealed].mean()
            if revealed.any() else np.nan,
            "belief_acc": (belief == target.tokens)[m].mean(),
        }
        if pairs is not None:
            row["pair_f1"] = pair_f1(pairs[k], target.pairs, m)
        rows.append(row)
    return pd.DataFrame(rows)


def contact_map_panel(ax, target: Target, title=None):
    """Native C1' distance map with base pairs (dots) and the contact tokens as a
    strip along the top."""
    n = len(target.sequence)
    d = np.linalg.norm(target.c1[:, None] - target.c1[None], axis=-1)
    d[~(target.mask[:, None] & target.mask[None])] = np.nan
    im = ax.imshow(d, cmap="viridis_r", vmax=40, extent=(0, n, n, 0))
    ii = np.flatnonzero(target.pairs > np.arange(n))
    jj = target.pairs[ii]
    ax.plot(jj + 0.5, ii + 0.5, "o", ms=2.5, mfc="none", mec="white", mew=0.8)
    ax.plot(ii + 0.5, jj + 0.5, "o", ms=2.5, mfc="none", mec="white", mew=0.8)
    ax.contour(np.arange(n) + 0.5, np.arange(n) + 0.5, np.nan_to_num(d, nan=99),
               levels=[8.0], colors="red", linewidths=0.6)
    for i in range(n):
        color = "black" if target.tokens[i] == CONTACT else "white"
        ax.add_patch(Rectangle((i, -4), 1, 3, color=color if target.mask[i] else
                               MASKED_COLOR, ec="none", clip_on=False))
    ax.set(ylim=(n, -4.5), xlim=(0, n), xlabel="nucleotide j", ylabel="nucleotide i")
    if title:
        ax.set_title(title, fontsize=10, pad=8)
    return im
