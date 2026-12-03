import gemmi
import matplotlib
import numpy as np
import pytest
import torch
from PIL import Image

from astrafold import render
from astrafold.data.all_atom import to_atom28_rna
from astrafold.data.nucleic_acid import to_pdb
from astrafold.data.sequence import sequence_features

pytestmark = pytest.mark.skipif(not render.available(), reason="PyMOL not installed")


def _helix_pdb(length: int = 16) -> str:
    """All atoms built from frames on a helix of C1' positions (as in test_metrics)."""
    feats = sequence_features("GC" * (length // 2))
    i = torch.arange(length, dtype=torch.float32)
    angle = i * 2 * np.pi / 11
    trans = torch.stack([9 * torch.cos(angle), 9 * torch.sin(angle), 2.8 * i], -1)
    rots = torch.eye(3).expand(length, 3, 3)
    torsions = torch.tensor([0.0, 1.0]).expand(length, 9, 2)
    atoms = to_atom28_rna(trans, rots, feats["aatype"], torsions,
                          feats["atom28_to_atom23"], feats["atom28_mask"])
    return to_pdb(feats["aatype"].numpy(), atoms.numpy(), feats["atom28_mask"].numpy())


def test_render_returns_a_non_blank_image():
    pdb = _helix_pdb()
    image = render.render([render.Layer(pdb, render.NATIVE_COLOR)], size=(160, 120))
    assert image.shape == (120, 160, 3)
    assert image.dtype == np.uint8
    assert (image < 250).any(axis=-1).mean() > 0.01  # something besides background


def test_fixed_view_gives_identical_frames():
    pdb = _helix_pdb()
    view = render.view_of(pdb, size=(120, 90))
    layers = [render.Layer(pdb, render.GREY, residue_colors={0: render.WRONG_COLOR})]
    a = render.render(layers, view=view, size=(120, 90))
    b = render.render(layers, view=view, size=(120, 90))
    np.testing.assert_array_equal(a, b)


def test_superpose_pdb_undoes_a_rigid_motion():
    pdb = _helix_pdb()
    moved = gemmi.read_pdb_string(pdb)
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for residue in moved[0][0]:
        for atom in residue:
            atom.pos = gemmi.Position(*(rot @ np.array(atom.pos.tolist()) + 7.0))
    back = gemmi.read_pdb_string(render.superpose_pdb(moved.make_pdb_string(), pdb))
    ref = gemmi.read_pdb_string(pdb)
    for r_back, r_ref in zip(back[0][0], ref[0][0], strict=True):
        for a_back, a_ref in zip(r_back, r_ref, strict=True):
            assert a_back.pos.dist(a_ref.pos) < 1e-2


def test_pair_colors_marks_native_and_wrong_pairs():
    true = np.array([5, -1, 4, -1, 2, 0])
    pred = np.array([5, 3, -1, 1, -1, 0])
    colors = render.pair_colors(pred, true)
    assert colors == {0: render.CORRECT_COLOR, 5: render.CORRECT_COLOR,
                      1: render.WRONG_COLOR, 3: render.WRONG_COLOR}


def test_supersampled_render_has_the_requested_size():
    pdb = _helix_pdb()
    for scale in (1, 3):
        image = render.render([render.Layer(pdb)], size=(90, 70), scale=scale)
        assert image.shape == (70, 90, 3)


def test_panel_size_follows_matplotlib_dpi():
    with matplotlib.rc_context({"figure.dpi": 150, "savefig.dpi": "figure"}):
        assert render.panel_size(2.0, 1.5) == (300, 225)
    with matplotlib.rc_context({"figure.dpi": 100, "savefig.dpi": 300}):
        assert render.panel_size(2.0, 1.5) == (600, 450)
    assert render.panel_size(2.0, 1.5, dpi=50) == (100, 75)


def test_save_animation_writes_webp_and_gif(tmp_path):
    frames = [np.full((20, 30, 3), v, np.uint8) for v in (0, 120, 240)]
    for suffix in (".webp", ".gif"):
        path = render.save_animation(frames, tmp_path / f"anim{suffix}", hold_last=2)
        with Image.open(path) as im:
            assert im.n_frames >= 3
            assert im.size == (30, 20)
