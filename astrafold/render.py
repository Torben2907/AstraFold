"""
Ray-traced cartoon renders of RNA structures with PyMOL, in the style of the structure
figures of Townshend et al., Science 2021 (ARES): the backbone as a flat, twisted oval
ribbon with one thin stick per nucleotide and bright, fog-free lighting; a prediction
superposed on the native in a second colour (Fig. S8), or single nucleotides highlighted
on a grey cartoon with base rings and thin outlines (Fig. S9).

Images are ray-traced at `scale` times the requested size and downsampled (Lanczos),
and `panel_size` turns a panel size in inches into pixels at matplotlib's dpi, so
figures stay sharp at whatever resolution the notebook uses.

PyMOL runs headless (`pymol2`, ray tracer on the CPU), so this works without a display.
Install it with `conda install -c conda-forge pymol-open-source=3.1.0`.

Structures are passed as PDB text, residues numbered 1..N as written by
`astrafold.data.nucleic_acid.to_pdb`, so residue index i (0-based) is `resi i + 1`.
"""

import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import gemmi
import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw, ImageFont

from astrafold.metrics import _superpose

# Colours of the ARES figures: native green, prediction blue, a second prediction orange.
NATIVE_COLOR = "#46c83c"
PRED_COLOR = "#4646c8"
OTHER_COLOR = "#e07b24"
GREY = "#d2d2d2"
# Base-pair status, as on the L x L pair boards of the notebooks.
CORRECT_COLOR = "#2ca02c"
WRONG_COLOR = "#d62728"

# PyMOL settings for the look of the paper figures.
STYLE = {
    "bg_rgb": "white",
    "ray_opaque_background": 1,
    "orthoscopic": 1,
    "cartoon_nucleic_acid_mode": 4,  # backbone through the C3' atoms
    "cartoon_ladder_mode": 1,  # one stick per nucleotide
    "cartoon_ladder_radius": 0.2,
    "cartoon_ring_mode": 0,  # no rings unless a layer asks for them
    "cartoon_smooth_loops": 1,
    "cartoon_sampling": 20,
    # flat oval ribbon (drawn with cmd.cartoon("oval")) instead of a round tube
    "cartoon_oval_width": 0.55,
    "cartoon_oval_length": 1.2,
    "cartoon_oval_quality": 20,
    # bright, saturated shading with highlights; no fog, no ambient occlusion
    "light_count": 3,
    "ambient": 0.25,
    "direct": 0.45,
    "reflect": 0.55,
    "specular": 0.7,
    "spec_power": 90,
    "spec_reflect": 0.6,
    "ray_shadows": 0,
    "ambient_occlusion_mode": 0,
    "depth_cue": 0,
    "antialias": 2,
    "ray_trace_mode": 0,
}
# Thin grey outlines, used when a layer shows base rings (highlight figures, Fig. S9).
OUTLINE_STYLE = {"ray_trace_mode": 1, "ray_trace_gain": 0.3, "ray_trace_color": "0x505050"}


@dataclass
class Layer:
    """One structure in a render."""

    pdb: str  # PDB text, residues numbered from 1
    color: str = GREY
    residue_colors: dict[int, str] | None = None  # 0-based residue index -> colour
    transparency: float = 0.0  # 0 = opaque, 1 = invisible
    rings: bool = False  # base rings instead of plain sticks; adds outlines to the render


_pymol = None


def _cmd():
    """A single headless PyMOL instance, started on first use."""
    global _pymol
    if _pymol is None:
        try:
            import pymol2
        except ImportError as err:
            raise ImportError(
                "Rendering needs PyMOL: conda install -c conda-forge "
                "pymol-open-source=3.1.0"
            ) from err
        _pymol = pymol2.PyMOL()
        _pymol.start()
    return _pymol.cmd


def available() -> bool:
    """True if PyMOL can be imported."""
    try:
        import pymol2  # noqa: F401
    except ImportError:
        return False
    return True


def _hex(color: str) -> str:
    r, g, b = to_rgb(color)
    return f"0x{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def _load(cmd, layers: list[Layer], size: tuple[int, int]) -> list[str]:
    cmd.delete("all")
    style = STYLE | (OUTLINE_STYLE if any(layer.rings for layer in layers) else {})
    for key, value in style.items():
        cmd.set(key, value)
    cmd.viewport(*size)
    names = []
    for k, layer in enumerate(layers):
        name = f"s{k}"
        cmd.read_pdbstr(layer.pdb, name)
        cmd.hide("everything", name)
        cmd.show("cartoon", name)
        cmd.cartoon("oval", name)
        cmd.color(_hex(layer.color), name)
        by_color = defaultdict(list)
        for i, color in (layer.residue_colors or {}).items():
            by_color[color].append(str(i + 1))
        for color, resis in by_color.items():
            cmd.color(_hex(color), f"{name} and resi {'+'.join(resis)}")
        if layer.transparency:
            cmd.set("cartoon_transparency", layer.transparency, name)
        if layer.rings:
            cmd.set("cartoon_ring_mode", 3, name)
            cmd.set("cartoon_ring_transparency", 0.0, name)
        names.append(name)
    return names


def _frame(cmd, orient_on: str, frame: str, size: tuple[int, int], fill: float) -> tuple:
    """
    Orients the camera on `orient_on` (principal axes) and places it so that the
    atoms of `frame` fill the fraction `fill` of the image, centred. PyMOL's own zoom
    fits a bounding sphere, which leaves wide margins around elongated RNAs.
    """
    cmd.orient(orient_on)
    view = list(cmd.get_view())
    # view[0:9]: model-to-camera rotation (column-major), view[12:15]: origin of
    # rotation, view[9:12]: camera-space offset of that origin (view[11] = -distance),
    # view[15:17]: front and back clipping planes, measured from the camera.
    rot = np.array(view[:9]).reshape(3, 3)
    cam = (cmd.get_coords(frame) - np.array(view[12:15])) @ rot
    lo, hi = cam.min(0), cam.max(0)
    center, half = (lo + hi) / 2, (hi - lo) / 2
    half_height = max(half[1], half[0] * size[1] / size[0]) / fill
    distance = half_height / np.tan(np.radians(cmd.get_setting_float("field_of_view") / 2))
    view[9], view[10], view[11] = -center[0], -center[1], -distance
    view[15] = max(distance - hi[2] - 5.0, 1.0)
    view[16] = distance - lo[2] + 5.0
    cmd.set_view(view)
    return tuple(view)


def view_of(pdb: str | list[str], size: tuple[int, int] = (800, 600),
            fill: float = 0.92) -> tuple:
    """
    A camera oriented on the first structure that frames all of them; pass it to
    `render` to keep the view fixed (e.g. for every step of a trajectory).
    """
    pdbs = [pdb] if isinstance(pdb, str) else pdb
    cmd = _cmd()
    names = _load(cmd, [Layer(p) for p in pdbs], size)
    return _frame(cmd, names[0], " or ".join(names), size, fill)


def render(
    layers: list[Layer],
    view: tuple | None = None,
    size: tuple[int, int] = (800, 600),
    path: str | Path | None = None,
    scale: int = 2,
) -> np.ndarray:
    """
    Ray-traces the layers and returns the image as an [H, W, 3] uint8 array of the
    given `size` (also written to `path` if given). The image is traced at `scale`
    times that size and downsampled, which gives cleaner edges and thin sticks; use
    scale=1 for quick drafts and animation frames. Without `view` the camera frames
    all layers.
    """
    cmd = _cmd()
    names = _load(cmd, layers, size)
    if view is None:
        _frame(cmd, names[0], " or ".join(names), size, fill=0.92)
    else:
        cmd.set_view(view)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "render.png"
        cmd.png(str(png), width=size[0] * scale, height=size[1] * scale, ray=1)
        img = Image.open(png).convert("RGB")
    if scale > 1:
        img = img.resize(size, Image.Resampling.LANCZOS)
    if path is not None:
        img.save(path)
    return np.asarray(img)


def panel_size(width_in: float, height_in: float, dpi: float | None = None
               ) -> tuple[int, int]:
    """
    Pixels for a panel of `width_in` x `height_in` inches, so that a render shown
    with `imshow` is never upsampled: at `dpi`, or else at the larger of matplotlib's
    figure.dpi and (numeric) savefig.dpi.
    """
    if dpi is None:
        dpi = matplotlib.rcParams["figure.dpi"]
        if isinstance(matplotlib.rcParams["savefig.dpi"], (int, float)):
            dpi = max(dpi, matplotlib.rcParams["savefig.dpi"])
    return round(width_in * dpi), round(height_in * dpi)


# ------------------------------------------------------------------------ helpers


def pair_colors(pred_pairs, true_pairs, mask=None, correct=CORRECT_COLOR,
                wrong=WRONG_COLOR) -> dict[int, str]:
    """
    Residue colours for base-pair status: nucleotides in a native pair `correct`,
    in a non-native pair `wrong`, unpaired ones are left out (keep the layer colour).
    Pairs are partner arrays [N] with -1 = unpaired.
    """
    pred_pairs, true_pairs = np.asarray(pred_pairs), np.asarray(true_pairs)
    mask = np.ones(len(pred_pairs), bool) if mask is None else np.asarray(mask)
    colors = {}
    for i, j in enumerate(pred_pairs):
        if j >= 0 and mask[i] and mask[j]:
            colors[i] = correct if true_pairs[i] == j else wrong
    return colors


def superpose_pdb(mobile: str, reference: str) -> str:
    """
    `mobile` (PDB text) superposed on `reference` by the C1' atoms of residues with
    the same number in both, returned as PDB text.
    """
    def c1_atoms(structure):
        return {r.seqid.num: r["C1'"][0].pos for r in structure[0][0] if r.find_atom("C1'", "*")}

    mob = gemmi.read_pdb_string(mobile)
    ref = gemmi.read_pdb_string(reference)
    c1_mob, c1_ref = c1_atoms(mob), c1_atoms(ref)
    common = sorted(set(c1_mob) & set(c1_ref))
    if len(common) < 3:
        raise ValueError("Fewer than 3 residues with C1' in common")
    x = np.array([c1_mob[i].tolist() for i in common])
    y = np.array([c1_ref[i].tolist() for i in common])
    rot, shift = _superpose(x, y)
    for residue in mob[0][0]:
        for atom in residue:
            atom.pos = gemmi.Position(*(rot @ np.array(atom.pos.tolist()) + shift))
    return mob.make_pdb_string()


def label(image: np.ndarray, text: str, size: int = 22) -> np.ndarray:
    """`image` with `text` in a white band above it (for panels and GIF frames)."""
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    lines = text.count("\n") + 1
    band = int(lines * size * 1.25 + size * 0.8)
    img = Image.new("RGB", (image.shape[1], image.shape[0] + band), "white")
    img.paste(Image.fromarray(image), (0, band))
    ImageDraw.Draw(img).multiline_text((size // 2, size // 3), text, fill=(30, 30, 30),
                                       font=font, spacing=size // 4)
    return np.asarray(img)


def hstack(images: list[np.ndarray], gap: int = 10) -> np.ndarray:
    """Images side by side, separated by white; shorter ones are padded below."""
    h = max(im.shape[0] for im in images)
    sep = np.full((h, gap, 3), 255, np.uint8)
    parts = []
    for k, im in enumerate(images):
        pad = np.full((h - im.shape[0], im.shape[1], 3), 255, np.uint8)
        im = np.concatenate([im, pad])
        parts += [im] if k == 0 else [sep, im]
    return np.concatenate(parts, axis=1)


def save_animation(frames: list[np.ndarray], path: str | Path, fps: float = 6,
                   hold_last: int = 6) -> Path:
    """
    Writes the frames as a looping animation, the format from the suffix: .webp
    (full colour, small; preferred) or .gif (256 colours, which bands smooth
    shading). The last frame is shown `hold_last` times.
    """
    path = Path(path)
    images = [Image.fromarray(f) for f in frames + [frames[-1]] * hold_last]
    options = {"lossless": False, "quality": 88, "method": 6} if path.suffix == ".webp" \
        else {"optimize": True}
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0, **options)
    return path
