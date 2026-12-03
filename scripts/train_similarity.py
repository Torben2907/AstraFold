"""
Measures how similar each evaluation chain is to the training set in 3D, and reports
the prediction metrics binned by that similarity.

RNA3DB's train/test split holds out Rfam families, but it never compares structures.
A test chain from an unseen family can still share its fold, or large parts of it,
with a training chain. This script makes that visible: for each evaluation chain it
finds the training chain with the highest TM-score (US-align, sequence-independent
alignment, `-mol RNA`, C3' atoms, normalized by the length of the evaluation chain).
If the metrics drop sharply for chains with a low maximum TM-score, the model mostly
reuses folds it has seen; if they hold up, it generalizes to new folds.

Two steps:

    # 1. Structural similarity to the training set (slow, run once per query set)
    python3 scripts/train_similarity.py similarity \\
        --query-natives benchmarks/RNA3DB/natives \\
        --out benchmarks/RNA3DB/train_similarity.csv

    # validation chains (pickles) against the chains trained on
    python3 scripts/train_similarity.py similarity \\
        --query-csv metadata/RNA3DB_val.csv \\
        --train-csv metadata/RNA3DB_train_split.csv \\
        --out metadata/RNA3DB_val_train_similarity.csv

    # 2. Metrics binned by similarity, for a compare_samplers.py output directory
    python3 scripts/train_similarity.py report \\
        --similarity benchmarks/RNA3DB/train_similarity.csv --results results/<run>

`similarity` writes one row per query chain: the nearest training chain, its TM-score
(`max_tm`), RMSD and sequence identity over the alignment. `report` writes
<results>/train_similarity_summary.md. The training chains are written as PDB files
from their feature pickles (the coordinates the model was trained on), with the
length filter of configs/data/rna3db.yaml applied.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from astrafold.data import utils as du  # noqa: E402
from astrafold.data.nucleic_acid import to_pdb  # noqa: E402

DEFAULT_USALIGN = Path.home() / "tools" / "USalign" / "USalign"
DATA_CFG = PROJECT_ROOT / "configs" / "data" / "rna3db.yaml"
# TM-score bins; for RNA, a TM-score of about 0.45 and above indicates the same fold
# (Gong et al., RNA-align, Bioinformatics 2019).
BINS = (0.0, 0.3, 0.45, 0.6, 1.0)
METRICS = ("tm_score", "rmsd", "lddt")


def feat_path(processed_path: str) -> Path:
    """Feature/train_pkl/<name>/<name>.pkl -> pkls/<name>_base/<name>_feat.pkl."""
    name = Path(processed_path).stem
    return PROJECT_ROOT / "pkls" / f"{name}_base" / f"{name}_feat.pkl"


def write_chains_from_csv(csv: Path, out_dir: Path, min_len: int, max_len: int) -> list[Path]:
    """Writes each chain of a metadata CSV (within the length filter) as <name>.pdb."""
    df = pd.read_csv(csv)
    df = df[(df.modeled_seq_len >= min_len) & (df.modeled_seq_len <= max_len)]
    paths = []
    for name, processed in zip(df.pdb_name, df.processed_path, strict=True):
        feats = du.read_pkl(str(feat_path(processed)))
        pdb = to_pdb(
            np.asarray(feats["aatype"]),
            np.asarray(feats["all_atom_positions"]),
            np.asarray(feats["all_atom_mask"]),
        )
        path = out_dir / f"{name}.pdb"
        path.write_text(pdb)
        paths.append(path)
    return paths


def usalign(binary: str, query: Path, ref: Path) -> tuple[float, float, float]:
    """(TM-score normalized by the query, RMSD, sequence identity over the alignment)."""
    cmd = [binary, str(query), str(ref), "-mol", "RNA", "-outfmt", "2"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    fields = [line for line in out.splitlines() if not line.startswith("#")][0]
    fields = fields.split("\t")
    # columns: chain1 chain2 TM1 TM2 RMSD ID1 ID2 IDali L1 L2 Lali
    return float(fields[2]), float(fields[4]), float(fields[7])


def similarity(args: argparse.Namespace) -> None:
    data_cfg = OmegaConf.load(DATA_CFG).filtering
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "train").mkdir()
        train = write_chains_from_csv(
            Path(args.train_csv), tmp / "train", data_cfg.min_len, data_cfg.max_len
        )
        if args.query_natives:
            queries = sorted(Path(args.query_natives).glob("*.cif"))
            queries += sorted(Path(args.query_natives).glob("*.pdb"))
        else:
            (tmp / "query").mkdir()
            # same length filter as compare_samplers.py applies to these chains
            queries = write_chains_from_csv(
                Path(args.query_csv), tmp / "query", data_cfg.min_len, data_cfg.max_len
            )
        if not queries:
            raise SystemExit("No query structures found")
        # a chain must never be compared with itself
        train_names = {p.stem for p in train}
        overlap = sorted(train_names & {q.stem for q in queries})
        if overlap:
            print(f"Warning: {len(overlap)} query chains are in the training set "
                  f"and are skipped there: {overlap}", file=sys.stderr)

        jobs = [(q, t) for q in queries for t in train if q.stem != t.stem]
        print(f"{len(queries)} query chains x {len(train)} training chains "
              f"= {len(jobs)} alignments", file=sys.stderr)

        def run(job):
            q, t = job
            tm, rmsd, ident = usalign(args.usalign, q, t)
            return q.stem, t.stem, tm, rmsd, ident

        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(run, jobs))

    pairs = pd.DataFrame(rows, columns=["pdb_name", "train_name", "tm", "rmsd", "seq_id"])
    best = pairs.loc[pairs.groupby("pdb_name").tm.idxmax()]
    best = best.rename(columns={
        "train_name": "nearest_train",
        "tm": "max_tm",
        "rmsd": "nearest_rmsd",
        "seq_id": "nearest_seq_id",
    })
    best = best.sort_values("max_tm", ascending=False)
    out = Path(args.out)
    best.to_csv(out, index=False)
    if args.pairs_out:
        pairs.to_csv(args.pairs_out, index=False)
    print(best.to_string(index=False))
    print(f"Wrote {out}")


def bin_label(lo: float, hi: float) -> str:
    return f"{lo:.2f}–{hi:.2f}"


def report(args: argparse.Namespace) -> None:
    results = Path(args.results)
    sim = pd.read_csv(args.similarity)
    samples = pd.concat(pd.read_csv(p) for p in sorted(results.glob("samples_*.csv")))
    metrics = [m for m in METRICS if m in samples.columns]

    # one value per target and sampler: the mean over samples, and the first seed
    grouped = samples.groupby(["pdb_name", "sampler"])
    per_target = grouped[metrics].mean()
    first = samples.loc[grouped.seed.idxmin()].set_index(["pdb_name", "sampler"])
    per_target = per_target.join(first[metrics].add_suffix("_first"))
    per_target = per_target.join(grouped.length.first()).reset_index()

    missing = sorted(set(per_target.pdb_name) - set(sim.pdb_name))
    if missing:
        print(f"Warning: no similarity for {len(missing)} targets, left out: {missing}",
              file=sys.stderr)
    df = per_target.merge(sim, on="pdb_name")
    edges = list(BINS)
    labels = [bin_label(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    df["bin"] = pd.cut(df.max_tm, edges, labels=labels, include_lowest=True)

    lines = [
        f"# Metrics by structural similarity to the training set ({results.name})",
        "",
        (
            f"{df.pdb_name.nunique()} targets with a similarity entry "
            f"({Path(args.similarity).name}). `max_tm` = highest TM-score of the target "
            "against any training chain (US-align, sequence-independent, normalized by "
            "the target length). A TM-score of about 0.45 and above means the same "
            "fold. Metrics are the mean over the samples of a target, then over the "
            "targets of a bin; *first* = the sample of the first seed only."
        ),
        "",
    ]
    for sampler, d in df.groupby("sampler", sort=False):
        lines += [
            f"## Sampler `{sampler}`",
            "",
            "| max TM to train | Targets | Mean length | "
            + " | ".join(f"{m} mean | {m} first" for m in metrics)
            + " |",
            "|---|---|---|" + "---|---|" * len(metrics),
        ]
        for label in labels:
            b = d[d.bin == label]
            if b.empty:
                lines.append(f"| {label} | 0 | – |" + " – | – |" * len(metrics))
                continue
            cells = " | ".join(
                f"{b[m].mean():.3f} | {b[m + '_first'].mean():.3f}" for m in metrics
            )
            lines.append(f"| {label} | {len(b)} | {b.length.mean():.0f} | {cells} |")
        corr = " · ".join(
            f"{m}: {d.max_tm.corr(d[m], method='spearman'):+.2f}" for m in metrics
        )
        lines += ["", f"Spearman correlation of `max_tm` with the metric: {corr}", ""]

    lines += [
        "## Per target",
        "",
        "| Target | Length | max TM | Nearest train chain | Seq. id. | Sampler | "
        + " | ".join(f"{m} mean" for m in metrics)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(metrics),
    ]
    for r in df.sort_values(["max_tm", "sampler"], ascending=[False, True]).itertuples():
        cells = " | ".join(f"{getattr(r, m):.3f}" for m in metrics)
        lines.append(
            f"| {r.pdb_name} | {r.length} | {r.max_tm:.3f} | {r.nearest_train} "
            f"| {r.nearest_seq_id:.2f} | {r.sampler} | {cells} |"
        )
    text = "\n".join(lines) + "\n"
    (results / "train_similarity_summary.md").write_text(text)
    df.to_csv(results / "train_similarity.csv", index=False)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("similarity", help="max TM-score of each query to the train set")
    query = p.add_mutually_exclusive_group(required=True)
    query.add_argument("--query-natives", help="directory of .cif/.pdb native structures")
    query.add_argument("--query-csv", help="metadata CSV of chains with feature pickles")
    p.add_argument("--train-csv", default="metadata/RNA3DB_train.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--pairs-out", help="also write all query-train pairs to this CSV")
    p.add_argument(
        "--usalign",
        default=os.environ.get("USALIGN") or shutil.which("USalign") or str(DEFAULT_USALIGN),
    )
    p.add_argument("--workers", type=int, default=os.cpu_count())

    r = sub.add_parser("report", help="metrics binned by the similarity")
    r.add_argument("--similarity", required=True)
    r.add_argument("--results", required=True, help="compare_samplers.py output dir")

    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    if args.command == "similarity":
        if not Path(args.usalign).exists():
            raise SystemExit(f"US-align not found at {args.usalign} (set --usalign)")
        similarity(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
