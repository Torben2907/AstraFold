#!/bin/bash
# Sampling runs read by 1.0-th-contact-token-exploration.ipynb (flow sampler,
# 10 samples per RNA, seeds 0-9). Run from anywhere; needs 4 GPUs and US-align.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CKPT=ckpt/AstraFold/full_4gpu_val/last.ckpt  # RNA3DB, contact tokens
CASP_CKPT=ckpt/Finetune/CASP15/last.ckpt     # CASP15_FT, contact tokens
OUT=results/contact_exploration
mkdir -p $OUT

# 56 random training chains, and the 4 natural CASP15 targets RNAbpFlow reports.
$PY - <<EOF
import pandas as pd
from astrafold.data.sequence import read_fasta
pd.read_csv("metadata/RNA3DB_train_split.csv").sample(n=56, random_state=0).to_csv(
    "$OUT/train_subset.csv", index=False)
keep = ("R1107", "R1108", "R1149", "R1156")
records = [r for r in read_fasta("benchmarks/CASP15/CASP15_test.fasta") if r[0] in keep]
open("$OUT/casp15_rnabpflow.fasta", "w").write("".join(f">{n}\n{s}\n" for n, s in records))
EOF

COMMON="--samplers flow --num-samples 10 --seed 0"
$PY scripts/compare_samplers.py run --ckpt $CKPT $COMMON --device cuda:0 \
  --val-csv $OUT/train_subset.csv --out $OUT/train > $OUT/train.log 2>&1 &
$PY scripts/compare_samplers.py run --ckpt $CKPT $COMMON --device cuda:1 \
  --val-csv metadata/RNA3DB_val.csv --out $OUT/val > $OUT/val.log 2>&1 &
$PY scripts/compare_samplers.py run --ckpt $CKPT $COMMON --device cuda:2 \
  --fasta benchmarks/RNA3DB/RNA3DB_test.fasta --natives benchmarks/RNA3DB/natives \
  --save-structures --out $OUT/test > $OUT/test.log 2>&1 &
$PY scripts/compare_samplers.py run --ckpt $CASP_CKPT $COMMON --device cuda:3 \
  --fasta $OUT/casp15_rnabpflow.fasta --natives benchmarks/CASP15/natives \
  --save-structures --out $OUT/casp15 > $OUT/casp15.log 2>&1 &
wait

for split in train val test casp15; do
  $PY scripts/compare_samplers.py summarize --out $OUT/$split
done
for split in test casp15; do
  $PY scripts/usalign_eval.py --out $OUT/$split
done
