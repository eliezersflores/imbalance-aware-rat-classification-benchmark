#!/bin/bash
# Resampled partitions (--split-seed 1..4) used for the stability analysis.
# The reference partition (no --split-seed) is covered by run_benchmark.py.
#   - the four compared objectives for all eight backbones;
#   - the two single-component DBCE variants (component ablation) for the
#     smallest and the most accurate backbones.
# Resumable: --skip-existing skips every run that already has results.
PY=${PY:-python}
cd "$(dirname "$0")"
run() {
  $PY train.py --backbone "$1" --weighting "$2" --split-seed "$3" --skip-existing &&
  $PY test.py  --backbone "$1" --weighting "$2" --split-seed "$3" --skip-existing ||
  echo "FAILED seed=$3 $1 $2"
}
for s in 1 2 3 4; do
  for b in mobilenetv3_small mobilenetv3_large mobilenetv2 nasnet_mobile efficientnet_b0 efficientnetv2_b0 resnet50 convnext_tiny; do
    for w in none class focal class+rec; do run $b $w $s; done
  done
  for b in mobilenetv3_small efficientnetv2_b0; do
    for w in class+recw class+cap; do run $b $w $s; done
  done
done
echo "ALL PARTITIONS DONE: $(date)"
