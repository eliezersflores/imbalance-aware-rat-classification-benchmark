#!/bin/bash
# Fase C: particoes reamostradas (seeds 1-4) x 8 backbones x 3 objetivos.
# Retomavel: --skip-existing pula tudo que ja existe; basta reexecutar.
PY=/home/eliezer/anaconda3/envs/rat_mobilenet/bin/python
cd "$(dirname "$0")"
for s in 1 2 3 4; do
  for b in mobilenetv3_small mobilenetv3_large mobilenetv2 nasnet_mobile efficientnet_b0 efficientnetv2_b0 resnet50 convnext_tiny; do
    for w in none class class+rec; do
      $PY train.py --backbone $b --weighting $w --split-seed $s --skip-existing &&
      $PY test.py  --backbone $b --weighting $w --split-seed $s --skip-existing ||
      echo "FALHOU seed=$s $b $w"
    done
  done
done
echo "FASE C COMPLETA: $(date)"
