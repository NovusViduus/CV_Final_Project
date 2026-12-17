#!/bin/sh
# Train every model in the report, one after another. Run from the repo root.
set -e
PY=${PYTHON:-python}
$PY -m ext2_composition.train --model mlp --epochs 60
$PY -m ext2_composition.train --model cnn --epochs 40
$PY -m ext2_composition.train --model vit --epochs 22 --lr 5e-4
# ablation: the same CNN with fewer side inputs
$PY -m ext2_composition.train --model cnn --epochs 40 --side scale --name cnn_no_facts
$PY -m ext2_composition.train --model cnn --epochs 40 --side none --name cnn_shape_only
