#!/bin/sh
# Train every model in the report, one after another. Run from the repo root.
# About two and a half hours on a laptop with a small GPU. A model that is already there is skipped.
set -e
PY=${PYTHON:-python}
train() {
    for last; do :; done                       # the last word is the run name
    if [ -f "ext2_composition/runs/$last/config.json" ]; then
        echo "$last is already trained"
    else
        $PY -m ext2_composition.train "$@"
    fi
}
# the best image version on val, from results/ext2/analysis/screen_images.csv
IMAGES=$($PY -m ext2_composition.analysis.screen best)
echo "image version: $IMAGES"

# first round
train --model mlp --epochs 60 --name mlp
train --model cnn --epochs 40 --name cnn
train --model vit --epochs 22 --lr 5e-4 --name vit

# one change at a time
train --model cnn --epochs 40 --features snr --name cnn_snr
train --model cnn --epochs 40 --features snr --ariel-share 0.2 --name cnn_snr_ext1
train --model vit --epochs 18 --lr 5e-4 --images $IMAGES --name vit_image

# final models. The long runs use their full schedule: stopping early made the CNN worse on val
train --model cnn --epochs 80 --patience 80 --features snr --ariel-share 0.2 --name cnn_v2
train --model vit --epochs 18 --lr 5e-4 --images $IMAGES --features snr --ariel-share 0.2 --name vit_v2

# the final CNN with less to look at
train --model cnn --epochs 80 --patience 80 --features snr --ariel-share 0.2 --side scale --name cnn_v2_no_facts
train --model cnn --epochs 80 --patience 80 --features snr --ariel-share 0.2 --side none --name cnn_v2_shape_only
