#!/bin/bash
# Full-test-set run for the representation detectors (ResNet pool + DINOv2), Stage 1, Stage 2 and CW training.
# Usage: bash run_full_test.sh imagenette | cifar10 | both
set -e
cd "$(dirname "$0")"
[ -f .venv-corpus/bin/activate ] && source .venv-corpus/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
DEV=$(python -c "import torch;print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')")
run () {
  NAME=$1; CFG=configs/experiments/$NAME.yaml
  echo "=== $NAME on $DEV  ($(date)) ==="
  python -m experiments.slice_belief --config $CFG --stage manifest
  python -m experiments.slice_belief --config $CFG --stage corpus
  [ -d results/resnet_$NAME ] || python -m experiments.resnet_representation --config $CFG --encoder resnet --stage both --device $DEV --prediction-policy record --output results/resnet_$NAME
  [ -d results/dinov2_$NAME ] || python -m experiments.resnet_representation --config $CFG --encoder dinov2 --stage both --device $DEV --prediction-policy record --output results/dinov2_$NAME
  [ -d results/resnet_${NAME}_cw_train ] || python -m experiments.resnet_representation --config $CFG --encoder resnet --train-attack cw --features results/resnet_$NAME/features --output results/resnet_${NAME}_cw_train
  [ -d results/dinov2_${NAME}_cw_train ] || python -m experiments.resnet_representation --config $CFG --encoder dinov2 --train-attack cw --features results/dinov2_$NAME/features --output results/dinov2_${NAME}_cw_train
  echo "=== $NAME done ($(date)) ==="
}
case "${1:-both}" in
  imagenette) run imagenette_full ;;
  cifar10)    run cifar10_native32_full ;;
  both)       run imagenette_full; run cifar10_native32_full ;;
esac
