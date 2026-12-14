#!/bin/bash
# Evalúa en CPU (no compite con el entrenamiento en GPU)
export CUDA_VISIBLE_DEVICES=-1
"${PYTHON:-python3}" -u "$(dirname "$0")/evaluar_cv.py" "$@" 2>&1 | grep -v "I0000\|W0000\|E0000\|oneDNN\|cuda\|TensorRT\|absl\|computation placer"
