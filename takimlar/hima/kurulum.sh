#!/usr/bin/env bash
# Kurulum: takımın derlenmiş model paketini (ONNX + TIDL artifacts + param.yaml) model/ içine açar.
# Sonuç: model/model/model.onnx, model/artifacts/, model/param.yaml
set -euo pipefail
cd "$(dirname "$0")/model"
PAKET=$(ls -1 *_onnxrt_AM67A.tar.gz | tail -n 1)
tar -xzf "$PAKET"
echo "model paketi açıldı: $PAKET"
