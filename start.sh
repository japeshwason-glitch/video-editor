#!/usr/bin/env bash
PROJ=/home/gignaati/ai/video-editor
VENV_SP=$PROJ/env/lib/python3.12/site-packages
export LD_LIBRARY_PATH=\
$VENV_SP/ctranslate2:\
$VENV_SP/nvidia/cudnn/lib:\
$VENV_SP/nvidia/cublas/lib:\
/usr/local/cuda/targets/sbsa-linux/lib:\
$LD_LIBRARY_PATH

cd "$PROJ"
# Use the venv's uvicorn explicitly so the server runs without activating the venv.
exec "$PROJ/env/bin/uvicorn" main:app --host 0.0.0.0 --port 8067
