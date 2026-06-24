#!/usr/bin/env bash
VENV_SP=/home/gignaati/ai/video-editor/env/lib/python3.12/site-packages
export LD_LIBRARY_PATH=\
$VENV_SP/ctranslate2:\
$VENV_SP/nvidia/cudnn/lib:\
$VENV_SP/nvidia/cublas/lib:\
/usr/local/cuda/targets/sbsa-linux/lib:\
$LD_LIBRARY_PATH

cd /home/gignaati/ai/video-editor
exec uvicorn main:app --host 0.0.0.0 --port 8067
