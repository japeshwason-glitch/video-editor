#!/usr/bin/env bash
set -e

VENV_SP=/home/gignaati/ai/video-editor/env/lib/python3.12/site-packages
CUDA_HOME=/usr/local/cuda
CUDNN_LIB=$VENV_SP/nvidia/cudnn/lib
CUDNN_INC=$VENV_SP/nvidia/cudnn/include
CUBLAS_LIB=$VENV_SP/nvidia/cublas/lib
CUDA_LIB=$CUDA_HOME/targets/sbsa-linux/lib
SRC_DIR=/tmp/ctranslate2_src
CPP_BUILD=/tmp/ct2_cbuild
INSTALL_DIR=/tmp/ct2_install
JOBS=$(nproc)

export LD_LIBRARY_PATH=$CUDNN_LIB:$CUBLAS_LIB:$CUDA_LIB:$LD_LIBRARY_PATH

echo "=== Paths ==="
echo "  SRC    : $SRC_DIR"
echo "  CUDA   : $CUDA_HOME"
echo "  cuDNN  : $CUDNN_LIB"
echo "  JOBS   : $JOBS"

# ── Step 1: Clone (skip if already there) ────────────────────────────────────
if [ ! -d "$SRC_DIR/.git" ]; then
  echo ""
  echo "=== Clone CTranslate2 v4.7.2 ==="
  rm -rf $SRC_DIR
  git clone --recursive --branch v4.7.2 --depth 1 \
    https://github.com/OpenNMT/CTranslate2.git $SRC_DIR
else
  echo ""
  echo "=== Source already cloned, skipping ==="
fi

# ── Step 2: Build C++ library ─────────────────────────────────────────────────
echo ""
echo "=== Step 2: Build C++ library (~10-20 min) ==="
rm -rf $CPP_BUILD $INSTALL_DIR
cmake -B $CPP_BUILD -S $SRC_DIR \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DWITH_MKL=OFF \
  -DWITH_OPENBLAS=ON \
  -DWITH_CUDA=ON \
  -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
  -DCUDNN_LIBRARY=$CUDNN_LIB/libcudnn.so.9 \
  -DCUDNN_INCLUDE_DIR=$CUDNN_INC \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DCMAKE_INSTALL_PREFIX=$INSTALL_DIR

cmake --build $CPP_BUILD -j$JOBS
cmake --install $CPP_BUILD

echo ""
echo "=== C++ library installed to $INSTALL_DIR ==="
ls $INSTALL_DIR/lib/

# ── Step 3: Build Python bindings ────────────────────────────────────────────
echo ""
echo "=== Step 3: Build Python bindings (~5-10 min) ==="

# Point Python build to the already-built C++ library
export CMAKE_ARGS="\
  -DCTranslate2_DIR=$INSTALL_DIR/lib/cmake/CTranslate2 \
  -DCMAKE_BUILD_TYPE=Release"

# Tell linker where to find the shared libs at build time
export LDFLAGS="-L$INSTALL_DIR/lib -L$CUDNN_LIB -L$CUBLAS_LIB -L$CUDA_LIB"
export CXXFLAGS="-I$INSTALL_DIR/include"

pip install $SRC_DIR/python \
  --no-cache-dir \
  --timeout 600 \
  -v 2>&1 | tee /tmp/ct2_build.log

# ── Step 4: Copy shared libs into venv so they're found at runtime ────────────
echo ""
echo "=== Step 4: Copy runtime libs into venv ==="
CT2_SITE=$VENV_SP/ctranslate2
mkdir -p $CT2_SITE
cp $INSTALL_DIR/lib/libctranslate2.so* $CT2_SITE/ 2>/dev/null || true
echo "Copied:"
ls $CT2_SITE/libctranslate2* 2>/dev/null || echo "  (none — may already be embedded)"

# ── Step 5: Verify ────────────────────────────────────────────────────────────
echo ""
echo "=== Step 5: Verify ==="
LD_LIBRARY_PATH=$INSTALL_DIR/lib:$CUDNN_LIB:$CUBLAS_LIB:$CUDA_LIB:$LD_LIBRARY_PATH \
python3 -c "
import ctranslate2
print('Version:', ctranslate2.__version__)
try:
    types = ctranslate2.get_supported_compute_types('cuda')
    print('CUDA types:', types)
    print()
    print('SUCCESS — GPU Whisper ready!')
    print()
    print('Add this to your startup command:')
    print('  export LD_LIBRARY_PATH=$INSTALL_DIR/lib:$CUDNN_LIB:$CUBLAS_LIB:$CUDA_LIB:\$LD_LIBRARY_PATH')
except Exception as e:
    print('CUDA still unavailable:', e)
    print('Check /tmp/ct2_build.log')
"
