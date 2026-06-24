import sys
import subprocess

def section(title):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print('='*50)

# ── 1. GPU info ───────────────────────────────────────────────────────────────
section("1. GPU / CUDA driver")
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True
    ).strip()
    print(out)
except Exception as e:
    print(f"nvidia-smi failed: {e}")

# ── 2. CUDA toolkit ───────────────────────────────────────────────────────────
section("2. CUDA toolkit")
try:
    out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT).strip()
    print(out)
except Exception:
    print("nvcc not found — checking via symlink")
    try:
        import glob
        paths = glob.glob("/usr/local/cuda*/version.txt")
        for p in paths:
            print(open(p).read().strip())
    except Exception as e:
        print(f"  {e}")

# ── 3. CTranslate2 ────────────────────────────────────────────────────────────
section("3. CTranslate2")
try:
    import ctranslate2
    print(f"Version : {ctranslate2.__version__}")
    cpu_types = ctranslate2.get_supported_compute_types("cpu")
    print(f"CPU types: {cpu_types}")
    try:
        cuda_types = ctranslate2.get_supported_compute_types("cuda")
        print(f"CUDA types: {cuda_types}")
        cuda_ok = len(cuda_types) > 0
    except Exception as e:
        print(f"CUDA types: FAILED — {e}")
        cuda_ok = False
except ImportError as e:
    print(f"CTranslate2 not installed: {e}")
    cuda_ok = False
    sys.exit(1)

# ── 4. cuDNN check ────────────────────────────────────────────────────────────
section("4. cuDNN libraries")
import glob, os
cudnn_paths = (
    glob.glob("/usr/lib/aarch64-linux-gnu/libcudnn*") +
    glob.glob("/usr/local/cuda*/lib64/libcudnn*") +
    glob.glob("/usr/local/cuda*/targets/*/lib/libcudnn*")
)
if cudnn_paths:
    for p in sorted(set(cudnn_paths))[:10]:
        print(f"  {p}")
else:
    print("  NOT FOUND — this is likely why CUDA is unavailable")
    print("  Fix: sudo apt install libcudnn9-cuda-12")

# ── 5. faster-whisper load test ───────────────────────────────────────────────
section("5. faster-whisper model load")
try:
    from faster_whisper import WhisperModel
    print("Trying device=cuda ...")
    try:
        m = WhisperModel("medium", device="cuda", compute_type="float16")
        print("  SUCCESS — faster-whisper on GPU ready")
    except Exception as e:
        print(f"  CUDA failed: {e}")
        print("Trying device=cpu ...")
        try:
            m = WhisperModel("medium", device="cpu", compute_type="int8")
            print("  SUCCESS — faster-whisper on CPU (fallback)")
        except Exception as e2:
            print(f"  CPU also failed: {e2}")
except ImportError as e:
    print(f"faster-whisper not installed: {e}")

# ── Summary ───────────────────────────────────────────────────────────────────
section("Summary")
if cuda_ok:
    print("✓ CTranslate2 CUDA support is AVAILABLE")
    print("  → faster-whisper will run on GPU")
else:
    print("✗ CTranslate2 CUDA support is NOT available")
    print("  → faster-whisper will run on CPU (slower but functional)")
    print()
    print("To enable GPU:")
    print("  sudo apt install libcudnn9-cuda-12")
    print("  then restart the server")
