#!/bin/bash
# ==============================================================================
# setup_environment.sh — Set up the environment for all chapter sample codes
#
# This script:
#   1. Creates (or reuses) the project .venv with --system-site-packages
#      enabled so system-installed TensorRT bindings are accessible.
#   2. Installs all Python dependencies from requirements.txt.
#   3. Handles TensorRT specially (pip fallback → system package).
#   4. Validates the environment by importing key modules.
#
# Usage:
#   cd /home/awe/disk/model-light-weight-code
#   bash setup_environment.sh
# ==============================================================================
set -e

DIR="$PWD"
VENV_DIR="$DIR/.venv"

echo "========================================"
echo "  LLM Lightweighting Environment Setup"
echo "========================================"
echo "Project dir : $DIR"
echo "Venv dir    : $VENV_DIR"
echo ""

# --------------------------------------------------------------------------
# Step 1: Create/recreate venv with --system-site-packages
#         This is needed so that the system-installed TensorRT (python3-libnvinfer)
#         can be accessed from within the venv.
# --------------------------------------------------------------------------
echo "[1/4] Checking virtual environment..."

# Check if venv already has system-site-packages enabled
if [ -f "$VENV_DIR/pyvenv.cfg" ]; then
    SYSTEM_SITE=$(grep "include-system-site-packages" "$VENV_DIR/pyvenv.cfg" | awk -F '=' '{print $2}' | tr -d ' ')
fi

if [ "$SYSTEM_SITE" != "true" ]; then
    echo "  → Recreating venv with --system-site-packages for TensorRT access..."
    # Save currently installed packages
    if [ -f "$VENV_DIR/bin/pip" ]; then
        "$VENV_DIR/bin/pip" freeze > /tmp/existing_pkgs_backup.txt 2>/dev/null || true
    fi
    rm -rf "$VENV_DIR"
    python3 -m venv --system-site-packages "$VENV_DIR"
    echo "  ✓ Venv created with system-site-packages enabled"
else
    echo "  ✓ Venv already has system-site-packages enabled"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# --------------------------------------------------------------------------
# Step 2: Upgrade pip and install build tools
# --------------------------------------------------------------------------
echo ""
echo "[2/4] Upgrading pip and build tools..."
pip install --upgrade pip setuptools wheel
pip install "numpy>=1.24.0" cython

# --------------------------------------------------------------------------
# Step 3: Install all dependencies from requirements.txt
#         TensorRT is handled specially: try pip first, fallback to system pkg.
# --------------------------------------------------------------------------
echo ""
echo "[3/4] Installing dependencies from requirements.txt..."

# Install everything except tensorrt (which may not be on PyPI for all platforms)
grep -v "^tensorrt$" requirements.txt | pip install --no-build-isolation -r /dev/stdin 2>&1 | tail -5

# TensorRT: Try pip install first; if it fails, rely on system package
echo ""
echo "  → Installing tensorrt..."
if ! pip install tensorrt 2>/dev/null; then
    echo "    ⚠ tensorrt pip package not available, checking system package..."
    if python -c "import tensorrt" 2>/dev/null; then
        echo "    ✓ Using system-installed TensorRT (via --system-site-packages)"
    else
        echo "    ✗ TensorRT not available. pytorch_to_tensorrt_conversion.py will not work."
        echo "      Install via: sudo apt-get install python3-libnvinfer"
    fi
fi

# --------------------------------------------------------------------------
# Step 4: Validate the environment
# --------------------------------------------------------------------------
echo ""
echo "[4/4] Validating environment..."
echo ""

ERRORS=0

validate_import() {
    local pkg="$1"
    local import_name="${2:-$1}"
    if python -c "import $import_name" 2>/dev/null; then
        echo "  ✓ $pkg"
    else
        echo "  ✗ $pkg (import failed)"
        ERRORS=$((ERRORS + 1))
    fi
}

echo "  Core packages:"
validate_import "numpy" "numpy"
validate_import "torch" "torch"
validate_import "onnx" "onnx"
validate_import "onnxruntime" "onnxruntime"
validate_import "transformers" "transformers"

echo ""
echo "  TensorFlow & conversion tools:"
validate_import "tensorflow" "tensorflow"
validate_import "tf2onnx" "tf2onnx"
validate_import "onnx-tf" "onnx_tf"
validate_import "onnx2pytorch" "onnx2pytorch"

echo ""
echo "  GPU & TensorRT:"
validate_import "pycuda" "pycuda"
validate_import "tensorrt" "tensorrt"

echo ""
echo "  ONNX Runtime quantization:"
if python -c "from onnxruntime.quantization import quantize_dynamic, QuantType" 2>/dev/null; then
    echo "  ✓ onnxruntime.quantization"
else
    echo "  ✗ onnxruntime.quantization (import failed)"
    ERRORS=$((ERRORS + 1))
fi

echo ""
echo "  GPU / CUDA:"
if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    echo "  ✓ CUDA available ($DEVICE)"
else
    echo "  ✗ CUDA not available to PyTorch"
    ERRORS=$((ERRORS + 1))
fi

echo ""
echo "========================================"
if [ $ERRORS -eq 0 ]; then
    echo "  ✅ All dependencies are ready!"
else
    echo "  ⚠  $ERRORS package(s) had issues (see above)"
fi
echo "========================================"
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To run a sample script:"
echo "  python ch3/<script_name>.py"
echo ""
