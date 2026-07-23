#!/bin/bash
set -e

DIR="/home/nvidia/model-lighweight-code"
echo "=== Setting up LLM Lightweighting Source Code Execution Environment ==="
echo "Target directory: $DIR"

if [ ! -d "$DIR/.venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$DIR/.venv"
fi

echo "Activating virtual environment..."
source "$DIR/.venv/bin/activate"

echo "Upgrading pip and installing numpy & Cython first..."
pip install --upgrade pip setuptools wheel
pip install "numpy>=1.24.0" cython

echo "Installing dependencies from requirements.txt..."
pip install --no-build-isolation -r requirements.txt

echo "Done! Environment ready in $DIR/.venv"
