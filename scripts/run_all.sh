#!/usr/bin/env bash
set -euo pipefail

#Folders
SRC_ROOT="../source_raw"
DATA_DIR="../data"
TFS_DIR="../tfs"

PYTHON="python3"
BUILD_TF="build_tfs.py"
ANALYSIS="vibration_response.py"

# -------------------- Logging setup --------------------
LOG_DIR="../logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/vibration_analysis.log"

# Send stdout and stderr to both terminal and log file
exec > >(tee "$LOG_FILE") 2>&1

# Prevent Python output buffering
export PYTHONUNBUFFERED=1

START_TIME=$(date +%s)

# Axis loop
for axis in x y z; do
    echo
    echo "========================================"
    echo " Processing axis: $axis"
    echo "========================================"

    # 1) Clean target data folder
    find "$DATA_DIR" -maxdepth 1 -type f -name "*.txt" -delete
    
    # 2) Copy raw files into data/
    echo "Copying source files: $SRC_ROOT/$axis -> $DATA_DIR"
    cp "$SRC_ROOT/$axis"/* "$DATA_DIR"/

    # 3) Rebuild transfer functions
    echo "Rebuilding TFs..."
    "$PYTHON" "$BUILD_TF"

    # 4) Run analysis for this axis
    echo "Running vibration analysis for axis $axis..."
    "$PYTHON" "$ANALYSIS" --axis "$axis"

done

echo
echo "========================================"
echo "   All axes processed successfully!"
echo "========================================"