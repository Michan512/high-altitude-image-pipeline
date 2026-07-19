#!/usr/bin/env bash
# MHAB LZ4 benchmark runner for the CM5 (has internet per Wei's setup).
# Pulls RAW16 test images from the shared Google Drive folder, builds, runs.
set -e

DRIVE_URL="https://drive.google.com/drive/folders/1ANVisrWO0FskU7TCZKJoEc1cL_JD2CoB?usp=sharing"
IMG_DIR="test_images"

# --- 1. Dependencies ---
echo "[1/4] Checking dependencies..."
if ! dpkg -s liblz4-dev libopencv-dev >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y liblz4-dev libopencv-dev g++ pkg-config python3-pip
fi
if ! command -v gdown >/dev/null 2>&1; then
    # Debian bookworm on the CM5 needs --break-system-packages for pip installs
    pip3 install --break-system-packages gdown || pip3 install gdown
fi

# --- 2. Pull test images from Drive (skipped if already present) ---
echo "[2/4] Fetching test images..."
if [ -d "$IMG_DIR" ] && [ "$(ls -A "$IMG_DIR" 2>/dev/null)" ]; then
    echo "      $IMG_DIR already populated, skipping download."
else
    mkdir -p "$IMG_DIR"
    gdown --folder "$DRIVE_URL" -O "$IMG_DIR"
    # gdown may nest a subfolder; flatten it
    find "$IMG_DIR" -mindepth 2 -type f -exec mv {} "$IMG_DIR"/ \;
    find "$IMG_DIR" -mindepth 1 -type d -empty -delete
    # remove Windows download artifacts that came along for the ride
    find "$IMG_DIR" -name "*Zone.Identifier*" -delete
fi
echo "      $(ls "$IMG_DIR" | wc -l) file(s) in $IMG_DIR"

# --- 3. Build ---
echo "[3/4] Building..."
g++ -O2 -std=c++17 mhab_lz4_bench.cpp -o mhab_lz4_bench \
    -llz4 $(pkg-config --cflags --libs opencv4)

# --- 4. Run: CPU-only pass, then the real write path with fsync ---
echo "[4/4] Running benchmark..."
./mhab_lz4_bench "$IMG_DIR" --sustained-secs 60
echo
echo "=== Second pass: including SSD write path (fsync + atomic rename) ==="
./mhab_lz4_bench "$IMG_DIR" --sustained-secs 60 --write
