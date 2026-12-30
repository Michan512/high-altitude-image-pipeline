#!/usr/bin/env bash
# Run mhab_postflight (monitored) and, when simulation logs exist, verify results.
#
# Usage:
#   [FORMAT=pgm|fits] ./run_postflight.sh [archive] [out]
#     archive defaults to sim_run/archive
#     out defaults to <parent of archive>/recovered
#
# Never deletes any files.
set -uo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

FORMAT="${FORMAT:-pgm}"
if [ "$FORMAT" != "pgm" ] && [ "$FORMAT" != "fits" ]; then
    die "FORMAT must be pgm or fits (got '$FORMAT')"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Resolve caller-supplied paths before changing into the script directory.
if [ $# -ge 1 ]; then
    ARCHIVE="$(realpath -m "$1")"
else
    ARCHIVE="$SCRIPT_DIR/sim_run/archive"
fi
PARENT="$(dirname "$ARCHIVE")"
if [ $# -ge 2 ]; then
    OUT="$(realpath -m "$2")"
else
    OUT="$PARENT/recovered"
fi

cd "$SCRIPT_DIR" || die "cannot cd to $SCRIPT_DIR"

# --- 1. Build mhab_postflight if missing or stale ----------------------------
need_build=0
if [ ! -x mhab_postflight ]; then
    need_build=1
else
    for src in mhab_postflight.cpp mhab_frame.h mhab_rs_codec.h mhab_rs_format.h; do
        if [ "$src" -nt mhab_postflight ]; then
            need_build=1
            break
        fi
    done
fi
if [ "$need_build" -eq 1 ]; then
    echo "[1/3] Building mhab_postflight..."
    g++ -O3 -std=c++17 mhab_postflight.cpp -o mhab_postflight \
        -isystem ezpwd/c++ -llz4 -lpthread || die "mhab_postflight build failed"
else
    echo "[1/3] mhab_postflight is up to date."
fi

# --- 2. Run monitored postflight decoder -------------------------------------
echo "[2/3] Decoding $ARCHIVE -> $OUT (format=$FORMAT)..."
mkdir -p "$PARENT/monitor"
python3 monitor.py --label postflight --out "$PARENT/monitor" -- \
    ./mhab_postflight "$ARCHIVE" --out "$OUT" --format "$FORMAT" \
    2>&1 | tee "$PARENT/postflight.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then
    die "mhab_postflight failed unexpectedly (exit $rc)"
fi

# --- 3. Verify against simulation logs if present ----------------------------
RAM_LOG="$PARENT/ram_damage.csv"
STORAGE_LOG="$PARENT/storage_damage.csv"
if [ -f "$RAM_LOG" ] && [ -f "$STORAGE_LOG" ]; then
    if [ "$FORMAT" = "pgm" ]; then
        echo "[3/3] Verifying recovered PGMs..."
        python3 sim_damage.py verify \
            --archive "$ARCHIVE" \
            --recovered "$OUT" \
            --source gray16bit_linear \
            --ram-log "$RAM_LOG" \
            --storage-log "$STORAGE_LOG" \
            --report "$PARENT/report.csv"
        exit $?
    else
        echo "[3/3] Skipping pixel verification (needs FORMAT=pgm)."
        exit "$rc"
    fi
else
    echo "[3/3] No simulation logs in $PARENT; skipping verification."
    exit "$rc"
fi
