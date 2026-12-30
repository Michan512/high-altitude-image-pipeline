#!/usr/bin/env bash
# Run the MHAB RAM + storage damage simulation (in-flight side).
#
# Usage:
#   ./run_inflight_sim.sh [frames]    default 55 frames (covers all 54 combinations)
#
# WARNING: wipes and recreates ./sim_run/ on every run.
set -uo pipefail

cd "$(dirname "$0")" || exit 1
die() { echo "ERROR: $*" >&2; exit 1; }

FRAMES="${1:-55}"
[[ "$FRAMES" =~ ^[1-9][0-9]*$ ]] || die "frames must be a positive integer (got '$FRAMES')"

# --- 1. Prerequisites --------------------------------------------------------
for f in mhab_ramsim.cpp mhab_inflight.cpp mhab_frame.h mhab_rs_codec.h mhab_rs_format.h sim_damage.py monitor.py; do
    [ -f "$f" ] || die "$f not found; run from the test bench directory"
done
if [ ! -d ezpwd ] || [ ! -d gray16bit_linear ] || [ -z "$(ls -A gray16bit_linear 2>/dev/null)" ]; then
    die "missing ./ezpwd or nonempty gray16bit_linear/; run ./run_functional.sh once first"
fi
for tool in g++ pkg-config python3; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool not found; run ./run_functional.sh once first"
done
avail_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "${avail_gb:-0}" -ge 3 ] || die "only ${avail_gb:-?} GB free here; need at least 3 GB"

# --- 2. Build mhab_ramsim if missing or stale --------------------------------
need_build=0
if [ ! -x mhab_ramsim ]; then
    need_build=1
else
    for src in mhab_ramsim.cpp mhab_inflight.cpp mhab_frame.h mhab_rs_codec.h mhab_rs_format.h; do
        if [ "$src" -nt mhab_ramsim ]; then
            need_build=1
            break
        fi
    done
fi
if [ "$need_build" -eq 1 ]; then
    echo "[1/4] Building mhab_ramsim..."
    OCV_FLAGS=$(pkg-config --cflags --libs opencv4) || die "pkg-config opencv4 failed"
    g++ -O3 -std=c++17 mhab_ramsim.cpp -o mhab_ramsim \
        -lsqlite3 -llz4 -lpthread $OCV_FLAGS || die "mhab_ramsim build failed"
else
    echo "[1/4] mhab_ramsim is up to date."
fi

# --- 3. Fresh workspace (constant path only) ---------------------------------
rm -rf ./sim_run
mkdir -p sim_run/monitor

# --- 4. Run monitored in-flight capture with RAM damage ----------------------
echo "[2/4] Running mhab_ramsim for ${FRAMES} frames..."
# Ctrl-C stops only the capture, cleanly; the frames taken so far still go on to
# the damage step. tee -i survives it so the end of the log is not lost.
trap : INT
MHAB_RAM_LOG=sim_run/ram_damage.csv python3 monitor.py --label inflight --out sim_run/monitor -- \
    ./mhab_ramsim --source gray16bit_linear --archive sim_run/archive --pattern mission --frames "$FRAMES" \
    2>&1 | tee -i sim_run/inflight.log
rc=${PIPESTATUS[0]}
trap - INT
[ "$rc" -eq 0 ] || die "mhab_ramsim failed (exit $rc)"

# --- 5. Check capture counters -----------------------------------------------
captured=$(sed -n 's/.*frames captured=\([0-9]*\).*/\1/p' sim_run/inflight.log | tail -1)
written=$(sed -n 's/.*frames captured=[0-9]* written=\([0-9]*\).*/\1/p' sim_run/inflight.log | tail -1)
dropped=$(sed -n 's/.*dropped=\([0-9]*\).*/\1/p' sim_run/inflight.log | tail -1)
failed=$(sed -n 's/.*failed=\([0-9]*\).*/\1/p' sim_run/inflight.log | tail -1)
echo "[3/4] Frames: captured=${captured:-?} written=${written:-?} dropped=${dropped:-?} failed=${failed:-?}"
if [ "${written:-x}" != "$FRAMES" ] || [ "${dropped:-x}" != "0" ] || [ "${failed:-x}" != "0" ]; then
    echo "WARNING: expected written=${FRAMES}, dropped=0, failed=0 (got written=${written:-?} dropped=${dropped:-?} failed=${failed:-?})" >&2
fi

# --- 6. Apply in-place storage damage ----------------------------------------
echo "[4/4] Applying storage damage..."
python3 sim_damage.py damage sim_run/archive || die "sim_damage.py damage failed"

echo
echo "Outputs in sim_run/:"
echo "  archive/            damaged .mhab files"
echo "  ram_damage.csv      RAM faults injected per frame"
echo "  storage_damage.csv  storage faults injected per frame"
echo "  inflight.log        mhab_ramsim console output"
echo "  monitor/            CPU/RAM/power samples and summary"
echo "Next: ./run_postflight.sh"
