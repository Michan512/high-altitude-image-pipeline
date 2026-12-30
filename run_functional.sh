#!/usr/bin/env bash
# MHAB v3 functional test — Pi 5 / CM5 over SSH or any Debian-like PC.
#   build -> mhab_test -> mission run -> postflight/pixel compare/DS-07
#   -> restart, failover, full-disk, SIGTERM, kill -9 tests
#
# Run from the directory holding mhab_inflight.cpp, mhab_postflight.cpp,
# mhab_test.cpp, mhab_frame.h, mhab_rs_codec.h, mhab_rs_format.h. Run inside tmux.
#
# Usage:
#   ./run_functional.sh [run_secs]                 default 30 s mission run
#   DRIVE_URL=<gdrive folder> ./run_functional.sh  fetch frames if none present
#   SKIP_DEPS=1 ./run_functional.sh                skip dependency check/install
#   PYTHON=python3.11 ./run_functional.sh          choose Python interpreter
#
# WARNING: deletes and recreates ./functional_run/ on every run (archives,
# exports and logs). Does not touch ./mhab_archive/.
set -uo pipefail

RUN_SECS="${1:-30}"
SRC_DIR="gray16bit_linear"
WORK="functional_run"
DRIVE_URL="${DRIVE_URL:-}"
PYTHON="${PYTHON:-python3}"
SKIP_DEPS="${SKIP_DEPS:-0}"

RESULTS=(); FAILS=0
record() {  # record "name" <exit status>
    if [ "$2" -eq 0 ]; then RESULTS+=("PASS  $1"); else RESULTS+=("FAIL  $1"); FAILS=$((FAILS+1)); fi
}
die() { echo "ERROR: $*" >&2; exit 1; }
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

for f in mhab_inflight.cpp mhab_postflight.cpp mhab_test.cpp mhab_frame.h mhab_rs_codec.h mhab_rs_format.h; do
    [ -f "$f" ] || die "$f not found in $(pwd)"
done

# Helper: count rows in frames_v3 table using Python's sqlite3 module.
db_count() {
    "$PYTHON" - "$1" <<'EOF'
import sqlite3, sys
try:
    con = sqlite3.connect(sys.argv[1])
    n = con.execute("SELECT COUNT(*) FROM frames_v3").fetchone()[0]
    con.close()
    print(n)
except Exception:
    print("err")
EOF
}

# Helper: list sorted integer frame IDs in a directory.
frame_ids() {
    "$PYTHON" - "$1" <<'EOF'
import os, re, sys
d = sys.argv[1]
if not os.path.isdir(d):
    sys.exit(0)
ids = []
for f in os.listdir(d):
    m = re.fullmatch(r"frame_(\d+)\.mhab", f)
    if m:
        ids.append(int(m.group(1)))
print(" ".join(str(x) for x in sorted(ids)))
EOF
}

# --- 1. Dependencies ---------------------------------------------------------
echo "[1/6] Dependencies..."
[ -n "${TMUX:-}" ] || echo "      WARNING: not inside tmux. If SSH drops, the test dies mid-run."
if [ "$SKIP_DEPS" != "1" ]; then
    PKGS="g++ git pkg-config liblz4-dev libsqlite3-dev libopencv-dev python3-opencv python3-numpy"
    if ! command -v g++ >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 \
       || ! command -v pkg-config >/dev/null 2>&1 || ! dpkg -s $PKGS >/dev/null 2>&1; then
        $SUDO apt-get update && $SUDO apt-get install -y $PKGS || die "apt install failed"
    fi
fi
if [ ! -d ezpwd ]; then
    git clone --depth 1 https://github.com/pjkundert/ezpwd-reed-solomon.git ezpwd \
        || die "ezpwd clone failed"
fi

# --- 2. Build (in parallel) --------------------------------------------------
echo "[2/6] Building..."
OCV_FLAGS=$(pkg-config --cflags --libs opencv4) || die "pkg-config opencv4 failed"
g++ -O3 -std=c++17 mhab_inflight.cpp -o mhab_inflight \
    -lsqlite3 -llz4 -lpthread $OCV_FLAGS &
pid_inf=$!
g++ -O3 -std=c++17 mhab_postflight.cpp -o mhab_postflight \
    -isystem ezpwd/c++ -llz4 -lpthread &
pid_post=$!
g++ -O2 -std=c++17 mhab_test.cpp -o mhab_test \
    -isystem ezpwd/c++ -llz4 &
pid_test=$!

wait "$pid_inf"  || die "mhab_inflight build failed"
wait "$pid_post" || die "mhab_postflight build failed"
wait "$pid_test" || die "mhab_test build failed"

# --- 3. Test frames & workspace ----------------------------------------------
echo "[3/6] Test frames..."
mkdir -p "$SRC_DIR"
if [ -z "$(ls -A "$SRC_DIR")" ]; then
    [ -n "$DRIVE_URL" ] || die "$SRC_DIR is empty. Copy a mono16 frame into it, or set DRIVE_URL."
    command -v gdown >/dev/null 2>&1 \
        || pip3 install --break-system-packages gdown || pip3 install gdown || die "gdown install failed"
    gdown --folder "$DRIVE_URL" -O "$SRC_DIR" || die "gdown failed"
    find "$SRC_DIR" -mindepth 2 -type f -exec mv {} "$SRC_DIR"/ \;
    find "$SRC_DIR" -mindepth 1 -type d -empty -delete
fi
find "$SRC_DIR" -name "*Zone.Identifier*" -delete

# Every file in SRC_DIR must load as mono16. If there is only one frame, make 3
# variants so that a frame written under the wrong ID is detectable.
"$PYTHON" - "$SRC_DIR" <<'EOF' || die "frame check failed (see above)"
import sys, os, cv2, numpy as np
d = sys.argv[1]
files = sorted(os.path.join(d, f) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
for f in files:
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint16 or im.ndim != 2:
        desc = "unreadable" if im is None else f"{im.dtype} {im.shape}"
        print(f"      BAD  {os.path.basename(f)}: {desc}. Need single-channel 16-bit.")
        sys.exit(1)
    print(f"      ok   {os.path.basename(f)}  {im.shape[1]}x{im.shape[0]} uint16")
if len(files) == 1:
    im = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
    for name, v in [("fliplr", np.fliplr(im)), ("flipud", np.flipud(im)), ("roll", np.roll(im, 1000))]:
        p = os.path.join(d, f"zz_variant_{name}.png")
        cv2.imwrite(p, np.ascontiguousarray(v))
        print(f"      made {os.path.basename(p)}")
EOF

avail_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$avail_gb" -ge 3 ] || die "only ${avail_gb} GB free here; need ~3 GB"

rm -rf "$WORK"
mkdir -p "$WORK"

# --- 4. Unit tests -----------------------------------------------------------
echo "[4/6] Running mhab_test..."
./mhab_test 2>&1 | tee "$WORK/mhab_test.log"
record "mhab_test unit suite" ${PIPESTATUS[0]}

# --- 5. Mission run (alone, so drops measure real performance) ---------------
echo
echo "[5/6] Mission run for ${RUN_SECS}s, then SIGINT..."
MISSION="$WORK/mission"
MISSION_OUT="$WORK/mission_out"
MISSION_LOG="$WORK/mission.log"
timeout --preserve-status -k 180 -s INT "$RUN_SECS" \
    ./mhab_inflight --source "$SRC_DIR" --archive "$MISSION" 2>&1 | tee "$MISSION_LOG"
rc=${PIPESTATUS[0]}

written=$(sed -n 's/.*frames captured=[0-9]* written=\([0-9]*\).*/\1/p' "$MISSION_LOG" | tail -1)
dropped=$(sed -n 's/.*dropped=\([0-9]*\).*/\1/p' "$MISSION_LOG" | tail -1)
failed=$(sed -n 's/.*failed=\([0-9]*\).*/\1/p' "$MISSION_LOG" | tail -1)

[ "$rc" -eq 0 ] && [ -n "$written" ] && [ "$written" -gt 0 ]
record "mission inflight clean exit, written=${written:-?}" $?

[ "${dropped:-x}" = "0" ] && [ "${failed:-x}" = "0" ]
record "mission zero dropped/failed (dropped=${dropped:-?} failed=${failed:-?})" $?

! grep -qE '\[Writer\].*failed:|\[DB Error\]' "$MISSION_LOG"
record "mission no writer/DB errors in log" $?

n_tmp=$(find "$MISSION" -maxdepth 1 -name '*.tmp' 2>/dev/null | wc -l)
[ "$n_tmp" -eq 0 ]
record "mission no leftover .tmp files ($n_tmp)" $?

n_mhab=$(find "$MISSION" -maxdepth 1 -name 'frame_[0-9]*.mhab' ! -name '*.partial.mhab' 2>/dev/null | wc -l)
n_db=$(db_count "$MISSION/mission_data.db")
[ "$n_mhab" = "${written:-x}" ] && [ "$n_db" = "${written:-x}" ]
record "mission file count == written == DB rows ($n_mhab vs ${written:-?} vs $n_db)" $?

echo "      postflight decode on mission archive..."
./mhab_postflight "$MISSION" --out "$MISSION_OUT" 2>&1 | tee "$WORK/mission_postflight.log"
record "mission postflight exit 0 (all exact)" ${PIPESTATUS[0]}

"$PYTHON" - "$SRC_DIR" "$MISSION_OUT" "${written:-0}" <<'EOF'
import sys, os, re, cv2, numpy as np
src_dir, out_dir, written = sys.argv[1], sys.argv[2], int(sys.argv[3])
srcs = sorted(os.path.join(src_dir, f) for f in os.listdir(src_dir)
              if os.path.isfile(os.path.join(src_dir, f)))
imgs = [cv2.imread(s, cv2.IMREAD_UNCHANGED) for s in srcs]
outs = [f for f in os.listdir(out_dir) if f.endswith(".pgm")] if os.path.isdir(out_dir) else []
bad = 0
for f in outs:
    fid = int(re.search(r"frame_(\d+)", f).group(1))
    out = cv2.imread(os.path.join(out_dir, f), cv2.IMREAD_UNCHANGED)
    if out is None or not np.array_equal(out, imgs[(fid - 1) % len(imgs)]):
        bad += 1
        print(f"      MISMATCH {f}")
print(f"      pixel compare: {len(outs)} exported, {bad} mismatched")
sys.exit(0 if outs and bad == 0 and len(outs) == written else 1)
EOF
record "mission exported pixels == source, all frames" $?

echo "      DS-07 --inject 16 and 17 (in parallel)..."
./mhab_postflight "$MISSION" --no-export --inject 16 > "$WORK/inject_16.log" 2>&1 &
pid_i16=$!
./mhab_postflight "$MISSION" --no-export --inject 17 > "$WORK/inject_17.log" 2>&1 &
pid_i17=$!
wait "$pid_i16"; record "DS-07 inject 16 (exit 0 PASS)" $?
wait "$pid_i17"; record "DS-07 inject 17 (exit 0 PASS)" $?

# --- 6. Independent fault/lifecycle tests (in parallel with each other) ------
echo
echo "[6/6] Failover test alone, then restart, full-disk, SIGTERM, kill -9 in parallel..."

rec_to() {
    local file="$1" name="$2" status="$3"
    if [ "$status" -eq 0 ]; then echo "PASS  $name" >> "$file"; else echo "FAIL  $name" >> "$file"; fi
}

test_restart() {
    local out="$WORK/results_restart.txt"
    local d="$WORK/restart"
    : > "$out"
    mkdir -p "$d"
    ./mhab_inflight --source "$SRC_DIR" --archive "$d" --pattern steady --frames 3 \
        > "$WORK/restart_a.log" 2>&1
    local rc_a=$?
    rec_to "$out" "restart run A exit 0" "$rc_a"
    md5sum "$d"/frame_*.mhab > "$WORK/restart_a.md5" 2>/dev/null

    # Fake leftover truncated file for ID 9.
    "$PYTHON" - "$d/frame_00000003.mhab" "$d/frame_00000009.mhab.tmp" <<'EOF'
import sys
data = open(sys.argv[1], "rb").read()
open(sys.argv[2], "wb").write(data[:-5000])
EOF

    timeout --preserve-status -k 30 -s TERM 60 \
        ./mhab_inflight --source "$SRC_DIR" --archive "$d" --pattern steady --frames 3 \
        > "$WORK/restart_b.log" 2>&1
    local rc_b=$?
    rec_to "$out" "restart run B exit 0" "$rc_b"

    md5sum -c "$WORK/restart_a.md5" > "$WORK/restart_md5.log" 2>&1
    rec_to "$out" "restart run A files unchanged" $?

    [ -f "$d/frame_00000010.mhab" ] && [ -f "$d/frame_00000011.mhab" ] && [ -f "$d/frame_00000012.mhab" ]
    rec_to "$out" "restart run B wrote IDs 10,11,12" $?

    [ -f "$d/frame_00000009.partial.mhab" ]
    rec_to "$out" "restart leftover renamed to frame_00000009.partial.mhab" $?

    local n_db
    n_db=$(db_count "$d/mission_data.db")
    [ "$n_db" = "6" ]
    rec_to "$out" "restart DB rows == 6 (got $n_db)" $?

    ! grep -q '\[DB Error\]' "$WORK/restart_a.log" "$WORK/restart_b.log"
    rec_to "$out" "restart no DB errors in logs" $?
}

# Highest frame ID in a directory, 0 if there is none.
max_id() {
    local ids; ids=$(frame_ids "$1"); ids=${ids##* }; echo "${ids:-0}"
}

wait_until() {  # wait_until <max seconds> <condition>
    local end=$((SECONDS + $1))
    until eval "$2"; do [ "$SECONDS" -lt "$end" ] || return 1; sleep 0.2; done
}

test_failover() {
    local out="$WORK/results_failover.txt"
    : > "$out"
    if [ "$(id -u)" -eq 0 ]; then
        echo "NOTE: skipping failover test (running as root; chmod does not block root)"
        echo "SKIP  failover (running as root)" >> "$out"
        return 0
    fi
    local ssd="$WORK/failover/ssd"
    local sd="$WORK/failover/sd"
    mkdir -p "$ssd" "$sd"
    ./mhab_inflight --source "$SRC_DIR" --archive "$ssd" --fallback "$sd" --pattern steady \
        > "$WORK/failover.log" 2>&1 &
    local pid=$!
    # Wait for events, not fixed times: an SD card can stall a write for seconds.
    wait_until 60 '[ "$(max_id "$ssd")" -ge 2 ]'
    chmod 555 "$ssd"
    wait_until 60 '[ "$(max_id "$sd")" -ge 1 ]'
    chmod 755 "$ssd"
    wait_until 60 '[ "$(max_id "$ssd")" -gt "$(max_id "$sd")" ]'
    kill -INT "$pid" 2>/dev/null || true
    wait "$pid"
    local rc=$?
    chmod 755 "$ssd" 2>/dev/null || true

    [ "$rc" -eq 0 ] || [ "$rc" -eq 2 ]
    rec_to "$out" "failover clean/expected exit ($rc)" $?

    "$PYTHON" - "$ssd" "$sd" <<'EOF' > "$WORK/failover_ids.log" 2>&1
import os, re, sys
def ids(d):
    s = set()
    if os.path.isdir(d):
        for f in os.listdir(d):
            m = re.fullmatch(r"frame_(\d+)\.mhab", f)
            if m: s.add(int(m.group(1)))
    return s
ssd, sd = ids(sys.argv[1]), ids(sys.argv[2])
print(f"ssd={sorted(ssd)} sd={sorted(sd)}")
ok = (len(sd) >= 1 and len(ssd) >= 2 and ssd.isdisjoint(sd)
      and min(ssd) < min(sd) and max(ssd) > max(sd))
sys.exit(0 if ok else 1)
EOF
    rec_to "$out" "failover IDs in sd, ssd before & after, disjoint" $?

    ./mhab_postflight "$ssd" --no-export > "$WORK/failover_post_ssd.log" 2>&1
    rec_to "$out" "failover ssd decodes exact" $?
    ./mhab_postflight "$sd" --no-export > "$WORK/failover_post_sd.log" 2>&1
    rec_to "$out" "failover sd decodes exact" $?

    [ -f "$ssd/fault_log.csv" ] && [ -f "$sd/fault_log.csv" ]
    rec_to "$out" "failover fault_log.csv exists in both dirs" $?
}

test_fulldisk() {
    local out="$WORK/results_fulldisk.txt"
    local d="$WORK/fulldisk"
    : > "$out"
    mkdir -p "$d"
    timeout --preserve-status -k 30 -s INT 3 \
        ./mhab_inflight --source "$SRC_DIR" --archive "$d" --pattern steady --stop-below 100 \
        > "$WORK/fulldisk.log" 2>&1
    local rc=$?
    local n_mhab
    n_mhab=$(find "$d" -maxdepth 1 -name '*.mhab' 2>/dev/null | wc -l)
    [ "$rc" -eq 0 ] && [ "$n_mhab" -eq 0 ]
    rec_to "$out" "full-disk pacing captured 0 frames and exited 0 (rc=$rc files=$n_mhab)" $?
}

test_sigterm() {
    local out="$WORK/results_sigterm.txt"
    local d="$WORK/sigterm"
    : > "$out"
    mkdir -p "$d"
    timeout --preserve-status -k 30 -s TERM 3 \
        ./mhab_inflight --source "$SRC_DIR" --archive "$d" --pattern steady \
        > "$WORK/sigterm.log" 2>&1
    local rc=$?
    local n_mhab n_db
    n_mhab=$(find "$d" -maxdepth 1 -name 'frame_[0-9]*.mhab' ! -name '*.partial.mhab' 2>/dev/null | wc -l)
    n_db=$(db_count "$d/mission_data.db")
    [ "$rc" -eq 0 ] && [ "$n_db" = "$n_mhab" ]
    rec_to "$out" "SIGTERM exit 0 and DB rows == files (rc=$rc files=$n_mhab db=$n_db)" $?
}

test_kill9() {
    local out="$WORK/results_kill9.txt"
    local d="$WORK/kill9"
    : > "$out"
    mkdir -p "$d"
    ./mhab_inflight --source "$SRC_DIR" --archive "$d" --pattern mission \
        > "$WORK/kill9.log" 2>&1 &
    local pid=$!
    # Kill in the middle of a burst, once some frames are on disk.
    wait_until 60 '[ "$(max_id "$d")" -ge 3 ]'
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    local n_mhab
    n_mhab=$(find "$d" -maxdepth 1 -name 'frame_[0-9]*.mhab' ! -name '*.partial.mhab' 2>/dev/null | wc -l)
    if [ "$n_mhab" -gt 0 ]; then
        ./mhab_postflight "$d" --no-export > "$WORK/kill9_postflight.log" 2>&1
        rec_to "$out" "kill -9 surviving $n_mhab .mhab files decode exact" $?
    else
        rec_to "$out" "kill -9 wrote at least one .mhab file" 1
    fi
}

test_failover   # alone: it depends on the disk keeping up
test_restart  & pid_r=$!
test_fulldisk & pid_d=$!
test_sigterm  & pid_t=$!
test_kill9    & pid_k=$!

wait "$pid_r" "$pid_d" "$pid_t" "$pid_k"

for f in "$WORK"/results_*.txt; do
    [ -f "$f" ] || continue
    while IFS= read -r line; do
        RESULTS+=("$line")
        case "$line" in FAIL*) FAILS=$((FAILS + 1)) ;; esac
    done < "$f"
done

# --- Summary -----------------------------------------------------------------
echo
echo "==== MHAB v3 FUNCTIONAL TEST ===="
printf '  %s\n' "${RESULTS[@]}"
echo "  logs & artifacts: $WORK/"
if [ "$FAILS" -eq 0 ]; then echo "  RESULT: ALL PASS"; else echo "  RESULT: $FAILS FAILED"; fi
exit $(( FAILS > 0 ))
