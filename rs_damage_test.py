#!/usr/bin/env python3
"""
MHAB v3 on-disk damage test: does Reed-Solomon repair damage to .mhab files?

Makes a real archive with mhab_inflight, corrupts copies of one frame file in
controlled ways, decodes each with mhab_postflight, and checks the result
against the known-good source frame.

Run from the folder with mhab_inflight, mhab_postflight and gray16bit_linear/:
    python3 rs_damage_test.py
Needs: numpy, cv2 (python3-opencv). Writes everything under ./rs_damage/;
images for visual comparison go to ./rs_damage/compare/.
"""
import concurrent.futures
import csv
import os
import re
import shutil
import struct
import subprocess
import sys
import numpy as np
import cv2

RS_N, RS_K, RS_T = 255, 223, 16
SECTOR = 4096
META_SHARD = 16
META_CAPACITY = RS_K * META_SHARD          # 3568
META_DISK = SECTOR                         # 4096
MAGIC = 0x4D484142
FORMAT_VERSION = 3
FRAME_NAME = "frame_00000001.mhab"
PGM_NAME = "frame_00000001.pgm"

ROOT = os.path.abspath(os.path.dirname(__file__) or ".")
WORK = os.path.join(ROOT, "rs_damage")
rng = np.random.default_rng(12345)         # fixed seed: reproducible damage


# ---------------------------------------------------------------- helpers
def die(msg):
    print("ERROR:", msg)
    sys.exit(1)

def make_archive():
    """Run inflight for 1 frame in steady pattern and return its .mhab bytes."""
    d = os.path.join(WORK, "src_archive")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    src_dir = os.path.join(ROOT, "gray16bit_linear")
    r = subprocess.run(
        [os.path.join(ROOT, "mhab_inflight"),
         "--pattern", "steady", "--frames", "1",
         "--archive", d, "--source", src_dir],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        die(f"mhab_inflight failed (rc={r.returncode}): {r.stdout}\n{r.stderr}")
    target = os.path.join(d, FRAME_NAME)
    if not os.path.exists(target):
        die(f"mhab_inflight did not create {target}")
    with open(target, "rb") as f:
        return bytearray(f.read())

def parse_meta(buf):
    """Read header + chunk table straight from metadata copy A (systematic RS)."""
    raw = bytes(buf[:META_CAPACITY])
    f = struct.unpack_from("<IHHIIQIIIIII4I", raw, 0)
    h = dict(zip(
        ["magic", "version", "n_chunks", "crc32_meta", "frame_id", "ts_ns",
         "width", "height", "chunk_rows", "payload_bytes", "shard_bytes",
         "n_stripes"],
        f[:12],
    ))
    if h["magic"] != MAGIC:
        die("magic not found in raw file; codec not systematic?")
    if h["version"] != FORMAT_VERSION:
        die(f"unexpected format version {h['version']}, expected {FORMAT_VERSION}")
    h["descs"] = [struct.unpack_from("<4I", raw, 64 + 16 * c) for c in range(h["n_chunks"])]
    return h

def corrupt_stripe_all_codewords(buf, base, S, n_errs):
    """Flip n_errs distinct bytes in every codeword of a stripe (vectorised)."""
    arr = np.frombuffer(buf, dtype=np.uint8, count=RS_N * S, offset=base).reshape(RS_N, S)
    keys = rng.random((RS_N, S))
    rows = np.argpartition(keys, n_errs, axis=0)[:n_errs, :]
    cols = np.arange(S)[None, :]
    vals = rng.integers(1, 256, size=(n_errs, S), dtype=np.uint8)
    arr[rows, cols] ^= vals

def corrupt_offsets(buf, offsets, n):
    """XOR n distinct positions from `offsets` with a nonzero byte."""
    for o in rng.choice(offsets, size=n, replace=False):
        buf[int(o)] ^= int(rng.integers(1, 256))

def chunks_overlapping_payload(start_off, end_off_excl, descs):
    """Chunk indices whose compressed byte range overlaps [start_off, end_off_excl)."""
    out, p = set(), 0
    for c, (cmp_b, *_rest) in enumerate(descs):
        if p < end_off_excl and p + cmp_b > start_off:
            out.add(c)
        p += cmp_b
    return out

def parse_row_ranges(spec, chunk_rows, height):
    """Convert inclusive row ranges like '0-162;326-488' to a set of chunk indices."""
    out = set()
    if not spec:
        return out
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
        else:
            a = b = int(part)
        c0 = max(0, a // chunk_rows)
        c1 = min((height - 1) // chunk_rows, b // chunk_rows)
        for c in range(c0, c1 + 1):
            out.add(c)
    return out

def run_postflight(case_dir, chunk_rows, height):
    out_dir = os.path.join(case_dir, "out")
    r = subprocess.run(
        [os.path.join(ROOT, "mhab_postflight"), case_dir, "--out", out_dir],
        capture_output=True, text=True,
    )
    txt = r.stdout + r.stderr
    with open(os.path.join(case_dir, "postflight.log"), "w") as f:
        f.write(txt)
    g = lambda pat: int(m.group(1)) if (m := re.search(pat, txt)) else -1

    manifest_lost = set()
    manifest_path = os.path.join(out_dir, "manifest.csv")
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                manifest_lost |= parse_row_ranges(row.get("lost_rows", ""), chunk_rows, height)

    return dict(
        rc=r.returncode,
        exact=g(r"exact:\s+(\d+)"),
        unreadable=g(r"unreadable:\s+(\d+)"),
        chunks_lost=g(r"chunks lost:\s+(\d+)"),
        chunks_suspect=g(r"chunks suspect:\s+(\d+)"),
        ram_repaired=g(r"RAM bits repaired:\s+(\d+)"),
        total=g(r"codewords:\s+(\d+)"),
        clean=g(r"clean:\s+(\d+)"),
        corrected=g(r"corrected by RS:\s+(\d+)"),
        failed=g(r"unrecoverable:\s+(\d+)"),
        manifest_lost=manifest_lost,
    )

def pixel_damage(case_dir, src, chunk_rows):
    """None if no export; else set of chunk indices whose rows differ from source."""
    p = os.path.join(case_dir, "out", PGM_NAME)
    if not os.path.exists(p):
        return None
    out = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if out is None or out.shape != src.shape:
        return {"shape-mismatch"}
    bad_rows = np.nonzero(np.any(out != src, axis=1))[0]
    return set(np.unique(bad_rows // chunk_rows).tolist())


# ---------------------------------------------------------------- visual compare
VIEW_W = 1500   # max width of each panel in the side-by-side image

def make_stretch(src):
    """8-bit display stretch from the SOURCE frame; reused for every case so
    brightness differences are real, not a re-stretch artefact."""
    lo, hi = np.percentile(src, [0.5, 99.5])
    hi = max(hi, lo + 1)
    return lambda im: (np.clip((im.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

def _fit(im, interp):
    h, w = im.shape[:2]
    if w <= VIEW_W:
        return im
    return cv2.resize(im, (VIEW_W, round(h * VIEW_W / w)), interpolation=interp)

def _label(im, text):
    im = im.copy()
    cv2.putText(im, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(im, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return im

def save_comparison(case_dir, name, src, stretch, cmp_dir):
    """Writes, per case:
         <case>_decoded16.png  exact 16-bit decoded frame (compare this to the source)
         <case>_compare.png    [source | decoded | changed pixels in red], display-stretched"""
    tag = name.split()[0]
    src_v = cv2.cvtColor(stretch(src), cv2.COLOR_GRAY2BGR)
    p = os.path.join(case_dir, "out", PGM_NAME)
    out = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
    if out is None or out.shape != src.shape:
        dec_v = np.zeros_like(src_v)
        cv2.putText(dec_v, "NO EXPORT", (src_v.shape[1] // 4, src_v.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 8, cv2.LINE_AA)
        mask = np.ones(src.shape, bool)
    else:
        cv2.imwrite(os.path.join(cmp_dir, f"{tag}_decoded16.png"), out)
        dec_v = cv2.cvtColor(stretch(out), cv2.COLOR_GRAY2BGR)
        mask = out != src
    # changed-pixel map: dimmed source, changed pixels pure red. Downscaling
    # uses AREA + threshold so a thin band cannot vanish when shrunk.
    diff_v = (src_v * 0.4).astype(np.uint8)
    m = _fit(mask.astype(np.float32), cv2.INTER_AREA) > 0
    diff_v = _fit(diff_v, cv2.INTER_AREA)
    diff_v[m] = (0, 0, 255)
    n = int(mask.sum())
    panels = [_label(_fit(src_v, cv2.INTER_AREA), "SOURCE"),
              _label(_fit(dec_v, cv2.INTER_AREA), f"DECODED  case {tag}"),
              _label(diff_v, f"CHANGED: {n:,} px ({100 * n / mask.size:.2f}%)")]
    gap = np.full((panels[0].shape[0], 8, 3), 128, np.uint8)
    cv2.imwrite(os.path.join(cmp_dir, f"{tag}_compare.png"),
                np.hstack([panels[0], gap, panels[1], gap, panels[2]]))


# ---------------------------------------------------------------- cases
def build_cases(clean, h):
    S = h["shard_bytes"]
    n_stripes = h["n_stripes"]
    data_bytes = RS_K * S
    stripe_bytes = RS_N * S
    descs = h["descs"]

    # Middle byte of chunk 1 (or 0 if only one chunk)
    c_mid = 1 if h["n_chunks"] > 1 else 0
    start_c = sum(cb for cb, *_ in descs[:c_mid])
    mid_byte = start_c + descs[c_mid][0] // 2
    s_mid = mid_byte // data_bytes
    within = mid_byte % data_bytes
    j_mid = within // S
    i_mid = within % S

    out = []

    # A: clean copy
    out.append(("A clean copy", "exit 0, corrected 0, pixels exact", bytearray(clean),
                lambda r, px: r["rc"] == 0 and r["failed"] == 0 and r["corrected"] == 0 and px == set()))

    # B: 16 errors in EVERY codeword (metadata copies + every payload stripe)
    b = bytearray(clean)
    corrupt_stripe_all_codewords(b, 0, META_SHARD, RS_T)
    corrupt_stripe_all_codewords(b, len(b) - META_DISK, META_SHARD, RS_T)
    for s in range(n_stripes):
        corrupt_stripe_all_codewords(b, META_DISK + s * stripe_bytes, S, RS_T)
    out.append((f"B {RS_T} errors in EVERY codeword", "exit 0, all corrected, pixels exact", b,
                lambda r, px: r["rc"] == 0 and r["failed"] == 0
                              and r["corrected"] == r["total"] and px == set()))

    # C: 17 errors in one payload codeword, guaranteed to hit the middle of c_mid
    b = bytearray(clean)
    base_mid = META_DISK + s_mid * stripe_bytes
    other_shards = rng.choice([j for j in range(RS_N) if j != j_mid], size=RS_T, replace=False)
    hit_shards = [j_mid] + [int(j) for j in other_shards]
    for j in hit_shards:
        b[base_mid + j * S + i_mid] ^= int(rng.integers(1, 256))
    exp_c = set()
    for j in hit_shards:
        if j < RS_K:
            p_off = s_mid * data_bytes + j * S + i_mid
            exp_c |= chunks_overlapping_payload(p_off, p_off + 1, descs)
    out.append((f"C {RS_T + 1} errors in payload stripe {s_mid} cw {i_mid}",
                f"exit 2, unrecoverable 1, chunk {c_mid} lost (subset of {sorted(exp_c)})", b,
                lambda r, px, exp=exp_c, cm=c_mid: (
                    r["rc"] == 2 and r["failed"] == 1
                    and px is not None and cm in px and px <= exp
                    and px <= r["manifest_lost"]
                )))

    # D: 4 KiB zeroed in the payload (sector-aligned inside stripe 0)
    sec_off = ((META_DISK + 2 * S + SECTOR - 1) // SECTOR) * SECTOR
    if sec_off + SECTOR <= META_DISK + stripe_bytes:
        b = bytearray(clean)
        b[sec_off:sec_off + SECTOR] = bytes(SECTOR)
        out.append(("D 4 KiB zeroed in payload", "exact", b,
                    lambda r, px: r["rc"] == 0 and r["failed"] == 0 and px == set()))

        # E: 4 KiB of 0xFF in the payload
        b = bytearray(clean)
        b[sec_off:sec_off + SECTOR] = b"\xff" * SECTOR
        out.append(("E 4 KiB 0xFF in payload", "exact", b,
                    lambda r, px: r["rc"] == 0 and r["failed"] == 0 and px == set()))
    else:
        print("NOTE: skipping D and E (stripe smaller than 4 KiB sector)")

    # F: first 4 KiB (header sector / metadata copy A) zeroed
    b = bytearray(clean)
    b[:SECTOR] = bytes(SECTOR)
    out.append(("F first 4 KiB (header) zeroed", "exact (recovered from copy B)", b,
                lambda r, px: r["rc"] == 0 and r["failed"] == 0 and px == set()))

    # G: 100 KiB contiguous zeroed inside stripe 0
    burst_len = 100 * 1024
    g_off = ((META_DISK + 2 * S + SECTOR - 1) // SECTOR) * SECTOR
    if S >= SECTOR and g_off + burst_len <= META_DISK + stripe_bytes and burst_len <= 31 * S:
        b = bytearray(clean)
        b[g_off:g_off + burst_len] = bytes(burst_len)
        out.append(("G 100 KiB contiguous zeroed in stripe 0", "exact", b,
                    lambda r, px: r["rc"] == 0 and r["failed"] == 0 and px == set()))
    else:
        print(f"NOTE: skipping G (100 KiB burst does not fit within stripe; S={S})")

    # H: whole first stripe overwritten with random bytes
    b = bytearray(clean)
    b[META_DISK:META_DISK + stripe_bytes] = rng.bytes(stripe_bytes)
    exp_h = chunks_overlapping_payload(0, data_bytes, descs)
    out.append(("H whole first stripe random",
                f"exit 2, only chunks {sorted(exp_h)} lost, rest exact", b,
                lambda r, px, exp=exp_h: (
                    r["rc"] == 2 and r["chunks_lost"] > 0
                    and px is not None and 0 < len(px) and px <= exp
                    and px <= r["manifest_lost"]
                )))

    # I: both metadata copies overwritten with random bytes
    b = bytearray(clean)
    b[:META_DISK] = rng.bytes(META_DISK)
    b[-META_DISK:] = rng.bytes(META_DISK)
    out.append(("I both metadata copies random", "unreadable 1, exit 2", b,
                lambda r, px: r["rc"] == 2 and r["unreadable"] == 1))

    # J: truncated by 50000 bytes
    trunc = 50000
    if len(clean) > trunc and S >= SECTOR:
        b = bytearray(clean[:-trunc])
        out.append((f"J truncated by {trunc} bytes", "exact", b,
                    lambda r, px: r["rc"] == 0 and r["failed"] == 0 and px == set()))
    else:
        print(f"NOTE: skipping J (file too small or S={S} < {SECTOR})")

    return out


# ---------------------------------------------------------------- main
def main():
    for f in ("mhab_inflight", "mhab_postflight"):
        if not os.access(os.path.join(ROOT, f), os.X_OK):
            die(f"{f} not built; build it first or run run_functional.sh")
    src_dir = os.path.join(ROOT, "gray16bit_linear")
    srcs = sorted(f for f in os.listdir(src_dir)
                  if os.path.isfile(os.path.join(src_dir, f)))
    if not srcs:
        die("gray16bit_linear/ is empty")
    src = cv2.imread(os.path.join(src_dir, srcs[0]), cv2.IMREAD_UNCHANGED)
    if src is None or src.dtype != np.uint16 or src.ndim != 2:
        die(f"{srcs[0]} is not mono16")

    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    print(f"Source frame: {srcs[0]} {src.shape[1]}x{src.shape[0]}")
    print("Making archive (1 frame, steady)...")
    clean = make_archive()
    h = parse_meta(clean)
    print(f"  {len(clean)} bytes on disk, {h['n_chunks']} chunks, "
          f"S={h['shard_bytes']}, {h['n_stripes']} stripe(s)\n")

    cmp_dir = os.path.join(WORK, "compare")
    os.makedirs(cmp_dir)
    cv2.imwrite(os.path.join(cmp_dir, "source16.png"), src)
    stretch = make_stretch(src)

    case_list = build_cases(clean, h)

    def eval_case(item):
        name, expect, buf, ok = item
        d = os.path.join(WORK, f"case_{name[0]}")
        os.makedirs(d)
        with open(os.path.join(d, FRAME_NAME), "wb") as f:
            f.write(buf)
        r = run_postflight(d, h["chunk_rows"], h["height"])
        px = pixel_damage(d, src, h["chunk_rows"])
        save_comparison(d, name, src, stretch, cmp_dir)
        passed = bool(ok(r, px))
        return name, expect, r, px, passed

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(eval_case, case_list))

    results = []
    for name, expect, r, px, passed in outcomes:
        results.append(passed)
        pxs = "no export" if px is None else ("exact" if not px else f"chunks {sorted(px)} differ")
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
        print(f"      expect: {expect}")
        print(f"      got:    exit={r['rc']} corrected={r['corrected']} unrecoverable={r['failed']} "
              f"chunks_lost={r['chunks_lost']} unreadable={r['unreadable']} "
              f"exact={r['exact']} pixels={pxs}")

    print(f"\nRESULT: {sum(results)}/{len(results)} passed.  Per-case logs: {WORK}/case_*/postflight.log")
    print(f"Images: {cmp_dir}/  (<case>_compare.png = side by side, <case>_decoded16.png = exact 16-bit)")
    sys.exit(0 if all(results) else 1)

if __name__ == "__main__":
    main()
