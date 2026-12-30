#!/usr/bin/env python3
"""
In-place storage damage simulator and end-to-end verifier for MHAB v3 archives.

Subcommands:
  damage  Corrupt frame_*.mhab files in place across 9 storage scenarios.
  verify  Check postflight manifest and recovered PGMs against RAM/storage logs.

Needs: numpy, cv2 (python3-opencv).
"""
import argparse
import csv
import os
import re
import struct
import sys
import zlib
import cv2
import numpy as np

RS_N, RS_K, RS_T = 255, 223, 16
SECTOR = 4096
META_SHARD = 16
META_CAPACITY = RS_K * META_SHARD          # 3568
META_DISK = SECTOR                         # 4096
MAGIC = 0x4D484142
FORMAT_VERSION = 3

RAM_SCENARIOS = [
    "none",
    "one_bit",
    "one_bit_every_chunk",
    "two_bits",
    "burst_64B",
    "encoded_buffer",
]

STORAGE_SCENARIOS = [
    "none",
    "scattered_500_bits",
    "15_per_codeword",
    "header_zeroed",
    "100KiB_zeroed",
    "56KiB_garbage",
    "cut_100000",
    "stripe0_garbage",
    "both_metadata_garbage",
]

FRAME_RE = re.compile(r"^frame_(\d+)\.mhab$")


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def read_layout(buf):
    """Parse FrameHeader + chunk table from metadata copy A or B (with CRC check).

    Returns (S, n_stripes, n_chunks, chunk_rows, height, cmp_bytes, stripe0_chunks).
    """
    candidates = []
    if len(buf) >= META_DISK:
        candidates.append(0)
    if len(buf) >= 2 * META_DISK:
        candidates.append(len(buf) - META_DISK)

    for base in candidates:
        raw = bytes(buf[base:base + META_CAPACITY])
        if len(raw) < META_CAPACITY:
            continue
        fields = struct.unpack_from("<IHHIIQIIIIII4I", raw, 0)
        magic, version, n_chunks, crc_meta = fields[0], fields[1], fields[2], fields[3]
        if magic != MAGIC or version != FORMAT_VERSION:
            continue
        zeroed = raw[:8] + b"\x00\x00\x00\x00" + raw[12:]
        if (zlib.crc32(zeroed) & 0xFFFFFFFF) != crc_meta:
            continue
        height = fields[7]
        chunk_rows = fields[8]
        shard_bytes = fields[10]
        n_stripes = fields[11]
        cmp_bytes = [struct.unpack_from("<4I", raw, 64 + 16 * c)[0] for c in range(n_chunks)]
        stripe0_end = RS_K * shard_bytes
        stripe0_chunks = []
        pos = 0
        for c, cb in enumerate(cmp_bytes):
            if pos < stripe0_end and pos + cb > 0:
                stripe0_chunks.append(c)
            pos += cb
        return shard_bytes, n_stripes, n_chunks, chunk_rows, height, cmp_bytes, stripe0_chunks

    raise ValueError("no valid metadata copy (A or B) found")


def corrupt_stripe_all_codewords(buf, base, S, n_errs, rng):
    """XOR n_errs distinct shards in every codeword of a stripe with nonzero bytes."""
    arr = np.frombuffer(buf, dtype=np.uint8, count=RS_N * S, offset=base).reshape(RS_N, S)
    keys = rng.random((RS_N, S))
    rows = np.argpartition(keys, n_errs, axis=0)[:n_errs, :]
    cols = np.arange(S)[None, :]
    vals = rng.integers(1, 256, size=(n_errs, S), dtype=np.uint8)
    arr[rows, cols] ^= vals


def parse_chunks_set(spec):
    out = set()
    if not spec:
        return out
    for part in spec.split(";"):
        part = part.strip()
        if part:
            out.add(int(part))
    return out


def parse_row_ranges(spec, chunk_rows, height):
    """Convert inclusive row ranges like '0-162;326-488' to chunk indices."""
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


def load_csv_by_file(path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[row["file"]] = row
    return rows


def cmd_damage(args):
    # This edits files in place and must never touch a real flight archive or
    # damage the same archive twice. Frame names are the same in every archive, so
    # the logs are not options: only the ones beside the archive count.
    parent = os.path.dirname(os.path.realpath(args.archive))
    args.ram_log = os.path.join(parent, "ram_damage.csv")
    args.log = os.path.join(parent, "storage_damage.csv")
    if not os.path.isfile(args.ram_log):
        die(f"not a simulated archive, refusing to damage it (no {args.ram_log})")
    if os.path.exists(args.log):
        die(f"storage log already exists (refusing to damage twice): {args.log}")
    if not os.path.isdir(args.archive):
        die(f"archive directory does not exist: {args.archive}")

    ram_rows = load_csv_by_file(args.ram_log)
    archive_files = sorted(
        f for f in os.listdir(args.archive)
        if os.path.isfile(os.path.join(args.archive, f)) and FRAME_RE.match(f)
    )
    archive_set = set(archive_files)
    ram_set = set(ram_rows.keys())

    extra_in_archive = sorted(archive_set - ram_set)
    if extra_in_archive:
        die(
            f"archive contains {len(extra_in_archive)} frame(s) missing from RAM log "
            f"(e.g. {extra_in_archive[0]}); refusing to touch this archive"
        )

    missing_from_archive = sorted(ram_set - archive_set)
    if missing_from_archive:
        print(
            f"WARNING: {len(missing_from_archive)} RAM log frame(s) not in archive "
            f"(assumed write failed): {', '.join(missing_from_archive)}",
            file=sys.stderr,
        )

    log_dir = os.path.dirname(os.path.abspath(args.log))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    counts = {s: 0 for s in STORAGE_SCENARIOS}
    sums = {s: 0 for s in STORAGE_SCENARIOS}

    with open(args.log, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow([
            "file", "frame_id", "scenario", "bytes_changed",
            "shard_bytes", "n_stripes", "chunk_rows", "height", "stripe0_chunks",
        ])

        for fname in archive_files:
            frame_id = int(FRAME_RE.match(fname).group(1))
            scenario_idx = ((frame_id - 1) // 6) % len(STORAGE_SCENARIOS)
            scenario = STORAGE_SCENARIOS[scenario_idx]
            rng = np.random.default_rng(1000 + frame_id)

            path = os.path.join(args.archive, fname)
            with open(path, "rb") as f:
                orig = f.read()

            try:
                S, n_stripes, _n_chunks, chunk_rows, height, _cmp, stripe0_chunks = read_layout(orig)
            except ValueError as e:
                die(f"{fname}: {e}")

            buf = bytearray(orig)
            stripe_bytes = RS_N * S

            if scenario == "none":
                pass
            elif scenario == "scattered_500_bits":
                total_bits = len(buf) * 8
                target = min(500, total_bits)
                picked = set()
                while len(picked) < target:
                    picked.add(int(rng.integers(0, total_bits)))
                for bit in picked:
                    buf[bit // 8] ^= 1 << (bit % 8)
            elif scenario == "15_per_codeword":
                corrupt_stripe_all_codewords(buf, 0, META_SHARD, 15, rng)
                corrupt_stripe_all_codewords(buf, len(buf) - META_DISK, META_SHARD, 15, rng)
                for s in range(n_stripes):
                    corrupt_stripe_all_codewords(buf, META_DISK + s * stripe_bytes, S, 15, rng)
            elif scenario == "header_zeroed":
                buf[:META_DISK] = bytes(META_DISK)
            elif scenario == "100KiB_zeroed":
                burst = 102400
                s = int(rng.integers(0, n_stripes))
                base = META_DISK + s * stripe_bytes
                end = base + stripe_bytes
                lo = ((base + SECTOR - 1) // SECTOR) * SECTOR
                hi = ((end - burst) // SECTOR) * SECTOR
                if hi < lo:
                    die(f"{fname}: 100 KiB aligned burst does not fit in stripe {s} (S={S})")
                n_slots = (hi - lo) // SECTOR + 1
                off = lo + int(rng.integers(0, n_slots)) * SECTOR
                buf[off:off + burst] = bytes(burst)
            elif scenario == "56KiB_garbage":
                burst = 57344
                s = int(rng.integers(0, n_stripes))
                base = META_DISK + s * stripe_bytes
                if stripe_bytes < burst:
                    die(f"{fname}: 56 KiB burst does not fit in stripe {s} (S={S})")
                off = int(rng.integers(base, base + stripe_bytes - burst + 1))
                buf[off:off + burst] = rng.bytes(burst)
            elif scenario == "cut_100000":
                if len(buf) <= 100000:
                    die(f"{fname}: file too small to truncate by 100000 bytes")
                del buf[-100000:]
            elif scenario == "stripe0_garbage":
                buf[META_DISK:META_DISK + stripe_bytes] = rng.bytes(stripe_bytes)
            elif scenario == "both_metadata_garbage":
                buf[:META_DISK] = rng.bytes(META_DISK)
                buf[-META_DISK:] = rng.bytes(META_DISK)

            with open(path, "r+b") as f:
                f.write(buf)
                f.truncate(len(buf))
                f.flush()
                os.fsync(f.fileno())
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

            # Re-read from disk to confirm the damage actually landed.
            # Then drop it from the cache again: postflight must read the card.
            with open(path, "rb") as f:
                after = f.read()
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            common = min(len(orig), len(after))
            a = np.frombuffer(orig, dtype=np.uint8, count=common)
            b = np.frombuffer(after, dtype=np.uint8, count=common)
            bytes_changed = int(np.count_nonzero(a != b)) + abs(len(orig) - len(after))

            counts[scenario] += 1
            sums[scenario] += bytes_changed
            writer.writerow([
                fname, frame_id, scenario, bytes_changed,
                S, n_stripes, chunk_rows, height,
                ";".join(str(c) for c in stripe0_chunks),
            ])

    print(f"\nStorage damage summary ({len(archive_files)} files):")
    print(f"  {'scenario':<24} {'frames':>6} {'avg bytes changed':>18}")
    for s in STORAGE_SCENARIOS:
        n = counts[s]
        avg = (sums[s] / n) if n else 0.0
        print(f"  {s:<24} {n:>6} {avg:>18.1f}")


def load_source_images(src_dir):
    if not os.path.isdir(src_dir):
        die(f"source directory does not exist: {src_dir}")
    imgs = []
    for name in sorted(os.listdir(src_dir)):
        path = os.path.join(src_dir, name)
        if not os.path.isfile(path):
            continue
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is not None and im.dtype == np.uint16 and im.ndim == 2:
            imgs.append(im)
    if not imgs:
        die(f"no single-channel uint16 source images found in {src_dir}")
    return imgs


def cmd_verify(args):
    manifest_path = os.path.join(args.recovered, "manifest.csv")
    if not os.path.isfile(manifest_path):
        die(f"manifest not found: {manifest_path}")
    if not os.path.isdir(args.recovered):
        die(f"recovered directory not found: {args.recovered}")
    pgm_files = [f for f in os.listdir(args.recovered) if f.endswith(".pgm")]
    if not pgm_files:
        die(
            f"no PGM files found in {args.recovered} "
            "(note: FORMAT=fits is not pixel-checked)"
        )

    ram_rows = load_csv_by_file(args.ram_log)
    storage_rows = load_csv_by_file(args.storage_log)
    manifest_rows = load_csv_by_file(manifest_path)

    # Always join by `file`: unreadable frames are listed as frame_id 0 in manifest.
    storage_set = set(storage_rows.keys())
    manifest_set = set(manifest_rows.keys())
    ram_set = set(ram_rows.keys())
    if storage_set != manifest_set:
        only_s = sorted(storage_set - manifest_set)
        only_m = sorted(manifest_set - storage_set)
        die(
            f"storage log and manifest cover different files "
            f"(only in storage: {only_s[:5]}, only in manifest: {only_m[:5]})"
        )
    missing_ram = sorted(storage_set - ram_set)
    if missing_ram:
        die(f"{len(missing_ram)} file(s) missing from RAM log (e.g. {missing_ram[0]})")

    sources = load_source_images(args.source)

    report_dir = os.path.dirname(os.path.abspath(args.report))
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)

    cell_status = {}
    cell_failed = {}
    failed_frames = []
    exact_count = 0
    detected_count = 0
    silent_errors = 0

    with open(args.report, "w", newline="") as repf:
        writer = csv.writer(repf)
        writer.writerow([
            "file", "ram_scenario", "storage_scenario", "expected",
            "status", "rows_wrong", "result", "reasons",
        ])

        for fname in sorted(storage_rows.keys()):
            rr = ram_rows[fname]
            sr = storage_rows[fname]
            mr = manifest_rows[fname]

            R = rr["scenario"]
            D = sr["scenario"]
            frame_id = int(sr["frame_id"])
            S = int(sr["shard_bytes"])
            n_stripes = int(sr["n_stripes"])
            chunk_rows = int(sr["chunk_rows"])
            height = int(sr["height"])
            S0 = parse_chunks_set(sr["stripe0_chunks"])
            C = parse_chunks_set(rr["chunks"])
            bits_flipped = int(rr["bits_flipped"])
            bytes_changed = int(sr["bytes_changed"])

            status = mr["status"]
            cw_corr = int(mr["codewords_corrected"])
            cw_fail = int(mr["codewords_failed"])

            if D == "both_metadata_garbage":
                expected = "unreadable"
            elif D == "stripe0_garbage":
                expected = "partial"
            elif R in ("two_bits", "burst_64B"):
                expected = "suspect"
            elif R in ("one_bit", "one_bit_every_chunk"):
                expected = "repaired_ram"
            else:
                expected = "exact"

            reasons = []
            if status != expected:
                reasons.append(f"status {status} != expected {expected}")

            pgm_path = os.path.join(args.recovered, f"frame_{frame_id:08d}.pgm")
            rows_wrong = ""
            frame_silent = False

            if expected == "unreadable":
                if os.path.exists(pgm_path):
                    reasons.append("PGM exists for unreadable frame")
                if bytes_changed <= 0:
                    reasons.append(f"bytes_changed={bytes_changed} expected > 0")
            else:
                lost = parse_row_ranges(mr.get("lost_rows", ""), chunk_rows, height)
                suspect = parse_row_ranges(mr.get("suspect_rows", ""), chunk_rows, height)
                repaired = parse_row_ranges(mr.get("repaired_rows", ""), chunk_rows, height)

                if not (lost <= S0):
                    reasons.append(f"lost chunks {sorted(lost)} not subset of stripe0 {sorted(S0)}")
                if D == "stripe0_garbage" and not lost:
                    reasons.append("stripe0_garbage but lost chunks empty")
                if D != "stripe0_garbage" and lost:
                    reasons.append(f"unexpected lost chunks {sorted(lost)}")

                if R in ("two_bits", "burst_64B"):
                    exp_sus = C - lost
                    if suspect != exp_sus:
                        reasons.append(f"suspect chunks {sorted(suspect)} != expected {sorted(exp_sus)}")
                elif suspect:
                    reasons.append(f"unexpected suspect chunks {sorted(suspect)}")

                if R in ("one_bit", "one_bit_every_chunk"):
                    exp_rep = C - lost
                    if repaired != exp_rep:
                        reasons.append(f"repaired chunks {sorted(repaired)} != expected {sorted(exp_rep)}")
                elif repaired:
                    reasons.append(f"unexpected repaired chunks {sorted(repaired)}")

                if D != "none" and bytes_changed <= 0:
                    reasons.append(f"bytes_changed={bytes_changed} expected > 0")
                if R != "none" and bits_flipped <= 0:
                    reasons.append(f"bits_flipped={bits_flipped} expected > 0")

                if D == "stripe0_garbage":
                    if cw_fail <= 0:
                        reasons.append(f"codewords_failed={cw_fail} expected > 0")
                elif cw_fail != 0:
                    reasons.append(f"codewords_failed={cw_fail} expected 0")

                if R != "encoded_buffer" and D in ("none", "header_zeroed"):
                    if cw_corr != 0:
                        reasons.append(f"codewords_corrected={cw_corr} expected 0")
                elif D == "15_per_codeword":
                    want_cw = n_stripes * S + 16
                    if cw_corr != want_cw:
                        reasons.append(f"codewords_corrected={cw_corr} expected {want_cw}")
                elif D in ("scattered_500_bits", "100KiB_zeroed", "56KiB_garbage", "cut_100000") or R == "encoded_buffer":
                    if cw_corr <= 0:
                        reasons.append(f"codewords_corrected={cw_corr} expected > 0")

                if not os.path.isfile(pgm_path):
                    reasons.append(f"missing PGM {os.path.basename(pgm_path)}")
                else:
                    src = sources[(frame_id - 1) % len(sources)]
                    out = cv2.imread(pgm_path, cv2.IMREAD_UNCHANGED)
                    if out is None or out.shape != src.shape:
                        reasons.append("PGM unreadable or shape mismatch")
                    else:
                        bad_rows = np.nonzero(np.any(out != src, axis=1))[0]
                        rows_wrong = int(len(bad_rows))
                        if expected in ("exact", "repaired_ram"):
                            if rows_wrong > 0:
                                frame_silent = True
                                reasons.append(f"SILENT ERROR: {rows_wrong} rows differ on {expected} frame")
                        else:
                            allowed = lost | suspect
                            bad_outside = [int(y) for y in bad_rows if (int(y) // chunk_rows) not in allowed]
                            if bad_outside:
                                frame_silent = True
                                reasons.append(
                                    f"SILENT ERROR: {len(bad_outside)} differing rows outside lost/suspect chunks"
                                )

            if frame_silent:
                silent_errors += 1
            if status in ("exact", "repaired_ram") and rows_wrong == 0:
                exact_count += 1
            if status in ("partial", "suspect", "unreadable"):
                detected_count += 1

            ok = len(reasons) == 0
            key = (D, R)
            cell_status[key] = status
            if not ok:
                cell_failed[key] = True
                failed_frames.append((fname, R, D, reasons))

            writer.writerow([
                fname, R, D, expected, status, rows_wrong,
                "PASS" if ok else "FAIL", "; ".join(reasons),
            ])

    # Print matrix: rows = storage scenarios, columns = RAM scenarios.
    col_w = 14
    print("\nVerification matrix (rows = storage, cols = RAM):")
    header = f"  {'storage \\ RAM':<22}" + "".join(f"{r[:col_w - 1]:>{col_w}}" for r in RAM_SCENARIOS)
    print(header)
    covered = 0
    for d in STORAGE_SCENARIOS:
        row_s = f"  {d:<22}"
        for r in RAM_SCENARIOS:
            key = (d, r)
            if key not in cell_status:
                cell = "-"
            else:
                covered += 1
                cell = cell_status[key] + ("!" if cell_failed.get(key) else "")
            row_s += f"{cell:>{col_w}}"
        print(row_s)

    if failed_frames:
        print("\nFailed frames:")
        for fname, r, d, reasons in failed_frames:
            print(f"  {fname} ({r}, {d}): {'; '.join(reasons)}")

    total_combos = len(STORAGE_SCENARIOS) * len(RAM_SCENARIOS)
    print(f"\ncombinations covered: {covered}/{total_combos}")
    print(f"bit-exact frames:     {exact_count}")
    print(f"detected damage:      {detected_count} (partial/suspect/unreadable)")
    print(f"SILENT ERRORS:        {silent_errors}")
    print(f"report:               {args.report}")
    if failed_frames:
        print(f"RESULT: {len(failed_frames)} FRAMES NOT AS EXPECTED")
        sys.exit(1)
    print("RESULT: ALL AS EXPECTED")
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="MHAB v3 storage damage simulator and verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dmg = sub.add_parser("damage", help="corrupt frame_*.mhab files in place")
    p_dmg.add_argument("archive", help="archive written by mhab_ramsim, with ram_damage.csv beside it")
    p_dmg.set_defaults(func=cmd_damage)

    p_ver = sub.add_parser("verify", help="verify recovered PGMs against RAM and storage logs")
    p_ver.add_argument("--archive", required=True, help="archive directory")
    p_ver.add_argument("--recovered", required=True, help="mhab_postflight output directory")
    p_ver.add_argument("--source", required=True, help="source images directory")
    p_ver.add_argument("--ram-log", required=True, help="RAM damage CSV log")
    p_ver.add_argument("--storage-log", required=True, help="storage damage CSV log")
    p_ver.add_argument("--report", required=True, help="output verification report CSV")
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
