#!/usr/bin/env python3
"""
Lightweight CPU, RAM, temperature, throttling and PMIC power monitor for Pi 5.

Usage:
    monitor.py --label NAME --out DIR [--baseline 10] [--interval 0.25] -- command args...

Standard library only. Writes DIR/NAME_samples.csv and DIR/NAME_summary.txt.
"""
import argparse
import csv
import os
import re
import signal
import subprocess
import sys
import time

CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
ADC_I_RE = re.compile(r"(\S+)_A\s+current\(\d+\)=([0-9.eE+-]+)A")
ADC_V_RE = re.compile(r"(\S+)_V\s+volt\(\d+\)=([0-9.eE+-]+)V")
THROTTLE_RE = re.compile(r"throttled=(0x[0-9a-fA-F]+)")


def read_text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def read_sys_cpu():
    txt = read_text("/proc/stat")
    if not txt:
        return None
    parts = txt.splitlines()[0].split()
    if len(parts) < 5 or parts[0] != "cpu":
        return None
    vals = [int(x) for x in parts[1:9]]
    total = sum(vals)
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # iowait counts as idle
    return total, idle


def read_sys_ram_mb():
    txt = read_text("/proc/meminfo")
    if not txt:
        return None
    total_kb = avail_kb = None
    for line in txt.splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    if total_kb is None or avail_kb is None:
        return None
    return (total_kb - avail_kb) / 1024.0


def read_proc_ticks(pid):
    txt = read_text(f"/proc/{pid}/stat")
    if not txt:
        return None
    idx = txt.rfind(")")
    if idx < 0:
        return None
    rest = txt[idx + 2:].split()
    if len(rest) < 13:
        return None
    return int(rest[11]) + int(rest[12])  # utime + stime


def read_proc_rss_mb(pid):
    txt = read_text(f"/proc/{pid}/status")
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def read_temp_c():
    txt = read_text("/sys/class/thermal/thermal_zone0/temp")
    if not txt:
        return None
    try:
        return int(txt.strip()) / 1000.0
    except ValueError:
        return None


def read_cpu_mhz():
    txt = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if not txt:
        return None
    try:
        return int(txt.strip()) / 1000.0
    except ValueError:
        return None


def run_vcgencmd(arg):
    try:
        r = subprocess.run(
            ["vcgencmd", arg],
            capture_output=True, text=True, timeout=2.0,
        )
        if r.returncode != 0:
            return None
        return r.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def read_throttled():
    out = run_vcgencmd("get_throttled")
    if not out:
        return ""
    m = THROTTLE_RE.search(out)
    return m.group(1) if m else ""


def read_power_w():
    out = run_vcgencmd("pmic_read_adc")
    if not out:
        return None
    amps = {}
    volts = {}
    for line in out.splitlines():
        mi = ADC_I_RE.search(line)
        if mi:
            amps[mi.group(1)] = float(mi.group(2))
            continue
        mv = ADC_V_RE.search(line)
        if mv:
            volts[mv.group(1)] = float(mv.group(2))
    # Only sum rails that report both voltage and current (skips EXT5V, BATT, etc.).
    paired = [rail for rail in amps if rail in volts]
    if not paired:
        return None
    return sum(amps[r] * volts[r] for r in paired)


def fmt(val, nd=2):
    return "" if val is None else f"{val:.{nd}f}"


def fmt_na(val, unit="", nd=2):
    if val is None:
        return "n/a"
    return f"{val:.{nd}f}{unit}"


def mean(vals):
    return sum(vals) / len(vals) if vals else None


def print_live(phase, elapsed, pcpu, prss, power_w, temp_c):
    cpu_s = f"{pcpu:.0f}%" if pcpu is not None else "n/a"
    rss_s = f"{prss:.0f} MB" if prss is not None else "n/a"
    pwr_s = f"{power_w:.2f} W" if power_w is not None else "n/a"
    tmp_s = f"{temp_c:.1f} C" if temp_c is not None else "n/a"
    print(
        f"[monitor] {phase:<4} {elapsed:5.1f}s  cpu {cpu_s}  rss {rss_s}  {pwr_s}  {tmp_s}",
        file=sys.stderr, flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Monitor CPU/RAM/temp/power of a command")
    parser.add_argument("--label", required=True, help="prefix for output files")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--baseline", type=float, default=10.0, help="idle baseline seconds (0 to skip)")
    parser.add_argument("--interval", type=float, default=0.25, help="sampling interval seconds")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="command after --")
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: missing command after --", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{args.label}_samples.csv")
    sum_path = os.path.join(args.out, f"{args.label}_summary.txt")

    # Settle pending disk writes before measuring the idle baseline.
    os.sync()
    time.sleep(3.0)

    samples = []
    prev_sys_cpu = read_sys_cpu()
    t0 = time.monotonic()
    last_live = t0 - 2.0

    def sample_once(phase, pid=None, prev_proc=None, now=None):
        nonlocal prev_sys_cpu
        if now is None:
            now = time.monotonic()
        elapsed = now - t0

        sys_now = read_sys_cpu()
        sys_cpu_pct = None
        if sys_now is not None and prev_sys_cpu is not None:
            dtot = sys_now[0] - prev_sys_cpu[0]
            didle = sys_now[1] - prev_sys_cpu[1]
            if dtot > 0:
                sys_cpu_pct = max(0.0, min(100.0, 100.0 * (1.0 - didle / dtot)))
        prev_sys_cpu = sys_now

        proc_cpu_pct = None
        proc_rss_mb = None
        new_proc = None
        if pid is not None:
            ticks = read_proc_ticks(pid)
            if ticks is not None:
                new_proc = (now, ticks)
                if prev_proc is not None:
                    dt = now - prev_proc[0]
                    if dt > 0:
                        proc_cpu_pct = 100.0 * (ticks - prev_proc[1]) / (dt * CLK_TCK)
            proc_rss_mb = read_proc_rss_mb(pid)

        row = {
            "time_s": elapsed,
            "phase": phase,
            "proc_cpu_pct": proc_cpu_pct,
            "proc_rss_mb": proc_rss_mb,
            "sys_cpu_pct": sys_cpu_pct,
            "sys_ram_used_mb": read_sys_ram_mb(),
            "temp_c": read_temp_c(),
            "cpu_mhz": read_cpu_mhz(),
            "throttled": read_throttled(),
            "power_w": read_power_w(),
        }
        samples.append(row)
        return row, new_proc

    # Idle baseline phase.
    if args.baseline > 0:
        base_end = time.monotonic() + args.baseline
        next_t = time.monotonic()
        while True:
            now = time.monotonic()
            if now >= base_end:
                break
            row, _ = sample_once("idle", now=now)
            if now - last_live >= 2.0:
                print_live("idle", now - t0, None, None, row["power_w"], row["temp_c"])
                last_live = now
            next_t += args.interval
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

    # Ignore SIGINT in the monitor so Ctrl-C stops only the child; restore
    # SIG_DFL in the child because children inherit SIG_IGN across exec.
    prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    child_pid = None

    def forward_sigterm(_signum, _frame):
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGTERM)
            except OSError:
                pass

    prev_sigterm = signal.signal(signal.SIGTERM, forward_sigterm)

    run_start = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        child_pid = proc.pid
    except FileNotFoundError:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        print(f"ERROR: command not found: {cmd[0]}", file=sys.stderr)
        sys.exit(127)

    prev_proc = None
    next_t = time.monotonic()
    status = None
    rusage = None
    while True:
        wpid, st, ru = os.wait4(proc.pid, os.WNOHANG)
        if wpid == proc.pid:
            status, rusage = st, ru
            break
        now = time.monotonic()
        row, np_state = sample_once("run", pid=proc.pid, prev_proc=prev_proc, now=now)
        if np_state is not None:
            prev_proc = np_state
        if now - last_live >= 2.0:
            print_live("run", now - run_start, row["proc_cpu_pct"], row["proc_rss_mb"],
                       row["power_w"], row["temp_c"])
            last_live = now
        next_t += args.interval
        sleep_s = next_t - time.monotonic()
        if sleep_s > 0:
            time.sleep(min(sleep_s, args.interval))

    run_end = time.monotonic()
    signal.signal(signal.SIGINT, prev_sigint)
    signal.signal(signal.SIGTERM, prev_sigterm)

    if os.WIFEXITED(status):
        exit_code = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        exit_code = 128 + os.WTERMSIG(status)
    else:
        exit_code = 1

    duration = max(1e-6, run_end - run_start)
    cpu_secs = rusage.ru_utime + rusage.ru_stime
    proc_cpu_avg = 100.0 * cpu_secs / duration
    proc_rss_peak = rusage.ru_maxrss / 1024.0  # KiB on Linux

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time_s", "phase", "proc_cpu_pct", "proc_rss_mb",
            "sys_cpu_pct", "sys_ram_used_mb", "temp_c", "cpu_mhz",
            "throttled", "power_w",
        ])
        for r in samples:
            writer.writerow([
                f"{r['time_s']:.3f}",
                r["phase"],
                fmt(r["proc_cpu_pct"], 1),
                fmt(r["proc_rss_mb"], 1),
                fmt(r["sys_cpu_pct"], 1),
                fmt(r["sys_ram_used_mb"], 1),
                fmt(r["temp_c"], 1),
                fmt(r["cpu_mhz"], 1),
                r["throttled"],
                fmt(r["power_w"], 3),
            ])

    idle_rows = [r for r in samples if r["phase"] == "idle"]
    run_rows = [r for r in samples if r["phase"] == "run"]

    proc_cpu_vals = [r["proc_cpu_pct"] for r in run_rows if r["proc_cpu_pct"] is not None]
    proc_rss_vals = [r["proc_rss_mb"] for r in run_rows if r["proc_rss_mb"] is not None]
    sys_cpu_vals = [r["sys_cpu_pct"] for r in run_rows if r["sys_cpu_pct"] is not None]
    sys_ram_vals = [r["sys_ram_used_mb"] for r in run_rows if r["sys_ram_used_mb"] is not None]
    temp_vals = [r["temp_c"] for r in run_rows if r["temp_c"] is not None]
    idle_pwr_vals = [r["power_w"] for r in idle_rows if r["power_w"] is not None]
    run_pwr_vals = [r["power_w"] for r in run_rows if r["power_w"] is not None]
    thr_vals = [r["throttled"] for r in run_rows if r["throttled"]]

    idle_pwr_avg = mean(idle_pwr_vals)
    run_pwr_avg = mean(run_pwr_vals)
    run_pwr_max = max(run_pwr_vals) if run_pwr_vals else None
    # Average power x full duration: the samples alone stop up to one interval early,
    # which matters for a run of a few seconds.
    energy_j = run_pwr_avg * duration if run_pwr_avg is not None else None
    energy_above_idle = (
        (run_pwr_avg - idle_pwr_avg) * duration
        if run_pwr_avg is not None and idle_pwr_avg is not None
        else None
    )

    if not thr_vals:
        throttled_str = "n/a"
    else:
        any_thr = any(int(v, 16) != 0 for v in thr_vals)
        throttled_str = "yes" if any_thr else "no"

    summary_lines = [
        f"==== MONITOR SUMMARY ({args.label}) ====",
        f"  command:            {' '.join(cmd)}",
        f"  exit code:          {exit_code}",
        f"  duration:           {duration:.2f} s",
        f"  process CPU:        avg {proc_cpu_avg:.1f}%  peak {fmt_na(max(proc_cpu_vals) if proc_cpu_vals else None, '%', 1)}  ({cpu_secs:.2f} CPU s)",
        f"  process RAM:        avg {fmt_na(mean(proc_rss_vals), ' MB', 1)}  peak {proc_rss_peak:.1f} MB (ru_maxrss)",
        f"  system CPU:         avg {fmt_na(mean(sys_cpu_vals), '%', 1)}  peak {fmt_na(max(sys_cpu_vals) if sys_cpu_vals else None, '%', 1)}",
        f"  system RAM:         avg {fmt_na(mean(sys_ram_vals), ' MB', 1)}  peak {fmt_na(max(sys_ram_vals) if sys_ram_vals else None, ' MB', 1)}",
        f"  temperature:        start {fmt_na(temp_vals[0] if temp_vals else None, ' C', 1)}  max {fmt_na(max(temp_vals) if temp_vals else None, ' C', 1)}",
        f"  throttled:          {throttled_str}",
        f"  power idle avg:     {fmt_na(idle_pwr_avg, ' W', 3)}",
        f"  power run avg:      {fmt_na(run_pwr_avg, ' W', 3)}  max {fmt_na(run_pwr_max, ' W', 3)}",
        f"  energy (run):       {fmt_na(energy_j, ' J', 2)}",
        f"  energy above idle:  {fmt_na(energy_above_idle, ' J', 2)}",
        "  power note:         PMIC rail sum reads lower than a USB-C meter (no 5 V USB",
        "                      devices, no regulator losses); disk writeback after exit",
        "                      is not included.",
        f"  files:              {csv_path}, {sum_path}",
    ]
    summary = "\n".join(summary_lines) + "\n"
    with open(sum_path, "w") as f:
        f.write(summary)
    print(summary, end="")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
