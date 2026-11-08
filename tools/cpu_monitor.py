#!/usr/bin/env python3
"""Log CPU clocks, CPU temperature and the top CPU consumers once a second.

    tools/cpu_monitor.py OUT.csv [--interval 1] [--cpus 0-7,16-23]

Diagnostic only, outside the harness: the run records carry the GPU clock and
the host's cpufreq *policy*, not the CPU frequency it actually ran at. Each row
has the UTC time, the mean/min/max `scaling_cur_freq` over the given CPUs (the
method's CCD by default) and over all CPUs, k10temp Tctl, the 1-minute load
average, and the three processes with the most CPU time in the interval, so
the file can be joined to run start/end times afterwards. Stop with Ctrl-C.
"""

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

CPU_ROOT = Path("/sys/devices/system/cpu")
HZ = os.sysconf("SC_CLK_TCK")


def parse_cpus(text):
    cpus = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus += range(int(lo), int(hi or lo) + 1)
    return cpus


def freqs_mhz():
    out = {}
    for path in CPU_ROOT.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        out[int(path.parent.parent.name[3:])] = int(path.read_text()) / 1000
    return out


def tctl_c():
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        if (hwmon / "name").read_text().strip() == "k10temp":
            for label in hwmon.glob("temp*_label"):
                if label.read_text().strip() == "Tctl":
                    return int((hwmon / label.name.replace("label", "input")).read_text()) / 1000
    return None


def proc_times():
    out = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        name = text[text.index("(") + 1 : text.rindex(")")]
        fields = text[text.rindex(")") + 2 :].split()
        out[int(stat.parent.name)] = (name, int(fields[11]) + int(fields[12]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--cpus", default="0-7,16-23")
    args = parser.parse_args()
    watch = parse_cpus(args.cpus)
    fields = [
        "utc", "freq_watch_mean", "freq_watch_min", "freq_watch_max",
        "freq_all_mean", "tctl_c", "load1", "top1", "top1_cpu_pct", "top2", "top2_cpu_pct",
        "top3", "top3_cpu_pct",
    ]
    out = Path(args.out)
    new = not out.exists()
    with open(out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new:
            writer.writeheader()
        before, t_before = proc_times(), time.monotonic()
        while True:
            time.sleep(args.interval)
            now, t_now = proc_times(), time.monotonic()
            span = (t_now - t_before) * HZ
            busy = sorted(
                (
                    ((ticks - before[pid][1]) / span * 100, name)
                    for pid, (name, ticks) in now.items()
                    if pid in before and ticks > before[pid][1]
                ),
                reverse=True,
            )[:3]
            before, t_before = now, t_now
            f = freqs_mhz()
            w = [f[c] for c in watch if c in f]
            row = {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "freq_watch_mean": round(sum(w) / len(w)),
                "freq_watch_min": round(min(w)),
                "freq_watch_max": round(max(w)),
                "freq_all_mean": round(sum(f.values()) / len(f)),
                "tctl_c": tctl_c(),
                "load1": os.getloadavg()[0],
            }
            for i, (pct, name) in enumerate(busy, 1):
                row[f"top{i}"], row[f"top{i}_cpu_pct"] = name, round(pct, 1)
            writer.writerow(row)
            handle.flush()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
