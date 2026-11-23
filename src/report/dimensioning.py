"""The dimensioning run's per-run table for the manuscript.

    uv run python -m report dimensioning [CAMPAIGN_DIR] --host NAME [--out PATH]

Reads `run.json` of every finished run in the `dimensioning` campaign (all
statuses, so failures stay visible) and writes one CSV row per run to
`thesis/generated/dimensioning/data/runs-<host>.csv`, which
`thesis/generated/dimensioning/scripts/dimensioning_run_statistics.py` turns
into the dimensioning figure. `<host>` is the short name of the machine the
campaign ran on (dev0, dev2): the dimensioning run was made on two machines and
the file name keeps them apart. Rows are ordered by start time. The store is
only read.
"""

import csv
import io
from pathlib import Path

from bench import store as st

from .load import ReportError

CAMPAIGN = "dimensioning"
OUT = "thesis/generated/dimensioning/data/runs-{host}.csv"

FIELDS = [
    "arm", "campaign", "run_key", "method", "scene", "width", "repeat", "status",
    "started_at", "ended_at", "wall_time_s", "container_wall_time_s", "container_startup_s",
    "preprocess_convert_s", "wall_time_with_preprocess_s", "f1_primary", "point_count",
    "peak_device_mem_bytes", "peak_host_rss_bytes", "cpu_governor", "cpu_epp", "cpu_boost",
    "cpuset_method", "cpuset_harness", "settle_s", "previous_run_key", "previous_run_gap_s",
    "loadavg1_at_measured_start", "foreign_gpu_process_count", "clock_min_mhz", "clock_max_mhz",
    "clock_held", "image_digest", "fork_sha", "x3d_vcache_mode",
]


def row(record):
    """One CSV row from one run record."""
    clock = record.get("clock_hold") or {}
    load = record.get("loadavg_at_measured_start") or [None]
    out = {field: record.get(field) for field in FIELDS}
    out.update(
        arm="dimensioning",
        loadavg1_at_measured_start=load[0],
        clock_min_mhz=clock.get("min_mhz"),
        clock_max_mhz=clock.get("max_mhz"),
        clock_held=clock.get("held"),
    )
    return out


def rows(campaign_dir):
    records = list(st.iter_records(campaign_dir))
    if not records:
        raise ReportError(f"{campaign_dir}: no finished runs")
    return sorted((row(r) for r in records), key=lambda r: (r["started_at"] or "", r["run_key"]))


def to_csv(table):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return buffer.getvalue()


def write(campaign_dir, out_path):
    table = rows(campaign_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(to_csv(table))
    return out_path, table
