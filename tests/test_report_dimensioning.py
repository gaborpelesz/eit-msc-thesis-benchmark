"""report dimensioning: one CSV row per finished run, in start order."""

import csv
import json

import pytest
from report import dimensioning as dm
from report import load as ld


def _run(campaign_dir, key, started, status="ok", **extra):
    d = campaign_dir / key
    d.mkdir(parents=True)
    method, scene, width, conf, rep = key.split("__")
    record = {
        "campaign": "dimensioning", "run_key": key, "method": method, "scene": scene,
        "width": int(width[1:]), "repeat": int(rep[1:]), "status": status,
        "started_at": started, "wall_time_s": 10.0, "f1_primary": 0.8,
        "clock_hold": {"min_mhz": 2310, "max_mhz": 2317, "held": True},
        "loadavg_at_measured_start": [0.5, 0.4, 0.3],
        **extra,
    }
    (d / "run.json").write_text(json.dumps(record))


def test_rows_flatten_clock_and_load_and_sort_by_start(tmp_path):
    c = tmp_path / "dimensioning"
    _run(c, "ACMM__pipes__w3200__author__r2", "2026-11-05T14:00:00")
    _run(c, "ACMH__office__w3200__author__r1", "2026-11-05T13:00:00", status="timeout")
    (c / "ACMP__pipes__w3200__author__r1.tmp").mkdir()  # unfinished: not a row
    out, table = dm.write(c, tmp_path / "out" / "runs.csv")
    assert [r["run_key"] for r in table] == [
        "ACMH__office__w3200__author__r1", "ACMM__pipes__w3200__author__r2"]
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == dm.FIELDS
    assert rows[0]["status"] == "timeout" and rows[0]["arm"] == "dimensioning"
    assert rows[1]["clock_min_mhz"] == "2310" and rows[1]["clock_held"] == "True"
    assert rows[1]["loadavg1_at_measured_start"] == "0.5"


def test_empty_campaign_is_an_error(tmp_path):
    (tmp_path / "dimensioning").mkdir()
    with pytest.raises(ld.ReportError):
        dm.rows(tmp_path / "dimensioning")
