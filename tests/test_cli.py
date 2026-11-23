import json

from bench import cli
from bench import runner as rn
from bench import sampler as smp
from bench import spec as sp
from bench import store as st

from test_store import _record, _result  # noqa: F401


def test_dry_run_prints_commands_and_writes_nothing(write_spec, spec_dict, capsys, tmp_path):
    path = write_spec(spec_dict)
    key = "ACMM__courtyard__w3200__author__r1"
    assert cli.main(["run", str(path), "--dry-run", "--only", key]) == 0
    out = capsys.readouterr().out
    assert key in out
    assert "docker run -d --name bench_" in out
    assert "MVS_BENCH_PHASES=1" in out
    assert "nothing was executed" in out
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "work").exists()


def test_repeated_only_flags_accumulate(write_spec, spec_dict, capsys):
    """argparse's default `store` would keep the last flag only, and a campaign
    would silently execute fewer runs than the operator asked for."""
    keys = ["ACMM__courtyard__w3200__author__r1", "ACMH__courtyard__w3200__author__r1"]
    path = write_spec(spec_dict)
    assert cli.main(["run", str(path), "--dry-run", "--only", keys[0], "--only", keys[1]]) == 0
    out = capsys.readouterr().out
    assert keys[0] in out and keys[1] in out
    assert "2 runs planned" in out


def test_dry_run_with_an_unknown_key_fails(write_spec, spec_dict):
    assert cli.main(["run", str(write_spec(spec_dict)), "--dry-run", "--only", "nope"]) == 2


def test_plan_projects_from_a_pilot_campaign(write_spec, spec_dict, manifest, capsys):
    spec = sp.load(write_spec(spec_dict), manifest)
    campaign = spec.campaign_dir
    campaign.mkdir(parents=True)
    for run in sp.expand(spec):
        tmp_dir, _ = rn.open_run_dir(campaign, run.key)
        st.write_record(tmp_dir, _record(spec, manifest, run, _result(wall=3600.0)))
        rn.commit_run_dir(tmp_dir)

    assert cli.main(["plan", str(spec.path), "--pilot", str(campaign)]) == 0
    out = capsys.readouterr().out
    assert "8 runs" in out
    # 8 runs x (3600 + 3 s preprocess)
    assert "projected 8.0 h" in out


def test_phases_command_prints_totals(tmp_path, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "phases.txt").write_text(
        "PHASE patchmatch BEGIN 0 pass=photometric\nPHASE patchmatch END 2000000000 pass=photometric\n"
    )
    (run_dir / "phases.harness.txt").write_text(
        "PHASE preprocess.convert BEGIN 0\nPHASE preprocess.convert END 1000000000\n"
    )
    assert cli.main(["phases", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "patchmatch" in out and "2.000" in out
    assert "preprocess.convert" in out and "1.000" in out
    assert "photometric" in out


def test_status_and_query_commands(write_spec, spec_dict, manifest, capsys):
    spec = sp.load(write_spec(spec_dict), manifest)
    campaign = spec.campaign_dir
    campaign.mkdir(parents=True)
    run = sp.expand(spec)[0]
    tmp_dir, _ = rn.open_run_dir(campaign, run.key)
    st.write_record(tmp_dir, _record(spec, manifest, run, _result()))
    smp.Sampler().write_parquet(tmp_dir / "telemetry.parquet")
    rn.commit_run_dir(tmp_dir)

    assert cli.main(["status", str(campaign), "--spec", str(spec.path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["finished"] == 1 and len(report["remaining"]) == 7

    assert cli.main(["query", str(campaign), "--report", "wall"]) == 0
    assert "repeats" in capsys.readouterr().out

    assert cli.main(["query", str(campaign), "--sql", "SELECT count(*) AS n FROM runs"]) == 0
    assert "1" in capsys.readouterr().out


def test_spec_error_exits_two(write_spec, spec_dict, capsys):
    spec_dict["methods"] = ["DVP-MVS"]
    assert cli.main(["plan", str(write_spec(spec_dict))]) == 2
    assert "excluded from the campaign" in capsys.readouterr().err


def _checks(*outcomes):
    """A stand-in for fp.check_gpu_state that returns `outcomes` in order."""
    calls = []

    def check(gpu_index=0):
        calls.append(gpu_index)
        return outcomes[len(calls) - 1]

    return check, calls


def test_gpu_recheck_not_used_when_the_first_check_passes(capsys):
    check, calls = _checks(([], {"clocks": "ok"}))
    problems, evidence = cli._gpu_state_before_run(0, "K", check=check, sleep=lambda s: None)
    assert problems == [] and evidence == {"clocks": "ok"} and len(calls) == 1
    assert "recheck" not in capsys.readouterr().err


def test_gpu_recheck_passes_and_keeps_the_failed_check_in_the_evidence(capsys):
    slept = []
    check, calls = _checks((["not locked"], {"clocks": "busy"}), ([], {"clocks": "ok"}))
    problems, evidence = cli._gpu_state_before_run(
        0, "K", check=check, delay_s=30, sleep=slept.append
    )
    assert problems == [] and len(calls) == 2 and sum(slept) == 30
    assert evidence["clocks"] == "ok"
    assert evidence["recheck"] == {
        "delay_s": 30,
        "first_problems": ["not locked"],
        "first_evidence": {"clocks": "busy"},
    }
    err = capsys.readouterr().err
    assert "not locked" in err and '"busy"' in err and "passed after 30s" in err


def test_gpu_recheck_fails_twice_and_returns_the_second_failure():
    check, calls = _checks((["first"], {"n": 1}), (["second"], {"n": 2}))
    problems, evidence = cli._gpu_state_before_run(0, "K", check=check, sleep=lambda s: None)
    assert problems == ["second"] and evidence == {"n": 2} and len(calls) == 2


def test_gpu_recheck_wait_ends_on_a_stop_request(monkeypatch):
    check, calls = _checks((["first"], {"n": 1}), ([], {}))
    monkeypatch.setitem(cli._STOP, "requested", False)

    def sleep(seconds):
        cli._STOP["requested"] = True

    problems, _ = cli._gpu_state_before_run(0, "K", check=check, delay_s=30, sleep=sleep)
    assert problems == ["first"] and len(calls) == 1
