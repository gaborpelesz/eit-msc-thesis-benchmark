"""`bench run` end to end through the CLI, against a fake docker.

`test_execute_integration` drives `runner.execute` directly, so nothing there
exercises the wiring in `cmd_run` -- the campaign gate, the skip/rerun
decision, the record it assembles. The first real campaign died in that
wiring, so it has a test of its own.
"""

import json
import stat
from pathlib import Path

import pytest

from bench import cli
from bench import spec as sp
from deviations import manifest as mf

ROOT = mf.repo_root(mf.default_manifest_path().parent)

FAKE_DOCKER = Path(__file__).parent / "fake_docker.py"

GPU_EVIDENCE = {
    "persistence_mode": "Enabled",
    "display_active": "Disabled",
    "clocks": {
        "locked_clocks_method": "idle-clock-inference",
        "locked_clocks_inferred_mhz": 1800,
    },
}

HOST_STATE = {
    "cpu_scaling_driver": "amd-pstate-epp",
    "amd_pstate_status": "active",
    "cpu_governor": "performance",
    "cpu_epp": "performance",
    "cpu_boost": "0",
    "cpu_boost_global": "0",
    "x3d_vcache_mode": "frequency",
    "gpu_power_limit_w": 250.0,
    "gpu_power_default_limit_w": 250.0,
    "gpu_memory_clock_lock": "none",
}

FOREIGN = [{"pid": 3489, "name": "gnome-shell", "types": ["graphics"], "used_gpu_memory_bytes": None}]


@pytest.fixture
def campaign(write_spec, spec_dict, manifest, monkeypatch, tmp_path):
    FAKE_DOCKER.chmod(FAKE_DOCKER.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(tmp_path / "docker-state"))
    monkeypatch.setenv("FAKE_DOCKER_OUTPUT_PLY", "ACMM/ACMM_model.ply")

    spec_dict["methods"] = ["ACMM"]
    spec_dict["widths"] = [3200]
    spec_dict["repeats"] = 1
    path = write_spec(spec_dict)
    spec = sp.load(path, manifest)
    scene = spec.raw_scene_dir("courtyard", 3200)
    (scene / "images").mkdir(parents=True)
    (scene / "images" / "one.jpg").write_bytes(b"\xff" * 4096)
    spec.ground_truth_mlp("courtyard", 3200).parent.mkdir(parents=True, exist_ok=True)
    spec.ground_truth_mlp("courtyard", 3200).write_text("<MeshLabProject/>")

    # The two gates and the fingerprint probe are the only parts of `cmd_run`
    # that need the real machine; everything between them is under test.
    monkeypatch.setattr(cli.vf, "verify", lambda manifest_path: 0)
    monkeypatch.setattr(cli.fp, "check_gpu_state", lambda gpu_index=0: ([], GPU_EVIDENCE))
    # The host side likewise: a controlled host, and gnome-shell on the card.
    monkeypatch.setattr(cli.fp, "host_state", lambda gpu_index=0: dict(HOST_STATE))
    monkeypatch.setattr(
        cli.host, "gpu_processes", lambda gpu_index=0: ([dict(p) for p in FOREIGN], None)
    )
    # The image the campaign would run is stood in for by the working tree's
    # own build manifest, so the D24.1 gate sees an image built from it.
    image_manifest = cli.imf.compute(ROOT, manifest)
    monkeypatch.setattr(
        cli.fp,
        "collect",
        lambda *a, **k: {
            "gpu_model": "fake",
            "driver_version": "1",
            "cuda_version": "12.8",
            "image_digest": "sha256:fake",
            "image_id": "sha256:fake",
            "submodules": [],
            "image_manifest": image_manifest,
            "image_manifest_sha256": cli.imf.digest(image_manifest),
            **HOST_STATE,
            **cli.fp.cpuset_fields(k.get("host_controls")),
        },
    )
    return spec


def _record(spec, key):
    return json.loads((spec.campaign_dir / key / "run.json").read_text())


def test_bench_run_executes_a_campaign_and_records_it(campaign, capsys):
    key = sp.expand(campaign)[0].key
    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    out = capsys.readouterr().out
    assert "1 runs executed, 0 not ok" in out

    record = _record(campaign, key)
    assert record["status"] == "ok"
    assert record["f1_primary"] == 0.55
    assert (campaign.campaign_dir / key / "telemetry.parquet").exists()
    assert (campaign.campaign_dir / "fingerprint.json").exists()
    assert (campaign.campaign_dir / "spec.yaml").exists()


def test_bench_run_carries_the_clock_gate_into_the_record(campaign):
    key = sp.expand(campaign)[0].key
    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    record = _record(campaign, key)
    assert record["clock_hold"]["expected_mhz"] == 1800
    assert record["clock_hold"]["method"] == "idle-clock-inference"
    assert json.loads(record["gpu_state_evidence_json"])["persistence_mode"] == "Enabled"


def test_bench_run_skips_a_finished_run_and_reruns_only_on_request(campaign, capsys):
    key = sp.expand(campaign)[0].key
    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    capsys.readouterr()

    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    assert f"skip     {key} (finished)" in capsys.readouterr().out

    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER), "--rerun"]) == 0
    superseded = list(campaign.campaign_dir.glob(f"{key}.*.superseded"))
    assert len(superseded) == 1
    assert (superseded[0] / "run.json").exists()
    assert _record(campaign, key)["status"] == "ok"


def test_bench_run_refuses_an_image_whose_manifest_differs(campaign, monkeypatch, capsys):
    """D24.1: a stale image would make every record name code that did not run."""
    stale = cli.imf.compute(ROOT, mf.load(mf.default_manifest_path()))
    stale["methods"][0]["fork_sha"] = "0" * 40
    stale["dockerfile"]["sha256"] = "1" * 64
    fingerprint = dict(
        cli.fp.collect(), image_manifest=stale, image_manifest_sha256=cli.imf.digest(stale)
    )
    monkeypatch.setattr(cli.fp, "collect", lambda *a, **k: fingerprint)

    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 1
    err = capsys.readouterr().err
    assert "was not built from this working tree" in err
    assert "dockerfile.sha256" in err
    assert f"methods[{stale['methods'][0]['name']}].fork_sha" in err
    # Nothing was executed, so the campaign directory was never created.
    assert not campaign.campaign_dir.exists()


def test_bench_run_refuses_an_image_without_a_manifest(campaign, monkeypatch, capsys):
    fingerprint = dict(cli.fp.collect(), image_manifest=None, image_manifest_sha256=None)
    monkeypatch.setattr(cli.fp, "collect", lambda *a, **k: fingerprint)

    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 1
    assert "carries no /sota/image-manifest.json" in capsys.readouterr().err


def test_bench_run_reports_the_image_and_the_manifest_check(campaign, capsys):
    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    out = capsys.readouterr().out
    assert "image    sota-deps:latest id=sha256:fake" in out
    assert "manifest ok" in out


def test_the_record_references_the_image_manifest(campaign):
    key = sp.expand(campaign)[0].key
    assert cli.main(["run", str(campaign.path), "--docker", str(FAKE_DOCKER)]) == 0
    record = _record(campaign, key)
    assert record["image_manifest_sha256"] == cli.imf.digest(
        record["fingerprint"]["image_manifest"]
    )


# --- host controls (R-ENV-06..R-ENV-10) ------------------------------------------


@pytest.fixture
def controlled(campaign, write_spec, spec_dict, monkeypatch):
    """The same campaign under the decided host controls, pinning stood in for."""
    spec_dict["host_controls"] = {"settle_seconds": 0}
    path = write_spec(spec_dict, "controlled.yaml")
    pinned = []
    monkeypatch.setattr(cli.host, "pin_process", lambda cpus: pinned.append(cpus) or cpus)
    monkeypatch.setattr(cli.host, "validate_cpusets", lambda method, harness: [])
    monkeypatch.setattr(cli.rn.os, "sync", lambda: None)
    return path, pinned


def _run(path):
    return cli.main(["run", str(path), "--docker", str(FAKE_DOCKER)])


def test_the_record_carries_the_host_evidence_of_the_gates(campaign):
    key = sp.expand(campaign)[0].key
    assert _run(campaign.path) == 0
    record = _record(campaign, key)
    assert record["foreign_gpu_process_count"] == 1
    assert record["foreign_gpu_processes"][0]["name"] == "gnome-shell"
    assert record["cpu_governor"] == "performance"
    assert record["gpu_memory_clock_lock"] == "none"
    assert record["host_controls_enabled"] is False
    assert record["fingerprint"]["cpuset_method"] is None


def test_a_controlled_campaign_pins_the_harness_and_binds_the_cpusets(controlled, campaign, capsys):
    path, pinned = controlled
    key = sp.expand(campaign)[0].key
    assert _run(path) == 0
    out = capsys.readouterr().out
    assert pinned == ["8-15,24-31"]
    assert "host     controls=on method_cpus=0-7,16-23 harness_cpus=8-15,24-31" in out
    record = _record(campaign, key)
    assert record["host_controls_enabled"] is True
    assert record["settle_s"] is not None
    assert record["fingerprint"]["cpuset_method"] == "0-7,16-23"
    assert record["fingerprint"]["cpuset_harness"] == "8-15,24-31"
    bound = json.loads((campaign.campaign_dir / "fingerprint.json").read_text())
    assert bound["cpu_boost"] == "0"


def test_the_cpufreq_gate_refuses_an_unprepared_host(controlled, campaign, monkeypatch, capsys):
    path, _ = controlled
    monkeypatch.setattr(
        cli.fp, "host_state", lambda gpu_index=0: dict(HOST_STATE, cpu_governor="powersave", cpu_boost="1")
    )
    assert _run(path) == 1
    err = capsys.readouterr().err
    assert "cpu_governor is 'powersave'" in err and "cpu_boost is '1'" in err
    assert not campaign.campaign_dir.exists()


def test_the_cpufreq_gate_is_off_without_host_controls(campaign, monkeypatch):
    """Old specs and pilots keep running on an unprepared host; the state is recorded."""
    state = dict(HOST_STATE, cpu_governor="powersave", cpu_epp="balance_performance", cpu_boost="1")
    monkeypatch.setattr(cli.fp, "host_state", lambda gpu_index=0: dict(state))
    collect = cli.fp.collect
    monkeypatch.setattr(cli.fp, "collect", lambda *a, **k: dict(collect(*a, **k), **state))
    assert _run(campaign.path) == 0
    assert _record(campaign, sp.expand(campaign)[0].key)["cpu_governor"] == "powersave"


def test_a_host_that_changes_mid_campaign_stops_it(campaign, monkeypatch, capsys):
    calls = []

    def drifting(gpu_index=0):
        calls.append(1)
        # The campaign-start gate sees the bound state, the per-run one does not.
        return dict(HOST_STATE, cpu_boost="1" if len(calls) > 1 else "0")

    monkeypatch.setattr(cli.fp, "host_state", drifting)
    assert _run(campaign.path) == 1
    err = capsys.readouterr().err
    assert "cpu_boost changed since the campaign was bound" in err
    assert not list(campaign.campaign_dir.glob("*__r1"))


def test_require_quiet_gpu_refuses_a_card_with_a_foreign_context(
    campaign, write_spec, spec_dict, capsys
):
    spec_dict["require_quiet_gpu"] = True
    assert _run(write_spec(spec_dict, "quiet.yaml")) == 1
    err = capsys.readouterr().err
    assert "GPU 0 is not quiet" in err and "gnome-shell (pid 3489, graphics)" in err


def test_require_quiet_gpu_refuses_when_the_card_cannot_be_listed(
    campaign, write_spec, spec_dict, monkeypatch, capsys
):
    monkeypatch.setattr(cli.host, "gpu_processes", lambda gpu_index=0: (None, "NVML unavailable"))
    spec_dict["require_quiet_gpu"] = True
    assert _run(write_spec(spec_dict, "quiet.yaml")) == 1
    assert "not known to be quiet" in capsys.readouterr().err


def test_a_quiet_card_passes_the_gate(campaign, write_spec, spec_dict, monkeypatch):
    monkeypatch.setattr(cli.host, "gpu_processes", lambda gpu_index=0: ([], None))
    spec_dict["require_quiet_gpu"] = True
    path = write_spec(spec_dict, "quiet.yaml")
    assert _run(path) == 0
    record = _record(sp.load(path), sp.expand(campaign)[0].key)
    assert record["foreign_gpu_process_count"] == 0
    assert record["require_quiet_gpu"] is True


def test_cpusets_that_do_not_fit_the_host_refuse_even_a_dry_run(
    campaign, write_spec, spec_dict, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli.host, "validate_cpusets", lambda method, harness: ["harness_cpus names CPU(s) 40"]
    )
    spec_dict["host_controls"] = True
    path = write_spec(spec_dict, "controlled.yaml")
    assert cli.main(["run", str(path), "--dry-run"]) == 1
    assert "do not fit this host" in capsys.readouterr().err


def test_dry_run_shows_the_cpusets(campaign, write_spec, spec_dict, monkeypatch, capsys):
    monkeypatch.setattr(cli.host, "validate_cpusets", lambda method, harness: [])
    spec_dict["host_controls"] = True
    assert cli.main(["run", str(write_spec(spec_dict, "controlled.yaml")), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "host     controls=on" in out
    assert "--cpuset-cpus 0-7,16-23" in out and "--cpuset-cpus 8-15,24-31" in out


def test_the_second_run_records_the_first_as_its_predecessor(campaign, write_spec, spec_dict):
    spec_dict["repeats"] = 2
    path = write_spec(spec_dict, "two.yaml")
    spec = sp.load(path)
    first, second = sp.expand(spec)
    assert _run(path) == 0
    assert _record(spec, second.key)["previous_run_key"] == first.key
    assert _record(spec, second.key)["previous_run_gap_s"] >= 0
