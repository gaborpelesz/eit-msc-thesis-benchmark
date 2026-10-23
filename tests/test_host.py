"""Host controls: CPU sets, cpufreq state, foreign GPU users, the previous run.

Everything here reads a fake sysfs tree or a fake NVML; nothing touches the
host's real CPU or GPU settings.
"""

import json
import sys
import types

import pytest

from bench import host


def _sysfs(root, governors, epps=None, boosts=None, global_boost="0", online=None):
    """A sysfs `devices/system/cpu` tree with the 9950X3D's two L3 domains."""
    n = len(governors)
    (root / "online").parent.mkdir(parents=True, exist_ok=True)
    (root / "online").write_text((online or f"0-{n - 1}") + "\n")
    (root / "cpufreq").mkdir(exist_ok=True)
    if global_boost is not None:
        (root / "cpufreq" / "boost").write_text(global_boost + "\n")
    (root / "amd_pstate").mkdir(exist_ok=True)
    (root / "amd_pstate" / "status").write_text("active\n")
    half = n // 2
    quarter = n // 4
    for cpu in range(n):
        base = root / f"cpu{cpu}" / "cpufreq"
        base.mkdir(parents=True, exist_ok=True)
        base.joinpath("scaling_governor").write_text(governors[cpu] + "\n")
        base.joinpath("scaling_driver").write_text("amd-pstate-epp\n")
        if epps is not None:
            base.joinpath("energy_performance_preference").write_text(epps[cpu] + "\n")
        if boosts is not None:
            base.joinpath("boost").write_text(boosts[cpu] + "\n")
        cache = root / f"cpu{cpu}" / "cache" / "index3"
        cache.mkdir(parents=True, exist_ok=True)
        # SMT siblings: cpu c and c+half share a core; the first CCD is
        # 0..quarter-1 and half..half+quarter-1.
        first_ccd = (cpu % half) < quarter
        if first_ccd:
            shared, size = f"0-{quarter - 1},{half}-{half + quarter - 1}", "98304K"
        else:
            shared, size = f"{quarter}-{half - 1},{half + quarter}-{n - 1}", "32768K"
        cache.joinpath("shared_cpu_list").write_text(shared + "\n")
        cache.joinpath("size").write_text(size + "\n")
    return root


@pytest.fixture
def sysfs(tmp_path):
    return _sysfs(tmp_path / "cpu", ["performance"] * 32, ["performance"] * 32, ["1"] * 32, "1")


# --- CPU lists ---------------------------------------------------------------


def test_cpulist_round_trip():
    cpus = host.parse_cpulist("0-7,16-23")
    assert cpus == frozenset(range(0, 8)) | frozenset(range(16, 24))
    assert host.format_cpulist(cpus) == "0-7,16-23"
    assert host.format_cpulist(host.parse_cpulist("3,1,2,9")) == "1-3,9"
    assert host.parse_cpulist(5) == frozenset({5})


@pytest.mark.parametrize("text", ["", "a-b", "7-3", "1,,2", "-1", None, True])
def test_bad_cpulists_are_refused(text):
    with pytest.raises(host.CpuListError):
        host.parse_cpulist(text)


def test_l3_domains_are_the_two_ccds(sysfs):
    assert host.l3_domains(sysfs) == [
        {"cpus": "0-7,16-23", "size": "98304K"},
        {"cpus": "8-15,24-31", "size": "32768K"},
    ]
    assert host.cpuset_l3("0-7,16-23", sysfs) == [{"cpus": "0-7,16-23", "size": "98304K"}]


def test_the_decided_cpusets_are_valid_on_the_9950x3d(sysfs):
    assert host.validate_cpusets("0-7,16-23", "8-15,24-31", sysfs) == []


def test_overlapping_cpusets_are_refused(sysfs):
    problems = host.validate_cpusets("0-8", "8-15", sysfs)
    assert len(problems) == 1 and "overlap on 8" in problems[0]


def test_cpus_that_are_not_online_are_refused(sysfs):
    problems = host.validate_cpusets("0-7,16-23", "8-15,24-40", sysfs)
    assert len(problems) == 1 and "32-40" in problems[0] and "not online" in problems[0]


def test_an_unreadable_topology_is_a_problem_not_a_pass(tmp_path):
    problems = host.validate_cpusets("0-7", "8-15", tmp_path / "nothing")
    assert problems and "unreadable" in problems[0]


# --- governor, EPP, boost ----------------------------------------------------


def test_cpufreq_state_of_a_prepared_host_passes_the_gate(sysfs, tmp_path):
    x3d = tmp_path / "x3d" / "AMDI0101:00"
    x3d.mkdir(parents=True)
    (x3d / "amd_x3d_mode").write_text("frequency\n")
    state = host.cpufreq_state(sysfs, x3d_pattern=str(tmp_path / "x3d" / "*" / "amd_x3d_mode"))
    assert state["cpu_governor"] == "performance"
    assert state["cpu_epp"] == "performance"
    assert state["cpu_boost"] == "1"
    assert state["cpu_scaling_driver"] == "amd-pstate-epp"
    assert state["amd_pstate_status"] == "active"
    assert state["x3d_vcache_mode"] == "frequency"
    assert host.check_cpufreq(state) == []


def test_an_unprepared_host_fails_every_part_of_the_gate(tmp_path):
    root = _sysfs(
        tmp_path / "cpu", ["powersave"] * 32, ["balance_performance"] * 32, ["0"] * 32, "0"
    )
    state = host.cpufreq_state(root, x3d_pattern=str(tmp_path / "none" / "*"))
    assert state["x3d_vcache_mode"] is None
    problems = host.check_cpufreq(state)
    assert len(problems) == 3
    assert all("host_prep.sh cpu" in p for p in problems)


def test_a_mixed_state_is_spelled_out_and_never_equals_the_uniform_one(tmp_path):
    governors = ["performance"] * 16 + ["powersave"] * 16
    root = _sysfs(tmp_path / "cpu", governors, ["performance"] * 32, ["0"] * 32)
    state = host.cpufreq_state(root, x3d_pattern=str(tmp_path / "none"))
    assert state["cpu_governor"] == "performance@0-15;powersave@16-31"
    assert any("cpu_governor" in p for p in host.check_cpufreq(state))


def test_boost_falls_back_to_the_global_switch(tmp_path):
    root = _sysfs(tmp_path / "cpu", ["performance"] * 4, ["performance"] * 4, None, "0")
    assert host.cpufreq_state(root, x3d_pattern="")["cpu_boost"] == "0"


def test_an_unreadable_epp_fails_the_gate(tmp_path):
    root = _sysfs(tmp_path / "cpu", ["performance"] * 4, None, ["0"] * 4)
    state = host.cpufreq_state(root, x3d_pattern="")
    assert state["cpu_epp"] is None
    assert [p for p in host.check_cpufreq(state) if "cpu_epp" in p]


# --- host_prep state ----------------------------------------------------------


def test_memory_clock_lock_comes_from_the_host_prep_state(tmp_path):
    assert host.memory_clock_lock(0, tmp_path) is None
    (tmp_path / "gpu0.state").write_text("# host_prep.sh gpu\nsm_clock_lock=2700\nmemory_clock_lock=none\n")
    assert host.memory_clock_lock(0, tmp_path) == "none"
    (tmp_path / "gpu1.state").write_text("memory_clock_lock=13801\n")
    assert host.memory_clock_lock(1, tmp_path) == "13801"


# --- foreign GPU processes -----------------------------------------------------


def _fake_nvml(monkeypatch, compute=(), graphics=(), fail=None):
    proc = types.SimpleNamespace
    module = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: object(),
        nvmlDeviceGetComputeRunningProcesses=lambda handle: [
            proc(pid=p, usedGpuMemory=m) for p, m in compute
        ],
        nvmlDeviceGetGraphicsRunningProcesses=lambda handle: [
            proc(pid=p, usedGpuMemory=m) for p, m in graphics
        ],
    )
    if fail:
        def boom():
            raise RuntimeError(fail)

        module.nvmlInit = boom
    monkeypatch.setitem(sys.modules, "pynvml", module)
    monkeypatch.setattr(host, "_process_name", lambda pid: {3489: "gnome-shell"}.get(pid))


def test_gpu_processes_merges_compute_and_graphics(monkeypatch):
    _fake_nvml(monkeypatch, compute=[(77, 1 << 20)], graphics=[(3489, 3 << 20), (77, None)])
    processes, error = host.gpu_processes(0)
    assert error is None
    assert processes == [
        {"pid": 77, "name": None, "types": ["compute", "graphics"], "used_gpu_memory_bytes": 1 << 20},
        {"pid": 3489, "name": "gnome-shell", "types": ["graphics"], "used_gpu_memory_bytes": 3 << 20},
    ]
    assert "gnome-shell (pid 3489, graphics)" in host.describe_processes(processes)


def test_a_quiet_card_is_an_empty_list_and_an_unknown_one_is_none(monkeypatch):
    _fake_nvml(monkeypatch)
    assert host.gpu_processes(0) == ([], None)
    _fake_nvml(monkeypatch, fail="no driver")
    processes, error = host.gpu_processes(0)
    assert processes is None and "no driver" in error


# --- pinning ------------------------------------------------------------------


def test_pin_process_sets_every_thread(tmp_path):
    tasks = tmp_path / "task"
    tasks.mkdir()
    for tid in (100, 101, 102):
        (tasks / str(tid)).mkdir()
    calls = []

    def setaffinity(tid, cpus):
        if tid == 102:
            raise ProcessLookupError  # exited between the listing and the call
        calls.append((tid, cpus))

    assert host.pin_process("8-15,24-31", setaffinity, task_dir=str(tasks)) == "8-15,24-31"
    wanted = host.parse_cpulist("8-15,24-31")
    assert sorted(calls) == [(100, wanted), (101, wanted)]


# --- previous run ---------------------------------------------------------------


def test_previous_run_gap_is_measured_from_the_marker(tmp_path):
    assert host.read_previous_run(tmp_path) == {
        "previous_run_key": None,
        "previous_run_campaign": None,
        "previous_run_gap_s": None,
    }
    host.write_last_run(tmp_path, "arm-a", "ACMM__pipes__w1600__author__r1", ended_ns=10_000_000_000, boot="b1")
    previous = host.read_previous_run(tmp_path, now_ns=17_700_000_000, boot="b1")
    assert previous["previous_run_key"] == "ACMM__pipes__w1600__author__r1"
    assert previous["previous_run_campaign"] == "arm-a"
    assert previous["previous_run_gap_s"] == pytest.approx(7.7)
    assert json.loads((tmp_path / host.LAST_RUN_MARKER).read_text())["boot_id"] == "b1"


def test_a_gap_across_a_reboot_is_unknown(tmp_path):
    host.write_last_run(tmp_path, "c", "k", ended_ns=5, boot="before")
    previous = host.read_previous_run(tmp_path, now_ns=10, boot="after")
    assert previous["previous_run_key"] == "k"
    assert previous["previous_run_gap_s"] is None
