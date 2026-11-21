import pytest

from bench import runner as rn
from bench import spec as sp


def _spec(write_spec, spec_dict, manifest, **overrides):
    spec_dict.update(overrides)
    return sp.load(write_spec(spec_dict), manifest)


def test_measured_docker_command(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMM"])
    run = next(r for r in sp.expand(spec) if r.width == 3200 and r.repeat == 1)
    entry = sp.method_entry(manifest, "ACMM")
    plan = rn.plan_commands(spec, entry, run)
    command = plan["measured"]["docker"]

    assert command[:3] == ["docker", "run", "-d"]
    assert "--gpus" in command and "device=0" in command
    raw = spec.raw_scene_dir("courtyard", 3200)
    # Calibration under both names: ACM converters want `sparse`, APD/DPE/CUMVS
    # want ETH3D's directory name.
    assert f"{raw}/images:/data/images:ro" in command
    assert f"{raw}/dslr_calibration_undistorted:/data/dslr_calibration_undistorted:ro" in command
    assert f"{raw}/dslr_calibration_undistorted:/data/sparse:ro" in command
    assert not any(m.endswith(":/data:ro") for m in command)
    assert "MVS_BENCH_PHASES=1" in command
    assert "MVS_BENCH_FILE=/out/phases.txt" in command
    assert command[command.index("--entrypoint") + 1] == "/sota/ACMM/build/ACMM"
    assert command[-1] == "/work/prepared"


def test_author_configuration_uses_the_forks_own_converter(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["APD-MVS"], configurations=["author"])
    run = sp.expand(spec)[0]
    entry = sp.method_entry(manifest, "APD-MVS")
    argv = rn.preprocess_argv(spec, entry, run)
    assert argv[0] == "/sota/.venv/bin/python"
    assert argv[1] == "/sota/APD-MVS/colmap2mvsnet.py"
    assert argv[2:] == [
        "--dense_folder",
        "/data",
        "--save_folder",
        "/work/prepared",
    ]


def test_cumvs_preprocessing_is_its_own_initialiser(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["CUMVS"], configurations=["author"])
    run = sp.expand(spec)[0]
    entry = sp.method_entry(manifest, "CUMVS")
    argv = rn.preprocess_argv(spec, entry, run)
    assert argv == [
        "/sota/cuda-multi-view-stereo/build/samples/app_initialize_ETH3D",
        "/data",
        "--output-directory=/work/prepared",
    ]
    method_argv = rn.resolve_invocation(spec, entry, run)
    assert method_argv[-1] == "--output-directory=/work/prepared/CUMVS"


def test_the_repeat_index_reaches_the_invocation_template(write_spec, spec_dict, manifest):
    """A method whose seed is a required argument has to write it in terms of
    something that differs per repeat and is stable across a re-run."""
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMM"])
    entry = dict(
        sp.method_entry(manifest, "ACMM"),
        invocation=["{executable}", "{dataset_dir}", "--seed", "{repeat}"],
    )
    seeds = {
        rn.resolve_invocation(spec, entry, run)[-1]
        for run in sp.expand(spec)
        if run.width == 3200
    }
    assert seeds == {"1", "2"}


def test_a_borrowed_converter_is_the_lenders_shipped_script(write_spec, spec_dict, manifest):
    """A method that ships no converter runs the one `converter_source` names,
    unchanged and from the lender's directory in the image, with exactly the
    arguments the lender's own `author` preprocessing gets."""
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMH"], configurations=["author"])
    run = sp.expand(spec)[0]
    borrower = dict(sp.method_entry(manifest, "ACMH"), converter=None, converter_source="ACMM")
    argv = rn.preprocess_argv(spec, borrower, run)
    lender = rn.preprocess_argv(spec, sp.method_entry(manifest, "ACMM"), run)
    assert argv == lender
    assert argv[:2] == ["/sota/.venv/bin/python", "/sota/ACMM/colmap2mvsnet_acm.py"]


def test_a_borrowed_converter_needs_the_manifest_and_a_real_lender(
    write_spec, spec_dict, manifest
):
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMH"])
    run = sp.expand(spec)[0]
    unknown = dict(sp.method_entry(manifest, "ACMH"), converter=None, converter_source="nope")
    with pytest.raises(rn.RunnerError, match="names no method"):
        rn.preprocess_argv(spec, unknown, run)
    # CUMVS ships no converter script, so it has nothing to lend.
    no_script = dict(sp.method_entry(manifest, "ACMH"), converter=None, converter_source="CUMVS")
    with pytest.raises(rn.RunnerError, match="ships no converter"):
        rn.preprocess_argv(spec, no_script, run)
    spec.manifest = None
    borrower = dict(sp.method_entry(manifest, "ACMH"), converter=None, converter_source="ACMM")
    with pytest.raises(rn.RunnerError, match="without the manifest"):
        rn.preprocess_argv(spec, borrower, run)


def test_mp_mvs_gets_its_config_file_argument(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["MP-MVS"])
    run = sp.expand(spec)[0]
    entry = sp.method_entry(manifest, "MP-MVS")
    argv = rn.resolve_invocation(spec, entry, run)
    # config.yaml must precede the flag: MP-MVS reads argv[2] as the config path (M-005).
    assert argv == ["/sota/MP-MVS/build/MPMVS", "/work/prepared", entry["config_path"], "--no-debug-output"]


@pytest.mark.parametrize(
    "exit_code,oom,stderr,timed_out,expected",
    [
        (0, False, "", False, "ok"),
        (0, False, "", True, "timeout"),
        (137, True, "", False, "oom_host"),
        (139, False, "", False, "segfault"),
        (1, False, "terminate called after throwing std::bad_alloc", False, "oom_host"),
        (1, False, "CUDA error: out of memory", False, "oom_gpu"),
        (1, False, "cudaErrorMemoryAllocation", False, "oom_gpu"),
        (1, False, "some other failure", False, "nonzero_exit"),
        (1, False, "Segmentation fault (core dumped)", False, "segfault"),
    ],
)
def test_status_classification(exit_code, oom, stderr, timed_out, expected):
    status, evidence = rn.classify(exit_code, oom, stderr, timed_out, {})
    assert status == expected
    assert evidence["exit_code"] == exit_code


def test_classification_records_its_evidence():
    _, evidence = rn.classify(
        1, False, "CUDA error: out of memory", False,
        {"last_device_mem_bytes": 11 << 30, "device_mem_total_bytes": 12 << 30},
    )
    assert evidence["log_markers"] == ["cuda error: out of memory"]
    assert evidence["last_device_mem_bytes"] == 11 << 30


def test_debug_output_upstream_removes_the_flag_from_the_invocation(
    write_spec, spec_dict, manifest
):
    entry = sp.method_entry(manifest, "APD-MVS")
    assert rn.DEBUG_OUTPUT_FLAG in entry["invocation"]

    off = _spec(write_spec, spec_dict, manifest, methods=["APD-MVS"])
    run = sp.expand(off)[0]
    assert rn.DEBUG_OUTPUT_FLAG in rn.resolve_invocation(off, entry, run)

    upstream = _spec(
        write_spec, dict(spec_dict), manifest, debug_output="upstream", methods=["APD-MVS"]
    )
    argv = rn.resolve_invocation(upstream, entry, sp.expand(upstream)[0])
    assert rn.DEBUG_OUTPUT_FLAG not in argv
    # Only the flag goes; the method still gets its dataset.
    assert argv == ["/sota/APD-MVS/build/APD", "/work/prepared"]


def test_debug_output_upstream_removes_dpe_mvs_guard_flag(write_spec, spec_dict, manifest):
    # DPE-MVS's DEBUG_COMPLEX block is compiled in and guarded by the flag at
    # run time, so removing the token restores that guard's released behaviour.
    spec = _spec(
        write_spec, spec_dict, manifest, debug_output="upstream", methods=["DPE-MVS"]
    )
    entry = sp.method_entry(manifest, "DPE-MVS")
    argv = rn.resolve_invocation(spec, entry, sp.expand(spec)[0])
    assert rn.DEBUG_OUTPUT_FLAG not in argv
    assert argv == ["/sota/DPE-MVS/DPE-MVS/build/DPE", "/work/prepared"]


def test_debug_output_state_distinguishes_reversed_from_inapplicable(
    write_spec, spec_dict, manifest
):
    off = _spec(write_spec, spec_dict, manifest)
    upstream = _spec(write_spec, dict(spec_dict), manifest, debug_output="upstream")

    with_flag = sp.method_entry(manifest, "APD-MVS")
    without = sp.method_entry(manifest, "ACMM")

    state = rn.debug_output_state(off, with_flag)
    assert state == {
        "setting": "off",
        "method_has_flag": True,
        "flag_passed": True,
        "normalization_in_force": True,
        "reason": state["reason"],
    }
    assert "skipped" in state["reason"]

    state = rn.debug_output_state(upstream, with_flag)
    assert state["method_has_flag"] and not state["flag_passed"]
    assert not state["normalization_in_force"]
    assert "NOT in force" in state["reason"]

    for spec in (off, upstream):
        state = rn.debug_output_state(spec, without)
        assert not state["method_has_flag"]
        assert not state["normalization_in_force"]
        assert "carries no --no-debug-output" in state["reason"]


def test_a_method_without_the_flag_is_invoked_identically_in_both_arms(
    write_spec, spec_dict, manifest
):
    off = _spec(write_spec, spec_dict, manifest, methods=["ACMM"])
    upstream = _spec(
        write_spec, dict(spec_dict), manifest, debug_output="upstream", methods=["ACMM"]
    )
    entry = sp.method_entry(manifest, "ACMM")
    run = sp.expand(off)[0]
    assert rn.resolve_invocation(off, entry, run) == rn.resolve_invocation(upstream, entry, run)


def test_phase_timer_false_gives_the_measured_container_no_trace_env(
    write_spec, spec_dict, manifest
):
    on = _spec(write_spec, spec_dict, manifest, methods=["ACMM"])
    assert rn.method_env(on) == {
        "MVS_BENCH_PHASES": "1",
        "MVS_BENCH_FILE": "/out/phases.txt",
    }

    off = _spec(write_spec, dict(spec_dict), manifest, methods=["ACMM"], phase_timer=False)
    assert rn.method_env(off) == {}
    command = rn.plan_commands(off, sp.method_entry(manifest, "ACMM"), sp.expand(off)[0])[
        "measured"
    ]["docker"]
    assert not any("MVS_BENCH" in token for token in command)


def test_method_env_reaches_the_measured_container(write_spec, spec_dict, manifest):
    # R-TIM-08: CUMVS's two unsynchronised launches are attributed to the
    # following span unless MVS_BENCH_SYNC is set.
    spec = _spec(
        write_spec,
        spec_dict,
        manifest,
        methods=["CUMVS"],
        method_env={"MVS_BENCH_SYNC": "1"},
    )
    entry = sp.method_entry(manifest, "CUMVS")
    plan = rn.plan_commands(spec, entry, sp.expand(spec)[0])
    assert plan["measured"]["env"]["MVS_BENCH_SYNC"] == "1"
    command = plan["measured"]["docker"]
    assert "MVS_BENCH_SYNC=1" in command
    # Passed with -e, before the image name, or the runtime would not see it.
    assert command.index("MVS_BENCH_SYNC=1") < command.index(spec.image)
    assert command[command.index("MVS_BENCH_SYNC=1") - 1] == "-e"


def test_missing_phase_trace_is_not_a_failure(tmp_path):
    from bench import phases as ph

    trace = ph.parse_file(tmp_path / "phases.txt")
    assert trace.spans == []
    assert ph.totals(trace) == []
    # The absence is recorded as a parser note, and classification never reads it.
    assert trace.errors and "no phase trace was written" in trace.errors[0]
    status, _ = rn.classify(0, False, "", False, {})
    assert status == "ok"


def test_method_env_by_method_reaches_only_the_named_method(write_spec, spec_dict, manifest):
    spec = _spec(
        write_spec,
        dict(spec_dict),
        manifest,
        methods=["ACMM", "CUMVS"],
        method_env_by_method={"CUMVS": {"MVS_BENCH_SYNC": 1}},
    )
    assert rn.method_env(spec, "CUMVS")["MVS_BENCH_SYNC"] == "1"
    assert "MVS_BENCH_SYNC" not in rn.method_env(spec, "ACMM")
    for run in sp.expand(spec):
        env = rn.plan_commands(spec, sp.method_entry(manifest, run.method), run)["measured"]["env"]
        assert ("MVS_BENCH_SYNC" in env) == (run.method == "CUMVS")


def test_method_env_by_method_refuses_a_method_the_spec_does_not_run(
    write_spec, spec_dict, manifest
):
    with pytest.raises(sp.SpecError, match="method_env_by_method"):
        _spec(
            write_spec,
            dict(spec_dict),
            manifest,
            methods=["ACMM"],
            method_env_by_method={"CUMVS": {"MVS_BENCH_SYNC": 1}},
        )


def test_visualization_argv_asks_for_one_tolerance_and_both_coloured_clouds(
    write_spec, spec_dict, manifest, tmp_path
):
    from bench import evaluate as ev

    spec = _spec(write_spec, dict(spec_dict), manifest, methods=["ACMM"])
    run = sp.expand(spec)[0]
    argv = ev.visualization_argv(
        spec, spec.artifact_path(run), run.scene, run.width, tmp_path / "viz", 0.02
    )
    assert argv[argv.index("--tolerances") + 1] == "0.02"
    assert argv[argv.index("--accuracy_cloud_output_path") + 1] == "/viz/accuracy"
    assert argv[argv.index("--completeness_cloud_output_path") + 1] == "/viz/completeness"
    assert f"{(tmp_path / 'viz').absolute()}:/viz" in argv
    assert f"{spec.scene_dir(run.scene, run.width)}:/gt:ro" in argv


def test_run_key_round_trips_through_the_visualize_parser(write_spec, spec_dict, manifest):
    from bench import cli

    spec = _spec(write_spec, dict(spec_dict), manifest, methods=["ACMM"])
    for run in sp.expand(spec):
        assert cli._run_from_key(run.key) == run
    with pytest.raises(sp.SpecError):
        cli._run_from_key("ACMM__kicker__3200__author__r1")


def test_width_params_fill_a_placeholder_by_run_width_and_refuse_a_missing_width(
    write_spec, spec_dict, manifest
):
    spec = _spec(write_spec, dict(spec_dict), manifest, methods=["ACMM"])
    entry = dict(sp.method_entry(manifest, "ACMM"))
    entry["invocation"] = ["{executable}", "--levels", "{levels}"]
    entry["width_params"] = {"levels": {1600: 3, 3200: 4}}
    seen = {}
    for run in sp.expand(spec):
        argv = rn.resolve_invocation(spec, entry, run)
        seen[run.width] = argv[argv.index("--levels") + 1]
    assert seen == {1600: "3", 3200: "4"}

    entry["width_params"] = {"levels": {3200: 4}}
    run = next(r for r in sp.expand(spec) if r.width == 1600)
    with pytest.raises(rn.RunnerError, match="no value"):
        rn.resolve_invocation(spec, entry, run)

    # Inside a `--key=value` token too, where the token itself is not empty.
    entry["invocation"] = ["{executable}", "--levels={levels}"]
    with pytest.raises(rn.RunnerError, match="no value"):
        rn.resolve_invocation(spec, entry, run)


# --- host controls: where each container runs (R-ENV-07) ------------------------


def _cpuset(command):
    return command[command.index("--cpuset-cpus") + 1] if "--cpuset-cpus" in command else None


def test_without_host_controls_no_container_is_pinned(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMM"])
    run = sp.expand(spec)[0]
    plan = rn.plan_commands(spec, sp.method_entry(manifest, "ACMM"), run)
    for stage in ("preprocess", "measured", "evaluation"):
        assert "--cpuset-cpus" not in plan[stage]["docker"], stage


def test_the_method_and_its_converter_run_on_the_method_ccd(write_spec, spec_dict, manifest):
    spec = _spec(write_spec, spec_dict, manifest, methods=["ACMM"], host_controls=True)
    run = sp.expand(spec)[0]
    plan = rn.plan_commands(spec, sp.method_entry(manifest, "ACMM"), run)
    assert _cpuset(plan["measured"]["docker"]) == "0-7,16-23"
    # Timed and reported as part of the method's pipeline, so the same CPUs.
    assert _cpuset(plan["preprocess"]["docker"]) == "0-7,16-23"
    # Not measured: off the method's CCD.
    assert _cpuset(plan["evaluation"]["docker"]) == "8-15,24-31"
    # The flag precedes the image, so docker reads it as its own option.
    measured = plan["measured"]["docker"]
    assert measured.index("--cpuset-cpus") < measured.index(spec.image)
