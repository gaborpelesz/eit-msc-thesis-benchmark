"""The result store: campaign layout, the run record, and DuckDB queries.

R-STO-01..R-STO-06, R-EXP-02, R-EXP-06, R-EXP-07, R-RUN-02, R-OBS-01,
R-REP-01, R-REP-02, R-STA-02.

The store is a directory tree; there is no database. A finished run directory
is never rewritten: `write_record` refuses to overwrite one, and queries read
only directories whose name is a bare run key, so a superseded run kept under
`<key>.<timestamp>.superseded` is visible on disk but never re-enters an
aggregate by accident.
"""

import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

from deviations import manifest as mf
from deviations.render import document as _deviations_document

RECORD_SCHEMA_VERSION = 1

CANNED_REPORTS = {
    "status": """
        SELECT status, count(*) AS runs
        FROM runs GROUP BY status ORDER BY runs DESC
    """,
    "wall": """
        SELECT method, configuration, width, count(*) AS repeats,
               avg(wall_time_s) AS mean_s, stddev_samp(wall_time_s) AS sd_s,
               min(wall_time_s) AS min_s, max(wall_time_s) AS max_s,
               sum(CASE WHEN status <> 'ok' THEN 1 ELSE 0 END) AS failed
        FROM runs GROUP BY method, configuration, width
        ORDER BY method, configuration, width
    """,
    "memory": """
        SELECT run_key, method, configuration, width,
               peak_device_mem_bytes, peak_host_rss_bytes,
               device_mem_attribution, sample_interval_ms
        FROM runs ORDER BY peak_device_mem_bytes DESC NULLS LAST
    """,
    "quality": """
        SELECT method, configuration, width, count(*) AS repeats,
               avg(CASE WHEN status = 'no_output' THEN 0 ELSE f1_primary END) AS mean_f1,
               stddev_samp(CASE WHEN status = 'no_output' THEN 0 ELSE f1_primary END) AS sd_f1,
               sum(CASE WHEN status = 'no_output' THEN 1 ELSE 0 END) AS no_output_runs,
               any_value(primary_tolerance) AS tolerance
        FROM runs GROUP BY method, configuration, width
        ORDER BY method, configuration, width
    """,
}


# Record fields added with the host controls (2026-10-23), with their DuckDB
# types. A campaign recorded before then has none of them, and a view over it
# alone would refuse every query naming one; the views add each missing column
# as a typed NULL so the same query runs on old and new campaigns (R-STO-06).
HOST_RECORD_COLUMNS = {
    "host_controls_enabled": "BOOLEAN",
    "host_controls_json": "VARCHAR",
    "cpuset_method": "VARCHAR",
    "cpuset_harness": "VARCHAR",
    "harness_cpu_affinity": "VARCHAR",
    "sampler_cpu_affinity": "VARCHAR",
    "cpu_governor": "VARCHAR",
    "cpu_epp": "VARCHAR",
    "cpu_boost": "VARCHAR",
    "x3d_vcache_mode": "VARCHAR",
    "gpu_power_limit_w": "DOUBLE",
    "gpu_memory_clock_lock": "VARCHAR",
    "loadavg_at_run_start": "DOUBLE[]",
    "loadavg_at_measured_start": "DOUBLE[]",
    "require_quiet_gpu": "BOOLEAN",
    "foreign_gpu_processes": (
        "STRUCT(pid BIGINT, name VARCHAR, types VARCHAR[], used_gpu_memory_bytes BIGINT)[]"
    ),
    "foreign_gpu_process_count": "BIGINT",
    "foreign_gpu_processes_error": "VARCHAR",
    "previous_run_key": "VARCHAR",
    "previous_run_campaign": "VARCHAR",
    "previous_run_gap_s": "DOUBLE",
    "settle_s": "DOUBLE",
    "settle_sync_s": "DOUBLE",
    "warm_prepared_bytes": "BIGINT",
}


def create_runs_view(con, records):
    """`runs` over the given run.json files, every HOST_RECORD_COLUMNS present."""
    source = f"read_json_auto({_sql_list(records)}, union_by_name=true)"
    present = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    fill = "".join(
        f", CAST(NULL AS {kind}) AS {name}"
        for name, kind in HOST_RECORD_COLUMNS.items()
        if name not in present
    )
    con.execute(f"CREATE VIEW runs AS SELECT *{fill} FROM {source}")


def is_run_key_dir(path):
    """Only bare run keys are part of the queryable store.

    `<key>.tmp`, `<key>.<timestamp>.aborted` and `<key>.<timestamp>.superseded`
    stay on disk as evidence and stay out of every aggregate.
    """
    return path.is_dir() and "." not in path.name and (path / "run.json").exists()


def finished_run_dirs(campaign_dir):
    campaign_dir = Path(campaign_dir)
    if not campaign_dir.is_dir():
        return []
    return sorted(p for p in campaign_dir.iterdir() if is_run_key_dir(p))


def deviations_document(manifest, repo_root):
    """The deviations.json embedded per campaign: the rendered document stamped
    with the campaign's start time (`deviations render` leaves it null)."""
    return _deviations_document(manifest, repo_root, generated_at=datetime.now(timezone.utc))


def iter_records(campaign_dir):
    for directory in finished_run_dirs(campaign_dir):
        with open(directory / "run.json") as f:
            yield json.load(f)


def invocation_context(spec, entry, run, result=None):
    """What this run actually executed, as the in-force test needs it.

    Taken from the run's own argv when there is one, and from the plan the
    runner would execute otherwise, so that `bench plan`-time callers see the
    same answer as a finished record.
    """
    from . import runner as rn

    preprocess = ((result or {}).get("preprocess") or {}).get("argv") or []
    command = (result or {}).get("command") or []
    method_argv = command[command.index(spec.image) + 1:] if spec.image in command else []
    if not preprocess or not method_argv:
        try:
            plan = rn.plan_commands(spec, entry, run)
        except rn.RunnerError:
            plan = {"preprocess": {"argv": []}, "measured": {"argv": []}}
        preprocess = preprocess or plan["preprocess"]["argv"]
        method_argv = method_argv or plan["measured"]["argv"]
    argv = [str(t) for t in list(preprocess) + list(method_argv)]
    template = [str(t) for t in (entry.get("invocation") or [])]
    executed = {t.split("=", 1)[0] for t in argv if t.startswith("-")}
    return {
        "flags": sorted(executed),
        # Flags methods.yaml puts in this method's invocation that this run did
        # not execute -- today only `debug_output: upstream` can produce one.
        # Their absence is a deliberate setting, not an inapplicable flag, and
        # the in-force reason has to say so.
        "removed_flags": sorted(
            {t.split("=", 1)[0] for t in template if t.startswith("-")} - executed
        ),
        "preprocess_argv": list(preprocess),
        "debug_output": spec.debug_output,
    }


def normalization_in_force(deviation, context, run):
    """(in force, why) for one declared `normalization` deviation.

    R-REP-01 asks what was in force for *this* run, so the answer is read off
    the executed invocation rather than off the manifest text: a global
    normalization that no argv carries (the `--no-debug-output` flag for a
    method whose invocation omits it, or under `debug_output: upstream`) is not
    in force, whatever the manifest declares.
    """
    reversible = deviation.get("reversible")
    text = "" if reversible in (None, False, True) else str(reversible).strip()
    if not text or text.lower() in ("false", "none", "no"):
        return False, "no reversal is declared and no argv shows it in force"
    if text.startswith("flag "):
        flag = text.split(None, 1)[1].split("=", 1)[0].split()[0]
        if flag in context["flags"]:
            return True, f"{flag} is in the executed argv"
        if flag in context.get("removed_flags", ()):
            return False, (
                f"{flag} is in this method's methods.yaml invocation but was removed "
                f"from this run's argv by the specification (`debug_output: "
                f"{context.get('debug_output')}`)"
            )
        return False, f"{flag} is not in the executed argv"
    return False, f"unrecognised reversal {text!r}; not claimed to be in force"


def declared_normalizations(manifest, entry, spec, run, result=None):
    """Every declared `normalization`, each with its in-force verdict."""
    context = invocation_context(spec, entry, run, result)
    declared = []
    for deviation in manifest.get("global_deviations") or []:
        if deviation.get("class") != "normalization" or deviation.get("status") != "active":
            continue
        declared.append({**deviation, "scope": "global"})
    for deviation in entry.get("harness_deviations") or []:
        if deviation.get("class") == "normalization":
            declared.append({**deviation, "scope": "method"})
    for deviation in declared:
        in_force, why = normalization_in_force(deviation, context, run)
        deviation["in_force"] = in_force
        deviation["in_force_reason"] = why
    return declared


def active_normalizations(manifest, entry, spec, run, result=None):
    """The `normalization` deviations in force for one run (R-REP-01)."""
    return [
        d for d in declared_normalizations(manifest, entry, spec, run, result) if d["in_force"]
    ]


def _summarise(text, limit=120):
    collapsed = " ".join(str(text).split())
    return collapsed[:limit]


def parameters(spec, manifest, entry, run, repo_root):
    """The complete parameter set the run was executed with (R-RUN-02).

    Most methods compile their parameters in, so what varies between runs of
    one fork is the invocation and, for MP-MVS, a config file whose contents
    are captured here. Which converter prepared the input is the separate
    `converter` field of the record (`converter_record`).
    """
    configuration = (manifest.get("configurations") or {}).get(run.configuration, {})
    params = {
        "configuration": run.configuration,
        "neighbours": configuration.get("neighbours"),
        "converter_kind": configuration.get("converter"),
        "timeout_s": spec.timeout_s,
        "invocation": entry.get("invocation"),
        "config_file": None,
        "phase_timer": spec.phase_timer,
        "debug_output": spec.debug_output,
        "method_env": dict(spec.method_env),
        "seed_exposed": False,  # R-STA-04: no fork exposes one; recorded, not set.
    }
    config_path = entry.get("config_path")
    if config_path:
        host_path = Path(repo_root) / entry["path"] / Path(config_path).name
        candidates = [
            Path(repo_root) / entry["path"] / "config" / Path(config_path).name,
            host_path,
        ]
        for candidate in candidates:
            if candidate.exists():
                params["config_file"] = {
                    "container_path": config_path,
                    "host_path": str(candidate),
                    "content": candidate.read_text(errors="replace"),
                }
                break
    return params


def converter_record(spec, entry, run, repo_root):
    """R-EXP-06: what preprocessed this run, and what identifies it.

    `kind` is `fork` (the method's own shipped converter), `borrowed` (another
    method's shipped converter, named by `converter_source` in methods.yaml and
    recorded in `borrowed_from`) or `initializer`. CUMVS's initializer is a
    binary that exists only inside the image, so the host has no file to hash;
    its identity is the hash of the source the image was built from
    (`identity: "source"`, D24 / M-006 open 3), and the image manifest in the
    fingerprint binds that source to the binary that ran.
    """
    from . import image_manifest as imf
    from .evaluate import sha256_file

    record = {
        "kind": None,
        "path": None,
        "sha256": None,
        "identity": "file",
        "source_path": None,
        "source_sha256": None,
        "borrowed_from": None,
    }
    if mf.borrows_converter(entry):
        owner = mf.converter_lender(spec.manifest, entry)
        record.update(kind="borrowed", borrowed_from=owner["name"])
    elif entry.get("converter") is None:
        source = imf.initializer_source(entry)
        record.update(
            kind="initializer",
            # The container path, because that is where the artefact that ran
            # lives; the host copy of it does not exist.
            path=f"{spec.container['method_root']}/{Path(entry['path']).name}/"
            f"{entry.get('initializer') or ''}",
            identity="source",
            source_path=source,
            source_sha256=(
                imf.converter_identity(repo_root, entry).get("sha256") if source else None
            ),
        )
        return record
    else:
        owner = entry
        record["kind"] = "fork"
    path = Path(repo_root) / owner["path"] / owner["converter"]
    try:
        digest = sha256_file(path)
    except OSError:
        digest = None
    record.update(path=str(path), sha256=digest)
    return record


def build_record(spec, manifest, entry, run, result, fingerprint, deviations, repo_root):
    """Assemble run.json (R-STO-03).

    Free-form structures (`status_evidence`, `parameters`, `deviations`) are
    stored as JSON strings next to flat scalars, so that DuckDB's
    `read_json_auto` unifies every record of a campaign without preprocessing
    (R-STO-06) no matter how the evidence of one failure differs from another.
    """
    from . import runner as rn

    measured_env = rn.method_env(spec, run.method)
    telemetry = result.get("telemetry") or {}
    quality = result.get("quality")
    primary = None
    if quality:
        primary = next(
            (q for q in quality if abs(q["tolerance"] - spec.primary_tolerance) < 1e-9), None
        )
    cloud = result.get("point_cloud") or {}
    declared = declared_normalizations(manifest, entry, spec, run, result)
    normalizations = [d for d in declared if d["in_force"]]
    preprocess = result.get("preprocess") or {}
    fork_sha = next(
        (
            m["fork_sha"]
            for m in deviations.get("methods", [])
            if m["name"] == entry["name"]
        ),
        None,
    )

    return {
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "run_key": run.key,
        "campaign": spec.campaign,
        "method": run.method,
        "scene": run.scene,
        "width": run.width,
        "configuration": run.configuration,
        "repeat": run.repeat,
        "provenance": entry.get("provenance"),
        "status": result.get("status"),
        "exit_code": result.get("exit_code"),
        "timed_out": bool((result.get("status_evidence") or {}).get("timed_out")),
        "status_evidence_json": json.dumps(result.get("status_evidence") or {}, default=str),
        "wall_time_s": result.get("wall_time_s"),
        "wall_time_with_preprocess_s": result.get("wall_time_with_preprocess_s"),
        "container_wall_time_s": result.get("container_wall_time_s"),
        "container_startup_s": result.get("container_startup_s"),
        "preprocess_convert_s": preprocess.get("duration_s"),
        # R-EXP-06/R-EXP-08: the neighbour count of a normalized configuration
        # reaches the method only through this argv, so it is recorded as run,
        # not only as the configuration that was asked for.
        "preprocess_argv": preprocess.get("argv") or [],
        "container_started_at": result.get("container_started_at"),
        "container_finished_at": result.get("container_finished_at"),
        "clock_hold": result.get("clock_hold")
        or {
            "expected_mhz": None,
            "min_mhz": None,
            "max_mhz": None,
            "samples": 0,
            "fraction_at_expected": None,
            "held": None,
            "method": None,
        },
        "gpu_state_evidence_json": json.dumps(
            result.get("gpu_state_evidence") or {}, default=str
        ),
        "warnings": result.get("warnings") or [],
        "phases": result.get("phases") or [],
        "phases_by_pass": result.get("phases_by_pass") or [],
        "phase_trace_errors": result.get("phase_trace_errors") or [],
        # R-TIM-09: false means the measured process was given no
        # MVS_BENCH_PHASES, so it wrote no trace and `phases` holds only the
        # harness's own spans. An absent phases.txt is then expected, not a
        # failure.
        "phase_timer": spec.phase_timer,
        "instrumented": spec.phase_timer,
        # R-EXP-11: which half of the debug-artefact pair this run is, and why.
        "debug_output": rn.debug_output_state(spec, entry),
        # R-TIM-08: the whole environment the measured process was given, as a
        # string so that DuckDB unifies campaigns that set different keys, plus
        # the one key the SYNC pair turns on, flat enough to group by.
        "method_env_json": json.dumps(measured_env, sort_keys=True),
        "mvs_bench_sync": measured_env.get("MVS_BENCH_SYNC"),
        "intermediates_bytes": result.get("intermediates_bytes"),
        "sample_interval_ms": telemetry.get("sample_interval_ms"),
        "sample_count": telemetry.get("sample_count"),
        "sampler_missed_ticks": telemetry.get("missed_ticks"),
        "peak_host_rss_bytes": telemetry.get("peak_host_rss_bytes"),
        "peak_host_uss_bytes": telemetry.get("peak_host_uss_bytes"),
        "peak_device_mem_bytes": telemetry.get("peak_device_mem_bytes"),
        "device_mem_attribution": telemetry.get("device_mem_attribution"),
        "device_mem_total_bytes": telemetry.get("device_mem_total_bytes"),
        "energy_j": telemetry.get("energy_j"),
        "mean_gpu_power_w": telemetry.get("mean_gpu_power_w"),
        "peak_gpu_temp_c": telemetry.get("peak_gpu_temp_c"),
        "mean_cpu_freq_mhz": telemetry.get("mean_cpu_freq_mhz"),
        "mean_cpu_freq_max_mhz": telemetry.get("mean_cpu_freq_max_mhz"),
        "peak_cpu_tctl_c": telemetry.get("peak_cpu_tctl_c"),
        "io_read_bytes": telemetry.get("io_read_bytes"),
        "io_write_bytes": telemetry.get("io_write_bytes"),
        "io_attribution": telemetry.get("io_attribution"),
        "telemetry_json": json.dumps(telemetry, default=str),
        "quality": quality or [],
        "primary_tolerance": spec.primary_tolerance,
        "f1_primary": (primary or {}).get("f1"),
        "accuracy_primary": (primary or {}).get("accuracy"),
        "completeness_primary": (primary or {}).get("completeness"),
        "evaluator_sha": spec.evaluator_sha,
        "point_cloud_path": cloud.get("path"),
        "point_cloud_size_bytes": cloud.get("size_bytes"),
        "point_cloud_sha256": cloud.get("sha256"),
        "point_count": cloud.get("point_count"),
        "fork_sha": fork_sha,
        "upstream_base": entry.get("upstream_base"),
        "converter": converter_record(spec, entry, run, repo_root),
        "neighbour_list": result.get("neighbour_list") or {"path": None, "sha256": None},
        "parameters_json": json.dumps(
            parameters(spec, manifest, entry, run, repo_root), default=str
        ),
        "normalizations": [_summarise(n.get("description")) for n in normalizations],
        "normalizations_json": json.dumps(normalizations, default=str),
        # Everything the manifest declares for this method, each with the
        # verdict above: the declared text stays readable next to what the run
        # actually carried.
        "declared_normalizations_json": json.dumps(declared, default=str),
        "deviations_json": json.dumps(deviations, default=str),
        "fingerprint": fingerprint,
        "image": spec.image,
        "image_digest": fingerprint.get("image_digest"),
        # D24.1: the image's own build manifest, which `bench run` checked
        # against the working tree before the campaign started. The manifest
        # itself is in `fingerprint.image_manifest`.
        "image_manifest_sha256": fingerprint.get("image_manifest_sha256"),
        "gpu_index": spec.gpu_index,
        "hostname": socket.gethostname(),
        "spec_sha256": spec.sha256,
        "spec_path": str(spec.path),
        "order_seed": spec.order_seed,
        "shard_index": spec.shard_index,
        "shard_count": spec.shard_count,
        "started_at": result.get("started_at"),
        "ended_at": result.get("ended_at"),
        "command": result.get("command") or [],
        "notes": result.get("notes") or [],
        "warm_cache_bytes": result.get("warm_cache_bytes"),
        "work_dir": result.get("work_dir"),
        # Host controls (R-ENV-07..R-ENV-10). The spec's setting, then what
        # was observed: the affinity the harness and the sampler actually had,
        # the host state read before this run (the campaign's bound values
        # are in `fingerprint`), load, other users of the card, the previous
        # run and the settle phase. Flat, so they group and filter directly.
        "host_controls_enabled": spec.host_controls is not None,
        "host_controls_json": (
            json.dumps(spec.host_controls, sort_keys=True) if spec.host_controls else None
        ),
        "cpuset_method": spec.method_cpuset,
        "cpuset_harness": spec.harness_cpuset,
        "harness_cpu_affinity": result.get("harness_cpu_affinity"),
        "sampler_cpu_affinity": telemetry.get("cpu_affinity"),
        **{
            field: (result.get("host_state") or {}).get(field)
            for field in (
                "cpu_governor",
                "cpu_epp",
                "cpu_boost",
                "x3d_vcache_mode",
                "gpu_power_limit_w",
                "gpu_memory_clock_lock",
            )
        },
        "loadavg_at_run_start": result.get("loadavg_at_run_start"),
        "loadavg_at_measured_start": result.get("loadavg_at_measured_start"),
        "require_quiet_gpu": spec.require_quiet_gpu,
        # Never [] for "not known": the count is null then, and the error says why.
        "foreign_gpu_processes": result.get("foreign_gpu_processes") or [],
        "foreign_gpu_process_count": (
            len(result["foreign_gpu_processes"])
            if result.get("foreign_gpu_processes") is not None
            else None
        ),
        "foreign_gpu_processes_error": result.get("foreign_gpu_processes_error"),
        "previous_run_key": result.get("previous_run_key"),
        "previous_run_campaign": result.get("previous_run_campaign"),
        "previous_run_gap_s": result.get("previous_run_gap_s"),
        "settle_s": result.get("settle_s"),
        "settle_sync_s": result.get("settle_sync_s"),
        "warm_prepared_bytes": result.get("warm_prepared_bytes"),
    }


def write_record(tmp_dir, record):
    """R-RUN-03: run.json is written last, into the `.tmp` directory."""
    path = Path(tmp_dir) / "run.json"
    if path.exists():
        raise FileExistsError(f"{path}: a run record is never overwritten")
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    return path


def check_configuration_consistency(campaign_dir, run, parameters_json, fork_sha):
    """R-RUN-02: one configuration name means one parameter set and one fork.

    Returns a list of conflicts; a non-empty list means the run may not be
    executed.
    """
    conflicts = []
    for record in iter_records(campaign_dir):
        if record.get("configuration") != run.configuration:
            continue
        if record.get("method") != run.method:
            continue
        if record.get("fork_sha") != fork_sha:
            conflicts.append(
                f"{record['run_key']} ran fork {record.get('fork_sha')}, this run "
                f"would run {fork_sha}"
            )
        if record.get("parameters_json") != parameters_json:
            conflicts.append(
                f"{record['run_key']} used a different parameter set under the same "
                f"configuration name `{run.configuration}`"
            )
    return conflicts


def init_campaign(spec, fingerprint_data, deviations):
    """Write spec.yaml, fingerprint.json and deviations.json (R-STO-02).

    The specification is copied verbatim (R-EXP-02) and never overwritten: a
    campaign whose specification changed is a different campaign.
    """
    from . import fingerprint as fp

    campaign_dir = spec.campaign_dir
    campaign_dir.mkdir(parents=True, exist_ok=True)
    spec_copy = campaign_dir / "spec.yaml"
    if spec_copy.exists():
        if spec_copy.read_text() != spec.text:
            raise FileExistsError(
                f"{spec_copy} differs from {spec.path}. A campaign is bound to one "
                "specification; start a new campaign rather than editing this one."
            )
    else:
        spec_copy.write_text(spec.text)

    bound = fp.bind(campaign_dir, fingerprint_data, spec.declared_fingerprint)
    (campaign_dir / "deviations.json").write_text(
        json.dumps(deviations, indent=2, sort_keys=True, default=str) + "\n"
    )
    return bound


def status_report(campaign_dir, runs=None):
    """R-OBS-01: reads only the store."""
    campaign_dir = Path(campaign_dir)
    by_status = {}
    finished = set()
    for record in iter_records(campaign_dir):
        by_status[record.get("status")] = by_status.get(record.get("status"), 0) + 1
        finished.add(record.get("run_key"))
    in_flight = []
    for directory in sorted(campaign_dir.glob("*.tmp")):
        started = datetime.fromtimestamp(directory.stat().st_mtime, tz=timezone.utc)
        host = None
        marker = directory / "host.txt"
        if marker.exists():
            host = marker.read_text().strip()
        in_flight.append(
            {
                "run_key": directory.name[: -len(".tmp")],
                "elapsed_s": (datetime.now(timezone.utc) - started).total_seconds(),
                "hostname": host,
                "alive": marker_is_alive(host),
            }
        )
    report = {
        "campaign": campaign_dir.name,
        "by_status": by_status,
        "finished": len(finished),
        "in_flight": in_flight,
    }
    if runs is not None:
        report["remaining"] = [r.key for r in runs if r.key not in finished]
        report["planned"] = len(runs)
    return report


def marker_is_alive(marker):
    """Is the process that wrote this `host.txt` still running?

    True/False only when the marker names this host, because a pid means
    nothing on another one; None otherwise. A `.tmp` whose writer is gone is
    the residue of a crash or a kill, and R-OBS-01 is useless if it cannot be
    told apart from a run in flight. Pid reuse can say True for a stranger; the
    marker keeps the pid so the operator can check.
    """
    if not marker:
        return None
    host, _, tail = marker.partition(" pid=")
    if host.strip() != socket.gethostname() or not tail.strip().isdigit():
        return None
    import psutil

    return psutil.pid_exists(int(tail.strip()))


def connect(campaign_dir):
    """A DuckDB connection with `runs` and `telemetry` over the store."""
    import duckdb

    campaign_dir = Path(campaign_dir)
    directories = finished_run_dirs(campaign_dir)
    if not directories:
        raise FileNotFoundError(f"{campaign_dir}: no finished runs")
    con = duckdb.connect()
    records = [str(d / "run.json") for d in directories]
    # A view definition cannot carry prepared parameters, so the file list is
    # inlined as a SQL list literal with quotes escaped.
    create_runs_view(con, records)
    telemetry = [
        str(d / "telemetry.parquet") for d in directories if (d / "telemetry.parquet").exists()
    ]
    if telemetry:
        # By name: files written before a column was added (the CPU clock
        # columns) read as NULL there rather than failing the view.
        con.execute(
            f"CREATE VIEW telemetry AS SELECT * FROM "
            f"read_parquet({_sql_list(telemetry)}, filename=true, union_by_name=true)"
        )
    return con


def _sql_list(paths):
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def format_table(con, statement):
    """Render a query as text without depending on pandas."""
    cursor = con.execute(statement)
    columns = [d[0] for d in cursor.description]
    rows = cursor.fetchall()
    widths = [
        max(len(columns[i]), *(len(_cell(r[i])) for r in rows)) if rows else len(columns[i])
        for i in range(len(columns))
    ]
    lines = [" | ".join(c.ljust(widths[i]) for i, c in enumerate(columns))]
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows:
        lines.append(" | ".join(_cell(v).ljust(widths[i]) for i, v in enumerate(row)))
    return "\n".join(lines) + f"\n({len(rows)} rows)"


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def write_host_marker(tmp_dir):
    """Who is executing an in-flight run (R-OBS-01)."""
    Path(tmp_dir, "host.txt").write_text(f"{socket.gethostname()} pid={os.getpid()}\n")
