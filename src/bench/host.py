"""Host-side state of a run: CPU placement, CPU frequency policy, other GPU users.

R-ENV-03, R-ENV-06, R-ENV-07..R-ENV-10 (host controls, 2026-10-23).

The GPU side of a run is controlled (R-ENV-02); this module is the CPU and host
side. It reads only sysfs, procfs and NVML and changes nothing on the host
except the harness process's own CPU affinity: governor, EPP and boost are set
by `tools/host_prep.sh` as root, and the harness checks and records them.
"""

import json
import os
import time
from pathlib import Path

SYS_CPU = Path("/sys/devices/system/cpu")
X3D_MODE_GLOB = "/sys/bus/platform/drivers/amd_x3d_vcache/*/amd_x3d_mode"
# Written by `tools/host_prep.sh` as root; /run is a tmpfs, so a reboot -- which
# also undoes everything the script applied -- removes it.
HOST_PREP_STATE_DIR = Path("/run/mvs-bench")
LAST_RUN_MARKER = "last_run.json"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")

# What `host_prep.sh cpu` sets and R-ENV-08 requires when a spec turns it on.
REQUIRED_CPUFREQ = {"cpu_governor": "performance", "cpu_epp": "performance", "cpu_boost": "1"}


class CpuListError(ValueError):
    pass


def parse_cpulist(text):
    """`0-7,16-23` -> frozenset({0..7, 16..23}), the kernel's cpulist format."""
    if isinstance(text, int) and not isinstance(text, bool):
        return frozenset({text})
    if not isinstance(text, str) or not text.strip():
        raise CpuListError(f"not a CPU list: {text!r}")
    cpus = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            raise CpuListError(f"empty element in CPU list {text!r}")
        low, sep, high = part.partition("-")
        try:
            first = int(low)
            last = int(high) if sep else first
        except ValueError:
            raise CpuListError(f"not a CPU list: {text!r}") from None
        if first < 0 or last < first:
            raise CpuListError(f"bad range {part!r} in CPU list {text!r}")
        cpus.update(range(first, last + 1))
    return frozenset(cpus)


def format_cpulist(cpus):
    """The canonical cpulist spelling, ranges collapsed: what docker and sysfs use."""
    ordered = sorted(set(cpus))
    parts = []
    start = prev = None
    for cpu in ordered:
        if start is None:
            start = prev = cpu
        elif cpu == prev + 1:
            prev = cpu
        else:
            parts.append(f"{start}-{prev}" if prev != start else str(start))
            start = prev = cpu
    if start is not None:
        parts.append(f"{start}-{prev}" if prev != start else str(start))
    return ",".join(parts)


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def online_cpus(root=SYS_CPU):
    text = _read(Path(root) / "online")
    if text is None:
        return None
    try:
        return parse_cpulist(text)
    except CpuListError:
        return None


def l3_domains(root=SYS_CPU):
    """Every distinct L3 cache of the online CPUs: [{cpus, size}], by first CPU.

    On the 9950X3D these are the two CCDs, 0-7,16-23 with 96 MB and 8-15,24-31
    with 32 MB; the V-cache CCD is the one with the larger size.
    """
    domains = {}
    for cpu in sorted(online_cpus(root) or ()):
        index3 = Path(root) / f"cpu{cpu}" / "cache" / "index3"
        shared = _read(index3 / "shared_cpu_list")
        if shared is None:
            continue
        try:
            key = format_cpulist(parse_cpulist(shared))
        except CpuListError:
            continue
        domains.setdefault(key, {"cpus": key, "size": _read(index3 / "size")})
    return sorted(domains.values(), key=lambda d: min(parse_cpulist(d["cpus"])))


def validate_cpusets(method_cpus, harness_cpus, root=SYS_CPU):
    """R-ENV-07: problems with the two CPU sets on this host; empty means usable.

    Both sets must be non-empty, disjoint and made of online CPUs. A set that
    straddles L3 domains is allowed but reported, because it is no longer "one
    CCD" and the record should not suggest otherwise.
    """
    problems = []
    sets = {}
    for name, text in (("method_cpus", method_cpus), ("harness_cpus", harness_cpus)):
        try:
            sets[name] = parse_cpulist(text)
        except CpuListError as exc:
            problems.append(f"{name}: {exc}")
    if problems:
        return problems
    overlap = sets["method_cpus"] & sets["harness_cpus"]
    if overlap:
        problems.append(
            f"method_cpus and harness_cpus overlap on {format_cpulist(overlap)}; the "
            "harness would compete with the measured process for those CPUs"
        )
    online = online_cpus(root)
    if online is None:
        problems.append(f"{Path(root) / 'online'} is unreadable; the CPU sets cannot be checked")
        return problems
    for name, cpus in sets.items():
        missing = cpus - online
        if missing:
            problems.append(
                f"{name} names CPU(s) {format_cpulist(missing)} that are not online here "
                f"(online: {format_cpulist(online)})"
            )
    return problems


def cpuset_l3(cpus, root=SYS_CPU):
    """The L3 domains a CPU set touches, for the record."""
    wanted = parse_cpulist(cpus)
    return [d for d in l3_domains(root) if parse_cpulist(d["cpus"]) & wanted]


def _summarise(by_cpu):
    """{cpu: value} -> `value` when uniform, else `v1@0-7;v2@8-31`, None if empty.

    A scalar string either way, so the field stays one DuckDB type across
    records, and a mixed state can never compare equal to the uniform one.
    """
    values = {cpu: v for cpu, v in by_cpu.items() if v is not None}
    if not values:
        return None
    distinct = sorted(set(values.values()))
    if len(distinct) == 1 and len(values) == len(by_cpu):
        return distinct[0]
    groups = []
    for value in distinct:
        groups.append(f"{value}@{format_cpulist(c for c, v in values.items() if v == value)}")
    unreadable = [c for c, v in by_cpu.items() if v is None]
    if unreadable:
        groups.append(f"unreadable@{format_cpulist(unreadable)}")
    return ";".join(groups)


def x3d_vcache_mode(pattern=X3D_MODE_GLOB):
    """`frequency` or `cache` from the amd_x3d_vcache driver, or None."""
    import glob

    for path in sorted(glob.glob(pattern)):
        value = _read(path)
        if value:
            return value
    return None


def cpufreq_state(root=SYS_CPU, x3d_pattern=X3D_MODE_GLOB):
    """Governor, EPP and boost over every online CPU, plus the driver and x3d mode.

    `cpu_boost` is the per-policy `boost` file where the driver has one
    (amd-pstate does), else the global `cpufreq/boost`; both are 0/1 strings.
    """
    root = Path(root)
    cpus = sorted(online_cpus(root) or ())
    governor, epp, boost, driver = {}, {}, {}, {}
    global_boost = _read(root / "cpufreq" / "boost")
    for cpu in cpus:
        base = root / f"cpu{cpu}" / "cpufreq"
        governor[cpu] = _read(base / "scaling_governor")
        epp[cpu] = _read(base / "energy_performance_preference")
        own = _read(base / "boost")
        boost[cpu] = own if own is not None else global_boost
        driver[cpu] = _read(base / "scaling_driver")
    return {
        "cpu_scaling_driver": _summarise(driver),
        "amd_pstate_status": _read(root / "amd_pstate" / "status"),
        "cpu_governor": _summarise(governor),
        "cpu_epp": _summarise(epp),
        "cpu_boost": _summarise(boost),
        "cpu_boost_global": global_boost,
        "x3d_vcache_mode": x3d_vcache_mode(x3d_pattern),
    }


def check_cpufreq(state, required=REQUIRED_CPUFREQ):
    """R-ENV-08: problems with governor, EPP and boost; empty means as required.

    An unreadable value is a problem, not a pass: an unverified host is not a
    measurement host (the same reading R-ENV-02 takes of the GPU clocks).
    """
    problems = []
    for field, want in required.items():
        got = state.get(field)
        if got != want:
            problems.append(
                f"{field} is {got!r}, required {want!r} on every online CPU; "
                "set it with `sudo tools/host_prep.sh cpu`"
            )
    return problems


def host_prep_state(name, state_dir=HOST_PREP_STATE_DIR):
    """`key=value` lines of a host_prep state file, or None when there is none."""
    text = _read(Path(state_dir) / name)
    if text is None:
        return None
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            values[key.strip()] = value.strip()
    return values


def memory_clock_lock(gpu_index=0, state_dir=HOST_PREP_STATE_DIR):
    """`<MHz>` or `none` as `host_prep.sh gpu` applied it this boot; None if unknown.

    NVML has a setter for locked memory clocks but no getter, and the memory
    clock reads its maximum at idle whether locked or not, so the state cannot
    be observed. It is what the script recorded when it applied it.
    """
    state = host_prep_state(f"gpu{gpu_index}.state", state_dir)
    if state is None:
        return None
    return state.get("memory_clock_lock") or None


def gpu_processes(gpu_index=0):
    """(processes, error): every process holding a context on the GPU.

    NVML's compute and graphics process lists, merged by pid. Called before the
    measured container exists, so every entry is foreign to the run. `error` is
    a string and `processes` None when NVML cannot answer: an unknown answer is
    never reported as an empty list.
    """
    try:
        import pynvml
    except ImportError:
        return None, "pynvml is not installed"
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return None, f"NVML unavailable: {exc}"
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        merged = {}
        for kind, call in (
            ("compute", pynvml.nvmlDeviceGetComputeRunningProcesses),
            ("graphics", pynvml.nvmlDeviceGetGraphicsRunningProcesses),
        ):
            for proc in call(handle):
                entry = merged.setdefault(
                    int(proc.pid),
                    {"pid": int(proc.pid), "name": None, "types": [], "used_gpu_memory_bytes": None},
                )
                entry["types"].append(kind)
                used = getattr(proc, "usedGpuMemory", None)
                if used is not None:
                    entry["used_gpu_memory_bytes"] = max(entry["used_gpu_memory_bytes"] or 0, int(used))
    except Exception as exc:
        return None, f"NVML process query failed: {exc}"
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    for entry in merged.values():
        entry["name"] = _process_name(entry["pid"])
    return sorted(merged.values(), key=lambda e: e["pid"]), None


def _process_name(pid):
    try:
        import psutil

        return psutil.Process(pid).name()
    except Exception:
        return None


def describe_processes(processes):
    return ", ".join(
        f"{p['name'] or '?'} (pid {p['pid']}, {'+'.join(p['types'])})" for p in processes
    )


def loadavg():
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return None


def affinity():
    """This thread's CPU affinity in cpulist form, or None where unsupported."""
    try:
        return format_cpulist(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def pin_process(cpus, setaffinity=None, task_dir="/proc/self/task"):
    """R-ENV-07: pin every thread of this process to `cpus`; return the cpulist.

    Each thread's affinity is its own on Linux, and a thread inherits it from
    the thread that creates it, so the threads alive now are set one by one and
    the sampler thread, created later, inherits it. Children (the docker CLI,
    `docker logs -f`) inherit it too; the containers do not, which is what
    `--cpuset-cpus` is for.
    """
    setaffinity = setaffinity or os.sched_setaffinity
    wanted = parse_cpulist(cpus)
    tids = []
    try:
        tids = [int(t) for t in os.listdir(task_dir)]
    except OSError:
        pass
    for tid in tids or [0]:
        try:
            setaffinity(tid, wanted)
        except ProcessLookupError:
            continue  # a thread that exited between the listing and the call
    return format_cpulist(wanted)


def boot_id(path=BOOT_ID):
    return _read(path)


def read_previous_run(work_root, now_ns=None, boot=None):
    """The previous run on this host and the gap since the harness finished it.

    Read from a marker in the work root rather than from process memory,
    because `tools/run_pair.sh` starts one `bench run` per key and the previous
    run is usually the other arm's. The monotonic clock is system-wide, so the
    gap is valid across processes within one boot; across a reboot it is None.
    """
    empty = {"previous_run_key": None, "previous_run_campaign": None, "previous_run_gap_s": None}
    try:
        marker = json.loads((Path(work_root) / LAST_RUN_MARKER).read_text())
    except (OSError, ValueError):
        return empty
    now_ns = time.monotonic_ns() if now_ns is None else now_ns
    same_boot = marker.get("boot_id") and marker.get("boot_id") == (boot or boot_id())
    ended = marker.get("ended_monotonic_ns")
    gap = (now_ns - ended) / 1e9 if same_boot and isinstance(ended, int) else None
    return {
        "previous_run_key": marker.get("run_key"),
        "previous_run_campaign": marker.get("campaign"),
        "previous_run_gap_s": gap if gap is None or gap >= 0 else None,
    }


def write_last_run(work_root, campaign, run_key, ended_ns=None, boot=None):
    """Record that the harness has finished with a run, atomically."""
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    marker = {
        "campaign": campaign,
        "run_key": run_key,
        "ended_monotonic_ns": time.monotonic_ns() if ended_ns is None else ended_ns,
        "ended_at_unix_s": time.time(),
        "boot_id": boot or boot_id(),
        "pid": os.getpid(),
    }
    tmp = work_root / f".{LAST_RUN_MARKER}.{os.getpid()}"
    tmp.write_text(json.dumps(marker, sort_keys=True) + "\n")
    os.replace(tmp, work_root / LAST_RUN_MARKER)
    return marker
