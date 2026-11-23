"""Experiment specification: parse, validate, expand into the run list.

R-EXP-01..R-EXP-04, R-RUN-01, R-RUN-08, R-STA-01, R-STA-03.
"""

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from deviations import manifest as mf

from . import SCHEMA_VERSION
from . import host

DEFAULT_TIMEOUT_S = 6 * 3600
DEFAULT_IMAGE = "sota-deps:latest"
DEFAULT_TOLERANCES = (0.01, 0.02, 0.05, 0.1, 0.2)
DEFAULT_PRIMARY_TOLERANCE = 0.02

# `widths: [native]` in a specification: the scene's original ETH3D images,
# neither rescaled nor re-encoded. ETH3D native widths differ per camera
# (6172-6223 px), so there is no number to name them by; inside the harness the
# width is this sentinel, in run keys and records it reads `native`.
NATIVE_WIDTH = 0


def width_label(width):
    """The width as run keys and reports spell it: `1600`, `3200`, `native`."""
    return "native" if width == NATIVE_WIDTH else str(width)


def parse_width(value):
    if str(value).strip().lower() == "native":
        return NATIVE_WIDTH
    width = int(value)
    if width <= 0:
        raise SpecError(f"width {value!r} must be positive or `native`")
    return width


DEFAULT_LAYOUT = {
    # Relative to `paths.dataset_root`. `{scene}` and `{width}` are the only
    # placeholders. A rescaled scene lives in `scene_dir`; the native scene is
    # the download itself, in `native_scene_dir`.
    "scene_dir": "{scene}_{width}",
    "native_scene_dir": "{scene}",
    "raw_scene_dir": "{scene}_dslr_undistorted/{scene}",
    "ground_truth_mlp": "{scene}_dslr_scan_eval/{scene}/dslr_scan_eval/scan_alignment.mlp",
}

DEFAULT_CONTAINER_PATHS = {
    "method_root": "/sota",
    "python": "/sota/.venv/bin/python",
    "data": "/data",
    "work": "/work",
    "out": "/out",
    "evaluator": "ETH3DMultiViewEvaluation",
}

# The host controls of 2026-10-23 (R-ENV-07..R-ENV-09), with the author's
# decision as the default: the measured process (and the converter, which is
# timed as part of the method's pipeline) on the V-cache CCD, the harness and
# the unmeasured containers on the other one; governor and EPP `performance`,
# boost on (author, 2026-10-23, after the pilot, C-RES-524); a sync and a 5 s idle before every measured process.
DEFAULT_HOST_CONTROLS = {
    "method_cpus": "0-7,16-23",
    "harness_cpus": "8-15,24-31",
    "require_cpufreq": True,
    "settle_seconds": 5.0,
    "warm_prepared": False,
}


class SpecError(Exception):
    """The specification cannot be executed as written."""


@dataclass(frozen=True)
class Run:
    method: str
    scene: str
    width: int
    configuration: str
    repeat: int

    @property
    def key(self):
        return (
            f"{self.method}__{self.scene}__w{width_label(self.width)}"
            f"__{self.configuration}__r{self.repeat}"
        )


@dataclass
class Spec:
    path: Path
    text: str
    data: dict
    campaign: str
    image: str
    methods: list
    scenes: list
    widths: list
    configurations: list
    repeats: int
    timeout_s: int
    exclusions: list
    order_seed: int
    shard_index: int
    shard_count: int
    gpu_index: int
    paths: dict
    layout: dict
    container: dict
    method_env: dict
    method_env_by_method: dict
    phase_timer: bool
    debug_output: str
    tolerances: list
    primary_tolerance: float
    declared_fingerprint: dict
    evaluator_sha: str = None
    keep_intermediates: bool = False
    # The repeat index of this campaign's first repeat. A campaign split into
    # one-repeat blocks (one campaign per block, each its own shuffle) sets it
    # to the block number, so the blocks' run keys never collide when pooled.
    first_repeat: int = 1
    # None: no host control applies and the run is executed as before the
    # controls existed (the "current setup" arm). Otherwise the normalised
    # `host_controls` block (`parse_host_controls`).
    host_controls: dict = None
    # R-ENV-10: refuse a run while another process holds a context on the
    # benchmark GPU. Off by default: the foreign processes are recorded only.
    require_quiet_gpu: bool = False
    # The parsed methods.yaml the spec was validated against, when it was: the
    # runner resolves a borrowed converter (`converter_source: <method>`) from it.
    manifest: dict = None
    extra: dict = field(default_factory=dict)

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()

    @property
    def campaign_dir(self):
        return Path(self.paths["results_root"]) / self.campaign

    def scene_dir(self, scene, width):
        template = self.layout["native_scene_dir" if width == NATIVE_WIDTH else "scene_dir"]
        return Path(self.paths["dataset_root"]) / template.format(
            scene=scene, width=width_label(width)
        )

    def raw_scene_dir(self, scene, width):
        return self.scene_dir(scene, width) / self.layout["raw_scene_dir"].format(
            scene=scene, width=width
        )

    def ground_truth_mlp(self, scene, width):
        return self.scene_dir(scene, width) / self.layout["ground_truth_mlp"].format(
            scene=scene, width=width
        )

    @property
    def method_cpuset(self):
        """The method's and the converter's CPUs (`--cpuset-cpus`), or None."""
        return (self.host_controls or {}).get("method_cpus")

    @property
    def harness_cpuset(self):
        """The harness's, the sampler's and the evaluator's CPUs, or None."""
        return (self.host_controls or {}).get("harness_cpus")

    def work_dir(self, run):
        return Path(self.paths["work_root"]) / self.campaign / run.key

    def artifact_path(self, run):
        return Path(self.paths["artifacts_root"]) / self.campaign / f"{run.key}.ply"


def _require(data, key, where):
    if key not in data or data[key] is None:
        raise SpecError(f"{where}: required field `{key}` is missing")
    return data[key]


def parse_host_controls(value, where="host_controls"):
    """The `host_controls` block -> None (off) or a complete, normalised dict.

    `false`, an absent key, or `{enabled: false}` turn every control off;
    `true` or a mapping turn them on, each unnamed key taking its default.
    Unknown keys are refused rather than ignored: a misspelt control that
    silently stays at its default would measure something else. The CPU lists
    are checked here for syntax and overlap; against this host's topology only
    when a run is planned (`host.validate_cpusets`).
    """
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise SpecError(f"`{where}` must be a mapping, true or false")
    value = dict(value)
    enabled = value.pop("enabled", True)
    if not isinstance(enabled, bool):
        raise SpecError(f"`{where}.enabled` must be true or false")
    unknown = sorted(set(value) - set(DEFAULT_HOST_CONTROLS))
    if unknown:
        raise SpecError(
            f"`{where}` has unknown key(s): {', '.join(unknown)} "
            f"(known: enabled, {', '.join(DEFAULT_HOST_CONTROLS)})"
        )
    if not enabled:
        return None
    controls = dict(DEFAULT_HOST_CONTROLS)
    controls.update(value)
    sets = {}
    for key in ("method_cpus", "harness_cpus"):
        try:
            sets[key] = host.parse_cpulist(controls[key])
        except host.CpuListError as exc:
            raise SpecError(f"`{where}.{key}`: {exc}") from None
        controls[key] = host.format_cpulist(sets[key])
    overlap = sets["method_cpus"] & sets["harness_cpus"]
    if overlap:
        raise SpecError(
            f"`{where}`: method_cpus and harness_cpus overlap on "
            f"{host.format_cpulist(overlap)}"
        )
    for key in ("require_cpufreq", "warm_prepared"):
        if not isinstance(controls[key], bool):
            raise SpecError(f"`{where}.{key}` must be true or false")
    try:
        controls["settle_seconds"] = float(controls["settle_seconds"])
    except (TypeError, ValueError):
        raise SpecError(f"`{where}.settle_seconds` must be a number") from None
    if controls["settle_seconds"] < 0:
        raise SpecError(f"`{where}.settle_seconds` must not be negative")
    return controls


def _as_list(value, key):
    if not isinstance(value, list) or not value:
        raise SpecError(f"`{key}` must be a non-empty list")
    return value


def load(path, manifest=None):
    """Parse and validate an experiment specification.

    `manifest` is the parsed methods.yaml; when given, method and
    configuration names are checked against it and `status: excluded` methods
    are refused (R-EXP-01).
    """
    path = Path(path)
    text = path.read_text()
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise SpecError(f"{path}: the specification must be a YAML mapping")

    version = _require(data, "version", str(path))
    if version != SCHEMA_VERSION:
        raise SpecError(
            f"{path}: schema version {version} is not implemented "
            f"(this harness implements version {SCHEMA_VERSION})"
        )

    paths = dict(_require(data, "paths", str(path)))
    for key in ("dataset_root", "results_root", "work_root", "artifacts_root"):
        _require(paths, key, f"{path}: paths")
    # Container mounts need absolute paths; symlinks are left alone so that a
    # record shows the path the operator configured.
    paths = {k: str(Path(v).expanduser().absolute()) for k, v in paths.items()}

    layout = dict(DEFAULT_LAYOUT)
    layout.update(data.get("dataset_layout") or {})
    container = dict(DEFAULT_CONTAINER_PATHS)
    container.update(data.get("container_paths") or {})
    # Keys of the retired `norm10` configuration and its shared converter
    # (removed 2026-10-18). Refused rather than ignored: a specification that
    # still sets them was written for a harness that no longer exists, and
    # running it silently without them would measure something else.
    retired = sorted(
        k
        for k in (
            "converter_args",
            "initializer_args",
            "padding",
            "scenes_have_equal_image_sizes",
        )
        if k in data
    )
    if retired:
        raise SpecError(
            f"{path}: {', '.join(f'`{k}`' for k in retired)} belonged to the shared "
            "converter and the `norm10` configuration, both removed on 2026-10-18; "
            "drop the key(s). Every method now prepares its input with its own "
            "converter, or with the one methods.yaml `converter_source` names."
        )

    # R-EXP-11: `off` passes the shared --no-debug-output flag to every method
    # whose invocation carries it; `upstream` removes the token, so the method
    # writes the debug artefacts its authors shipped it writing. The pair is a
    # measured result, not only a disclosure (deviation policy rule 1).
    debug_output = data.get("debug_output", "off")
    if isinstance(debug_output, bool):
        # YAML 1.1 resolves a bare `off` to False, so an unquoted `debug_output:
        # off` never reaches this function as the string the operator wrote.
        raise SpecError(
            f"{path}: `debug_output` was parsed as the YAML boolean "
            f"{debug_output}; write it quoted, as `debug_output: \"off\"`"
        )
    debug_output = str(debug_output)
    if debug_output not in ("off", "upstream"):
        raise SpecError(
            f"{path}: `debug_output` must be `off` (R-EXP-11 in force) or "
            "`upstream` (the released behaviour)"
        )

    campaign = str(_require(data, "campaign", str(path)))
    if "/" in campaign or campaign.startswith("."):
        raise SpecError(f"{path}: `campaign` must be a plain directory name")

    spec = Spec(
        path=path,
        text=text,
        data=data,
        campaign=campaign,
        image=str(data.get("image") or DEFAULT_IMAGE),
        methods=_as_list(_require(data, "methods", str(path)), "methods"),
        scenes=_as_list(_require(data, "scenes", str(path)), "scenes"),
        widths=[parse_width(w) for w in _as_list(_require(data, "widths", str(path)), "widths")],
        configurations=_as_list(
            _require(data, "configurations", str(path)), "configurations"
        ),
        repeats=int(_require(data, "repeats", str(path))),
        first_repeat=int(data.get("first_repeat", 1)),
        timeout_s=int(data.get("timeout_seconds") or DEFAULT_TIMEOUT_S),
        exclusions=list(data.get("exclude") or []),
        # A campaign with no declared seed still has to be reproducible, so the
        # order is drawn from the campaign name rather than from the clock.
        order_seed=int(
            data.get("order_seed")
            if data.get("order_seed") is not None
            else int(hashlib.blake2b(campaign.encode(), digest_size=4).hexdigest(), 16)
        ),
        shard_index=int((data.get("shard") or {}).get("index", 0)),
        shard_count=int((data.get("shard") or {}).get("count", 1)),
        gpu_index=int(data.get("gpu_index", 0)),
        paths=paths,
        layout=layout,
        container=container,
        method_env=dict(data.get("method_env") or {}),
        method_env_by_method={
            str(name): dict(env or {})
            for name, env in (data.get("method_env_by_method") or {}).items()
        },
        phase_timer=bool(data.get("phase_timer", True)),
        debug_output=debug_output,
        tolerances=[float(t) for t in (data.get("tolerances") or DEFAULT_TOLERANCES)],
        primary_tolerance=float(
            data.get("primary_tolerance", DEFAULT_PRIMARY_TOLERANCE)
        ),
        declared_fingerprint=dict(data.get("fingerprint") or {}),
        evaluator_sha=data.get("evaluator_sha"),
        keep_intermediates=bool(data.get("keep_intermediates", False)),
        host_controls=parse_host_controls(data.get("host_controls")),
        require_quiet_gpu=data.get("require_quiet_gpu", False),
        extra={
            k: v
            for k, v in data.items()
            if k
            not in {
                "version",
                "campaign",
                "image",
                "methods",
                "scenes",
                "widths",
                "configurations",
                "repeats",
                "first_repeat",
                "timeout_seconds",
                "exclude",
                "order_seed",
                "shard",
                "gpu_index",
                "paths",
                "dataset_layout",
                "container_paths",
                "method_env",
                "method_env_by_method",
                "phase_timer",
                "debug_output",
                "tolerances",
                "primary_tolerance",
                "fingerprint",
                "evaluator_sha",
                "keep_intermediates",
                "host_controls",
                "require_quiet_gpu",
            }
        },
    )

    if not isinstance(spec.require_quiet_gpu, bool):
        raise SpecError(f"{path}: `require_quiet_gpu` must be true or false")
    if spec.repeats < 1:
        raise SpecError(f"{path}: `repeats` must be at least 1 (R-STA-03)")
    if spec.first_repeat < 1:
        raise SpecError(f"{path}: `first_repeat` must be at least 1")
    if spec.shard_count < 1 or not (0 <= spec.shard_index < spec.shard_count):
        raise SpecError(f"{path}: `shard` must satisfy 0 <= index < count")
    stray = sorted(set(spec.method_env_by_method) - set(spec.methods))
    if stray:
        raise SpecError(
            f"{path}: `method_env_by_method` names method(s) not in `methods`: "
            f"{', '.join(stray)}"
        )
    if spec.primary_tolerance not in spec.tolerances:
        raise SpecError(
            f"{path}: `primary_tolerance` {spec.primary_tolerance} is not in `tolerances`"
        )

    if manifest is not None:
        validate_against_manifest(spec, manifest)
        spec.manifest = manifest
    return spec


def method_entry(manifest, name):
    for entry in manifest.get("methods") or []:
        if entry.get("name") == name:
            return entry
    return None


def validate_against_manifest(spec, manifest):
    """R-EXP-01: unknown or unmeasurable methods, unknown configurations."""
    known_configs = set(manifest.get("configurations") or {})
    for name in spec.configurations:
        if name not in known_configs:
            raise SpecError(
                f"configuration `{name}` is not defined in methods.yaml "
                f"(known: {', '.join(sorted(known_configs))})"
            )
    for name in spec.methods:
        entry = method_entry(manifest, name)
        if entry is None:
            raise SpecError(f"method `{name}` is not in methods.yaml")
        if not mf.is_measurable(entry):
            status = mf.status(entry)
            reason = " ".join(str(entry.get("reason", "")).split())
            verdict = (
                "is excluded from the campaign by methods.yaml"
                if status == "excluded"
                else f"carries `status: {status}` in methods.yaml"
            )
            raise SpecError(
                f"method `{name}` {verdict} and may not be measured. "
                f"Reason: {reason}"
            )


def _matches(run, rule):
    """An exclusion rule matches a run when every field it names matches."""
    fields = {
        "method": run.method,
        "scene": run.scene,
        "width": run.width,
        "configuration": run.configuration,
        "config": run.configuration,
        "repeat": run.repeat,
    }
    unknown = set(rule) - set(fields)
    if unknown:
        raise SpecError(f"exclusion rule has unknown field(s): {', '.join(sorted(unknown))}")
    return all(
        fields[k] == (parse_width(v) if k == "width" else v) for k, v in rule.items()
    )


def shard_of(key, shard_count):
    """Deterministic shard for a run key (R-RUN-08)."""
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_count


def expand(spec):
    """The run list: Cartesian product minus exclusions, randomised, sharded.

    Order is randomised across repeats (R-STA-01) with the spec's `order_seed`,
    so the same specification always produces the same order and the order is
    recorded in every run record.
    """
    runs = []
    for repeat in range(spec.first_repeat, spec.first_repeat + spec.repeats):
        for method in spec.methods:
            for scene in spec.scenes:
                for width in spec.widths:
                    for configuration in spec.configurations:
                        run = Run(method, scene, width, configuration, repeat)
                        if any(_matches(run, rule) for rule in spec.exclusions):
                            continue
                        runs.append(run)
    random.Random(spec.order_seed).shuffle(runs)
    if spec.shard_count > 1:
        runs = [r for r in runs if shard_of(r.key, spec.shard_count) == spec.shard_index]
    return runs
