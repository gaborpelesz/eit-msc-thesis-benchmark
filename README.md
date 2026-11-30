# PatchMatch MVS benchmark harness

This is the benchmarking harness of the MSc thesis *High-Performance
Patch-Match Multi-View Stereo: Separating Algorithmic Cost from
Implementation Overhead* (Eötvös Loránd University, Faculty of Informatics,
and Aalto University, School of Electrical Engineering, 2026). It builds ten
published PatchMatch multi-view stereo implementations and the author's own
method in one Docker image and runs them on ETH3D under controlled
conditions. For each run it records the runtime per phase, the GPU memory
and the reconstruction quality, together with every deviation from the
upstream code.

The method implementations are git submodules under `methods/`. Each
published implementation is a fork of its authors' release, and each fork
carries only recorded deviations (see [Deviations](#deviations)).
`methods/cumvs-apd` (`production-apd-mvs` in `methods/methods.yaml`) is the
thesis author's own method. It is APD-MVS's algorithm (Wang et al., CVPR 2023)
re-engineered inside the production frontend of CUMVS (Fixstars), and is
neither of the two.

```bash
git clone --recursive https://github.com/gaborpelesz/eit-msc-thesis-benchmark.git
cd eit-msc-thesis-benchmark
uv sync
uv run pytest                 # no GPU or Docker needed
uv run deviations verify
```

Identifiers such as `D35`, `F-073`, `M-009` or `R-ENV-06` in comments and
commit messages refer to the author's private design notes (the decision
register, findings and the harness specification). They are kept so the
history stays traceable. Each rule they name is stated in full where it is
enforced.

Licensing: the harness is MIT (see `LICENSE`). Each submodule keeps its
upstream license, and no dataset is included. See
[THIRD_PARTY.md](THIRD_PARTY.md).

## Docker

Build docker image
```bash
docker buildx build -t sota-mvs .
```

Run docker container
```bash
docker run --rm --gpus all -it sota-mvs:latest
```

## Evaluation (v0, superseded by `bench`)

The original harness (SQLite, wall time + F1). Kept for reference; campaigns
are run with `bench` below. It no longer runs: `Method.prepare()`, used by
every method but CUMVS, invokes the `colmap2mvsnet_acm_perf` console script,
which was removed with the shared converter on 2026-10-18.

```bash
eval-cli --datasets courtyard --methods ACMH --width 1300 2>&1 | tee evaluation.log
```

## Deviations

`methods/methods.yaml` is the source of truth for the harness: per method its
provenance, upstream URL and fork point, the executable and invocation, the
output PLY, the mapping from the method's own pass names to the canonical
vocabulary, its known limitations, and the deviations that live in the harness
rather than in a fork. `global_deviations:` records what applies to every
method (Docker toolchain, CUDA architecture target, debug-output flag and
phase timer). There is one configuration, `author`: every method prepares its
input with the converter its fork ships, and a method that ships none names the
method whose converter it borrows with `converter_source:`. `DEVIATIONS.md`, `deviations.json` and
`deviations.tex` are generated from it and must never be hand-edited.

`deviations verify` is the gate in front of every benchmark run. **A
measurement may not be produced from code whose deviations are not recorded,
and no number taken while `verify` was failing may be quoted.**

```bash
deviations verify                                  # the whole manifest
deviations verify --manifest path/to/methods.yaml
deviations verify --arch 120 --binaries /sota      # also check the built binaries (host cuobjdump)
deviations verify --arch 120 --image sota-deps     # ... or inside the image's /sota
deviations list                                    # the deviation table, from the forks' git logs
deviations render                                  # DEVIATIONS.md, deviations.json, thesis tables (--thesis-dir)
```

It prints one `OK`/`FAIL` line per check per method and exits non-zero unless
every check passes. What it checks:

- the manifest parses and every required field is present, for the file as a
  whole, for each method, and for each recorded deviation;
- `provenance` is one of `published-reference`, `third-party-optimization`,
  `own`, and every method-native pass name maps to a `canonical_passes` entry;
- `path` is an initialised submodule, `source_subdir/CMakeLists.txt` exists,
  and the shipped converter exists (or, for CUMVS, an `initializer` is
  declared in its place);
- the fork carries a `upstream-base` tag equal to the manifest's
  `upstream_base`; a non-null `fork_sha` equals the fork's HEAD; and the
  gitlink recorded in this repository equals the fork's HEAD;
- every commit in `upstream-base..HEAD` carries `Deviation:`, `Affects:`,
  `Reversible:`, `Rationale:` and `Upstream-ref:` trailers, with `Deviation:`
  one of the seven classes and `Affects:` drawn from
  `none|timing|memory|quality|io`;
- `Deviation: normalization|optimization` declares `Reversible: flag …`;
- a `published-reference` or `third-party-optimization` fork carries no
  `optimization` commit;
- a method with `status: excluded` has zero commits after
  `upstream-base`, i.e. its fork is pristine;
- with `--arch` and `--binaries`, `cuobjdump --list-elf` on each built binary
  reports exactly the configured architecture. Five forks build through
  FindCUDA's `cuda_add_executable`, which ignores `CMAKE_CUDA_ARCHITECTURES`,
  so this check is what keeps the "all methods target the same architecture"
  claim honest.

`--arch` requires either `--binaries` (a host directory holding the built
binaries; needs `cuobjdump` on the host) or `--image` (a Docker image whose
`/sota` holds them; `cuobjdump` runs inside it).

## Benchmark harness (`bench`)

`bench` executes a campaign to the SPEC: an experiment YAML expands into a run
list, each run gets one container, a host-side sampler watches it at 100 ms,
and the result is a directory per run under `results/<campaign>/`:

```
results/<campaign>/
  spec.yaml  fingerprint.json  deviations.json
  <run key>/       run.json telemetry.parquet phases.txt phases.harness.txt
                   stdout.log stderr.log convert.*.log eval.*.log
  <run key>.tmp/   in flight
```

A run key is `<method>__<scene>__w<width>__<config>__r<repeat>`. A run is
finished when `run.json` exists; the directory is renamed into place only then.
**Nothing in the store is ever deleted or overwritten**: an interrupted attempt
becomes `<key>.tmp.<timestamp>.aborted` and a re-run moves the old record to
`<key>.<timestamp>.superseded`. Only bare run-key directories are queried.

```bash
bench plan   experiments/pilot-a.yaml [--pilot results/pilot-a]
bench run    experiments/pilot-a.yaml [--only KEY ...] [--dry-run] [--rerun]
bench fingerprint --image sota-deps:latest
bench image-manifest [--out PATH]                  # build manifest `docker build` copies in
bench status results/pilot-a --spec experiments/pilot-a.yaml
bench query  results/pilot-a [--report wall|memory|quality|status] [--sql SQL]
bench variance results/pilot-a [...]               # dispersion per method, D17 repeat count
bench pair   --a results/arm-a --b results/arm-b   # two arms differing in one harness setting
bench phases results/pilot-a/<run key> [--depth N]
```

`bench run` refuses to start when `deviations verify` fails (R-ENV-01), when the
benchmark GPU has unlocked clocks, persistence mode off or a display attached
(R-ENV-02), or when the campaign's `fingerprint.json` was written on a machine
with a different GPU model, driver, CUDA version or image digest, CPU governor,
EPP or boost state, GPU power limit or memory-clock lock, or CPU sets
(R-ENV-06; the host-side fields are re-checked before every run). A spec with a
`host_controls:` block also pins the method to one CPU set and the harness to
another, refuses a host whose governor and EPP are not `performance` or whose
boost is on (`sudo tools/host_prep.sh cpu`), and syncs and idles before each
measured process (R-ENV-07..R-ENV-09); `require_quiet_gpu: true` refuses a
card on which another process holds a context (R-ENV-10).
The first SIGINT pauses after the run in flight has been recorded; the second
aborts it.

`--dry-run` prints the exact docker commands and executes nothing.

## Layout

- [ETH3D dataset downloader](./eth3d)
- benchmark harness: `src/bench/`, experiment specs in `experiments/`
- evaluation (v0, superseded by `bench`): `src/eval/eval.py`
- deviation manifest and verifier: `methods/methods.yaml`, `src/deviations/`
- tests: `tests/` (`uv run pytest`; no GPU or docker needed)
