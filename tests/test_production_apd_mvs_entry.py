"""The own method production-apd-mvs (D37): its manifest entry and its M8 specs.

Pins what a reader must not have to infer: it is the author's own method and
neither CUMVS nor APD-MVS; it prepares its input with its own copy of CUMVS's
initializer; the run's width selects the binary's own rescale cap (3200 at
width 3200, 8192 at width native) while its campaigns mount the ORIGINAL images
at both widths, never the prepared `{scene}_3200` copies; the harness supplies
no seed; and the five m8-author blocks are the final campaign's platform.
"""

from pathlib import Path

import pytest
import yaml

from bench import image_manifest as imf
from bench import runner as rn
from bench import spec as sp
from deviations import manifest as mf

NAME = "production-apd-mvs"
EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
BLOCKS = range(1, 6)
SCENES = [
    "courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office",
    "pipes", "playground", "relief", "relief_2", "terrace", "terrains",
]
CAP = {3200: "3200", sp.NATIVE_WIDTH: "8192"}
# What may differ between two blocks, and between block k and final-author-rk.
PER_BLOCK = {"campaign", "first_repeat", "order_seed"}
PLATFORM = (
    "gpu_index", "phase_timer", "debug_output", "method_env", "host_controls",
    "require_quiet_gpu", "timeout_seconds", "primary_tolerance", "tolerances",
    "evaluator_sha", "fingerprint", "paths",
)


def _entry(manifest):
    entry = sp.method_entry(manifest, NAME)
    assert entry is not None, f"{NAME} is not in methods.yaml"
    return entry


def _yaml(name):
    return yaml.safe_load((EXPERIMENTS / name).read_text())


def test_it_is_own_and_neither_cumvs_nor_apd_mvs(manifest):
    entry = _entry(manifest)
    assert mf.is_own(entry)
    assert entry["upstream"] is None and entry["upstream_base"] is None
    assert sp.method_entry(manifest, "CUMVS")["provenance"] == "third-party-optimization"
    assert sp.method_entry(manifest, "APD-MVS")["provenance"] == "published-reference"
    note = " ".join(str(entry["provenance_note"]).split())
    assert "credited to CUMVS" in note
    assert "neither CUMVS nor APD-MVS" in note


def test_it_prepares_with_its_own_initializer(write_spec, spec_dict, manifest):
    spec_dict.update(methods=[NAME], widths=[3200], repeats=1)
    spec = sp.load(write_spec(spec_dict), manifest)
    run = sp.expand(spec)[0]
    argv = rn.preprocess_argv(spec, _entry(manifest), run)
    assert argv[0] == f"/sota/{NAME}/build/samples/app_initialize_ETH3D"
    assert imf.initializer_source(_entry(manifest)) == (
        f"benchmark/methods/{NAME}/samples/app_initialize_ETH3D.cpp"
    )


def test_the_width_selects_the_cap_and_no_seed_is_passed(write_spec, spec_dict, manifest):
    spec_dict.update(methods=[NAME], widths=[3200, "native"], repeats=2)
    spec = sp.load(write_spec(spec_dict), manifest)
    entry = _entry(manifest)
    assert rn.DEBUG_OUTPUT_FLAG not in entry["invocation"], "its parser rejects unknown flags"
    for run in sp.expand(spec):
        argv = rn.resolve_invocation(spec, entry, run)
        assert f"--max-image-size={CAP[run.width]}" in argv
        assert argv[-1] == "--apd"
        assert not any("seed" in a.lower() for a in argv)
    assert "APD_SEED" not in rn.method_env(spec, NAME)


def test_a_width_without_a_cap_is_refused(write_spec, spec_dict, manifest):
    spec_dict.update(methods=[NAME], widths=[1600], repeats=1)
    spec = sp.load(write_spec(spec_dict), manifest)
    with pytest.raises(rn.RunnerError):
        rn.resolve_invocation(spec, _entry(manifest), sp.expand(spec)[0])


def _check_runs(spec, manifest):
    """Every run reads the original scene and gets its width's cap."""
    entry = _entry(manifest)
    root = Path(spec.paths["dataset_root"])
    for run in sp.expand(spec):
        original = root / run.scene
        mounts = rn.scene_mounts(spec, run)
        sources = [Path(m.split(":")[0]) for m in mounts if m != "-v"]
        assert sources and all(s.is_relative_to(original) for s in sources), run.key
        assert not any("_3200" in str(s) for s in sources), run.key
        assert spec.ground_truth_mlp(run.scene, run.width).is_relative_to(original)
        argv = rn.resolve_invocation(spec, entry, run)
        assert f"--max-image-size={CAP[run.width]}" in argv, run.key
        assert not rn.method_env(spec, NAME).get("APD_SEED")


@pytest.mark.parametrize("k", BLOCKS)
def test_each_m8_block_is_26_runs_on_the_originals(k, manifest):
    spec = sp.load(EXPERIMENTS / f"m8-author-r{k}.yaml", manifest)
    assert spec.methods == [NAME]
    assert spec.scenes == SCENES
    assert spec.widths == [3200, sp.NATIVE_WIDTH]
    assert spec.first_repeat == k and spec.repeats == 1
    runs = sp.expand(spec)
    assert len(runs) == 26 == len({r.key for r in runs})
    assert {r.repeat for r in runs} == {k}
    _check_runs(spec, manifest)


@pytest.mark.parametrize("k", BLOCKS)
def test_each_m8_block_has_the_final_campaign_platform(k):
    ours, final = _yaml(f"m8-author-r{k}.yaml"), _yaml(f"final-author-r{k}.yaml")
    for key in PLATFORM:
        assert ours.get(key) == final.get(key), key
    assert ours["first_repeat"] == final["first_repeat"] == k
    assert ours["campaign"] == f"m8-author-r{k}"
    assert not ours.get("method_env_by_method")


def test_the_m8_blocks_differ_only_in_block_number_and_seed():
    first = _yaml("m8-author-r1.yaml")
    seeds = set()
    for k in BLOCKS:
        block = _yaml(f"m8-author-r{k}.yaml")
        seeds.add(block["order_seed"])
        for key in set(first) | set(block):
            if key not in PER_BLOCK:
                assert block.get(key) == first.get(key), (k, key)
    assert len(seeds) == len(BLOCKS)


def test_the_shakedown_runs_four_keys_on_the_m8_platform(manifest):
    spec = sp.load(EXPERIMENTS / "m8-shakedown.yaml", manifest)
    keys = sorted(r.key for r in sp.expand(spec))
    assert keys == sorted(
        f"{NAME}__{scene}__w{width}__author__r1"
        for scene, width in [
            ("pipes", "3200"), ("playground", "3200"), ("pipes", "native"), ("facade", "native"),
        ]
    )
    _check_runs(spec, manifest)
    ours, block = _yaml("m8-shakedown.yaml"), _yaml("m8-author-r4.yaml")
    for key in PLATFORM + ("image", "dataset_layout"):
        assert ours.get(key) == block.get(key), key
