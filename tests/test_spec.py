import re

import pytest

from bench import spec as sp


def test_run_key_format(write_spec, spec_dict, manifest):
    spec = sp.load(write_spec(spec_dict), manifest)
    runs = sp.expand(spec)
    pattern = re.compile(r"^[\w.+-]+__[\w-]+__w\d+__[\w-]+__r\d+$")
    for run in runs:
        assert pattern.match(run.key), run.key
    assert "ACMH__courtyard__w1600__author__r1" in {r.key for r in runs}


def test_cartesian_product_and_exclusions(write_spec, spec_dict, manifest):
    spec = sp.load(write_spec(spec_dict), manifest)
    assert len(sp.expand(spec)) == 2 * 1 * 2 * 1 * 2

    spec_dict["exclude"] = [{"method": "ACMH", "width": 3200}]
    spec = sp.load(write_spec(spec_dict, "excl.yaml"), manifest)
    runs = sp.expand(spec)
    assert len(runs) == 6
    assert not any(r.method == "ACMH" and r.width == 3200 for r in runs)


def test_unknown_exclusion_field_is_refused(write_spec, spec_dict, manifest):
    spec_dict["exclude"] = [{"methods": "ACMH"}]
    spec = sp.load(write_spec(spec_dict), manifest)
    with pytest.raises(sp.SpecError, match="unknown field"):
        sp.expand(spec)


def test_order_is_randomised_but_reproducible(write_spec, spec_dict, manifest):
    spec_dict["repeats"] = 3
    spec = sp.load(write_spec(spec_dict), manifest)
    first = [r.key for r in sp.expand(spec)]
    second = [r.key for r in sp.expand(spec)]
    assert first == second

    ordered = sorted(first)
    assert first != ordered, "the run list must not be in Cartesian order (R-STA-01)"

    spec_dict["order_seed"] = 8
    other = [r.key for r in sp.expand(sp.load(write_spec(spec_dict, "b.yaml"), manifest))]
    assert sorted(other) == ordered
    assert other != first


def test_shards_are_disjoint_and_complete(write_spec, spec_dict, manifest):
    spec_dict["repeats"] = 3
    keys = {r.key for r in sp.expand(sp.load(write_spec(spec_dict), manifest))}
    collected = []
    for index in range(3):
        spec_dict["shard"] = {"index": index, "count": 3}
        shard = sp.load(write_spec(spec_dict, f"s{index}.yaml"), manifest)
        collected.append({r.key for r in sp.expand(shard)})
    assert set().union(*collected) == keys
    assert sum(len(s) for s in collected) == len(keys)


def test_excluded_method_is_refused(write_spec, spec_dict, manifest):
    spec_dict["methods"] = ["ACMH", "DVP-MVS"]
    with pytest.raises(sp.SpecError, match="excluded from the campaign"):
        sp.load(write_spec(spec_dict), manifest)


def test_pending_method_is_refused(write_spec, spec_dict, manifest):
    """A fork in the manifest but not yet audited, built or instrumented."""
    spec_dict["methods"] = ["ACMH", "APDe-MVS"]
    with pytest.raises(sp.SpecError, match="status: pending"):
        sp.load(write_spec(spec_dict), manifest)


def test_unknown_method_and_configuration_are_refused(write_spec, spec_dict, manifest):
    spec_dict["methods"] = ["NOT-A-METHOD"]
    with pytest.raises(sp.SpecError, match="not in methods.yaml"):
        sp.load(write_spec(spec_dict), manifest)

    spec_dict["methods"] = ["ACMH"]
    spec_dict["configurations"] = ["nope"]
    with pytest.raises(sp.SpecError, match="not defined in methods.yaml"):
        sp.load(write_spec(spec_dict, "cfg.yaml"), manifest)


def test_schema_version_is_enforced(write_spec, spec_dict, manifest):
    spec_dict["version"] = 99
    with pytest.raises(sp.SpecError, match="not implemented"):
        sp.load(write_spec(spec_dict), manifest)


@pytest.mark.parametrize(
    "key, value",
    [
        ("padding", "none"),
        ("converter_args", {"author": []}),
        ("initializer_args", {"author": []}),
        ("scenes_have_equal_image_sizes", True),
    ],
)
def test_keys_of_the_retired_shared_converter_are_refused(
    write_spec, spec_dict, manifest, key, value
):
    """A spec written for `norm10` and the shared converter must not run
    silently without them: it would measure something other than it says."""
    spec_dict[key] = value
    with pytest.raises(sp.SpecError, match="removed on 2026-10-18"):
        sp.load(write_spec(spec_dict), manifest)


def test_norm10_is_no_longer_a_configuration(write_spec, spec_dict, manifest):
    spec_dict["configurations"] = ["author", "norm10"]
    with pytest.raises(sp.SpecError, match="norm10"):
        sp.load(write_spec(spec_dict), manifest)


def test_spec_hash_and_timeout_default(write_spec, spec_dict, manifest):
    del spec_dict["timeout_seconds"]
    path = write_spec(spec_dict)
    spec = sp.load(path, manifest)
    assert spec.timeout_s == sp.DEFAULT_TIMEOUT_S
    assert spec.sha256 == sp.load(path, manifest).sha256
    assert len(spec.sha256) == 64


def test_debug_output_defaults_to_off_and_refuses_anything_else(
    write_spec, spec_dict, manifest
):
    assert sp.load(write_spec(spec_dict), manifest).debug_output == "off"

    spec_dict["debug_output"] = "upstream"
    assert sp.load(write_spec(spec_dict, "up.yaml"), manifest).debug_output == "upstream"

    spec_dict["debug_output"] = "on"
    with pytest.raises(sp.SpecError, match="debug_output"):
        sp.load(write_spec(spec_dict, "bad.yaml"), manifest)


def test_debug_output_is_a_known_key_not_spec_extra(write_spec, spec_dict, manifest):
    spec_dict["debug_output"] = "upstream"
    spec = sp.load(write_spec(spec_dict), manifest)
    assert "debug_output" not in spec.extra


def test_unquoted_yaml_off_is_refused_with_the_fix(tmp_path, spec_dict, manifest):
    # YAML 1.1 resolves a bare `off` to False; the operator must not silently
    # get the `upstream` arm's opposite of what they wrote.
    path = tmp_path / "yaml11.yaml"
    import yaml as _yaml

    path.write_text(_yaml.safe_dump(spec_dict, sort_keys=False) + "\ndebug_output: off\n")
    with pytest.raises(sp.SpecError, match='write it quoted'):
        sp.load(path, manifest)
