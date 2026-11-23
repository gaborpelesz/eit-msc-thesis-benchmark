"""The `own` method's manifest entry -- the facts a reader must not have to
infer.

Provenance is load-bearing here in both directions: this method is the author's
and CUMVS is not, and neither may be described as the other. The rest of this
file pins the two ways its entry differs in kind from every other one.
"""

from bench import runner as rn
from bench import spec as sp
from deviations import manifest as mf

NAME = "quorum-mvs"


def _entry(manifest):
    entry = sp.method_entry(manifest, NAME)
    assert entry is not None, f"{NAME} is not in methods.yaml"
    return entry


# Two own methods since M8: Quorum MVS (private, unreported reference) and
# production-apd-mvs (D37). Every own method declares no upstream.
OWN_METHODS = [NAME, "production-apd-mvs"]


def test_the_own_methods_are_exactly_these_and_declare_no_upstream(manifest):
    own = [e for e in manifest["methods"] if mf.is_own(e)]
    assert sorted(e["name"] for e in own) == sorted(OWN_METHODS)
    for entry in own:
        assert entry["upstream"] is None and entry["upstream_base"] is None


def test_cumvs_is_not_attributed_to_the_author(manifest):
    assert sp.method_entry(manifest, "CUMVS")["provenance"] == "third-party-optimization"


def test_it_ships_no_converter_and_borrows_acmms(manifest):
    entry = _entry(manifest)
    assert entry["converter"] is None
    assert mf.converter_source(entry) == "ACMM"
    assert mf.converter_lender(manifest, entry)["name"] == "ACMM"
    # The borrowing is what has to be disclosed, not the null field.
    assert any(
        "ACMM" in str(d["description"]) and "converter" in str(d["description"]).lower()
        for d in entry["harness_deviations"]
    )


def test_its_preprocessing_is_acmms_shipped_converter(write_spec, spec_dict, manifest):
    spec_dict.update(methods=[NAME, "ACMM"], configurations=["author"])
    spec = sp.load(write_spec(spec_dict), manifest)
    runs = sp.expand(spec)
    quorum = next(r for r in runs if r.method == NAME)
    acmm = next(r for r in runs if r.method == "ACMM")
    argv = rn.preprocess_argv(spec, _entry(manifest), quorum)
    assert argv[1] == "/sota/ACMM/colmap2mvsnet_acm.py"
    # The same script with the same arguments: same pair.txt, same images.
    assert argv == rn.preprocess_argv(spec, sp.method_entry(manifest, "ACMM"), acmm)


def test_the_invocation_carries_a_per_repeat_seed_and_no_debug_flag(
    write_spec, spec_dict, manifest
):
    spec_dict.update(methods=[NAME], repeats=3)
    spec = sp.load(write_spec(spec_dict), manifest)
    entry = _entry(manifest)
    assert rn.DEBUG_OUTPUT_FLAG not in entry["invocation"], "its parser rejects unknown flags"
    seeds = set()
    for run in sp.expand(spec):
        argv = rn.resolve_invocation(spec, entry, run)
        seeds.add(argv[argv.index("--seed") + 1])
        assert argv[-1].endswith(f"/{entry['output_ply']}")
    assert seeds == {"1", "2", "3"}


def test_the_view_budget_is_the_twenty_every_number_was_measured_at(manifest):
    invocation = _entry(manifest)["invocation"]
    assert invocation[invocation.index("--num-source-views") + 1] == "20"
