"""`converter_source: <method>` in `verify_files` -- a borrowed converter.

A method that ships no converter may run another method's shipped one. The
verifier admits that only while the lender exists, prepares its own input with
a file that is really there, and the borrowing entry discloses it.
"""

import copy

import pytest

from deviations import manifest as mf
from deviations import verify as vf

ROOT = mf.repo_root(mf.default_manifest_path().parent)


def _failures(manifest, entry, capsys):
    report = vf.Report()
    vf.verify_files(entry, ROOT, report, manifest)
    return report.failures, capsys.readouterr().out


def _quorum(manifest):
    return copy.deepcopy(next(e for e in manifest["methods"] if e["name"] == "quorum-mvs"))


def test_the_manifest_as_checked_in_passes(manifest, capsys):
    failures, out = _failures(manifest, _quorum(manifest), capsys)
    assert failures == 0, out
    assert "borrowed converter: ACMM/colmap2mvsnet_acm.py" in out


@pytest.mark.parametrize(
    "change, message",
    [
        ({"converter_source": "NoSuchMethod"}, "names no method"),
        ({"converter_source": "CUMVS"}, "ships no converter of its own"),
        ({"converter": "colmap2mvsnet_acm.py"}, "requires `converter: null`"),
        ({"harness_deviations": []}, "no harness deviation names `ACMM`"),
    ],
)
def test_each_condition_is_enforced(manifest, capsys, change, message):
    entry = dict(_quorum(manifest), **change)
    failures, out = _failures(manifest, entry, capsys)
    assert failures >= 1
    assert message in out


def test_a_lender_whose_file_is_missing_fails(manifest, capsys):
    data = copy.deepcopy(manifest)
    acmm = next(e for e in data["methods"] if e["name"] == "ACMM")
    acmm["converter"] = "no_such_converter.py"
    failures, out = _failures(data, _quorum(data), capsys)
    assert failures == 1
    assert "no_such_converter.py does not exist" in out
