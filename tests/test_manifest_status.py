"""`status:` in methods.yaml -- what may and may not be measured.

`active` is the default and the only measurable status. The other two say why a
fork is in the manifest without being measurable, and the verifier demands
different things of them: an `excluded` fork must stay pristine, a `pending`
one is expected to grow its audit commits.
"""

import pytest
from deviations import manifest as mf


def test_absent_status_means_active():
    assert mf.status({}) == "active"
    assert mf.is_measurable({})


@pytest.mark.parametrize("status", ["pending", "excluded"])
def test_only_active_is_measurable(status):
    assert not mf.is_measurable({"status": status})


def test_every_manifest_status_is_in_the_vocabulary(manifest):
    for entry in manifest["methods"]:
        assert mf.status(entry) in mf.STATUSES, entry["name"]


def test_a_method_that_is_not_measurable_says_why(manifest):
    from conftest import PENDING, with_status

    data = with_status(manifest, PENDING, "pending")
    unmeasurable = [e for e in data["methods"] if not mf.is_measurable(e)]
    assert unmeasurable
    for entry in unmeasurable:
        assert str(entry.get("reason", "")).strip(), entry["name"]


def test_the_excluded_method_is_the_one_the_decision_log_names(manifest):
    excluded = sorted(e["name"] for e in manifest["methods"] if mf.status(e) == "excluded")
    # DVP-MVS (D19-b) and TSAR-MVS (D30) were excluded until their removal
    # on 2026-11-30.
    assert excluded == [], "a new exclusion needs a decision-log entry"
