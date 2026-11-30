"""Reading and shape-checking `methods/methods.yaml`."""

import os
import re
import subprocess
from pathlib import Path

import yaml

# CLAUDE.md, "Deviation policy" -> Classes.
DEVIATION_CLASSES = (
    "build",
    "compat",
    "interface",
    "instrumentation",
    "bugfix",
    "normalization",
    "optimization",
)

# `optimization` is reserved for the author's own reimplementation; a fork of
# someone else's published code may never carry it.
CLASSES_ALLOWED_IN_FOREIGN_FORK = tuple(c for c in DEVIATION_CLASSES if c != "optimization")

PROVENANCES = ("published-reference", "third-party-optimization", "own")

# `status:` in methods.yaml. Absent means `active`. Only an `active` method may
# appear in an experiment spec: `pending` is a fork that is in the manifest for
# provenance but has not been audited, built or instrumented yet, and
# `excluded` is a release that will never be measured (none of either today;
# APDe-MVS was pending, DVP-MVS and TSAR-MVS excluded, until their removal on
# 2026-11-30). The difference between the two is what the verifier demands of
# the fork — a pending fork is expected to grow audit commits, an excluded one
# must stay pristine.
STATUSES = ("active", "pending", "excluded")
MEASURABLE_STATUSES = ("active",)

AFFECTS_VALUES = ("none", "timing", "memory", "quality", "io")

# `converter_source:` in methods.yaml. Absent (or `fork`) means the method
# prepares its own input: with the converter its fork ships (`converter:`), or,
# for CUMVS, with its compiled initializer. Any other value is the NAME of
# another method in this manifest whose shipped converter is borrowed unchanged:
# the borrowing method ships no converter of its own (`converter: null`), so the
# lender's script prepares its input, run from the lender's directory in the
# image. That is declared here rather than inferred from a null `converter:`,
# which CUMVS also has for an unrelated reason, and `deviations verify` checks
# that the lender exists and ships the file.
CONVERTER_SOURCE_OWN = "fork"

REQUIRED_METHOD_FIELDS = (
    "name",
    "path",
    "upstream",
    "upstream_default_branch",
    "upstream_base",
    "provenance",
    "paper",
    "source_subdir",
    "executable",
    "invocation",
    "converter",
    "output_ply",
    "requires_equal_image_sizes",
    "passes",
    "known_limitations",
    "harness_deviations",
    "fork_sha",
)

REQUIRED_TOP_LEVEL_FIELDS = (
    "canonical_passes",
    "canonical_phases",
    "configurations",
    "global_deviations",
    "methods",
)

REQUIRED_HARNESS_DEVIATION_FIELDS = ("class", "description", "reversible", "affects")

REQUIRED_GLOBAL_DEVIATION_FIELDS = ("class", "description", "affects", "reversible", "status")

SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def default_manifest_path():
    """The manifest sits next to the method submodule directories."""
    return Path(__file__).resolve().parents[2] / "methods" / "methods.yaml"


def repo_root(start=None):
    """Root of the harness repository containing `start` (default: this file)."""
    start = Path(start) if start else Path(__file__).resolve().parent
    return Path(
        run_git(["rev-parse", "--show-toplevel"], cwd=start, check=True).strip()
    )


def generated_dir(root):
    """Default directory for the generated thesis tables.

    Inside the thesis monorepo this repository is the `benchmark/` submodule,
    and the tables belong in the manuscript's `thesis/generated/`. A
    stand-alone checkout writes them to `generated/` here instead
    (git-ignored).
    """
    root = Path(root)
    superproject = run_git(["rev-parse", "--show-superproject-working-tree"], cwd=root).strip()
    if superproject and (Path(superproject) / "thesis").is_dir():
        return Path(superproject) / "thesis" / "generated"
    return root / "generated"


def load(path):
    path = Path(path)
    with open(path) as f:
        return yaml.safe_load(f)


def run_git(args, cwd, check=False):
    """Run git in `cwd`; return stdout, or "" when git fails and check is False."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        if check:
            raise RuntimeError(
                f"git {' '.join(args)} in {cwd} failed: {proc.stderr.strip()}"
            )
        return ""
    return proc.stdout


def status(entry):
    return entry.get("status") or "active"


def is_own(entry):
    """A method the thesis author wrote, living in this repository.

    It has no upstream to deviate from, so the whole fork-point machinery --
    the `upstream-base` tag, the trailer-carrying commit range, the
    superproject gitlink -- does not apply to it. What takes their place is
    the superproject's own HEAD, recorded in every run record like a fork SHA.
    """
    return entry.get("provenance") == "own"


def is_measurable(entry):
    """May a run be produced from this method at all?"""
    return status(entry) in MEASURABLE_STATUSES


def converter_source(entry):
    """`fork` when the method prepares its own input, else the lender's name."""
    return entry.get("converter_source") or CONVERTER_SOURCE_OWN


def borrows_converter(entry):
    """Does this method run another method's shipped converter?"""
    return converter_source(entry) != CONVERTER_SOURCE_OWN


def converter_lender(manifest, entry):
    """The manifest entry whose shipped converter prepares `entry`'s input.

    None when the method prepares its own input. Raises KeyError when
    `converter_source` names a method that is not in the manifest -- a state
    `deviations verify` refuses, so a caller past the gate never sees it.
    """
    if not borrows_converter(entry):
        return None
    name = converter_source(entry)
    for candidate in (manifest or {}).get("methods") or []:
        if candidate.get("name") == name:
            return candidate
    raise KeyError(
        f"{entry.get('name')}: `converter_source: {name}` names no method in methods.yaml"
    )


def is_initialised_submodule(fork_dir):
    """A submodule is initialised once its .git file/dir exists."""
    return os.path.exists(os.path.join(fork_dir, ".git"))


def head_sha(fork_dir):
    return run_git(["rev-parse", "HEAD"], cwd=fork_dir).strip()


def tag_sha(fork_dir, tag):
    """Peel `tag` to a commit; "" when the tag does not exist."""
    return run_git(["rev-parse", f"{tag}^{{commit}}"], cwd=fork_dir).strip()


def gitlink_sha(root, path):
    """The SHA the superproject records for the submodule at `path`."""
    out = run_git(["ls-tree", "HEAD", path], cwd=root).strip()
    parts = out.split()
    if len(parts) >= 3 and parts[1] == "commit":
        return parts[2]
    return ""


def commits_since(fork_dir, base):
    """Commits in `base..HEAD`, oldest first, as dicts.

    Returns None when the range cannot be resolved (missing tag or base).
    """
    sep = "\x1e"
    out = run_git(
        ["log", "--reverse", f"--format=%H%x1f%s%x1f%B{sep}", f"{base}..HEAD"],
        cwd=fork_dir,
    )
    if out == "":
        # Empty output is ambiguous: no commits, or a failed range. Resolve the
        # base explicitly to tell the two apart.
        if not run_git(["rev-parse", "--verify", f"{base}^{{commit}}"], cwd=fork_dir).strip():
            return None
        return []
    commits = []
    for record in out.split(sep):
        record = record.strip("\n")
        if not record:
            continue
        sha, subject, body = record.split("\x1f", 2)
        commits.append({"sha": sha, "subject": subject, "message": body})
    return commits


def parse_trailers(message):
    """Extract the deviation trailers from a commit message.

    Trailers are `Key: value` lines with optional indented continuation lines.
    They are not required to be the last block of the message -- the forks put
    `Co-Authored-By:` after them -- so the whole message is scanned and only the
    keys the policy defines are collected.
    """
    keys = ("Deviation", "Affects", "Reversible", "Rationale", "Upstream-ref")
    trailers = {}
    current = None
    for line in message.splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z-]*):\s?(.*)$", line)
        if match and match.group(1) in keys:
            current = match.group(1)
            trailers[current] = match.group(2).strip()
        elif current and line.startswith((" ", "\t")) and line.strip():
            trailers[current] = (trailers[current] + " " + line.strip()).strip()
        elif not line.strip():
            current = None
        else:
            current = None
    return trailers
