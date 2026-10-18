"""Which canonical phases each method's own timer emits, across campaigns.

The table is structural: a cell says whether a phase name appears in a
method's trace, not how long it took. It is read from the `phases` list of
each `status=ok` run record, restricted to rows the method emitted
(`source: method`), so harness phases such as `preprocess.convert` are not
counted, and so are runs of any configuration other than `author` (D35
withdrew `norm10`; its records stay in the store, unreported). A phase present
in only some of a method's runs is marked separately:
an absence that depends on the scene or width is not the same as a phase the
implementation does not have.

Typst only: there is no LaTeX artefact for this table.
"""

from deviations import typeset as ts
from deviations import typst

from .load import OK, ReportError

CONFIGURATION = "author"

COMMAND = "python -m report coverage"
STEM = "results-phase-coverage"

HARNESS_PREFIX = "preprocess."

# Column labels. Eleven methods do not fit a text width under their full names;
# the footer spells every abbreviation out, so nothing depends on this map
# being read.
SHORT = {
    "HPM-MVS": "HPM",
    "HPM-MVS_plusplus": "HPM++",
    "MP-MVS": "MP",
    "APD-MVS": "APD",
    "APDe-MVS": "APDe",
    "DPE-MVS": "DPE",
    "TSAR-MVS": "TSAR",
    "DVP-MVS": "DVP",
    "quorum-mvs": "Quorum",
}

ALL = "✓"
SOME = "(✓)"

CAPTION = [
    ts.text(
        "Phases emitted by each method's own phase timer in the campaign traces. "
    ),
    ts.text(ALL),
    ts.text(" every run of the method; "),
    ts.text(SOME),
    ts.text(" some runs only; "),
    ts.DASH,
    ts.text(" none. A shared name does not imply the same work in every method."),
]


def coverage(campaigns):
    """Per method: the ok runs read, and how many of them emitted each phase.

    Raises ReportError when no campaign has an ok run at all.
    """
    runs = {}
    counts = {}
    sources = {}
    for campaign in campaigns:
        for record in campaign.records:
            if record.get("status") != OK or record.get("configuration") != CONFIGURATION:
                continue
            method = record["method"]
            names = {
                row["name"]
                for row in record.get("phases") or []
                if row.get("source", "method") == "method"
                and not row["name"].startswith(HARNESS_PREFIX)
            }
            runs[method] = runs.get(method, 0) + 1
            per = counts.setdefault(method, {})
            for name in names:
                per[name] = per.get(name, 0) + 1
            sources.setdefault(method, set()).add(campaign.name)
    if not runs:
        raise ReportError(
            f"no status=ok `{CONFIGURATION}` run in any of the campaigns"
        )
    return runs, counts, sources


def phase_order(manifest, counts):
    """`run`, then the manifest's canonical phases, then anything else seen.

    A name outside the canonical vocabulary is kept, last, rather than dropped:
    it is either a timer the manifest has not caught up with or a typo in a
    fork, and either should be visible.
    """
    canonical = ["run"] + [
        name
        for name in manifest.get("canonical_phases") or []
        if not name.startswith(HARNESS_PREFIX)
    ]
    seen = set().union(*counts.values()) if counts else set()
    extra = sorted(seen - set(canonical))
    return canonical, extra


def method_order(manifest, runs):
    names = [m["name"] for m in manifest["methods"] if m["name"] in runs]
    return names + sorted(set(runs) - set(names))


def provenance(manifest, method):
    for entry in manifest["methods"]:
        if entry["name"] == method:
            return entry.get("provenance")
    raise ReportError(f"{method}: not in methods.yaml")


def mark(n, total):
    if n == 0:
        return [ts.DASH]
    return [ts.text(ALL if n == total else SOME)]


def coverage_table(campaigns, manifest, command=COMMAND):
    runs, counts, sources = coverage(campaigns)
    methods = method_order(manifest, runs)
    canonical, extra = phase_order(manifest, counts)

    body = []
    for name in canonical + extra:
        cells = [[ts.mono(name)]]
        cells += [mark(counts[m].get(name, 0), runs[m]) for m in methods]
        body.append(cells)

    abbreviations = "; ".join(f"{SHORT[m]} = {m}" for m in methods if m in SHORT)
    by_source = {}
    for m in methods:
        by_source.setdefault(", ".join(sorted(sources[m])), []).append(
            f"{SHORT.get(m, m)} {runs[m]}"
        )
    provenances = {}
    for m in methods:
        provenances.setdefault(provenance(manifest, m), []).append(SHORT.get(m, m))
    footer = ts.cell(
        (f"{abbreviations}. " if abbreviations else "")
        + "Provenance: "
        + "; ".join(f"{p}: {', '.join(ms)}" for p, ms in provenances.items())
        + ". Runs read (configuration "
        + CONFIGURATION
        + ", status ok): "
        + "; ".join(f"{src}: {', '.join(ms)}" for src, ms in by_source.items())
        + ". ",
        "Read from the ",
        ts.mono("phases"),
        " list of every ",
        ts.mono("status=ok"),
        " run record, rows emitted by the method (",
        ts.mono("source: method"),
        "); the harness's own ",
        ts.mono("preprocess.*"),
        " phases are excluded. A phase absent from a column was not emitted by "
        "that method's instrumented fork at the commit the run records; it may "
        "be absent from the implementation or uninstrumented. Generated by "
        f"{command} from campaigns " + ", ".join(c.name for c in campaigns) + ".",
    )
    if extra:
        footer += ts.cell(
            " Names outside the canonical vocabulary of methods.yaml: "
            + ", ".join(extra)
            + "."
        )
    return ts.Table(
        colspec="@{}l" + "c" * len(methods) + "@{}",
        head=["phase"] + [SHORT.get(m, m) for m in methods],
        rows=body,
        caption=CAPTION,
        label="tab:results-phase-coverage",
        footer=footer,
    )


def artefacts(campaigns, manifest, out_dir, command=COMMAND):
    """[(path, text)] for the `.typ` and its `.table.json`."""
    table = coverage_table(campaigns, manifest, command)
    source = ", ".join(c.name for c in campaigns)
    return typst.artefacts(table, out_dir, STEM, command, source)
