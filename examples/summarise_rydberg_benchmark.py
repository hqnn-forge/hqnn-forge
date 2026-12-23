"""
examples/summarise_rydberg_benchmark.py
=======================================
The tables of ``docs/results/rydberg-features-benchmark.md``, computed from
the JSON lines of ``examples/benchmark_rydberg_features.py``.

Every number in that note is printed by this script from the committed
results file; nothing is typed in by hand.  For each dataset, and within
it each label (*Groups* below), it prints, as Markdown:

* **Scores**: test MCC and PR-AUC per arm, head and grid point over the outer
  folds, as mean, sample standard deviation and a two-sided 95 % Student-t
  interval over the folds, ``mean ± t(0.975, n − 1) · sd / √n``.  Beside them
  the feature dimension, the trainable parameters and the mean seconds of
  feature simulation and of the final fit over the lines that computed them.
  ``feature s`` is the fold's own feature matrix.  When a line of the group
  records the seconds of its tuning folds' matrices too (#785), ``total
  feature s`` beside it is the mean over the same lines of the fold's and
  the tuning folds' seconds together (:func:`total_feature_seconds`), not a
  sum over the file, and is ``–`` in a row with a line that does not; a
  file without such a line, as every committed one, prints the table it
  printed before.
  Under the table, one line (:func:`degeneracy_line`, #747) says in how many
  folds the PCA fit, and in how many a tuning fold's fit, was degenerate
  (the runner's ``pca`` and ``tuning["pca"]``, #525): in such a fold the
  assignment of components to atoms, and with it ``A − B``, is arbitrary.
  Lines written before #525 do not record it, and the line says ``not
  recorded``.
* **A against B** paired by fold, per head and grid point, and **every arm
  against each classical baseline** (arm C with the linear and with the MLP
  head), paired by fold, as ``V/Ω`` × ``γ/Ω`` grids of the mean MCC
  difference and its Holm-adjusted p-value
  (:func:`hqnn_forge.evaluation.holm_correction` over the exact two-sided
  Wilcoxon signed-rank p-values of
  :func:`hqnn_forge.evaluation.wilcoxon_signed_rank`).  ``--long`` adds one
  row per comparison with the pairs left after ties, the exact p-value, its
  floor and the rank-biserial effect.  **All comparisons of one group (one
  dataset, one label) form one Holm family**; an undefined test (every pair
  tied) counts as ``p = 1`` in it, as ``docs/methodology.md`` prescribes.
  A group without arm C (no ``C/linear`` and no ``C/mlp`` row, as a run of
  the runner's ``--arms A B``) has no comparison with a baseline, and its
  family is A − B only: the section of the baselines is then one line that
  says so.  With one baseline, only its grids and its column of the other
  arms are printed, and no grid or table of them without rows (#830).
  Likewise a group without arm B (no B row, as a run of the runner's
  ``--arms A C``) has no A − B comparison, and its family no A − B slot: the
  section *A against B* is then one line that says so.  No A − B grid or
  table without rows is printed, nor, with ``--long``, *Every comparison*
  without a table (#843).
  The ``results − OTHER`` comparisons of ``--against`` (*Two runs on the
  same folds* below) are a family of their own, never pooled with this one.  They
  are not printed with this summary: ``--against`` prints them in its place.
* **Trained pulses** (#891), for a group with lines of the runner's
  ``A-hybrid``: ``A-hybrid − A``, against arm A's ``linear`` head at the
  same geometry and grid point (what training the pulse adds over the fixed
  π pulse, the comparison of two linear heads on ``N`` readouts of the same
  starting map), and ``A-hybrid − B-hybrid``, against the one ``B-hybrid``
  row of its ``γ/Ω`` (what the interactions add once the pulse is trained),
  each as a ``V/Ω`` × ``γ/Ω`` grid per geometry, paired by fold with the
  statistics above and in the same Holm family (:data:`TRAINED`); both
  trained arms are also compared with the baselines, under *The other
  arms*.  ``B-hybrid`` is keyed by ``γ/Ω`` alone, as B is, its lines reused
  across ``V/Ω`` and geometries counted once.  A group without ``A-hybrid``
  lines, every file the runner wrote before #891 and every committed one,
  prints what it printed before, and has the family it had.
* **Mechanism**: the separation measures of arms A and B on the real rows
  of the training part (as the runner records them under ``"train"``),
  averaged over folds per grid point, and for each measure
  the Spearman rank correlation across the grid points between its A − B
  difference and the A − B difference of mean MCC, with the number of grid
  points and a two-sided permutation p-value (``--permutations`` draws,
  seeded).  A group without arm B (no B row, as a run of the runner's
  ``--arms A C``) has no A − B difference to correlate: its table holds arm
  A's measures alone, with no ``… B`` column, and one line that says so
  takes the place of the table of correlations (#854).  In a group with B
  lines, a head of arm A with no B line of its own at any of its grid
  points (lines put together by hand: the runner writes B for every head
  and ``γ/Ω`` of A) gets one line in place of its correlation rows, and
  B's measures at a grid point are read from any head of B that has it,
  as they do not depend on the head (#861); likewise arm A's, from any
  head of A that has the grid point (#863).

**Geometries** (``--geometry`` of the runner, #733).  Arm A is grouped by
geometry as well (``chain``, ``ring``, ``grid-RxC``), and so is ``A-hybrid``;
a line written before the option existed is a chain line.  Arms B, C and D
(and ``B-hybrid``) do not depend on the geometry and appear once per group:
B's features do not depend on where its atoms sit, so every A line of a
group, whatever its geometry, is paired with the same B line.  A file of a
single geometry prints exactly the tables it printed before the option
existed.  With several in one group (a UCI dataset, whose label does not
depend on the geometry), the scores table gains a ``geometry`` column, every
grid and mechanism table is printed once per geometry, and the comparisons of
all its geometries still form **one** Holm family.

**Groups: one dataset, one label** (#741).  The positive control's label
follows the geometry (#738), so one dataset can hold lines of several
labels on the same inputs, each with its own folds (stratified on the
label) and its own arms B, C and D.  Lines are therefore grouped by
``(dataset, label_bonds)``, in the order first seen (:func:`groups`), and
each group gets its own section and its own Holm family; the comparisons
of two labels are never pooled.  A line without ``label_bonds`` (the field
missing or ``null``) is keyed ``(dataset, None)``: a UCI dataset, whose
lines record ``null``, or a positive control written before #738, whose
label is the chain's.  Such a control is *not* keyed as the chain's bonds,
so beside lines that record them (every control line since #738, the chain
as ``[[0, 1], [1, 2], …]``) it is a group of its own, even on the same
data.  A dataset with one group keeps the heading ``## <dataset>`` it had
before; with several, each heading adds ``, label_bonds [[j, k], …]`` (or
``, label_bonds not recorded``).

**One group, one data** (#742).  Every line of a group must carry the same
``data_sha256``: two positive-control runs of one geometry but different
``--seed`` or ``--samples`` have the same ``label_bonds``, and read
together they would otherwise be paired by fold index across data in one
Holm family.  The script refuses such input with a ``ValueError`` naming
the dataset, its label bonds and each fingerprint with its number of lines
(a line without the field counts as one more, ``not recorded``) before
printing anything; summarise each run on its own.  Lines of different
labels carry different fingerprints too, but are in different groups.

**One group, one split** (#753).  Lines are paired by fold index, so every
line of a group must also carry the same ``n_splits``, and every line of one
fold the same ``test_idx``.  Two runs of one dataset with another
``--folds`` (the 13- and the 15-fold Iranian Churn files, #746), or of a UCI
dataset with another ``--seed``, have the same fingerprint and label bonds,
so the guard above lets them through.  The script refuses them too, before
printing anything, with a ``ValueError`` naming the dataset, its label bonds
and each ``n_splits`` with its number of lines, or the folds whose test sets
differ and, for the first, each test set by its size and digest
(:func:`_check_one_split`); a line without the field counts as one more
value, ``not recorded``.

**One row, one measurement** (#763).  The lines of one row (arm, head, arm
A's geometry and grid point) must also have measured their features alike:
the same ``(measurement, shots, shot_stream)``, the last read from the
line's ``feature_map`` (:func:`feature_measurement`).  A shots line since
#762 draws every feature matrix from a stream of its own
(``"shot_stream": "per-matrix"``), so the fold spread holds the shot noise
of every fold; a shots line written before it has no ``shot_stream``, and
all its folds carry one shot-noise realisation, whose shared part the
spread leaves out; an exact line has none.  Two runs of the same data,
seeds and folds that differ only in ``--shots`` or in the shot stream pass
both guards above, and a row pooling their lines would report a spread,
interval or paired test of neither kind.  The script refuses them too,
before printing anything, with a ``ValueError`` naming the dataset, its
label bonds, the first such row and each value found there with its number
of lines (:func:`_check_one_measurement`); a field a line does not record
counts as one more value, ``not recorded``.  The check is per row: within
one shots run arm C and ``D-hybrid`` are exact while A, B and D are
sampled, and such a run summarises as before.

**One row, one device model** (#775).  Nor may the lines of a row come from
different device models: the same ``(readout_error, position_jitter,
jitter_samples, encoding, detuning_jitter, rabi_spread, global_rabi_jitter,
detuning_spread, global_detuning_jitter, global_detuning_offset)``,
read from the map's
settings in the line's
``feature_map`` (:func:`feature_realism`; the encoding as ``square`` or as the
global drive's ``levels``, ``t_ramp`` and ``n_ramp_segments``).  An ideal run
and one under the runner's ``--device aquila``, or two runs that differ in
one of these options, pass every guard above.  The script refuses them,
before printing anything, with a ``ValueError`` naming the dataset, its label
bonds, the first such row and each value found there with its number of
lines (:func:`_check_one_realism`).  Unlike the measurement, a key a line
does not have is the model without the option, not ``not recorded``: a line
written before the option existed was computed without it, so the committed
results, all of them ideal, summarise as before.

**One row, one readout** (#805).  Nor may the lines of a row have been read at
different times: the same ``readout_times`` of the runner's ``--readout-times``,
read from the map's settings in the line's ``feature_map``
(:func:`feature_readout`).  With ``K`` times a line's features are ``K``
blocks of ``N`` (of ``N + N(N−1)/2`` with the runner's ``--correlations``),
one per time, so two runs that differ in the option give
their rows features of other times and, for another ``K``, of another width;
they pass every guard above.  The script refuses them, before printing
anything, with a ``ValueError`` naming the dataset, its label bonds, the
first such row and each value found there with its number of lines
(:func:`_check_one_readout`).  As for the device model, a line without the
key read once, at the end of the pulse: a line written before the option,
and every line of arms C, D and ``D-hybrid``, which read no Rydberg map.
The times are compared as recorded, so a run with ``--readout-times`` of the
pulse's own duration is kept apart from one without the option, although
their features agree.

**One row, one pulse** (#810).  Nor may the lines of a row come from pulses of
different lengths: the same ``(omega_t, T)``, the line's pulse area ``ΩT`` of the
runner's ``--omega-t`` and the encoding's ``t`` in its ``feature_map``
(:func:`feature_pulse`).  The device-model guard compares the encoding's class,
levels and ramp but not its ``t``, so two runs that differ only in the option,
each read once at the end of its pulse, pass every guard above although their
features are those of different pulses.  The script refuses them, before
printing anything, with a ``ValueError`` naming the dataset, its label bonds,
the first such row and each value found there with its number of lines
(:func:`_check_one_pulse`).  A line without ``omega_t`` has ``ΩT = π``, the
pulse of every run before the option, and arms C, D and ``D-hybrid`` have no
pulse; the committed results, all at ``ΩT = π``, summarise as before.

**One row, one set of observables** (#820).  Nor may the lines of a row differ
in whether their features hold the pair correlations ``⟨n_i n_j⟩``, ``i < j``,
of the runner's ``--correlations``: the same ``correlations`` in the line's
``feature_map`` (:func:`feature_correlations`).  With the option a readout is
``N + N(N−1)/2`` features, ``N`` without, so two runs that differ only in it
give their rows other observables and another width, and they pass every guard
above.  The script refuses them, before printing anything, with a
``ValueError`` naming the dataset, its label bonds, the first such row and each
value found there with its number of lines (:func:`_check_one_correlations`).
A line without the key reads no pairs, and so do arms C, D and ``D-hybrid``;
the committed results, all without the option, summarise as before.

**Two runs on the same folds** (``--against``, #784).  The guards above keep
two runs that differ by design out of one row, so the two cannot be read as
one input: for example a device run (the runner's ``--device aquila``) and
the ideal run, or two ideal runs that differ only in ``--readout-times``,
``--omega-t`` or ``--correlations`` (#821).  ``results --against OTHER``
compares them instead: ``results`` is the positional file and ``OTHER`` any
second run of the same data, seeds and folds, and **every difference is
``results − OTHER``**, as the output's first line of each section and its
table headings name the two files (#829); with a device run against the
ideal run, device − ideal.  An option rather than a second positional file
because the positional file stays the one run that the script, without the
option, summarises in every documented command, and the run that ``--against``
names is the one subtracted from it.  With the option the script prints only
this comparison; each file's own summary is the script on that file alone,
unchanged, and ``--permutations`` and ``--seed`` (the mechanism table's) are
not used.

1. *Each file on its own* passes every guard above, with the messages above.
   The measurement, the device model, the readout times, the pulse and the pair
   correlations are checked per file, not across: across the files they may differ by design, and no
   line of one is pooled into a row of the other.
2. *Across the files*, before printing anything, the guards of #742 and #753
   (:func:`_check_same_labels`, :func:`_check_same_folds`): a dataset of both
   must have a ``label_bonds`` in common, and each group of both the same
   ``data_sha256`` and ``n_splits`` and, per fold, the same ``test_idx``.  A
   mismatch is a ``ValueError`` naming the group and the values found, for
   the test sets the first fold that differs and every other.  Fold ``k`` is
   the 0-based ``fold`` of a line; with the test sets equal, fold ``k`` of
   one file is the same rows as fold ``k`` of the other, so pairing by ``k``
   pairs scores of the same test rows.
3. *Per group of both* (:func:`paired_comparisons`), with ``M^R_k`` and
   ``M^O_k`` the test MCC of fold ``k`` in ``results`` and in ``OTHER``: for
   every row in both (arm, head, arm A's geometry, grid point) the mean over
   the folds of ``M^R_k − M^O_k``, and for every A − B cell (A's row and its
   B row in both) the mean of ``[M^R_k(A) − M^R_k(B)] − [M^O_k(A) −
   M^O_k(B)]``, each over the folds its rows have in both files, with the
   exact two-sided Wilcoxon p-value of those differences and its floor, as
   the summary's (the trained arms' rows among the rows; their two
   comparisons of the summary have no cells here).  **All ``results − OTHER``
   comparisons of one group (its rows and its A − B cells) form one Holm
   family**, an undefined test holding a ``p = 1`` slot as above; it is not
   pooled with the family of either file's own summary.  A row of one file only is listed under ``Rows of one
   file only``, and a group (or dataset) of one file only gets a section
   that says so; neither is compared, nor counts in a family.

Usage::

    python examples/summarise_rydberg_benchmark.py \\
        docs/results/rydberg_features_benchmark.jsonl.xz

    # results − OTHER, paired by fold, OTHER any second run of the same data, seeds and
    # folds; here device − ideal: the device run first, the ideal run after --against
    python examples/summarise_rydberg_benchmark.py DEVICE.jsonl.xz \\
        --against docs/results/rydberg_features_geometries_control_chain.jsonl.xz

The committed file is the runner's JSONL, xz-compressed; the runner's
``read_records``, which this script reads through, opens a ``.xz`` path with
:mod:`lzma` and any other path as plain text.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hqnn_forge.evaluation import holm_correction, rank_biserial_correlation, wilcoxon_signed_rank

FloatArray = npt.NDArray[np.float64]

#: Family-wise error rate of the Holm family of one group (dataset and label).
ALPHA = 0.05
#: Separation measures of the mechanism table, in the order printed.
MEASURES: tuple[str, ...] = (
    "distance_ratio",
    "fisher_ratio",
    "effective_rank",
    "kernel_alignment",
)
#: The classical baselines: arm C with each head.
BASELINES: tuple[tuple[str, str], ...] = (("C", "linear"), ("C", "mlp"))
#: The comparisons of the trained analog arms (#891), each ``(kind, a, b)``: ``A-hybrid``
#: against arm A's linear head at the same geometry and grid point (what training the pulse
#: adds), and against ``B-hybrid`` at the same ``γ/Ω`` (what the interactions add once the
#: pulse is trained).
TRAINED: tuple[tuple[str, tuple[str, str], tuple[str, str]], ...] = (
    ("A-hybrid − A", ("A-hybrid", "hybrid"), ("A", "linear")),
    ("A-hybrid − B-hybrid", ("A-hybrid", "hybrid"), ("B-hybrid", "hybrid")),
)
#: The arms keyed by ``γ/Ω`` alone: without interactions their lines are the same at every
#: ``V/Ω`` and geometry (the runner reuses them there).
NONINTERACTING: tuple[str, ...] = ("B", "B-hybrid")
#: The arms keyed by their geometry and ``V/Ω`` as well.
INTERACTING: tuple[str, ...] = ("A", "A-hybrid")

_RUNNER = Path(__file__).with_name("benchmark_rydberg_features.py")


def _runner() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_rydberg_features", _RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_records(path: Path) -> list[dict[str, Any]]:
    """The records of ``path``, read with the runner's own :func:`read_records`."""
    records: list[dict[str, Any]] = _runner().read_records(path)
    return records


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _t_cdf(x: float, df: int) -> float:
    """Student-t CDF at ``x >= 0`` by Simpson's rule on its density (2000 panels)."""
    norm = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))

    def pdf(t: float) -> float:
        return norm * (1.0 + t * t / df) ** (-(df + 1) / 2)

    panels = 2000
    h = x / panels
    total = pdf(0.0) + pdf(x)
    total += sum((4 if k % 2 else 2) * pdf(k * h) for k in range(1, panels))
    return 0.5 + total * h / 3.0


def t_quantile(p: float, df: int) -> float:
    """The ``p`` quantile (``p > 0.5``) of Student's t with ``df`` degrees of freedom."""
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if _t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2.0


def interval(values: Sequence[float]) -> tuple[float, float, float, float]:
    """``(mean, sd, low, high)``: the two-sided 95 % t-interval of the mean."""
    a = np.asarray(values, dtype=np.float64)
    mean = float(a.mean())
    if a.size < 2:
        return mean, math.nan, math.nan, math.nan
    sd = float(a.std(ddof=1))
    half = t_quantile(0.975, a.size - 1) * sd / math.sqrt(a.size)
    return mean, sd, mean - half, mean + half


def _ranks(values: FloatArray) -> FloatArray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(1, values.size + 1, dtype=np.float64)
    for value in np.unique(values):  # average ranks over ties
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(
    x: Sequence[float], y: Sequence[float], *, permutations: int, seed: int
) -> tuple[float, int, float]:
    """``(rho, n, p)``: Spearman's rho over the finite pairs and its permutation p-value."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    n = int(a.size)
    if n < 3:
        return math.nan, n, math.nan
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan, n, math.nan
    rho = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(permutations)])
    # The observed statistic counts as one draw of the null (Phipson & Smyth 2010).
    p = (1 + int(np.sum(np.abs(null) >= abs(rho) - 1e-12))) / (permutations + 1)
    return rho, n, p


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

Key = tuple[str, str, Any, Any, Any]  # arm, head, geometry, V/Ω, γ/Ω


def data_fingerprints(records: Iterable[Mapping[str, Any]]) -> dict[str | None, int]:
    """
    ``{data_sha256: number of lines}`` over ``records``, in the order first seen.

    ``None`` stands for lines without the field, whose data is not recorded.
    """
    counts: dict[str | None, int] = {}
    for r in records:
        sha = r.get("data_sha256")
        counts[sha] = counts.get(sha, 0) + 1
    return counts


Bonds = tuple[tuple[int, int], ...]
GroupKey = tuple[str, Bonds | None]  # dataset, label_bonds


def label_bonds(record: Mapping[str, Any]) -> Bonds | None:
    """
    The ``label_bonds`` of a line as a tuple of pairs, in the order recorded.

    ``None`` for a line without them, the field missing or ``null``: a UCI
    dataset, or a positive control written before #738 (whose label is the
    chain's, but which is not keyed as the chain's bonds; see the module
    docstring).
    """
    bonds = record.get("label_bonds")
    if bonds is None:
        return None
    return tuple((int(j), int(k)) for j, k in bonds)


def _bonds_text(bonds: Bonds | None) -> str:
    """``label_bonds`` as the runner writes them, ``[[0, 1], …]``, or ``not recorded``."""
    if bonds is None:
        return "not recorded"
    return str([list(pair) for pair in bonds])


def groups(records: Iterable[Mapping[str, Any]]) -> dict[GroupKey, list[Mapping[str, Any]]]:
    """
    ``{(dataset, label_bonds): lines}``, in the order first seen.

    One group per dataset and label (:func:`label_bonds`): the unit of the
    fingerprint check, of the tables and of the Holm family.
    """
    out: dict[GroupKey, list[Mapping[str, Any]]] = {}
    for r in records:
        out.setdefault((r["dataset"], label_bonds(r)), []).append(r)
    return out


def _check_one_fingerprint(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless they all carry the same ``data_sha256``.

    ``records`` are one group of :func:`groups`, ``bonds`` its
    ``label_bonds``.  The folds, arm B's row of each γ/Ω and the Holm family
    are keyed by the group, so lines of other data in it, e.g. two
    positive-control runs of one geometry with different seeds, would be
    paired by fold index across data.  Every line without the field counts
    as one more fingerprint, ``not recorded``, so it is not merged with
    lines that have one.
    """
    counts = data_fingerprints(records)
    if len(counts) > 1:
        found = ", ".join(
            f"{'not recorded' if sha is None else sha} ({n} lines)" for sha, n in counts.items()
        )
        label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
        raise ValueError(
            f"dataset {dataset!r}{label} has lines of {len(counts)} data fingerprints "
            f"(data_sha256): {found}.  Its folds and Holm family would pair lines of "
            "different data; summarise each run's lines on their own."
        )


def _test_set_text(test_idx: tuple[int, ...] | None) -> str:
    """
    A fold's ``test_idx`` as its size and digest: ``6 rows, sha256 <12 hex digits>``.

    The digest is the first 12 hex digits of the SHA-256 of the sorted row
    indices written in decimal, joined by commas without spaces (``3,16,29``).
    ``not recorded`` for a line without the field.
    """
    if test_idx is None:
        return "not recorded"
    digest = hashlib.sha256(",".join(map(str, test_idx)).encode()).hexdigest()[:12]
    return f"{len(test_idx)} rows, sha256 {digest}"


def _check_one_split(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless they all rest on the same outer split.

    ``records`` are one group of :func:`groups`, ``bonds`` its
    ``label_bonds``.  :func:`_rows` keys a row's lines by ``fold``, the
    0-based index ``k`` of the outer fold, and :func:`comparisons` pairs two
    rows by it, so every line of fold ``k`` must have the same test rows.
    Two runs of one dataset and label with another ``--folds`` (the 13- and
    15-fold Iranian Churn files, #746), or of a UCI dataset with another
    ``--seed`` (its data, and so its fingerprint, do not depend on the
    seed), pass :func:`_check_one_fingerprint` but not this check:

    1. Every line must record the same ``n_splits``; otherwise the
       ``ValueError`` names each value found with its number of lines.
    2. Within each fold ``k``, every line must record the same ``test_idx``
       (the sorted row indices of the fold's test part); otherwise it names
       the folds where they differ and, for the first of them, each test set
       (:func:`_test_set_text`) with its number of lines.

    As in :func:`_check_one_fingerprint`, a line without the field counts as
    one more value, ``not recorded``, and values are listed in the order
    first seen.
    """
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    advice = (
        "Its folds and Holm family would pair lines of different splits by fold index; "
        "summarise each run's lines on their own."
    )
    n_splits: dict[int | None, int] = {}
    for r in records:
        n = r.get("n_splits")
        n_splits[n] = n_splits.get(n, 0) + 1
    if len(n_splits) > 1:
        found = ", ".join(
            f"{'not recorded' if n is None else n} ({count} lines)"
            for n, count in n_splits.items()
        )
        raise ValueError(
            f"dataset {dataset!r}{label} has lines of {len(n_splits)} fold counts "
            f"(n_splits): {found}.  {advice}"
        )
    test_sets: dict[int, dict[tuple[int, ...] | None, int]] = {}
    for r in records:
        idx = r.get("test_idx")
        key = None if idx is None else tuple(sorted(int(i) for i in idx))
        per_fold = test_sets.setdefault(int(r["fold"]), {})
        per_fold[key] = per_fold.get(key, 0) + 1
    differing = sorted(k for k, sets in test_sets.items() if len(sets) > 1)
    if differing:
        first = test_sets[differing[0]]
        found = ", ".join(f"{_test_set_text(idx)} ({count} lines)" for idx, count in first.items())
        raise ValueError(
            f"dataset {dataset!r}{label} has lines of {len(first)} test sets (test_idx) for "
            f"fold {differing[0]}: {found} (folds with more than one: {differing}).  {advice}"
        )


def geometry_label(record: Mapping[str, Any]) -> str:
    """
    The geometry of an arm A line as one word: ``chain``, ``ring`` or ``grid-RxC``.

    A line without the field was written before ``--geometry`` existed, on
    the chain.
    """
    geometry = str(record.get("geometry") or "chain")
    if geometry == "grid" and record.get("grid_shape") is not None:
        rows, cols = record["grid_shape"]
        return f"grid-{rows}x{cols}"
    return geometry


def _key(record: Mapping[str, Any]) -> Key:
    """
    The row of a line: ``(arm, head, geometry, V/Ω, γ/Ω)``.

    Arms B and ``B-hybrid`` are keyed by γ/Ω alone (:data:`NONINTERACTING`),
    and only arms A and ``A-hybrid`` by their geometry
    (:func:`geometry_label`); the other arms have ``None`` there.
    """
    v = None if record["arm"] in NONINTERACTING else record["v_over_omega"]
    geometry = geometry_label(record) if record["arm"] in INTERACTING else None
    return (record["arm"], record["head"], geometry, v, record["gamma_over_omega"])


def _rows(records: Iterable[Mapping[str, Any]]) -> dict[Key, dict[int, Mapping[str, Any]]]:
    """``{(arm, head, geometry, V/Ω, γ/Ω): {fold: record}}``, keyed by :func:`_key`."""
    rows: dict[Key, dict[int, Mapping[str, Any]]] = {}
    for r in records:
        folds = rows.setdefault(_key(r), {})
        # Arms B and B-hybrid have one line per geometry and V/Ω, all with the same scores
        # (reused); keep the computed one.
        if r["fold"] in folds and r.get("reused_from_v_over_omega") is not None:
            continue
        folds[r["fold"]] = r
    return rows


Measurement = tuple[Any, Any, Any]  # measurement, shots, shot_stream


def feature_measurement(record: Mapping[str, Any]) -> Measurement:
    """
    How a line's features were measured: ``(measurement, shots, shot_stream)``.

    ``measurement`` is ``"exact"`` or ``"shots"`` and ``shots`` the number of
    sampled bitstrings per sample (``null`` on an exact line), as the runner
    records them.  ``shot_stream`` is that of the line's ``feature_map``,
    the config of its matrices: ``"per-matrix"`` on a shots line since #762,
    whose every matrix is drawn from a stream of its own, and absent on a
    shots line written before it, all of whose matrices started at the one
    ``shot_seed`` stream, and on an exact line.  ``None`` stands for a field
    the line does not record (missing or ``null``; arm C and ``D-hybrid``
    record ``feature_map`` as ``null``).
    """
    config = record.get("feature_map") or {}
    return record.get("measurement"), record.get("shots"), config.get("shot_stream")


def _measurement_text(value: Measurement) -> str:
    """
    A :func:`feature_measurement` as ``measurement shots, shots 16, shot_stream per-matrix``.

    ``not recorded`` for a field that is ``None``.
    """
    names = ("measurement", "shots", "shot_stream")
    return ", ".join(
        f"{name} {'not recorded' if field is None else field}"
        for name, field in zip(names, value, strict=True)
    )


def _check_one_measurement(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless the lines of each row were measured alike.

    ``records`` are one group of :func:`groups`, ``bonds`` its
    ``label_bonds``.  A row (:func:`_key`: arm, head, arm A's geometry and
    the grid point) is scored by the mean, spread and t-interval over its
    lines, and :func:`comparisons` pairs it with another by fold, so its
    lines must mean the same across folds.  Lines of the same data, label
    and folds that differ only in how their features were measured pass
    :func:`_check_one_fingerprint` and :func:`_check_one_split`, and
    :func:`_rows` would keep the later line of each fold.  With a stream per
    matrix (#762) the fold spread holds the shot noise of every fold; with
    the one stream of a shots run from before #762 every fold carries the
    same realisation and its shared part is missing from the spread; exact
    lines have none.  A row of lines of more than one kind reports a
    spread, interval or test of neither.

    Every line of a row must have the same :func:`feature_measurement`;
    otherwise the ``ValueError`` names the first such row in the order of
    the scores table (:func:`_label`, with arm A's geometry), each value
    found there (:func:`_measurement_text`) with its number of lines, and
    how many of the group's rows have more than one.  The check is per row,
    not per group: in one shots run arm C and ``D-hybrid`` are exact while
    A, B and D are sampled.  As in :func:`_check_one_fingerprint`, a field
    a line does not record counts as one more value, ``not recorded``, and
    values are listed in the order first seen.
    """
    per_row: dict[Key, dict[Measurement, int]] = {}
    for r in records:
        found = per_row.setdefault(_key(r), {})
        value = feature_measurement(r)
        found[value] = found.get(value, 0) + 1
    mixed = [key for key in sorted(per_row, key=_sort) if len(per_row[key]) > 1]
    if not mixed:
        return
    first = per_row[mixed[0]]
    found_text = "; ".join(f"{_measurement_text(v)} ({n} lines)" for v, n in first.items())
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} feature measurements "
        f"(measurement, shots, shot_stream) in row {_label(mixed[0], geometry=True)}: "
        f"{found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  Its "
        "spread, intervals and paired tests would pool lines whose features were measured "
        "differently; summarise each run's lines on their own."
    )


#: readout_error, position_jitter, jitter_samples, encoding, detuning_jitter, rabi_spread,
#: global_rabi_jitter, detuning_spread, global_detuning_jitter, global_detuning_offset
Realism = tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]


def feature_realism(record: Mapping[str, Any]) -> Realism:
    """
    The device model of a line's features: ``(readout_error, position_jitter, jitter_samples,
    encoding, detuning_jitter, rabi_spread, global_rabi_jitter, detuning_spread,
    global_detuning_jitter, global_detuning_offset)``.

    As the runner's :func:`feature_realism`, read from the map's settings in
    the line's ``feature_map`` (``feature_map["config"]``): ``readout_error``
    as ``(p01, p10)`` or ``None``; ``position_jitter`` (µm) and
    ``jitter_samples``, ``0.0`` and ``None`` without jitter; ``encoding``
    ``"square"``, ``("global-drive", levels, t_ramp, n_ramp_segments)``, or
    ``None`` for a line without a pulse (arms C, D and ``D-hybrid``);
    ``detuning_jitter`` (rad/µs) and ``rabi_spread``, ``0.0`` each without
    them (#889); ``global_rabi_jitter``, ``0.0`` without it (#896);
    ``detuning_spread`` (rad/µs), ``0.0`` without it (#897);
    ``global_detuning_jitter`` (rad/µs), ``0.0`` without it (#905);
    ``global_detuning_offset`` (rad/µs, either sign), ``0.0`` without it
    (#906).  A key the line does not have is the model without the option,
    not ``not recorded``: a line written before the map had it (#730, #731,
    #732, #889, #896, #897, #905, #906) was computed without it, arm D
    records ``readout_error`` only with one, and the map records the options
    of #889, #896, #897, #905 and #906 only when they are on.
    The jitter's seed is left out: another ``--seed`` draws other
    displacements of the same model, as it draws other folds of the same
    data.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    error = config.get("readout_error")
    encoding = config.get("encoding")
    pulse: Any = None
    if encoding is not None:
        pulse = (
            (
                "global-drive",
                encoding.get("levels"),
                encoding.get("t_ramp"),
                encoding.get("n_ramp_segments"),
            )
            if "t_ramp" in encoding
            else "square"
        )
    return (
        None if error is None else tuple(error),
        config.get("position_jitter", 0.0),
        config.get("jitter_samples"),
        pulse,
        config.get("detuning_jitter", 0.0),
        config.get("rabi_spread", 0.0),
        config.get("global_rabi_jitter", 0.0),
        config.get("detuning_spread", 0.0),
        config.get("global_detuning_jitter", 0.0),
        config.get("global_detuning_offset", 0.0),
    )


def _realism_text(value: Realism) -> str:
    """
    A :func:`feature_realism` in words: ``readout_error [0.01, 0.08], position_jitter 0.2,
    jitter_samples 8, encoding global-drive levels 4 t_ramp 0.0503 n_ramp_segments 32,
    detuning_jitter 0.18, rabi_spread 0.02, global_rabi_jitter 0.008, detuning_spread 0.37,
    global_detuning_jitter 0, global_detuning_offset 0``.

    ``none`` for a readout without error, a ``K`` not given or no pulse.
    """
    error, sigma, count, pulse, delta_sigma, spread, fluctuation, offsets, common, shift = value
    if isinstance(pulse, tuple):
        kind, levels, t_ramp, segments = pulse
        pulse_text = (
            f"{kind} levels {'continuous' if levels is None else levels} t_ramp {t_ramp:g} "
            f"n_ramp_segments {'none' if segments is None else segments}"
        )
    else:
        pulse_text = "none" if pulse is None else str(pulse)
    return (
        f"readout_error {'none' if error is None else list(error)}, position_jitter "
        f"{sigma:g}, jitter_samples {'none' if count is None else count}, encoding {pulse_text}, "
        f"detuning_jitter {delta_sigma:g}, rabi_spread {spread:g}, "
        f"global_rabi_jitter {fluctuation:g}, detuning_spread {offsets:g}, "
        f"global_detuning_jitter {common:g}, global_detuning_offset {shift:g}"
    )


def _check_one_realism(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless the lines of each row share one device model.

    As :func:`_check_one_measurement`, for :func:`feature_realism`: the
    detection error, the position jitter, the encoding (#775), the detuning
    jitter and the Rabi-frequency spread (#889), the global Rabi-frequency
    jitter (#896), the detuning spread (#897), the global detuning jitter
    (#905) and the global detuning offset (#906).  Two runs
    of the same data, label and folds, one ideal and one under the runner's
    ``--device aquila``, or two that differ in one of these options, pass
    every guard above, and a row pooling their lines would report a spread,
    interval or paired test over features of different models.  Every line
    of a row must have the same value; otherwise the ``ValueError`` names the
    first such row in the order of the scores table, each value found there
    (:func:`_realism_text`) with its number of lines, and how many of the
    group's rows have more than one.  Per row: arms C and ``D-hybrid`` have
    no device model, and the lines of one run all have the run's.
    """
    per_row: dict[Key, dict[Realism, int]] = {}
    for r in records:
        found = per_row.setdefault(_key(r), {})
        value = feature_realism(r)
        found[value] = found.get(value, 0) + 1
    mixed = [key for key in sorted(per_row, key=_sort) if len(per_row[key]) > 1]
    if not mixed:
        return
    first = per_row[mixed[0]]
    found_text = "; ".join(f"{_realism_text(v)} ({n} lines)" for v, n in first.items())
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} device models (readout_error, "
        f"position_jitter, jitter_samples, encoding, detuning_jitter, rabi_spread, "
        "global_rabi_jitter, detuning_spread, global_detuning_jitter, global_detuning_offset) "
        f"in row "
        f"{_label(mixed[0], geometry=True)}: "
        f"{found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  Its "
        "spread, intervals and paired tests would pool lines whose features come from "
        "different models; summarise each run's lines on their own."
    )


Readout = tuple[float, ...] | None  # readout_times in µs, None for one readout at the end


def feature_readout(record: Mapping[str, Any]) -> Readout:
    """
    The readout times of a line's features in µs, or ``None`` for one readout at the end.

    As the runner's :func:`feature_readout`, read from the map's settings in
    the line's ``feature_map`` (``feature_map["config"]["readout_times"]``,
    recorded only when given, #804).  A key the line does not have is one
    readout at the end of the pulse, as for :func:`feature_realism`: a line
    written before #805 read there, and so do arms C, D and ``D-hybrid``,
    which read no Rydberg map.  The times are compared as recorded, so
    ``(T,)`` is kept apart from ``None`` although their features agree.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    times = config.get("readout_times")
    return None if times is None else tuple(float(t) for t in times)


def _readout_text(value: Readout) -> str:
    """
    A :func:`feature_readout` in words: ``readout_times [0.125, 0.25] µs``.

    ``readout_times none, once at the end of the pulse`` for ``None``.
    """
    if value is None:
        return "readout_times none, once at the end of the pulse"
    return f"readout_times [{', '.join(format(t, 'g') for t in value)}] µs"


def _check_one_readout(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless the lines of each row were read at the same times.

    As :func:`_check_one_measurement`, for :func:`feature_readout` (#805).
    Two runs of the same data, label and folds that differ only in the
    runner's ``--readout-times`` pass every guard above, and a row pooling
    their lines would report a spread, interval or paired test over
    features read at other times, with ``K`` blocks, one per time, or
    another number of them.  Every line of a row must have the same value; otherwise
    the ``ValueError`` names the first such row in the order of the scores
    table, each value found there (:func:`_readout_text`) with its number of
    lines, and how many of the group's rows have more than one.  Per row:
    arms C, D and ``D-hybrid`` read no Rydberg map, and the lines of A and B
    of one run all have the run's times.
    """
    per_row: dict[Key, dict[Readout, int]] = {}
    for r in records:
        found = per_row.setdefault(_key(r), {})
        value = feature_readout(r)
        found[value] = found.get(value, 0) + 1
    mixed = [key for key in sorted(per_row, key=_sort) if len(per_row[key]) > 1]
    if not mixed:
        return
    first = per_row[mixed[0]]
    found_text = "; ".join(f"{_readout_text(v)} ({n} lines)" for v, n in first.items())
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} readouts (readout_times) in row "
        f"{_label(mixed[0], geometry=True)}: {found_text} (rows with more than one: "
        f"{len(mixed)} of {len(per_row)}).  Its spread, intervals and paired tests would pool "
        "lines whose features were read at different times; summarise each run's lines on "
        "their own."
    )


Pulse = tuple[float, Any] | None  # omega_t in rad and the encoding's t in µs; None: no pulse


def feature_pulse(record: Mapping[str, Any]) -> Pulse:
    """
    The pulse of a line's features: ``(omega_t, T)``, or ``None`` for a line without a pulse.

    As the runner's :func:`feature_pulse` (#810): the line's ``omega_t``
    (``ΩT`` in rad) and the encoding's ``t`` in its ``feature_map``
    (``feature_map["config"]["encoding"]["t"]``, ``T`` in µs), which together
    fix the pulse.  For ``A-hybrid`` and ``B-hybrid`` (#891) ``T`` is their
    layer's whole pulse, ``n_segments · segment_duration``.  ``None`` for a
    line whose config has neither (arms C, D and ``D-hybrid``, which read no
    Rydberg map).  A line without ``omega_t`` (missing or ``null``) has
    ``ΩT = π``, as every run before #810.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    encoding = config.get("encoding")
    omega_t = record.get("omega_t")
    area = math.pi if omega_t is None else float(omega_t)
    if encoding is None:
        if "segment_duration" in config:
            return (area, config["n_segments"] * config["segment_duration"])
        return None
    return (area, encoding.get("t"))


def _pulse_text(value: Pulse) -> str:
    """
    A :func:`feature_pulse` in words: ``omega_t 15.708 (ΩT/π = 5), T 1.25 µs``.

    ``omega_t none, no pulse`` for ``None``.
    """
    if value is None:
        return "omega_t none, no pulse"
    omega_t, t = value
    duration = "not recorded" if t is None else f"{t:g} µs"
    return f"omega_t {omega_t:g} (ΩT/π = {omega_t / math.pi:g}), T {duration}"


def _check_one_pulse(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless the lines of each row come from one pulse.

    As :func:`_check_one_measurement`, for :func:`feature_pulse` (#810).  Two
    runs of the same data, label and folds that differ only in the runner's
    ``--omega-t`` pass every guard above (:func:`feature_realism` compares the
    encoding's class, levels and ramp, not its ``t``), and a row pooling their
    lines would report a spread, interval or paired test over features of
    pulses of different lengths.  Every line of a row must have the same
    value; otherwise the ``ValueError`` names the first such row in the order
    of the scores table, each value found there (:func:`_pulse_text`) with its
    number of lines, and how many of the group's rows have more than one.
    Per row: arms C, D and ``D-hybrid`` have no pulse, and the lines of A and
    B of one run all have the run's.
    """
    per_row: dict[Key, dict[Pulse, int]] = {}
    for r in records:
        found = per_row.setdefault(_key(r), {})
        value = feature_pulse(r)
        found[value] = found.get(value, 0) + 1
    mixed = [key for key in sorted(per_row, key=_sort) if len(per_row[key]) > 1]
    if not mixed:
        return
    first = per_row[mixed[0]]
    found_text = "; ".join(f"{_pulse_text(v)} ({n} lines)" for v, n in first.items())
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} pulses (omega_t, T) in row "
        f"{_label(mixed[0], geometry=True)}: {found_text} (rows with more than one: "
        f"{len(mixed)} of {len(per_row)}).  Its spread, intervals and paired tests would pool "
        "lines whose features come from pulses of different lengths; summarise each run's "
        "lines on their own."
    )


def feature_correlations(record: Mapping[str, Any]) -> bool:
    """
    Whether a line's features hold the pair correlations ``⟨n_i n_j⟩``, ``i < j`` (#820).

    As the runner's :func:`feature_correlations`, read from the map's settings
    in the line's ``feature_map`` (``feature_map["config"]["correlations"]``,
    which the map records always, ``false`` without the runner's
    ``--correlations``).  A key the line does not have is no pairs, as for
    :func:`feature_readout`: a config that predates the key, and arms C, D
    and ``D-hybrid``, which read no Rydberg map.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    return config.get("correlations") is True


def _correlations_text(value: bool) -> str:
    """
    A :func:`feature_correlations` in words: ``correlations true, ⟨n_i⟩ and ⟨n_i n_j⟩, i < j``.

    ``correlations false, ⟨n_i⟩ only`` for ``False``.
    """
    if value:
        return "correlations true, ⟨n_i⟩ and ⟨n_i n_j⟩, i < j"
    return "correlations false, ⟨n_i⟩ only"


def _check_one_correlations(
    dataset: str, records: Sequence[Mapping[str, Any]], bonds: Bonds | None = None
) -> None:
    """
    Refuse ``records`` of ``dataset`` unless the lines of each row read the same observables.

    As :func:`_check_one_measurement`, for :func:`feature_correlations`
    (#820).  Two runs of the same data, label and folds that differ only in
    the runner's ``--correlations`` pass every guard above, and a row
    pooling their lines would report a spread, interval or paired test over
    features of ``N`` and of ``N + N(N−1)/2`` columns per readout.  Every
    line of a row must have the same value; otherwise the ``ValueError``
    names the first such row in the order of the scores table, each value
    found there (:func:`_correlations_text`) with its number of lines, and
    how many of the group's rows have more than one.  Per row: arms C, D and
    ``D-hybrid`` read no Rydberg map, and the lines of A and B of one run
    all have the run's setting.
    """
    per_row: dict[Key, dict[bool, int]] = {}
    for r in records:
        found = per_row.setdefault(_key(r), {})
        value = feature_correlations(r)
        found[value] = found.get(value, 0) + 1
    mixed = [key for key in sorted(per_row, key=_sort) if len(per_row[key]) > 1]
    if not mixed:
        return
    first = per_row[mixed[0]]
    found_text = "; ".join(f"{_correlations_text(v)} ({n} lines)" for v, n in first.items())
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} feature sets (correlations) in "
        f"row {_label(mixed[0], geometry=True)}: {found_text} (rows with more than one: "
        f"{len(mixed)} of {len(per_row)}).  Its spread, intervals and paired tests would pool "
        "lines whose features hold different observables; summarise each run's lines on "
        "their own."
    )


def _label(key: Key, *, geometry: bool = False) -> str:
    """``arm/head`` and the grid point; with ``geometry``, arm A's geometry first."""
    arm, head, shape, v, gamma = key
    grid = (
        "" if gamma is None else (f" γ/Ω={gamma:g}" if v is None else f" V/Ω={v:g} γ/Ω={gamma:g}")
    )
    where = f" {shape}" if geometry and shape is not None else ""
    return f"{arm}/{head}{where}{grid}"


#: The runner's order of the geometries, in which the tables print them.
GEOMETRY_ORDER: tuple[str, ...] = ("chain", "ring", "grid")


def _geometry_rank(shape: str) -> tuple[int, str]:
    """Sort key of a :func:`geometry_label`: the runner's order, a shape after its kind."""
    kind = shape.split("-")[0]
    rank = GEOMETRY_ORDER.index(kind) if kind in GEOMETRY_ORDER else len(GEOMETRY_ORDER)
    return rank, shape


def _geometries(rows: Iterable[Key]) -> list[str]:
    """
    The geometries of arms A and ``A-hybrid`` in ``rows``, in the order of :func:`_geometry_rank`.

    A run of the runner gives both the same (#891); a file without ``A-hybrid``
    lines has arm A's.
    """
    return sorted({k[2] for k in rows if k[0] in INTERACTING}, key=_geometry_rank)


def _sort(key: Key) -> tuple[Any, ...]:
    arm, head, shape, v, gamma = key
    return (
        arm,
        head,
        (-1, "") if shape is None else _geometry_rank(shape),
        -1.0 if gamma is None else gamma,
        -1.0 if v is None else v,
    )


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:.{digits}f}"


def _p(value: float) -> str:
    if not math.isfinite(value):
        return "–"
    return f"{value:.2e}" if value < 1e-3 else f"{value:.4f}"


def _times_tuning(record: Mapping[str, Any]) -> bool:
    """Whether a line records the seconds of its tuning folds' features (#785)."""
    tuning = record.get("tuning")
    return isinstance(tuning, Mapping) and "feature_seconds" in tuning


def total_feature_seconds(record: Mapping[str, Any]) -> float | None:
    """
    The seconds of feature simulation behind a line: its fold's matrix and its tuning folds'.

    ``T = feature_seconds + Σ_j tuning["feature_seconds"][j]``, in seconds,
    with ``j`` over the tuning folds (#785), as the runner's
    ``total_feature_seconds`` has it.  A line without tuning (``tuning``
    ``null`` or absent) simulated no tuning matrix, so ``T =
    feature_seconds``; one whose ``tuning`` does not record the field was
    written before #785, and ``T`` is ``None``.
    """
    tuning = record.get("tuning")
    if tuning is None:
        return float(record["feature_seconds"])
    if not _times_tuning(record):
        return None
    return float(record["feature_seconds"]) + float(sum(tuning["feature_seconds"]))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def scores_table(
    rows: Mapping[Key, Mapping[int, Mapping[str, Any]]], *, geometry: bool = False
) -> str:
    """
    One row per arm, head and grid point; with ``geometry``, a column for arm A's geometry.

    With a line that records its tuning folds' feature seconds, a ``total feature s``
    column after ``feature s``: the mean :func:`total_feature_seconds` over the row's
    folds, as ``feature s`` is the mean ``feature_seconds``; without one, none.
    """
    where = ("geometry | ", "---|") if geometry else ("", "")
    timed = any(_times_tuning(r) for folds in rows.values() for r in folds.values())
    total = ("total feature s | ", "---|") if timed else ("", "")
    lines = [
        (
            f"| arm | head | {where[0]}V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI "
            f"| PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | {total[0]}fit s |"
        ),
        f"|---|---|{where[1]}---|---|---|---|---|---|---|---|---|{total[1]}---|---|",
    ]
    for key in sorted(rows, key=_sort):
        arm, head, shape, v, gamma = key
        folds = rows[key]
        recs = [folds[f] for f in sorted(folds)]
        mcc = interval([r["mcc"] for r in recs])
        ap = interval([r["pr_auc"] for r in recs])
        dims = sorted({r["feature_dim"] for r in recs})
        params = sorted({r["n_parameters"] for r in recs})
        feat = np.mean([r["feature_seconds"] for r in recs])
        fit = np.mean([r["train_seconds"] for r in recs])
        cell = f"{'–' if shape is None else shape} | " if geometry else ""
        seconds = f"{feat:.2f}"
        if timed:
            totals = [t for t in map(total_feature_seconds, recs) if t is not None]
            seconds += f" | {np.mean(totals):.2f}" if len(totals) == len(recs) else " | –"
        lines.append(
            f"| {arm} | {head} | {cell}{'–' if v is None else f'{v:g}'} | "
            f"{'–' if gamma is None else f'{gamma:g}'} | {len(recs)} | "
            f"{_fmt(mcc[0])} ± {_fmt(mcc[1])} | [{_fmt(mcc[2])}, {_fmt(mcc[3])}] | "
            f"{_fmt(ap[0])} ± {_fmt(ap[1])} | [{_fmt(ap[2])}, {_fmt(ap[3])}] | "
            f"{'/'.join(map(str, dims))} | {'/'.join(map(str, params))} | "
            f"{seconds} | {fit:.2f} |"
        )
    return "\n".join(lines)


def degenerate_folds(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """
    How many folds of one group had a degenerate PCA fit, as the runner records it (#525).

    ``records`` are one group of :func:`groups`.  Every line of a fold, of
    whatever arm, head or grid point, is trained and scored on the inputs of
    the same PCA fit, on the fold's training part, and its tuning folds on
    those of the same tuning fits, so the count is over folds (``fold``), not
    lines.  Returns ``{"folds": n, "fold": f, "tuning": t}``:

    * ``n``: the number of distinct folds in ``records``.
    * ``f``: ``(degenerate, recorded)`` for the fold's own fit, ``pca`` on
      the line: ``recorded`` is the number of folds with a line carrying it
      (not ``null``), ``degenerate`` of those the folds with a line whose
      ``pca["degenerate"]`` is true (there the assignment of components to
      atoms, and with it ``A − B``, is arbitrary).  ``None`` if no line
      records it: every line written before #525.
    * ``t``: the same for the tuning fits, ``tuning["pca"]`` (one record per
      tuning fold): a fold is degenerate if any of them is (its choice of
      hyperparameters may then depend on the platform).  A line without
      tuning (``tuning`` null), or written before #525, records none.

    A fold counts as degenerate if any of its lines says so; the runner
    writes the same record on all of them.
    """
    folds: set[int] = set()
    fold_fit: dict[int, bool] = {}
    tuning_fit: dict[int, bool] = {}
    for r in records:
        k = int(r["fold"])
        folds.add(k)
        if r.get("pca") is not None:
            fold_fit[k] = fold_fit.get(k, False) or bool(r["pca"]["degenerate"])
        tuning = r.get("tuning")
        if tuning and tuning.get("pca"):
            any_fit = any(bool(fit["degenerate"]) for fit in tuning["pca"])
            tuning_fit[k] = tuning_fit.get(k, False) or any_fit
    return {
        "folds": len(folds),
        "fold": (sum(fold_fit.values()), len(fold_fit)) if fold_fit else None,
        "tuning": (sum(tuning_fit.values()), len(tuning_fit)) if tuning_fit else None,
    }


def degeneracy_line(records: Iterable[Mapping[str, Any]]) -> str:
    """
    :func:`degenerate_folds` of one group as the sentence under its scores table.

    ``Degenerate PCA fits (#525): fold fit in d of r folds, a tuning fit in
    d of r folds.``, each part ``not recorded`` when no line records it, and
    with ``(m folds not recorded)`` after it when ``m`` of the group's folds
    have no line that does (``(1 fold not recorded)`` for one).
    """
    counts = degenerate_folds(records)

    def part(found: tuple[int, int] | None) -> str:
        if found is None:
            return "not recorded"
        degenerate, recorded = found
        text = f"in {degenerate} of {recorded} folds"
        missing = counts["folds"] - recorded
        if not missing:
            return text
        return text + f" ({missing} {'fold' if missing == 1 else 'folds'} not recorded)"

    return (
        f"Degenerate PCA fits (#525): fold fit {part(counts['fold'])}, "
        f"a tuning fit {part(counts['tuning'])}."
    )


def _paired(
    a: Mapping[int, Mapping[str, Any]], b: Mapping[int, Mapping[str, Any]]
) -> tuple[FloatArray, FloatArray]:
    folds = sorted(set(a) & set(b))
    return (
        np.array([a[f]["mcc"] for f in folds], dtype=np.float64),
        np.array([b[f]["mcc"] for f in folds], dtype=np.float64),
    )


def comparisons(
    rows: Mapping[Key, Mapping[int, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """
    Every A − B, trained-pulse and arm − baseline comparison of one group, Holm-adjusted
    as one family.

    ``rows`` are the :func:`_rows` of one group of :func:`groups`, one
    dataset and label.  The family spans every geometry of the group.  Arm A
    of each geometry is compared with the one B row of its γ/Ω, and B, C and
    D, which have no geometry, are compared with the baselines once.  Each
    ``A-hybrid`` row is compared as :data:`TRAINED` says: with arm A's
    ``linear`` row of its geometry and grid point (``"A-hybrid − A"``) and
    with the one ``B-hybrid`` row of its γ/Ω (``"A-hybrid − B-hybrid"``),
    where those rows exist (#891); every arm but C, the trained ones too,
    with the baselines.  A file without ``A-hybrid`` lines has the family it
    had before.
    """
    out: list[dict[str, Any]] = []
    for key in sorted(rows, key=_sort):
        arm, head, shape, v, gamma = key
        if arm == "A":
            b_key: Key = ("B", head, None, None, gamma)
            if b_key in rows:
                out.append({"kind": "A − B", "a": key, "b": b_key})
        for kind, a, b in TRAINED:
            if (arm, head) != a:
                continue
            other: Key = (
                (*b, None, None, gamma) if b[0] in NONINTERACTING else (*b, shape, v, gamma)
            )
            if other in rows:
                out.append({"kind": kind, "a": key, "b": other})
        if arm != "C":
            for base in BASELINES:
                base_key: Key = (*base, None, None, None)
                if base_key in rows:
                    out.append({"kind": "arm − baseline", "a": key, "b": base_key})
    for c in out:
        _signed_rank_test(c, *_paired(rows[c["a"]], rows[c["b"]]))
    _adjust_holm(out)
    return out


def _signed_rank_test(c: dict[str, Any], a: FloatArray, b: FloatArray) -> None:
    """
    Fill the comparison ``c`` with the paired test of ``a`` against ``b``, one value per fold.

    ``n_folds`` is the number of pairs and ``mean_diff`` the mean of ``a − b``; ``p``,
    ``n_pairs``, ``min_p`` and ``effect`` are the exact two-sided p-value, the pairs left
    after ties (``|a − b| <= 1e-12`` dropped), the p-value's floor and the rank-biserial
    correlation of :func:`wilcoxon_signed_rank` and :func:`rank_biserial_correlation`.  With
    every pair tied the test is undefined: ``p`` and ``min_p`` are NaN, ``n_pairs`` 0 and the
    effect 0.
    """
    c["n_folds"] = int(a.size)
    c["mean_diff"] = float(np.mean(a - b))
    try:
        res = wilcoxon_signed_rank(a, b)
    except ValueError:  # every pair tied: undefined
        c.update(p=math.nan, n_pairs=0, min_p=math.nan, effect=0.0)
    else:
        c.update(
            p=res.p_value,
            n_pairs=res.n,
            min_p=res.min_p_value,
            effect=rank_biserial_correlation(a, b),
        )


def _adjust_holm(family: Sequence[dict[str, Any]]) -> None:
    """``p_holm`` of every comparison of ``family``, one Holm family; an undefined p counts as 1."""
    if family:
        raw = np.array([1.0 if math.isnan(c["p"]) else c["p"] for c in family])
        for c, adjusted in zip(family, holm_correction(raw), strict=True):
            c["p_holm"] = float(adjusted)


def comparison_table(
    family: Sequence[Mapping[str, Any]], kind: str, *, geometry: bool = False
) -> str:
    lines = [
        "| comparison | against | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in family:
        if c["kind"] != kind:
            continue
        mark = " **✓**" if c["p_holm"] <= ALPHA else ""
        lines.append(
            f"| {_label(c['a'], geometry=geometry)} | {_label(c['b'])} | {c['n_folds']} | "
            f"{c['mean_diff']:+.3f} | {c['n_pairs']} | {_p(c['p'])} | {_p(c['min_p'])} | "
            f"{_p(c['p_holm'])}{mark} | {c['effect']:+.2f} |"
        )
    return "\n".join(lines)


def _cell(c: Mapping[str, Any]) -> str:
    mark = " ✓" if c["p_holm"] <= ALPHA else ""
    return f"{c['mean_diff']:+.3f} ({_p(c['p_holm'])}{mark})"


def grid_table(
    family: Sequence[Mapping[str, Any]],
    kind: str,
    head: str,
    against: Key,
    geometry: str | None = None,
    arm: str = "A",
) -> str:
    """
    Arm A's comparisons of one head as a ``V/Ω`` × ``γ/Ω`` grid: ΔMCC (Holm p).

    ``geometry`` (a :func:`geometry_label`) restricts it to arm A of that
    geometry; ``None`` takes every A row, as for a file of one geometry.
    ``arm`` takes another arm with a grid point in place of A: ``A-hybrid``.
    """
    cells = _grid_cells(family, kind, head, against, geometry, arm)
    vs = sorted({v for v, _ in cells})
    gammas = sorted({g for _, g in cells})
    lines = [
        "| V/Ω | " + " | ".join(f"γ/Ω = {g:g}" for g in gammas) + " |",
        "|---|" + "---|" * len(gammas),
    ]
    for v in vs:
        entries = [_cell(cells[(v, g)]) if (v, g) in cells else "–" for g in gammas]
        lines.append(f"| {v:g} | " + " | ".join(entries) + " |")
    return "\n".join(lines)


def _grid_cells(
    family: Sequence[Mapping[str, Any]],
    kind: str,
    head: str,
    against: Key,
    geometry: str | None = None,
    arm: str = "A",
) -> dict[tuple[Any, Any], Mapping[str, Any]]:
    """``{(V/Ω, γ/Ω): comparison}`` of the cells of :func:`grid_table`, empty if it has none."""
    return {
        (c["a"][3], c["a"][4]): c
        for c in family
        if c["kind"] == kind
        and c["a"][0] == arm
        and c["a"][1] == head
        and (geometry is None or c["a"][2] == geometry)
        and c["b"][:2] == against[:2]
    }


def other_arms_table(family: Sequence[Mapping[str, Any]], *, geometry: bool = False) -> str:
    """
    Every arm row except A against each baseline it is compared with: ΔMCC (Holm p).

    One column per baseline of :data:`BASELINES` that some row here is compared with, in
    that order; the empty string when no row other than A is compared with a baseline (a
    group without arm C, or with arms A and C only), so that no table is printed without rows.
    With ``geometry``, an ``A-hybrid`` row names its geometry (the other arms here have none).
    """
    rows: dict[Key, dict[Key, Mapping[str, Any]]] = {}
    for c in family:
        if c["kind"] == "arm − baseline" and c["a"][0] != "A":
            rows.setdefault(c["a"], {})[c["b"]] = c
    if not rows:
        return ""
    found = {b for compared in rows.values() for b in compared}
    bases: list[Key] = [key for b in BASELINES if (key := (*b, None, None, None)) in found]
    lines = [
        "| arm | " + " | ".join(f"against {_label(b)}" for b in bases) + " |",
        "|---|" + "---|" * len(bases),
    ]
    for key in sorted(rows, key=_sort):
        entries = [_cell(rows[key][b]) if b in rows[key] else "–" for b in bases]
        lines.append(f"| {_label(key, geometry=geometry)} | " + " | ".join(entries) + " |")
    return "\n".join(lines)


def _mean_measure(folds: Mapping[int, Mapping[str, Any]], measure: str, part: str) -> float:
    values = [float(r["separation"][part][measure]) for r in folds.values()]
    finite = [x for x in values if math.isfinite(x)]
    return float(np.mean(finite)) if len(finite) == len(values) else math.nan


def mechanism_tables(
    rows: Mapping[Key, Mapping[int, Mapping[str, Any]]],
    *,
    part: str,
    permutations: int,
    seed: int,
    heads: Sequence[str],
    geometry: str | None = None,
) -> str:
    """
    Separation measures of A and B per grid point and their rank correlation with ΔMCC.

    ``geometry`` restricts arm A to that geometry (the rank correlation then
    runs over its grid points only); ``None`` takes every A row.  Without a B
    row in ``rows`` (#854), the measures are arm A's alone, with no ``… B``
    column, and one line in place of the table of rank correlations says that
    no A − B difference is correlated.

    The measures are properties of the features, not of the head: the runner
    computes them once per feature matrix, before the heads are fit, and
    writes them on the line of every head.  Arm A's at a grid point are read
    from the first head of ``heads``, in that order, that has an A row there,
    else from the first other head of A in sorted order (#863); the grid
    points are taken from every head of A, so one of them has the row.  Arm
    B's at a grid point are read from the first head of ``heads``, in that
    order, that has a B row at its ``γ/Ω``, else from the first other head of
    B in sorted order (#861), and are ``–`` when no head of B has one.  In a
    run of the runner every head of A has every grid point of its geometry,
    and B every head of A at every ``γ/Ω`` of A, so both come from
    ``heads[0]``.

    The rank correlation of a head runs over the grid points where both arm
    A and arm B have a row of that head.  A head of arm A with no B row of
    its own at any of its grid points (#861) gets, in place of its rows of
    ``| – | 0 | – |``, one line naming it after the table, which holds the
    rows of the other heads and is left out when no head has one.  A head
    that arm A does not have in ``geometry`` gets neither, as its A − B grid
    is left out there (#843).
    """
    out: list[str] = []
    a_keys = {k for k in rows if k[0] == "A" and (geometry is None or k[2] == geometry)}
    shapes = {k[3:]: k[2] for k in a_keys}
    cells = sorted(shapes, key=lambda c: (c[1], c[0]))
    # The measures are properties of the features, not of the head: read them from one head.
    # Without arm B (#854), no column of B and no A − B difference to correlate.
    arms = ("A", "B") if any(k[0] == "B" for k in rows) else ("A",)
    # The heads in the order each arm's measures are read from: ``heads``, then the arm's
    # other heads sorted (A's here, #863; B's, #861).
    a_heads = [*heads, *sorted({k[1] for k in a_keys} - set(heads))]
    b_heads = [*heads, *sorted({k[1] for k in rows if k[0] == "B"} - set(heads))]
    out.append(
        "| V/Ω | γ/Ω | " + " | ".join(f"{m} {arm}" for m in MEASURES for arm in arms) + " |"
    )
    out.append("|---|---|" + "---|" * (len(MEASURES) * len(arms)))
    for v, gamma in cells:
        shape = shapes[(v, gamma)]
        a = next(rows[key] for h in a_heads if (key := ("A", h, shape, v, gamma)) in rows)
        b = next((rows[key] for h in b_heads if (key := ("B", h, None, None, gamma)) in rows), {})
        vals = []
        for m in MEASURES:
            vals.append(_fmt(_mean_measure(a, m, part)))
            if "B" in arms:
                vals.append(_fmt(_mean_measure(b, m, part)) if b else "–")
        out.append(f"| {v:g} | {gamma:g} | " + " | ".join(vals) + " |")
    out.append("")
    if "B" not in arms:
        out.append("(no arm B lines, so no A − B difference is correlated)")
        return "\n".join(out)
    correlations: list[str] = []
    without_b: list[str] = []
    for head in heads:
        if not any(k[1] == head for k in a_keys):
            continue  # Not a head of arm A in this geometry: nothing to correlate (#861).
        d_mcc: list[float] = []
        d_measure: dict[str, list[float]] = {m: [] for m in MEASURES}
        for v, gamma in cells:
            a_rows = rows.get(("A", head, shapes[(v, gamma)], v, gamma))
            b_rows = rows.get(("B", head, None, None, gamma))
            if not a_rows or not b_rows:
                continue
            ma, mb = _paired(a_rows, b_rows)
            d_mcc.append(float(np.mean(ma - mb)))
            for m in MEASURES:
                d_measure[m].append(
                    _mean_measure(a_rows, m, part) - _mean_measure(b_rows, m, part)
                )
        if not d_mcc:
            without_b.append(head)  # No B row of its own at any of its grid points (#861).
            continue
        for m in MEASURES:
            rho, n, p = spearman(d_measure[m], d_mcc, permutations=permutations, seed=seed)
            correlations.append(f"| {head} | {m} | {_fmt(rho, 2)} | {n} | {_p(p)} |")
    if correlations:
        out.append(
            "| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |"
        )
        out.append("|---|---|---|---|---|")
        out += correlations
    for head in without_b:
        if out[-1]:
            out.append("")  # One paragraph per line, after the table if there is one.
        out.append(
            f"(no arm B lines of head {head} at its grid points, "
            "so no A − B difference is correlated)"
        )
    return "\n".join(out)


def _check_groups(by_group: Mapping[GroupKey, Sequence[Mapping[str, Any]]]) -> None:
    """
    Every guard of one input on each group of :func:`groups`: one data, one split, and per
    row one measurement, one device model, one set of readout times, one pulse and one set
    of observables (:func:`_check_one_fingerprint`, :func:`_check_one_split`,
    :func:`_check_one_measurement`, :func:`_check_one_realism`, :func:`_check_one_readout`,
    :func:`_check_one_pulse`, :func:`_check_one_correlations`).
    """
    for (dataset, bonds), recs in by_group.items():
        _check_one_fingerprint(dataset, recs, bonds)
        _check_one_split(dataset, recs, bonds)
        _check_one_measurement(dataset, recs, bonds)
        _check_one_realism(dataset, recs, bonds)
        _check_one_readout(dataset, recs, bonds)
        _check_one_pulse(dataset, recs, bonds)
        _check_one_correlations(dataset, recs, bonds)


def summarise(
    records: Sequence[Mapping[str, Any]],
    *,
    permutations: int = 10_000,
    seed: int = 0,
    long: bool = False,
) -> str:
    """
    The Markdown tables of every dataset in ``records``; ``long`` adds one row per test.

    One section per group of :func:`groups`, ``(dataset, label_bonds)``, in
    the order first seen, each its own Holm family.  Its heading is the
    dataset's name, followed by ``, label_bonds [[j, k], …]`` (or
    ``, label_bonds not recorded``) when the dataset has more than one group.
    A group with arm A in several geometries gets a ``geometry`` column in
    its scores, and its grid and mechanism tables once per geometry; with one
    geometry the output is that of a file from before ``--geometry``.  Under
    each scores table, :func:`degeneracy_line` counts the group's folds with
    a degenerate PCA fit; apart from that line the output is that of a file
    from before #747.  A group without a baseline row (arm C) prints, under
    the heading of the baselines, one line in place of their grids and of
    the table of the other arms; with one baseline, its grids and its column
    only.  No grid or table of the baselines is printed without rows, with
    ``long`` neither (#830); a group with both prints what it printed before,
    less a grid or table that had no rows: the grids of a head of arm A
    missing from one geometry, the table of the other arms when no arm but A
    is compared, and with ``long`` the arm − baseline table of a group of arm
    C only.  Likewise a group without a B row prints, under the heading
    *A against B*, one line in place of its grids, and no A − B grid or table
    without rows (#843): with arm B, a group prints what it printed before,
    less an A − B grid or table that had no rows: the grid of a head of arm
    A missing from one geometry, with ``long`` the A − B table of a group
    with no A − B comparison (no arm A), and *Every comparison* when no
    table is left under it (a group without any comparison).  Under
    *Separation measures*, a group without a B row prints arm A's measures
    only and, per geometry, one line in place of the table of rank
    correlations (:func:`mechanism_tables`, #854).  With arm B, a head of
    arm A without a B row of its own at any of its grid points gets one line
    in place of its correlation rows, and B's measures at a grid point are
    read from a head of B that has it, not only from the first head of A
    (#861); a group whose B has every head of A at every ``γ/Ω`` of A, as
    every run of the runner, prints what it printed before, less the rows of
    ``| – | 0 | – |`` of a head of arm A missing from one geometry.  Arm A's
    measures at a grid point are read from a head of A that has it, not only
    from its first head, which raised ``KeyError`` when it lacked the grid
    point (#863).  A group with ``A-hybrid`` lines also prints *Trained
    pulses*, its two comparisons of :data:`TRAINED` as grids per geometry,
    after *A against B*, and with ``long`` their tables (#891); a group
    without prints what it printed before.

    Raises
    ------
    ValueError
        If the lines of one group carry more than one ``data_sha256``
        (a line without it counting as one more), naming the dataset, its
        label bonds and the fingerprints; or if they do not rest on one
        outer split, more than one ``n_splits`` or, for one fold, more than
        one ``test_idx`` (:func:`_check_one_split`), naming the dataset, its
        label bonds and the values found; or if the lines of one row differ
        in how their features were measured (:func:`_check_one_measurement`),
        in their device model (:func:`_check_one_realism`), in their
        readout times (:func:`_check_one_readout`), in their pulse
        (:func:`_check_one_pulse`) or in their pair correlations
        (:func:`_check_one_correlations`), naming the dataset, its label bonds, the
        row and the values found.  Nothing is printed then.
    """
    by_group = groups(records)
    _check_groups(by_group)
    labels_per_dataset: dict[str, int] = {}
    for dataset, _ in by_group:
        labels_per_dataset[dataset] = labels_per_dataset.get(dataset, 0) + 1
    sections: list[str] = []
    for (dataset, bonds), recs in by_group.items():
        heading = (
            dataset
            if labels_per_dataset[dataset] == 1
            else f"{dataset}, label_bonds {_bonds_text(bonds)}"
        )
        rows = _rows(recs)
        family = comparisons(rows)
        n_folds = {len(f) for f in rows.values()}
        heads = sorted({k[1] for k in rows if k[0] == "A"})
        found = _geometries(rows)
        several = len(found) > 1
        # Per geometry, with its name, when there are several; else once, as before #733.
        per_geometry: list[tuple[str | None, str]] = (
            [(g, f", geometry `{g}`") for g in found] if several else [(None, "")]
        )
        m = len(family)
        sections += [
            f"## {heading}",
            "",
            (
                f"Folds per row: {sorted(n_folds)}.  Holm family: {m} comparisons at "
                f"α = {ALPHA}, first threshold α/m = {_p(ALPHA / m) if m else '–'}."
            ),
            "",
            "### Scores",
            "",
            scores_table(rows, geometry=several),
            "",
            degeneracy_line(recs),
            "",
            "### A against B (MCC, paired by fold)",
            "",
            # Without arm B no A − B difference is compared (#843), and one line says so.
            (
                "Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α)."
                if any(k[0] == "B" for k in rows)
                else "(no arm B lines, so no A − B difference is compared)"
            ),
            "",
        ]
        for head in heads:
            for shape, named in per_geometry:
                b_row: Key = ("B", head, None, None, None)
                if not _grid_cells(family, "A − B", head, b_row, shape):
                    continue
                sections += [
                    f"Head `{head}`{named}:",
                    "",
                    grid_table(family, "A − B", head, b_row, shape),
                    "",
                ]
        # The trained pulses (#891): only for a group with A-hybrid lines, so a file without
        # them prints what it printed before.
        trained = [
            (kind, a, b) for kind, a, b in TRAINED if any(c["kind"] == kind for c in family)
        ]
        if trained:
            sections += [
                "### Trained pulses (MCC, paired by fold)",
                "",
                (
                    "Mean ΔMCC = A-hybrid − A/linear (what training the pulse adds) and "
                    "A-hybrid − B-hybrid (what the interactions add to a trained pulse) "
                    "(Holm-adjusted p; ✓: at most α)."
                ),
                "",
            ]
        for kind, a, b in trained:
            for shape, named in per_geometry:
                other: Key = (*b, None, None, None)
                if not _grid_cells(family, kind, a[1], other, shape, a[0]):
                    continue
                sections += [
                    f"{a[0]}/{a[1]} against {b[0]}/{b[1]}{named}:",
                    "",
                    grid_table(family, kind, a[1], other, shape, a[0]),
                    "",
                ]
        # The baselines of this group (#830): none without arm C, and then one line instead.
        bases = [b for b in BASELINES if (*b, None, None, None) in rows]
        sections += [
            "### Every arm against the classical baselines (MCC, paired by fold)",
            "",
            (
                "Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α)."
                if bases
                else "(no arm C lines, so no arm is compared with a classical baseline)"
            ),
            "",
        ]
        for head in heads:
            for base in bases:
                for shape, named in per_geometry:
                    against: Key = (*base, None, None, None)
                    if not _grid_cells(family, "arm − baseline", head, against, shape):
                        continue
                    sections += [
                        f"Arm A, head `{head}`{named}, against {base[0]}/{base[1]}:",
                        "",
                        grid_table(family, "arm − baseline", head, against, shape),
                        "",
                    ]
        others = other_arms_table(family, geometry=several)
        if others:
            sections += [
                "The other arms:",
                "",
                others,
                "",
            ]
        if long:
            # The table of each kind the family has (#830, #843); with neither, no heading.
            tables = [
                comparison_table(family, kind, geometry=several)
                for kind in ("A − B", *(t[0] for t in TRAINED), "arm − baseline")
                if any(c["kind"] == kind for c in family)
            ]
            if tables:
                sections += ["### Every comparison", ""]
                for table in tables:
                    sections += [table, ""]
        sections += [
            "### Separation measures (real rows of the training part, mean over folds)",
            "",
        ]
        if not heads:
            sections += ["(no arm A lines)", ""]
        for shape, _ in per_geometry:
            if heads and several:
                sections += [f"Geometry `{shape}`:", ""]
            if heads:
                sections += [
                    mechanism_tables(
                        rows,
                        part="train",
                        permutations=permutations,
                        seed=seed,
                        heads=heads,
                        geometry=shape,
                    ),
                    "",
                ]
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Two runs on the same folds (#784)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`_check_same_labels` and :func:`_check_same_folds`.
_FOLDS_ADVICE = (
    "`--against` is paired by fold index, so both runs must rest on the same data and the "
    "same folds; run the second with the data, seeds and --folds of the first."
)


def _check_same_labels(
    device: Mapping[GroupKey, Sequence[Mapping[str, Any]]],
    ideal: Mapping[GroupKey, Sequence[Mapping[str, Any]]],
    names: tuple[str, str],
) -> None:
    """
    Refuse a dataset of both runs unless they have a label, ``label_bonds``, in common.

    ``device`` and ``ideal`` are the :func:`groups` of the two files, ``names`` their names
    in that order.  A group is matched with the group of the same ``(dataset,
    label_bonds)`` in the other file; a dataset none of whose label bonds is in both files,
    e.g. a control written before #738 (``not recorded``) against one since (the chain's
    bonds), would have no group to pair with, though it is the same data, so it is refused,
    naming the dataset and each file's label bonds in the order first seen.  A dataset with
    a label in common is not refused: its groups of both are checked and compared, and a
    group of one file only (e.g. the ring control beside the chain control in one file, its
    own data and folds, #741) is listed by :func:`summarise_paired` as not compared, as is a
    dataset of one file only.
    """
    labels: tuple[dict[str, list[Bonds | None]], dict[str, list[Bonds | None]]] = ({}, {})
    for found, by_group in zip(labels, (device, ideal), strict=True):
        for dataset, bonds in by_group:
            found.setdefault(dataset, []).append(bonds)
    for dataset, in_device in labels[0].items():
        in_ideal = labels[1].get(dataset)
        if in_ideal is not None and not set(in_device) & set(in_ideal):
            raise ValueError(
                f"dataset {dataset!r} has label_bonds {'; '.join(map(_bonds_text, in_device))} "
                f"in `{names[0]}` but {'; '.join(map(_bonds_text, in_ideal))} in `{names[1]}`."
                f"  {_FOLDS_ADVICE}"
            )


def _fold_test_sets(records: Iterable[Mapping[str, Any]]) -> dict[int, tuple[int, ...] | None]:
    """
    ``{fold: test_idx}`` of one group, each ``test_idx`` sorted, ``None`` if not recorded.

    For a group that passed :func:`_check_one_split`, whose lines of one fold all have the
    same test set.
    """
    out: dict[int, tuple[int, ...] | None] = {}
    for r in records:
        idx = r.get("test_idx")
        out[int(r["fold"])] = None if idx is None else tuple(sorted(int(i) for i in idx))
    return out


def _check_same_folds(
    dataset: str,
    bonds: Bonds | None,
    device: Sequence[Mapping[str, Any]],
    ideal: Sequence[Mapping[str, Any]],
    names: tuple[str, str],
) -> None:
    """
    Refuse the two runs' lines of one group unless they rest on the same rows and folds.

    ``device`` and ``ideal`` are the lines of group ``(dataset, bonds)`` in each file, each
    through :func:`_check_groups` already, so each has one ``data_sha256``, one ``n_splits``
    and one ``test_idx`` per fold.  The guards of #742 and #753, applied across the files:

    1. both must have the same ``data_sha256``, and then
    2. the same ``n_splits``; otherwise the ``ValueError`` names the group and each file's
       value;
    3. for every fold ``k`` that both record, the same ``test_idx``; otherwise it names the
       group, the first such fold (the smallest ``k``) with each file's test set
       (:func:`_test_set_text`), and every such fold.

    As within one file, a field a file does not record is one more value, ``not recorded``:
    it differs from every recorded one, and two files that both lack it pass, as one file
    without it does.  A fold that only one file has is not compared here; its lines have no
    pair (:func:`paired_comparisons` pairs the folds both have).
    """
    label = "" if bonds is None else f" (label_bonds {_bonds_text(bonds)})"

    def text(value: Any) -> str:
        return "not recorded" if value is None else str(value)

    for field, in_device, in_ideal in (
        (
            "data_sha256",
            next(iter(data_fingerprints(device))),
            next(iter(data_fingerprints(ideal))),
        ),
        ("n_splits", device[0].get("n_splits"), ideal[0].get("n_splits")),
    ):
        if in_device != in_ideal:
            raise ValueError(
                f"dataset {dataset!r}{label} has {field} {text(in_device)} in `{names[0]}` but "
                f"{text(in_ideal)} in `{names[1]}`.  {_FOLDS_ADVICE}"
            )
    sets = (_fold_test_sets(device), _fold_test_sets(ideal))
    differing = sorted(k for k in set(sets[0]) & set(sets[1]) if sets[0][k] != sets[1][k])
    if differing:
        k = differing[0]
        raise ValueError(
            f"dataset {dataset!r}{label} has other test sets (test_idx) in the two runs for "
            f"fold {k}: {_test_set_text(sets[0][k])} in `{names[0]}`, "
            f"{_test_set_text(sets[1][k])} in `{names[1]}` (folds that differ: {differing}).  "
            f"{_FOLDS_ADVICE}"
        )


def _gaps(
    rows: Mapping[Key, Mapping[int, Mapping[str, Any]]], a: Key, b: Key, folds: Sequence[int]
) -> FloatArray:
    """``MCC_k(a) − MCC_k(b)`` of one run's rows ``a`` and ``b``, per fold ``k`` of ``folds``."""
    return np.array([rows[a][k]["mcc"] - rows[b][k]["mcc"] for k in folds], dtype=np.float64)


def paired_comparisons(
    device: Mapping[Key, Mapping[int, Mapping[str, Any]]],
    ideal: Mapping[Key, Mapping[int, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """
    Device − ideal of every row and of every A − B difference of one group, paired by fold.

    ``device`` and ``ideal`` are the :func:`_rows` of the same group in the two files, which
    rest on the same folds (:func:`_check_same_folds`): fold ``k``, the 0-based ``fold`` of
    a line, holds the same test rows in both.  With ``M^D_k(r)`` and ``M^I_k(r)`` the test
    MCC (dimensionless, in [−1, 1]) of row ``r`` in fold ``k`` of each run:

    * ``"row"``, for every row ``r`` (arm, head, arm A's geometry, grid point) in both:
      ``d_k = M^D_k(r) − M^I_k(r)`` over the folds ``K`` of ``r`` in both runs; positive
      where the device run scores higher.
    * ``"A − B"``, for every arm A row ``a`` in both whose B row ``b`` (same head and γ/Ω,
      as in :func:`comparisons`) is in both too:
      ``d_k = [M^D_k(a) − M^D_k(b)] − [M^I_k(a) − M^I_k(b)]``, the device run's A − B
      difference minus the ideal run's, over the folds ``K`` of all four rows; positive
      where A − B is larger in the device run.

    Each comparison gets the same statistics as one of :func:`comparisons`
    (:func:`_signed_rank_test` of the device values ``x_k`` against the ideal values
    ``y_k``, ``d_k = x_k − y_k``): ``n_folds = |K|``, ``mean_diff = (1/|K|) Σ_k d_k``, the
    exact two-sided Wilcoxon signed-rank p-value of the ``d_k`` with ``|d_k| <= 1e-12``
    dropped, its floor and the rank-biserial effect; with every ``d_k`` zero the test is
    undefined.  Rows first, then the A − B cells, each in the order of the scores table.
    **All of them form one Holm family** (:func:`_adjust_holm`, an undefined test holding a
    ``p = 1`` slot), of this group and these two runs alone: it is not pooled with the
    family of either file's own summary (:func:`comparisons`).  A row of one run only is in
    neither kind; :func:`summarise_paired` lists it.
    """
    out: list[dict[str, Any]] = []
    both = sorted(set(device) & set(ideal), key=_sort)
    for key in both:
        c: dict[str, Any] = {"kind": "row", "a": key}
        _signed_rank_test(c, *_paired(device[key], ideal[key]))
        out.append(c)
    for key in both:
        arm, head, _, _, gamma = key
        b_key: Key = ("B", head, None, None, gamma)
        if arm != "A" or b_key not in device or b_key not in ideal:
            continue
        folds = sorted(set(device[key]) & set(device[b_key]) & set(ideal[key]) & set(ideal[b_key]))
        c = {"kind": "A − B", "a": key, "b": b_key}
        _signed_rank_test(c, _gaps(device, key, b_key, folds), _gaps(ideal, key, b_key, folds))
        out.append(c)
    _adjust_holm(out)
    return out


def paired_row_table(family: Sequence[Mapping[str, Any]]) -> str:
    """The ``"row"`` comparisons of :func:`paired_comparisons`, one per row, with arm A's geometry."""
    lines = [
        "| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in family:
        if c["kind"] != "row":
            continue
        mark = " **✓**" if c["p_holm"] <= ALPHA else ""
        lines.append(
            f"| {_label(c['a'], geometry=True)} | {c['n_folds']} | {c['mean_diff']:+.3f} | "
            f"{c['n_pairs']} | {_p(c['p'])} | {_p(c['min_p'])} | {_p(c['p_holm'])}{mark} | "
            f"{c['effect']:+.2f} |"
        )
    return "\n".join(lines)


def summarise_paired(
    device: Sequence[Mapping[str, Any]],
    ideal: Sequence[Mapping[str, Any]],
    *,
    names: tuple[str, str] = ("device", "ideal"),
    long: bool = False,
) -> str:
    """
    Results − other of two runs on the same folds, as Markdown; ``long`` adds a row per A − B test.

    ``device`` and ``ideal`` are the lines of the two files (the positional file and
    ``--against``, any second run of the same data, seeds and folds; a device run against
    the ideal run is the example the names keep), ``names`` their names in the same order;
    every difference is ``device − ideal``, and each section's first line and its table
    headings name it by the two ``names`` (#829).  One section per group of either file,
    the device file's in the order first seen, then those of the ideal file only, each
    headed as in :func:`summarise`.  A group of both gets one Holm family
    (:func:`paired_comparisons`): the table of every row, the rows of one file only
    (listed, not compared), and the A − B differences of differences as ``V/Ω`` × ``γ/Ω``
    grids per head (and per geometry, with several).  A group of one file only says so and
    is not compared.  With arm A in both runs but no B row in both, one line under the
    heading of the A − B grids says so in their place, as without arm A in both; no A − B
    grid without cells is printed, and with ``long`` no table of every A − B comparison
    without rows (#843).

    Raises
    ------
    ValueError
        If either file fails a guard of :func:`summarise` on its own (:func:`_check_groups`),
        with that guard's message; if a dataset of both has no ``label_bonds`` in common
        (:func:`_check_same_labels`); or if a group of both has another ``data_sha256``,
        ``n_splits`` or, for a fold, ``test_idx`` in the two files
        (:func:`_check_same_folds`), naming the group, the first such fold and the values
        found.  Nothing is printed then.
    """
    by_group = (groups(device), groups(ideal))
    for found in by_group:
        _check_groups(found)
    _check_same_labels(*by_group, names)
    for key, recs in by_group[0].items():
        if key in by_group[1]:
            _check_same_folds(*key, recs, by_group[1][key], names)
    keys = list(by_group[0]) + [k for k in by_group[1] if k not in by_group[0]]
    labels_per_dataset: dict[str, int] = {}
    for dataset, _ in keys:
        labels_per_dataset[dataset] = labels_per_dataset.get(dataset, 0) + 1
    sections: list[str] = []
    for key in keys:
        dataset, bonds = key
        heading = (
            dataset
            if labels_per_dataset[dataset] == 1
            else f"{dataset}, label_bonds {_bonds_text(bonds)}"
        )
        sections += [f"## {heading}", ""]
        if not all(key in found for found in by_group):
            only = names[0] if key in by_group[0] else names[1]
            sections += [f"In `{only}` only, not compared.", ""]
            continue
        rows = (_rows(by_group[0][key]), _rows(by_group[1][key]))
        family = paired_comparisons(*rows)
        m = len(family)
        compared = [c["a"] for c in family if c["kind"] == "row"]
        heads = sorted({k[1] for k in compared if k[0] == "A"})
        found_geometries = _geometries(compared)
        per_geometry: list[tuple[str | None, str]] = (
            [(g, f", geometry `{g}`") for g in found_geometries]
            if len(found_geometries) > 1
            else [(None, "")]
        )
        only_one: list[str] = []
        for name, mine, other in ((names[0], *rows), (names[1], *rows[::-1])):
            alone = sorted(set(mine) - set(other), key=_sort)
            listed = ", ".join(_label(k, geometry=True) for k in alone)
            only_one.append(
                f"in `{name}` {len(alone)} ({listed})" if alone else f"in `{name}` none"
            )
        sections += [
            (
                f"Paired by fold: `{names[0]}` − `{names[1]}` (`--against`).  "
                f"Folds per comparison: {sorted({c['n_folds'] for c in family})}.  Holm "
                f"family: {m} comparisons at α = {ALPHA}, first threshold α/m = "
                f"{_p(ALPHA / m) if m else '–'}; its own, apart from the family of each "
                "file's summary."
            ),
            "",
            (
                "Rows of one file only, not compared: "
                f"{', '.join(only_one) if set(rows[0]) ^ set(rows[1]) else 'none'}."
            ),
            "",
            f"### Every row: `{names[0]}` − `{names[1]}` (MCC, paired by fold)",
            "",
            (
                f"Mean ΔMCC = `{names[0]}` − `{names[1]}` over the folds (exact two-sided "
                "Wilcoxon p and Holm-adjusted p; ✓: at most α)."
            ),
            "",
            paired_row_table(family),
            "",
            f"### A − B: `{names[0]}` − `{names[1]}` (MCC, paired by fold)",
            "",
            (
                f"Mean Δ(A − B) = (A − B in `{names[0]}`) − (A − B in `{names[1]}`) over the "
                "folds (Holm-adjusted p; ✓: at most α)."
            ),
            "",
        ]
        if not heads:
            sections += ["(no arm A rows in both runs)", ""]
        elif not any(k[0] == "B" for k in compared):
            sections += ["(no arm B rows in both runs, so no A − B difference is compared)", ""]
        for head in heads:
            for shape, named in per_geometry:
                b_row: Key = ("B", head, None, None, None)
                if not _grid_cells(family, "A − B", head, b_row, shape):
                    continue
                sections += [
                    f"Head `{head}`{named}:",
                    "",
                    grid_table(family, "A − B", head, b_row, shape),
                    "",
                ]
        if long and any(c["kind"] == "A − B" for c in family):
            sections += [
                "### Every A − B comparison",
                "",
                comparison_table(family, "A − B", geometry=True),
                "",
            ]
    return "\n".join(sections)


def main(
    argv: Sequence[str] | None = None,
    *,
    read: Callable[[Path], list[dict[str, Any]]] = read_records,
) -> str:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[1])
    parser.add_argument(
        "results", type=Path, help="JSON lines of benchmark_rydberg_features.py, or .jsonl.xz"
    )
    parser.add_argument(
        "--permutations", type=int, default=10_000, help="draws of the permutation p-values"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the permutation draws")
    parser.add_argument(
        "--long",
        action="store_true",
        help="also print every comparison as a row: n, W pairs, exact p, its floor, effect",
    )
    parser.add_argument(
        "--against",
        type=Path,
        metavar="OTHER",
        help=(
            "any second run of the same data, seeds and folds (e.g. the ideal run against a "
            "device run): print, in place of the summary, results − OTHER of every row and "
            "every A − B difference, paired by fold, as a Holm family of its own"
        ),
    )
    args = parser.parse_args(argv)
    if args.against is None:
        text = summarise(
            read(args.results), permutations=args.permutations, seed=args.seed, long=args.long
        )
    else:
        text = summarise_paired(
            read(args.results),
            read(args.against),
            names=(str(args.results), str(args.against)),
            long=args.long,
        )
    print(text)
    return text


if __name__ == "__main__":
    main()
