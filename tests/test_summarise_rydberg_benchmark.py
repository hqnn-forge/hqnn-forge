"""
tests/test_summarise_rydberg_benchmark.py
=========================================
``examples/summarise_rydberg_benchmark.py`` (#502): the statistics behind the
tables of ``docs/results/rydberg-features-benchmark.md``.

The t quantiles are checked against tabulated values, the Wilcoxon p-value of
a comparison won in every one of 13 folds against its exact floor ``2/2^13``,
and the Holm family against :func:`holm_correction` called directly.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from hqnn_forge.evaluation import holm_correction

ROOT = Path(__file__).resolve().parent.parent


def _script() -> ModuleType:
    path = ROOT / "examples" / "summarise_rydberg_benchmark.py"
    spec = importlib.util.spec_from_file_location("summarise_rydberg_benchmark", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


summary = _script()

N_FOLDS = 13
MEASURES = {
    "n_samples": 10,
    "n_features": 4,
    "distance_ratio": 1.0,
    "fisher_ratio": 0.5,
    "effective_rank": 3.0,
    "kernel_alignment": 0.1,
}


def _line(
    arm: str,
    head: str,
    fold: int,
    mcc: float,
    *,
    v: float | None = None,
    gamma: float | None = None,
    reused: float | None = None,
    **measures: float,
) -> dict[str, Any]:
    return {
        "dataset": "toy",
        "arm": arm,
        "head": head,
        "v_over_omega": v,
        "gamma_over_omega": gamma,
        "fold": fold,
        "reused_from_v_over_omega": reused,
        "mcc": mcc,
        "pr_auc": 0.5,
        "feature_dim": 4,
        "n_parameters": 5,
        "feature_seconds": 0.0 if reused is not None else 1.0,
        "train_seconds": 0.1,
        "separation": {"train": {**MEASURES, **measures}, "test": dict(MEASURES)},
    }


def _records() -> list[dict[str, Any]]:
    """A at two V/Ω and one γ/Ω, B (computed at the first V/Ω, reused at the second), C."""
    rng = np.random.default_rng(1)
    records = []
    for fold in range(N_FOLDS):
        base = float(rng.uniform(0.0, 0.2))
        # A wins every fold at V/Ω = 1 and is indistinguishable from B at V/Ω = 10.
        records.append(
            _line("A", "linear", fold, base + 0.3 + 0.01 * fold, v=1.0, gamma=0.0, fisher_ratio=2)
        )
        records.append(
            _line("A", "linear", fold, base + (-1) ** fold * 0.01 * (fold + 1), v=10.0, gamma=0.0)
        )
        records.append(_line("B", "linear", fold, base, v=1.0, gamma=0.0))
        records.append(_line("B", "linear", fold, base, v=10.0, gamma=0.0, reused=1.0))
        records.append(_line("C", "linear", fold, base + 0.05))
        records.append(_line("C", "mlp", fold, base + 0.05))
    return records


@pytest.mark.parametrize(
    ("df", "expected"), [(1, 12.706205), (4, 2.776445), (12, 2.178813), (30, 2.042272)]
)
def test_t_quantile_matches_tables(df: int, expected: float) -> None:
    assert summary.t_quantile(0.975, df) == pytest.approx(expected, abs=1e-5)


def test_interval_is_the_t_interval() -> None:
    mean, sd, low, high = summary.interval([1.0, 2.0, 3.0])
    half = 4.302653 / math.sqrt(3)
    assert (mean, sd) == pytest.approx((2.0, 1.0))
    assert (low, high) == pytest.approx((2.0 - half, 2.0 + half), abs=1e-5)


def test_spearman_of_a_monotone_map_is_one_and_ties_average() -> None:
    rho, n, p = summary.spearman([1, 2, 3, 4, 5], [1, 4, 9, 16, 25], permutations=999, seed=0)
    assert (rho, n) == (pytest.approx(1.0), 5)
    # Only the identity and nothing else reaches |rho| = 1 among the 120 orders but its
    # reverse, so about 2/120 of the draws plus the observed one.
    assert p == pytest.approx((1 + 999 * 2 / 120) / 1000, abs=0.02)
    assert summary._ranks(np.array([3.0, 1.0, 3.0])).tolist() == [2.5, 1.0, 2.5]


def test_b_lines_reused_across_v_count_once() -> None:
    rows = summary._rows(_records())
    b = rows[("B", "linear", None, None, 0.0)]
    assert len(b) == N_FOLDS
    assert all(r["reused_from_v_over_omega"] is None for r in b.values())


def _score_cells(text: str, row: str) -> list[str]:
    """The cells of the scores row that starts with ``row``, e.g. ``"| A | linear | 1 | 0 |"``."""
    (line,) = [line for line in text.splitlines() if line.startswith(row)]
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_scores_add_the_feature_seconds_of_the_tuning_folds() -> None:
    """
    #785: once a line records ``tuning["feature_seconds"]``, the scores table has a
    ``total feature s`` column after ``feature s``, the mean over the row's folds of
    ``feature_seconds + Σ_j tuning["feature_seconds"][j]``; arm B's from its computed
    lines, as ``feature s`` is.  A line without tuning adds nothing, and a row with a line
    from before #785 (``tuning`` without the field) shows ``–``.  Without such a line the
    table has no such column.
    """
    records = _records()  # feature_seconds 1.0, 0.0 on the reused B lines; no "tuning"
    plain = summary.summarise(records, permutations=99)
    assert "total feature s" not in plain
    for r in records:
        fold = r["fold"]
        if r["arm"] == "A" and r["v_over_omega"] == 1.0:
            # 1 + 0.25 + 0.25 · fold: mean 1.25 + 0.25 · 6 = 2.75 over folds 0 … 12
            r["tuning"] = {"feature_seconds": [0.25, 0.25 * fold]}
        elif r["arm"] == "A":
            r["tuning"] = {"feature_seconds": [1.0]} if fold else {"scores": [0.5]}
        elif r["arm"] == "B":
            # the computed line: 1 + 2 + 1 = 4; a reused one carries the same tuning seconds
            r["tuning"] = {"feature_seconds": [2.0, 1.0]}
        elif r["head"] == "linear":
            r["tuning"] = None
    text = summary.summarise(records, permutations=99)
    assert "| dim | params | feature s | total feature s | fit s |" in text
    assert "\n|" + "---|" * 14 + "\n" in text
    # cells: ..., dim, params, feature s, total feature s, fit s
    assert _score_cells(text, "| A | linear | 1 | 0 |")[-3:] == ["1.00", "2.75", "0.10"]
    assert _score_cells(text, "| A | linear | 10 | 0 |")[-3:] == ["1.00", "–", "0.10"]
    assert _score_cells(text, "| B | linear | – | 0 |")[-3:] == ["1.00", "4.00", "0.10"]
    assert _score_cells(text, "| C | linear |")[-3:] == ["1.00", "1.00", "0.10"]
    assert _score_cells(text, "| C | mlp |")[-3:] == ["1.00", "1.00", "0.10"]

    def outside_scores(text: str) -> str:
        above, scores = text.split("### Scores", 1)
        return above + scores.split("### A against B", 1)[1]

    assert outside_scores(text) == outside_scores(plain)  # only the scores table changes


def test_comparisons_form_one_holm_family() -> None:
    family = summary.comparisons(summary._rows(_records()))
    # A − B at two grid points; A at two, B at one, each against two baselines.
    assert [c["kind"] for c in family].count("A − B") == 2
    assert [c["kind"] for c in family].count("arm − baseline") == (2 + 1) * 2
    raw = [c["p"] for c in family]
    assert [c["p_holm"] for c in family] == pytest.approx(holm_correction(raw).tolist())
    won = next(c for c in family if c["kind"] == "A − B" and c["a"][3] == 1.0)
    # Won in all 13 folds: the exact two-sided floor, 2/2^13, and it survives Holm over 8.
    assert won["n_pairs"] == N_FOLDS
    assert won["p"] == pytest.approx(2 / 2**N_FOLDS)
    assert won["min_p"] == pytest.approx(2 / 2**N_FOLDS)
    assert won["effect"] == pytest.approx(1.0)
    assert won["p_holm"] == pytest.approx(len(family) * 2 / 2**N_FOLDS)


def test_a_tie_in_every_fold_is_undefined_and_counts_as_one() -> None:
    records = [r for r in _records() if r["arm"] in ("A", "B") and r["v_over_omega"] == 1.0]
    for r in records:
        if r["arm"] == "A":
            r["mcc"] = next(
                b["mcc"] for b in records if b["arm"] == "B" and b["fold"] == r["fold"]
            )
    (only,) = summary.comparisons(summary._rows(records))
    assert math.isnan(only["p"]) and only["n_pairs"] == 0
    assert only["p_holm"] == 1.0


def test_tracking_pairs_a_minus_b_of_measure_and_mcc_per_grid_point() -> None:
    """ρ is +1 where A − B of a measure rises with A − B of MCC, −1 where it falls."""
    records = []
    for fold in range(N_FOLDS):
        records.append(_line("B", "linear", fold, 0.1, v=1.0, gamma=0.0))
        for k, v in enumerate((1.0, 3.0, 10.0, 30.0)):
            # ΔMCC = 0.1 k; ΔFisher = (1 + k) − 0.5 rises with it, Δrank = −0.5 k falls.
            records.append(
                _line(
                    "A",
                    "linear",
                    fold,
                    0.1 + 0.1 * k,
                    v=v,
                    gamma=0.0,
                    fisher_ratio=1.0 + k,
                    effective_rank=3.0 - 0.5 * k,
                )
            )
    text = summary.mechanism_tables(
        summary._rows(records), part="train", permutations=99, seed=0, heads=["linear"]
    )
    assert "| linear | fisher_ratio | 1.00 | 4 |" in text
    assert "| linear | effective_rank | -1.00 | 4 |" in text


def test_summarise_prints_the_tracking_correlation() -> None:
    text = summary.summarise(_records(), permutations=99)
    assert "Holm family: 8 comparisons" in text
    # The A − B grid: ΔMCC 0.36 over the 13 folds, Holm p 8 · 2/2^13, significant.
    assert "| 1 | +0.360 (0.0020 ✓) |" in text
    # Two grid points are too few for a rank correlation: it is reported as missing, with n.
    assert "| linear | fisher_ratio | – | 2 | – |" in text
    # The Fisher ratio of A at V/Ω = 1 (2 in every fold) beside that of B (0.5).
    assert "| 1 | 0 | 1.000 | 1.000 | 2.000 | 0.500 |" in text


# ---------------------------------------------------------------------------
# A group without a classical baseline (#830)
# ---------------------------------------------------------------------------

#: Six folds of arm B, and arm A at two grid points as B plus a difference per fold: at
#: ``V/Ω = 1`` the differences of :func:`test_a_hand_built_difference_and_its_exact_p_are_reproduced`
#: (ranks of ``|d|`` 5, 1, 3, 4, 2, 6, the one negative of rank 1: ``p = 2 · 2/2^6 = 1/16``),
#: at ``V/Ω = 10`` six positive ones (``p = 2/2^6 = 1/32``).
NO_C_B = [0.10, 0.12, 0.08, 0.11, 0.09, 0.10]
NO_C_D1 = [0.05, -0.01, 0.03, 0.04, 0.02, 0.06]
NO_C_D10 = [0.11, 0.12, 0.13, 0.14, 0.15, 0.16]


def _without_c() -> list[dict[str, Any]]:
    """Arms A and B only, as a run with ``--arms A B``: no baseline row."""
    return (
        _six_folds("A", [b + d for b, d in zip(NO_C_B, NO_C_D1, strict=True)], v=1.0, gamma=0.0)
        + _six_folds(
            "A", [b + d for b, d in zip(NO_C_B, NO_C_D10, strict=True)], v=10.0, gamma=0.0
        )
        + _six_folds("B", NO_C_B, v=1.0, gamma=0.0)
    )


def _empty_tables(text: str) -> list[int]:
    """The line numbers of every Markdown table separator (``|---|…``) with no row under it."""
    lines = text.splitlines()
    return [
        n
        for n, line in enumerate(lines)
        if line.startswith("|---") and not (n + 1 < len(lines) and lines[n + 1].startswith("|"))
    ]


def _section(text: str, heading: str) -> str:
    """The body under the one line ``heading`` of ``text``, up to the next ``###`` heading."""
    heading += "\n\n"
    assert text.count(heading) == 1
    return text.split(heading, 1)[1].split("\n### ", 1)[0]


def _baseline_section(text: str) -> str:
    """The body of *Every arm against the classical baselines*, up to the next ``###`` heading."""
    return _section(text, "### Every arm against the classical baselines (MCC, paired by fold)")


def test_a_file_without_arm_c_says_so_in_one_line_and_prints_no_empty_table() -> None:
    """
    #830: a group of arms A and B only has no baseline row, so the section of the baselines
    is the one line that says so, and no table is printed without rows, with ``--long`` too.
    Its Holm family is A − B only, as before: ``m = 2``, raw ``p`` ``1/16`` and ``1/32``
    (:data:`NO_C_D1`, :data:`NO_C_D10`), so Holm gives ``2 · 1/32 = 1/16`` to the smaller
    and ``max(1/16, 1 · 1/16) = 1/16`` to the larger; both are checked against the sign-flip
    enumeration :func:`_signed_rank_p` and :func:`_holm` as well.
    """
    records = _without_c()
    family = summary.comparisons(summary._rows(records))
    assert [(c["kind"], c["a"][3]) for c in family] == [("A − B", 1.0), ("A − B", 10.0)]
    assert [c["p"] for c in family] == pytest.approx([1 / 16, 1 / 32])
    assert [c["p_holm"] for c in family] == pytest.approx([1 / 16, 1 / 16])
    brute = np.array([_signed_rank_p(np.array(d)) for d in (NO_C_D1, NO_C_D10)], dtype=np.float64)
    assert brute.tolist() == pytest.approx([1 / 16, 1 / 32])
    assert [c["p_holm"] for c in family] == pytest.approx(_holm(brute).tolist())

    for long in (False, True):
        text = summary.summarise(records, permutations=99, long=long)
        assert "Holm family: 2 comparisons at α = 0.05, first threshold α/m = 0.0250." in text
        assert "| 1 | +0.032 (0.0625) |" in text and "| 10 | +0.135 (0.0625) |" in text
        assert _baseline_section(text) == (
            "(no arm C lines, so no arm is compared with a classical baseline)\n"
        )
        assert "against C/" not in text and "The other arms" not in text
        assert _empty_tables(text) == []
    # --long: the A − B rows, and no table of arm − baseline comparisons.
    assert text.count("| comparison | against |") == 1
    assert "| A/linear V/Ω=1 γ/Ω=0 | B/linear γ/Ω=0 | 6 | +0.032 | 6 | 0.0625 |" in text


def test_one_baseline_prints_only_its_grids_and_column() -> None:
    """
    #830: with C/linear but no C/mlp, the section prints the grids against C/linear only and
    the other arms against it only, no grid or column of the missing baseline.  C scores 0 in
    every fold, so A at both grid points and B beat it in all six (``p = 1/32`` each), and the
    family is ``m = 5``: raw ``1/16, 1/32, 1/32, 1/32, 1/32``, Holm ``5 · 1/32`` for the four
    smallest and ``max(5/32, 1 · 1/16) = 5/32`` for the last.
    """
    records = _without_c() + _six_folds("C", [0.0] * 6)
    family = summary.comparisons(summary._rows(records))
    assert [(c["kind"], c["a"][0], c["b"][0]) for c in family] == [
        ("A − B", "A", "B"),
        ("arm − baseline", "A", "C"),
        ("A − B", "A", "B"),
        ("arm − baseline", "A", "C"),
        ("arm − baseline", "B", "C"),
    ]
    assert [c["p"] for c in family] == pytest.approx([1 / 16] + [1 / 32] * 4)
    assert [c["p_holm"] for c in family] == pytest.approx([5 / 32] * 5)
    text = summary.summarise(records, permutations=99, long=True)
    assert "Holm family: 5 comparisons" in text
    assert _baseline_section(text) == (
        "Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α).\n\n"
        "Arm A, head `linear`, against C/linear:\n\n"
        "| V/Ω | γ/Ω = 0 |\n|---|---|\n| 1 | +0.132 (0.1562) |\n| 10 | +0.235 (0.1562) |\n\n"
        "The other arms:\n\n"
        "| arm | against C/linear |\n|---|---|\n| B/linear γ/Ω=0 | +0.100 (0.1562) |\n"
    )
    assert "C/mlp" not in text
    assert _empty_tables(text) == []


def test_a_head_missing_from_one_geometry_prints_no_empty_baseline_grid() -> None:
    """
    #830: with both baselines, a head that arm A has in one geometry only (here ``mlp`` in the
    chain, not on the 2 × 2 grid) has no cell against a baseline in the other, so that grid is
    left out and every other one printed: of the 2 heads × 2 baselines × 2 geometries, the 6
    with cells, each with its 2 ``V/Ω`` rows, 12 rows for the 12 arm A − baseline comparisons.
    """
    records = _two_geometries() + [
        {**r, "head": "mlp"} for r in _records() if r["arm"] in ("A", "B")
    ]
    family = summary.comparisons(summary._rows(records))
    a_against_c = [c for c in family if c["kind"] == "arm − baseline" and c["a"][0] == "A"]
    assert len(a_against_c) == 12
    section = _baseline_section(summary.summarise(records, permutations=99))
    assert [line for line in section.splitlines() if line.startswith("Arm A")] == [
        f"Arm A, head `{head}`, geometry `{shape}`, against {base}:"
        for head, base, shape in [
            ("linear", "C/linear", "chain"),
            ("linear", "C/linear", "grid-2x2"),
            ("linear", "C/mlp", "chain"),
            ("linear", "C/mlp", "grid-2x2"),
            ("mlp", "C/linear", "chain"),
            ("mlp", "C/mlp", "chain"),
        ]
    ]
    assert sum(line.startswith(("| 1 |", "| 10 |")) for line in section.splitlines()) == 12
    assert _empty_tables(section) == []


# ---------------------------------------------------------------------------
# A group without arm B (#843)
# ---------------------------------------------------------------------------

#: The section *A against B* of a group without arm B, its one line in place of the grids.
NO_B_LINE = "(no arm B lines, so no A − B difference is compared)\n"


def _without_b() -> list[dict[str, Any]]:
    """:func:`_records` without its B lines, as a run with ``--arms A C``: no A − B cell."""
    return [r for r in _records() if r["arm"] != "B"]


def test_a_file_without_arm_b_says_so_in_one_line_and_prints_no_empty_table() -> None:
    """
    #843: a group of arms A and C only has no B row, so the section *A against B* is the one
    line that says so, and no table is printed without rows, with ``--long`` too.

    Its Holm family is what it was before: arm A against each baseline only, ``m = 4``.
    Per fold ``k``, C scores ``base_k + 0.05`` (both heads alike) and A ``base_k + 0.3 +
    0.01 k`` at ``V/Ω = 1``, ``base_k + (−1)^k · 0.01 (k + 1)`` at ``V/Ω = 10``.  So

    * A at ``V/Ω = 1`` − C is ``0.25 + 0.01 k > 0`` in all 13 folds: mean ``0.31``,
      ``p = 2/2^13``;
    * A at ``V/Ω = 10`` − C is ``(−1)^k · 0.01 (k + 1) − 0.05``: 0 at ``k = 4`` (dropped),
      and of the other 12 the positive ones are ``0.02, 0.04, 0.06, 0.08`` (``k = 6, 8, 10,
      12``) beside the negative ``0.04, 0.07, 0.02, 0.09, 0.11, 0.13, 0.15, 0.17``; the
      ``|d|`` ``0.02`` and ``0.04`` are tied in pairs (ranks 1.5, 3.5), so ``W+ = 1.5 + 3.5
      + 5 + 7 = 17`` of 78, mean ``−0.58/13``, and the sign enumeration
      (:func:`_signed_rank_p`) finds ``p = 181/2048``.

    Holm over ``(2/2^13, 2/2^13, 181/2048, 181/2048)``: ``4 · 2/2^13 = 2^−10`` for the two
    smallest and ``2 · 181/2048 = 181/1024`` for the others.
    """
    records = _without_b()
    family = summary.comparisons(summary._rows(records))
    assert [(c["kind"], c["a"][3], c["b"][:2]) for c in family] == [
        ("arm − baseline", 1.0, ("C", "linear")),
        ("arm − baseline", 1.0, ("C", "mlp")),
        ("arm − baseline", 10.0, ("C", "linear")),
        ("arm − baseline", 10.0, ("C", "mlp")),
    ]
    by_fold = {(r["arm"], r["v_over_omega"], r["head"], r["fold"]): r["mcc"] for r in records}
    diffs = [
        np.array(
            [
                by_fold[("A", v, "linear", k)] - by_fold[("C", None, head, k)]
                for k in range(N_FOLDS)
            ]
        )
        for v in (1.0, 10.0)
        for head in ("linear", "mlp")
    ]
    brute = np.array([_signed_rank_p(d) for d in diffs])
    assert brute.tolist() == pytest.approx([2 / 2**N_FOLDS] * 2 + [181 / 2048] * 2)
    assert [c["p"] for c in family] == pytest.approx(brute.tolist())
    assert [c["n_pairs"] for c in family] == [13, 13, 12, 12]
    assert [c["mean_diff"] for c in family] == pytest.approx([0.31] * 2 + [-0.58 / 13] * 2)
    assert [c["p_holm"] for c in family] == pytest.approx([2**-10] * 2 + [181 / 1024] * 2)
    assert [c["p_holm"] for c in family] == pytest.approx(_holm(brute).tolist())

    for long in (False, True):
        text = summary.summarise(records, permutations=99, long=long)
        assert "Holm family: 4 comparisons at α = 0.05, first threshold α/m = 0.0125." in text
        assert _section(text, "### A against B (MCC, paired by fold)") == NO_B_LINE
        assert "Head `" not in text and "B/linear" not in text
        assert _empty_tables(text) == []
        # The baselines print as before.
        assert (
            _baseline_section(text).count("| 1 | +0.310 (9.77e-04 ✓) |\n| 10 | -0.045 (0.1768) |")
            == 2
        )
    # --long: the arm − baseline rows, and no table of A − B comparisons.
    assert _section(text, "### Every comparison") == (
        "| comparison | against | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb "
        "|\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| A/linear V/Ω=1 γ/Ω=0 | C/linear | 13 | +0.310 | 13 | 2.44e-04 | 2.44e-04 | "
        "9.77e-04 **✓** | +1.00 |\n"
        "| A/linear V/Ω=1 γ/Ω=0 | C/mlp | 13 | +0.310 | 13 | 2.44e-04 | 2.44e-04 | "
        "9.77e-04 **✓** | +1.00 |\n"
        "| A/linear V/Ω=10 γ/Ω=0 | C/linear | 13 | -0.045 | 12 | 0.0884 | 4.88e-04 | "
        "0.1768 | -0.56 |\n"
        "| A/linear V/Ω=10 γ/Ω=0 | C/mlp | 13 | -0.045 | 12 | 0.0884 | 4.88e-04 | "
        "0.1768 | -0.56 |\n"
    )


def test_a_file_of_arm_a_only_prints_no_comparison_heading_with_long() -> None:
    """
    #843: arm A alone has no comparison at all (``m = 0``), so with ``--long`` there is no
    table under *Every comparison*, and the heading is left out with its tables, as the
    caption *The other arms* is without its table (#830).
    """
    records = [r for r in _records() if r["arm"] == "A"]
    assert summary.comparisons(summary._rows(records)) == []
    text = summary.summarise(records, permutations=99, long=True)
    assert "Holm family: 0 comparisons at α = 0.05, first threshold α/m = –." in text
    assert _section(text, "### A against B (MCC, paired by fold)") == NO_B_LINE
    assert "### Every comparison" not in text
    assert _empty_tables(text) == []


def test_a_head_missing_from_one_geometry_prints_no_empty_a_minus_b_grid() -> None:
    """
    #843: with arm B, a head that arm A has in one geometry only (``mlp`` in the chain, not
    on the 2 × 2 grid) has no A − B cell in the other, so that grid is left out and the
    other three printed, each with its two ``V/Ω`` rows: 6 rows for the 6 A − B
    comparisons.  The same holds for the A − B grids of ``--against``.  With arm B in the
    file (in both runs), the grids keep their caption, and no line of a group without arm
    B is printed beside them.
    """
    records = _two_geometries() + [
        {**r, "head": "mlp"} for r in _records() if r["arm"] in ("A", "B")
    ]
    family = summary.comparisons(summary._rows(records))
    assert [c["kind"] for c in family].count("A − B") == 6
    expected = [
        "Head `linear`, geometry `chain`:",
        "Head `linear`, geometry `grid-2x2`:",
        "Head `mlp`, geometry `chain`:",
    ]
    paired = summary.summarise_paired(records, records, names=("x", "y"))
    for text, heading, caption in (
        (
            summary.summarise(records, permutations=99),
            "### A against B (MCC, paired by fold)",
            "Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).",
        ),
        (
            paired,
            "### A − B: `x` − `y` (MCC, paired by fold)",
            (
                "Mean Δ(A − B) = (A − B in `x`) − (A − B in `y`) over the folds "
                "(Holm-adjusted p; ✓: at most α)."
            ),
        ),
    ):
        section = _section(text, heading)
        assert [
            line for line in section.splitlines() if line and not line.startswith(("Head", "|"))
        ] == [caption]
        assert [line for line in section.splitlines() if line.startswith("Head")] == expected
        assert sum(line.startswith(("| 1 |", "| 10 |")) for line in section.splitlines()) == 6
        assert _empty_tables(section) == []


# ---------------------------------------------------------------------------
# Separation measures of a group without arm B (#854)
# ---------------------------------------------------------------------------

#: The heading of the section of the separation measures.
SEPARATION = "### Separation measures (real rows of the training part, mean over folds)"
#: The line of a group without arm B in place of the table of rank correlations.
NO_B_CORRELATION_LINE = "(no arm B lines, so no A − B difference is correlated)"
#: Arm A's measures of :func:`_records` alone: the ``MEASURES`` of every line, but a Fisher
#: ratio of 2 at ``V/Ω = 1``.
A_MEASURES = (
    "| V/Ω | γ/Ω | distance_ratio A | fisher_ratio A | effective_rank A | kernel_alignment A |\n"
    "|---|---|---|---|---|---|\n"
    "| 1 | 0 | 1.000 | 2.000 | 3.000 | 0.100 |\n"
    "| 10 | 0 | 1.000 | 0.500 | 3.000 | 0.100 |\n"
)


def test_a_file_without_arm_b_prints_arm_a_measures_and_one_line_for_the_correlations() -> None:
    """
    #854: a group of arms A and C only has no B row, so the separation measures are arm A's
    alone, with no ``… B`` column, and one line takes the place of the table of rank
    correlations, which would hold a row ``| – | 0 | – |`` per head and measure: no grid
    point has an A − B difference to correlate.  ``--long`` does not change the section.
    """
    for long in (False, True):
        text = summary.summarise(_without_b(), permutations=99, long=long)
        assert _section(text, SEPARATION) == f"{A_MEASURES}\n{NO_B_CORRELATION_LINE}\n"
        assert "Spearman" not in text and "| linear | distance_ratio |" not in text
        assert " B |" not in _section(text, SEPARATION)
        assert _empty_tables(text) == []


def test_two_geometries_without_arm_b_print_the_line_under_each_geometry() -> None:
    """
    #854: with arm A in two geometries and no B row, each geometry's table of arm A's
    measures is followed by the line, in place of the table of correlations it had there.
    The grid's lines are the chain's (only their MCC differs), so are their measures.
    """
    records = [r for r in _two_geometries() if r["arm"] != "B"]
    text = summary.summarise(records, permutations=99)
    assert _section(text, SEPARATION) == "".join(
        f"Geometry `{shape}`:\n\n{A_MEASURES}\n{NO_B_CORRELATION_LINE}\n\n"
        for shape in ("chain", "grid-2x2")
    ).removesuffix("\n")
    assert "Spearman" not in text
    assert _empty_tables(text) == []


def test_a_file_with_arm_b_still_prints_its_b_columns_and_correlation_rows() -> None:
    """
    #854: with arm B in the group, the section is what it was: the measures of A and B side
    by side (B's are the plain ``MEASURES``, its Fisher ratio 0.5), and per head and measure
    a correlation row over the 2 grid points, too few for a rank correlation (``–``), with
    ``--long`` too; the line of a group without arm B is not printed.
    """
    for long in (False, True):
        text = summary.summarise(_records(), permutations=99, long=long)
        assert _section(text, SEPARATION) == (
            "| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | "
            "fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | "
            "kernel_alignment B |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n"
            "| 1 | 0 | 1.000 | 1.000 | 2.000 | 0.500 | 3.000 | 3.000 | 0.100 | 0.100 |\n"
            "| 10 | 0 | 1.000 | 1.000 | 0.500 | 0.500 | 3.000 | 3.000 | 0.100 | 0.100 |\n"
            "\n"
            "| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |\n"
            "|---|---|---|---|---|\n"
            "| linear | distance_ratio | – | 2 | – |\n"
            "| linear | fisher_ratio | – | 2 | – |\n"
            "| linear | effective_rank | – | 2 | – |\n"
            "| linear | kernel_alignment | – | 2 | – |\n"
        )
        assert NO_B_CORRELATION_LINE not in text


# ---------------------------------------------------------------------------
# Separation measures of a head of arm A without a B row at its grid points (#861)
# ---------------------------------------------------------------------------

#: The header of the table of A's and B's measures.
AB_HEADER = (
    "| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | "
    "effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)
#: Arm A's measures of :func:`_records` per ``V/Ω``, in the order of ``MEASURES``: the
#: ``MEASURES`` of every line, but a Fisher ratio of 2 at ``V/Ω = 1``.
A_ROWS = (
    ("1", ("1.000", "2.000", "3.000", "0.100")),
    ("10", ("1.000", "0.500", "3.000", "0.100")),
)
#: Arm B's measures of :func:`_records` (the plain ``MEASURES``), and none.
B_PLAIN = ("1.000", "0.500", "3.000", "0.100")
B_NONE = ("–", "–", "–", "–")
#: The header of the table of rank correlations.
CORRELATION_HEADER = (
    "| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |\n"
    "|---|---|---|---|---|\n"
)


def _ab_measures(
    b: tuple[str, ...], a_rows: tuple[tuple[str, tuple[str, ...]], ...] = A_ROWS
) -> str:
    """The table of ``a_rows`` (by default A's measures of :func:`_records`) beside ``b``."""
    return AB_HEADER + "".join(
        f"| {v} | 0 | " + " | ".join(x for pair in zip(a, b, strict=True) for x in pair) + " |\n"
        for v, a in a_rows
    )


def _correlations(head: str) -> str:
    """The four rows of ``head`` over the 2 grid points of :func:`_records`, too few for ρ."""
    return "".join(
        f"| {head} | {m} | – | 2 | – |\n"
        for m in ("distance_ratio", "fisher_ratio", "effective_rank", "kernel_alignment")
    )


def _no_b_line(head: str) -> str:
    """The line in place of the correlation rows of a head without a B row at its grid points."""
    return (
        f"(no arm B lines of head {head} at its grid points, so no A − B difference is correlated)"
    )


def _b_for_mlp_only() -> list[dict[str, Any]]:
    """:func:`_records` with arm A for the heads ``linear`` and ``mlp``, and B for ``mlp`` only."""
    records: list[dict[str, Any]] = []
    for r in _records():
        if r["arm"] == "A":
            records += [r, {**r, "head": "mlp"}]
        else:
            records.append({**r, "head": "mlp"} if r["arm"] == "B" else r)
    return records


def test_a_head_without_b_gets_one_line_and_b_measures_come_from_a_head_that_has_them() -> None:
    """
    #861, B for one head only: arm A has ``linear`` and ``mlp``, arm B ``mlp`` only.  B's
    measures at ``γ/Ω = 0`` are read from its ``mlp`` lines (the plain ``MEASURES``), not
    ``–`` for want of a ``linear`` line; ``mlp`` keeps its correlation rows over its 2 grid
    points, and ``linear``, with no B line of its own at either, gets one line in place of
    its rows, which read ``| – | 0 | – |``.  ``--long`` does not change the section.
    """
    for long in (False, True):
        text = summary.summarise(_b_for_mlp_only(), permutations=99, long=long)
        assert _section(text, SEPARATION) == (
            f"{_ab_measures(B_PLAIN)}\n{CORRELATION_HEADER}{_correlations('mlp')}\n"
            f"{_no_b_line('linear')}\n"
        )
        assert "| 0 | – |" not in text
        assert _empty_tables(text) == []


def test_b_at_no_grid_point_of_arm_a_prints_dashes_for_b_and_one_line_per_head() -> None:
    """
    #861, B at a ``γ/Ω`` where arm A has no grid point (5 against A's 0): no head of B has
    A's grid points, so B's columns stay ``–``, and with no head left to correlate no table
    of rank correlations is printed, only one line per head of arm A, in its order.
    """
    b_elsewhere = [{**r, "gamma_over_omega": 5.0} if r["arm"] == "B" else r for r in _records()]
    two_heads = b_elsewhere + [{**r, "head": "mlp"} for r in b_elsewhere if r["arm"] == "A"]
    for records, heads in ((b_elsewhere, ["linear"]), (two_heads, ["linear", "mlp"])):
        text = summary.summarise(records, permutations=99)
        lines = "\n\n".join(_no_b_line(head) for head in heads)
        assert _section(text, SEPARATION) == f"{_ab_measures(B_NONE)}\n{lines}\n"
        assert "Spearman" not in text
        assert _empty_tables(text) == []


def test_b_measures_are_read_from_the_heads_of_a_in_order_then_the_other_heads_of_b() -> None:
    """
    #861: every head of a B line carries the same measures in a run of the runner, so which
    head they are read from matters only for lines put together by hand.  The order is
    stated in :func:`mechanism_tables`: the heads of arm A in their order (``linear``, then
    ``mlp``), then B's other heads sorted.  Each head here gets its own Fisher ratio.
    """
    a_lines = [x for r in _records() if r["arm"] == "A" for x in (r, {**r, "head": "mlp"})]

    def b(head: str, fisher: float) -> list[dict[str, Any]]:
        train = {**MEASURES, "fisher_ratio": fisher}
        return [
            {**r, "head": head, "separation": {"train": train, "test": dict(MEASURES)}}
            for r in _records()
            if r["arm"] == "B"
        ]

    for b_lines, fisher in (
        (b("mlp", 0.25) + b("linear", 0.5), "0.500"),
        (b("zeta", 0.125) + b("mlp", 0.25), "0.250"),
        (b("zeta", 0.125) + b("hybrid", 0.75), "0.750"),
    ):
        text = summary.mechanism_tables(
            summary._rows(a_lines + b_lines),
            part="train",
            permutations=99,
            seed=0,
            heads=["linear", "mlp"],
        )
        assert text.startswith(_ab_measures(("1.000", fisher, "3.000", "0.100")))


def test_a_head_missing_from_one_geometry_has_no_correlation_rows_there() -> None:
    """
    #861: a head that arm A has in the chain only (``mlp``) has no grid point on the 2 × 2
    grid, so there it gets neither correlation rows (which read ``| – | 0 | – |``) nor the
    line, as #843 leaves out its A − B grid there; in the chain it keeps its rows.
    """
    records = _two_geometries() + [
        {**r, "head": "mlp"} for r in _records() if r["arm"] in ("A", "B")
    ]
    text = summary.summarise(records, permutations=99)
    bodies = (
        ("chain", f"{_correlations('linear')}{_correlations('mlp')}"),
        ("grid-2x2", _correlations("linear")),
    )
    assert _section(text, SEPARATION) == "".join(
        f"Geometry `{shape}`:\n\n{_ab_measures(B_PLAIN)}\n{CORRELATION_HEADER}{rows}\n"
        for shape, rows in bodies
    ).removesuffix("\n")
    assert "| 0 | – |" not in text


# ---------------------------------------------------------------------------
# Separation measures of arm A when its first head lacks a grid point (#863)
# ---------------------------------------------------------------------------


def test_a_measures_come_from_a_head_that_has_the_grid_point_in_each_geometry() -> None:
    """
    #863: :func:`_two_geometries` with the 2 × 2 grid's A lines and every B line moved to
    ``mlp``, so ``linear`` (the first head) is in the chain only and ``mlp`` on the grid
    only.  On the grid, arm A's measures are read from ``mlp``, the head that has its grid
    points, where reading them from ``linear`` raised ``KeyError``.  The grid's lines are
    the chain's but for their MCC, so both geometries print :data:`A_ROWS` for arm A beside
    B's plain ``MEASURES``.  In the chain, ``linear`` has no B line of its own and gets the
    line of #861; on the grid, ``mlp`` gets its rows over its 2 grid points.  ``--long``
    does not change the section.
    """
    records = [
        {**r, "head": "mlp"} if r["arm"] == "B" or (r["arm"] == "A" and "geometry" in r) else r
        for r in _two_geometries()
    ]
    for long in (False, True):
        text = summary.summarise(records, permutations=99, long=long)
        assert _section(text, SEPARATION) == (
            f"Geometry `chain`:\n\n{_ab_measures(B_PLAIN)}\n{_no_b_line('linear')}\n\n"
            f"Geometry `grid-2x2`:\n\n{_ab_measures(B_PLAIN)}\n"
            f"{CORRELATION_HEADER}{_correlations('mlp')}"
        )
        assert "| 0 | – |" not in text
        assert _empty_tables(text) == []


def test_a_measures_are_read_from_the_heads_of_a_in_order_then_its_other_heads() -> None:
    """
    #863, one geometry: ``linear`` has arm A at ``V/Ω = 1`` only (Fisher ratio 2, as in
    :func:`_records`), ``mlp`` at both ``V/Ω`` with a Fisher ratio of 0.125.  Each grid
    point's measures come from the first head of ``heads`` that has it, else, as for B's
    (#861), from the first other head of arm A in sorted order: with ``heads`` ``linear``,
    ``mlp`` the row of ``V/Ω = 1`` is ``linear``'s and that of ``V/Ω = 10`` ``mlp``'s;
    with ``mlp`` first both are ``mlp``'s; with ``linear`` alone, ``V/Ω = 10`` falls back
    to ``mlp``, not to ``rf`` (Fisher ratio 0.25 at ``V/Ω = 10`` only, its lines first),
    which sorts after it.  Reading every row from ``heads[0]`` raised ``KeyError`` in the
    first and third case.
    """
    a = [r for r in _records() if r["arm"] == "A"]
    mlp_train = {**MEASURES, "fisher_ratio": 0.125}
    rf_train = {**MEASURES, "fisher_ratio": 0.25}
    records = [
        *[
            {**r, "head": "rf", "separation": {"train": rf_train, "test": dict(MEASURES)}}
            for r in a
            if r["v_over_omega"] == 10.0
        ],
        *[r for r in _records() if r["arm"] == "B"],
        *[r for r in a if r["v_over_omega"] == 1.0],
        *[
            {**r, "head": "mlp", "separation": {"train": mlp_train, "test": dict(MEASURES)}}
            for r in a
        ],
    ]
    linear_at_1 = ("1", ("1.000", "2.000", "3.000", "0.100"))
    mlp_at = {v: (v, ("1.000", "0.125", "3.000", "0.100")) for v in ("1", "10")}
    for heads, a_rows in (
        (["linear", "mlp"], (linear_at_1, mlp_at["10"])),
        (["mlp", "linear"], (mlp_at["1"], mlp_at["10"])),
        (["linear"], (linear_at_1, mlp_at["10"])),
    ):
        text = summary.mechanism_tables(
            summary._rows(records), part="train", permutations=99, seed=0, heads=heads
        )
        assert text.startswith(f"{_ab_measures(B_PLAIN, a_rows)}\n")


def _two_geometries() -> list[dict[str, Any]]:
    """
    :func:`_records` (chain lines without the field, as before #733) and arm A on a 2 × 2
    grid at the same grid points, with B reused for the grid lines as the runner does.
    """
    records = _records()
    for r in list(records):
        if r["arm"] == "A":
            # The grid wins every fold at both V/Ω, by more than the chain at V/Ω = 1.
            records.append({**r, "geometry": "grid", "grid_shape": [2, 2], "mcc": r["mcc"] + 1})
        if r["arm"] == "B":
            records.append(
                {
                    **r,
                    "geometry": "grid",
                    "grid_shape": [2, 2],
                    "reused_from_v_over_omega": 1.0,
                    "reused_from_geometry": "chain",
                }
            )
    return records


def test_lines_without_a_geometry_are_the_chain_and_a_grid_is_labelled_by_its_shape() -> None:
    assert summary.geometry_label({"arm": "A"}) == "chain"
    assert summary.geometry_label({"arm": "A", "geometry": "ring", "grid_shape": None}) == "ring"
    assert summary.geometry_label({"geometry": "grid", "grid_shape": [2, 3]}) == "grid-2x3"


def test_arm_a_is_grouped_by_geometry_and_b_counts_once() -> None:
    rows = summary._rows(_two_geometries())
    a_keys = sorted((k[2], k[3]) for k in rows if k[0] == "A")
    assert a_keys == [("chain", 1.0), ("chain", 10.0), ("grid-2x2", 1.0), ("grid-2x2", 10.0)]
    # One B row, its computed lines only, although the grid lines repeat it.
    (b_key,) = [k for k in rows if k[0] == "B"]
    assert b_key == ("B", "linear", None, None, 0.0)
    assert all(r.get("geometry") is None for r in rows[b_key].values())
    assert summary._geometries(rows) == ["chain", "grid-2x2"]


def test_the_geometries_of_a_dataset_form_one_holm_family() -> None:
    family = summary.comparisons(summary._rows(_two_geometries()))
    # A − B at four rows (two geometries × two V/Ω); A at four, B at one against two baselines.
    assert [c["kind"] for c in family].count("A − B") == 4
    assert [c["kind"] for c in family].count("arm − baseline") == (4 + 1) * 2
    raw = [c["p"] for c in family]
    assert [c["p_holm"] for c in family] == pytest.approx(holm_correction(raw).tolist())
    grid = [c for c in family if c["kind"] == "A − B" and c["a"][2] == "grid-2x2"]
    assert all(c["b"] == ("B", "linear", None, None, 0.0) for c in grid)
    # MCC + 1 over the chain's: A − B of the grid at V/Ω = 1 is that of the chain plus 1.
    chain = next(c for c in family if c["kind"] == "A − B" and c["a"][2:4] == ("chain", 1.0))
    assert grid[0]["a"][3] == 1.0
    assert grid[0]["mean_diff"] == pytest.approx(chain["mean_diff"] + 1.0)


def test_one_geometry_prints_what_it_printed_before_and_two_print_each() -> None:
    one = summary.summarise(_records(), permutations=99, long=True)
    assert "geometry" not in one
    assert "Head `linear`:" in one
    text = summary.summarise(_two_geometries(), permutations=99, long=True)
    assert "Holm family: 14 comparisons" in text
    assert "| arm | head | geometry | V/Ω | γ/Ω |" in text
    assert "| A | linear | grid-2x2 | 1 | 0 |" in text
    assert "| B | linear | – | – | 0 |" in text
    assert text.count("Head `linear`, geometry `chain`:") == 1
    assert text.count("Head `linear`, geometry `grid-2x2`:") == 1
    assert text.count("Geometry `grid-2x2`:") == 1
    assert "| A/linear grid-2x2 V/Ω=1 γ/Ω=0 | B/linear γ/Ω=0 |" in text
    # The grid's A − B table, ΔMCC 1.36 at V/Ω = 1, its Holm p 14 · 2/2^13.
    grid_section = text.split("Head `linear`, geometry `grid-2x2`:")[1]
    assert grid_section.split("\n\n")[1].splitlines()[2].startswith("| 1 | +1.360 (0.0034 ✓) |")


# ---------------------------------------------------------------------------
# One dataset, one data fingerprint (#742)
# ---------------------------------------------------------------------------

bench = summary._runner()

#: ``fingerprint`` of the default positive control (4 atoms, 600 samples, random_state 0,
#: chain), as pinned in tests/test_benchmark_rydberg_features.py and recorded in every
#: control line of docs/results/rydberg_features_benchmark.jsonl.xz.
CHAIN_CONTROL_SHA = "0f76549d09e84e908f062cdaf914bbcc0470a9cde46fbea4a27bccd17695e593"
#: Lines per fold of :func:`_records`: A at two V/Ω, B computed and reused, C with two heads.
LINES_PER_FOLD = 6


def _control_run(**changes: Any) -> tuple[list[dict[str, Any]], str]:
    """
    :func:`_records` as the lines of one positive-control run of ``bench.Settings(**changes)``.

    Each line carries the fingerprint of the control that run draws (``load_dataset``) and its
    ``label_bonds``; arm A carries the run's geometry, as the runner writes them.
    """
    settings = bench.Settings(**changes)
    X, y, _ = bench.load_dataset("positive-control", settings)
    sha: str = bench.fingerprint(X, y)
    (geometry,) = settings.geometries
    bonds = [[j, k] for j, k in bench.control_bonds(settings)]
    lines = []
    for r in _records():
        line = {**r, "dataset": "positive-control", "data_sha256": sha, "label_bonds": bonds}
        if r["arm"] == "A":
            line["geometry"] = geometry
        lines.append(line)
    return lines, sha


def test_two_control_runs_of_different_geometries_in_one_input_are_two_groups() -> None:
    """
    #741: lines of two labels of one dataset are two groups, keyed by ``label_bonds``, each
    with its one fingerprint.  Each prints what it prints on its own, under a heading that
    names its bonds, in the order first seen.
    """
    chain, chain_sha = _control_run(geometries=("chain",))
    ring, ring_sha = _control_run(geometries=("ring",))
    # The chain's is the committed control's fingerprint; the ring's label differs.
    assert chain_sha == CHAIN_CONTROL_SHA
    assert ring_sha != chain_sha
    assert chain[0]["label_bonds"] != ring[0]["label_bonds"]
    alone = {
        "chain": summary.summarise(chain, permutations=99),
        "ring": summary.summarise(ring, permutations=99),
    }
    assert all(text.startswith("## positive-control\n") for text in alone.values())
    bonds = {"chain": "[[0, 1], [1, 2], [2, 3]]", "ring": "[[0, 1], [0, 3], [1, 2], [2, 3]]"}
    headed = {
        name: text.replace(
            "## positive-control\n", f"## positive-control, label_bonds {bonds[name]}\n", 1
        )
        for name, text in alone.items()
    }
    assert summary.summarise(chain + ring, permutations=99) == "\n".join(
        (headed["chain"], headed["ring"])
    )
    assert summary.summarise(ring + chain, permutations=99) == "\n".join(
        (headed["ring"], headed["chain"])
    )
    groups = summary.groups(ring + chain)
    assert list(groups) == [
        ("positive-control", ((0, 1), (0, 3), (1, 2), (2, 3))),
        ("positive-control", ((0, 1), (1, 2), (2, 3))),
    ]
    assert [len(g) for g in groups.values()] == [LINES_PER_FOLD * N_FOLDS] * 2


def test_two_control_runs_of_different_seeds_in_one_input_are_refused() -> None:
    first, first_sha = _control_run(geometries=("chain",))
    second, second_sha = _control_run(geometries=("chain",), random_state=1)
    assert first_sha == CHAIN_CONTROL_SHA != second_sha
    # Same geometry, so the same label_bonds: only the fingerprint tells the two apart.
    assert first[0]["label_bonds"] == second[0]["label_bonds"]
    with pytest.raises(ValueError, match="'positive-control'") as caught:
        summary.summarise(first + second, permutations=99)
    message = str(caught.value)
    assert first_sha in message and second_sha in message
    assert "(label_bonds [[0, 1], [1, 2], [2, 3]])" in message


def test_lines_without_a_fingerprint_and_lines_with_one_are_refused() -> None:
    """A line written without ``data_sha256`` is not known to share the others' data."""
    run, sha = _control_run(geometries=("chain",))
    unrecorded = [
        {
            **{k: v for k, v in r.items() if k != "data_sha256"},
            "dataset": "positive-control",
            "label_bonds": run[0]["label_bonds"],
        }
        for r in _records()
    ]
    with pytest.raises(ValueError, match="not recorded") as caught:
        summary.summarise(run + unrecorded, permutations=99)
    assert sha in str(caught.value)
    assert summary.data_fingerprints(unrecorded) == {None: LINES_PER_FOLD * N_FOLDS}


def test_a_line_without_label_bonds_is_a_group_of_its_own() -> None:
    """
    A line without ``label_bonds`` (missing or ``null``: a UCI dataset, or a control written
    before #738, whose label is the chain's) is keyed ``None``.  It is not merged with control
    lines that record the chain's bonds, even of the same data, and the guard applies within
    the ``None`` group too.
    """
    run, sha = _control_run(geometries=("chain",))
    old = [{**r, "dataset": "positive-control", "data_sha256": sha} for r in _records()]
    null = [{**r, "label_bonds": None} for r in old]
    assert "label_bonds" not in old[0]
    assert list(summary.groups(run + old + null)) == [
        ("positive-control", ((0, 1), (1, 2), (2, 3))),
        ("positive-control", None),
    ]
    assert len(summary.groups(old + null)[("positive-control", None)]) == 2 * len(old)
    text = summary.summarise(run + old, permutations=99)
    assert text.count("## positive-control, label_bonds [[0, 1], [1, 2], [2, 3]]\n") == 1
    assert text.count("## positive-control, label_bonds not recorded\n") == 1
    assert text.count("Holm family: 8 comparisons") == 2
    # A dataset of one group keeps the heading from before #741, whatever its bonds.
    assert summary.summarise(old, permutations=99).startswith("## positive-control\n")
    other = [{**r, "data_sha256": "f" * 64} for r in old]
    with pytest.raises(ValueError, match="'positive-control' has lines of 2"):
        summary.summarise(old + other, permutations=99)


def _family_line(fold: int, arm: str, head: str, mcc: float, bonds: Any, sha: str) -> dict:
    v, gamma = (1.0, 0.1) if arm in ("A", "B") else (None, None)
    # The chain of 4 atoms has 3 bonds, the ring 4.
    geometry = None if arm != "A" else ("chain" if len(bonds) == 3 else "ring")
    return {
        **_line(arm, head, fold, mcc, v=v, gamma=gamma),
        "dataset": "positive-control",
        "data_sha256": sha,
        "label_bonds": bonds,
        "geometry": geometry,
    }


def test_two_labels_form_two_holm_families_by_hand() -> None:
    """
    Two labels of one control, six folds each, arm A and B linear at one grid point and both
    baselines at MCC 0, so each group has m = 5 comparisons: A − B, A and B against C/linear
    and C/mlp.  The exact two-sided signed-rank p-values over 6 untied pairs, by hand:

    * every pair won: one sign pattern of 2^6 reaches W− = 0, ``p = 2 · 1/64 = 0.03125``;
    * one lost, of rank 1: W− ≤ 1 for ∅ and {1}, ``p = 2 · 2/64 = 0.0625``;
    * every pair tied: undefined, a slot of ``p = 1`` in its family.

    Chain: A = 0.1 … 0.6, B = A − (−0.01, 0.02, …, 0.06): A − B 0.0625, the four against
    the baselines 0.03125.  Holm over m = 5, ascending: 5 · 0.03125, then
    max(0.15625, 4 · 0.03125), … and max(0.15625, 1 · 0.0625), so 0.15625 throughout.
    Ring: A = B = 0.6 … 0.1: A − B undefined (1), the others 0.03125, so 0.15625 four times
    and max(0.15625, 1 · 1) = 1.  One family of the ten would instead give the chain's
    smallest 10 · 0.03125 = 0.3125.
    """
    chain_bonds = [[0, 1], [1, 2], [2, 3]]
    ring_bonds = [[0, 1], [0, 3], [1, 2], [2, 3]]
    lines = []
    for fold in range(6):
        a = 0.1 * (fold + 1)
        b = a - (-0.01 if fold == 0 else 0.01 * (fold + 1))
        ring_a = 0.1 * (6 - fold)
        for bonds, sha, mccs in (
            (chain_bonds, "a" * 64, {"A": a, "B": b}),
            (ring_bonds, "b" * 64, {"A": ring_a, "B": ring_a}),
        ):
            lines.append(_family_line(fold, "A", "linear", mccs["A"], bonds, sha))
            lines.append(_family_line(fold, "B", "linear", mccs["B"], bonds, sha))
            lines.append(_family_line(fold, "C", "linear", 0.0, bonds, sha))
            lines.append(_family_line(fold, "C", "mlp", 0.0, bonds, sha))
    groups = summary.groups(lines)
    families = {key[1]: summary.comparisons(summary._rows(recs)) for key, recs in groups.items()}
    chain, ring = families[((0, 1), (1, 2), (2, 3))], families[((0, 1), (0, 3), (1, 2), (2, 3))]

    def by_name(family: list[dict[str, Any]]) -> dict[tuple[str, str], tuple[float, float]]:
        return {(c["a"][0], c["b"][0] + c["b"][1]): (c["p"], c["p_holm"]) for c in family}

    assert by_name(chain) == {
        ("A", "Blinear"): (pytest.approx(0.0625), pytest.approx(0.15625)),
        ("A", "Clinear"): (pytest.approx(0.03125), pytest.approx(0.15625)),
        ("A", "Cmlp"): (pytest.approx(0.03125), pytest.approx(0.15625)),
        ("B", "Clinear"): (pytest.approx(0.03125), pytest.approx(0.15625)),
        ("B", "Cmlp"): (pytest.approx(0.03125), pytest.approx(0.15625)),
    }
    ring_p = by_name(ring)
    assert math.isnan(ring_p.pop(("A", "Blinear"))[0])
    assert next(c["p_holm"] for c in ring if c["kind"] == "A − B") == 1.0
    assert ring_p == dict.fromkeys(
        [("A", "Clinear"), ("A", "Cmlp"), ("B", "Clinear"), ("B", "Cmlp")],
        (pytest.approx(0.03125), pytest.approx(0.15625)),
    )
    # As printed: one family of 5 per label, the chain's A − B at Holm p 0.15625.
    text = summary.summarise(lines, permutations=99, long=True)
    assert text.count("Holm family: 5 comparisons") == 2
    chain_text, ring_text = text.split("## positive-control, label_bonds ")[1:]
    assert chain_text.startswith("[[0, 1], [1, 2], [2, 3]]\n")
    # Mean ΔMCC 0.19/6; floor 2/2^6; r_rb = (20 − 1)/21 = +0.90.
    row = "| A/linear V/Ω=1 γ/Ω=0.1 | B/linear γ/Ω=0.1 | 6 |"
    assert f"{row} +0.032 | 6 | 0.0625 | 0.0312 | 0.1562 | +0.90 |" in chain_text
    assert f"{row} +0.000 | 0 | – | – | 1.0000 | +0.00 |" in ring_text


def test_each_dataset_may_have_its_own_fingerprint() -> None:
    """The guard is per dataset: two datasets of one fingerprint each are summarised as before."""
    run, sha = _control_run(geometries=("chain",))
    other = [{**r, "data_sha256": "f" * 64} for r in _records()]
    assert summary.data_fingerprints(run) == {sha: LINES_PER_FOLD * N_FOLDS}
    text = summary.summarise(run + other, permutations=99)
    assert text.count("Holm family: 8 comparisons") == 2
    assert text.endswith(summary.summarise(other, permutations=99))


#: The line under the scores table of every committed results file (#747): their lines
#: predate the runner's ``pca`` record (#525).
NOT_RECORDED = "Degenerate PCA fits (#525): fold fit not recorded, a tuning fit not recorded."


def _without_degeneracy(text: str, sections: int) -> str:
    """
    ``text`` with its ``sections`` :data:`NOT_RECORDED` lines removed, each with the blank line
    after it: the output from before #747.  Each must sit right under a scores table.
    """
    block = f"|\n\n{NOT_RECORDED}\n\n### A against B"
    assert text.count(NOT_RECORDED) == text.count(block) == sections
    return text.replace(f"{NOT_RECORDED}\n\n", "")


def test_the_committed_results_summarise_as_before() -> None:
    """
    The summary of the committed results, ``--long`` with 99 permutations, is byte for byte
    that of ``main`` at 29c8931, before the fingerprint guard (#742), apart from the line of
    #747 under each scores table, which says the PCA degeneracy is not recorded: the SHA-256
    below is that of the script's output there.
    """
    records = summary.read_records(ROOT / "docs/results/rydberg_features_benchmark.jsonl.xz")
    assert {r["dataset"]: r["data_sha256"] for r in records}["positive-control"] == (
        CHAIN_CONTROL_SHA
    )
    assert not any("pca" in r for r in records)
    text = summary.summarise(records, permutations=99, long=True)
    assert (
        hashlib.sha256(_without_degeneracy(text, 2).encode()).hexdigest()
        == "171f37e71e738a6378621c86e241243d6d5f451610ba6cc83d5ebd19c818c315"
    )


#: The committed results of the ring and grid run (#737): one file per geometry of the
#: positive control (a run with the control takes one geometry, #738) and one of Iranian Churn
#: over all three.  Per file: its datasets, each with its data fingerprint and label bonds
#: (``None`` for a UCI dataset), the geometries of its A lines, and the SHA-256 of its
#: ``--long`` summary with 99 permutations.
GEOMETRY_RESULTS: tuple[tuple[str, dict[str, tuple[str, Any]], set[str], str], ...] = (
    (
        "rydberg_features_geometries_control_chain.jsonl.xz",
        {"positive-control": (CHAIN_CONTROL_SHA, [[0, 1], [1, 2], [2, 3]])},
        {"chain"},
        "ea7f09e360aa4bb89889bfd78c4e07a4e86a0bf05a3c84ca758707d79e0deb36",
    ),
    (
        "rydberg_features_geometries_control_ring.jsonl.xz",
        {
            "positive-control": (
                "c76aa50e12d80c25a2b3c58f7575f656fdfa46f3c499bcd554dcddf9d77994a2",
                [[0, 1], [0, 3], [1, 2], [2, 3]],
            )
        },
        {"ring"},
        "250d77f21b6e75d806bbd9f9ce38f2a477df582e92404ce1733fdf7d1d12b336",
    ),
    (
        "rydberg_features_geometries_control_grid.jsonl.xz",
        {
            "positive-control": (
                "c0da2581bc06e975bc4cddacc8b93247b7614b47c0e64cfe20ce39909eaccfa9",
                [[0, 1], [0, 2], [1, 3], [2, 3]],
            )
        },
        {"grid-2x2"},
        "934726139f32e050bb120c9bac0d8de0c1e45afc2f9854b5516b3904dcdf1752",
    ),
    (
        "rydberg_features_geometries_iranian_churn.jsonl.xz",
        {
            "iranian-churn": (
                "1c24f5e361662ad22e66d998438378c873a403193804090212314ff0d7acae63",
                None,
            )
        },
        {"chain", "ring", "grid-2x2"},
        "daf2f4cf7c25c4c6bf97d69a3354bd129fabb961faeb872982bd5ef0956b5369",
    ),
)


@pytest.mark.parametrize(("name", "datasets", "geometries", "digest"), GEOMETRY_RESULTS)
def test_the_committed_geometry_results_summarise(
    name: str, datasets: dict[str, tuple[str, Any]], geometries: set[str], digest: str
) -> None:
    """
    Each results file of the ring and grid run (#737) holds one data fingerprint per dataset
    (the guard of #742 refuses anything else), the label bonds of its geometry, A lines of
    the stated geometries and 13 folds, and summarises without error to a fixed output: the
    output from before #747, with a line under the scores table that says the PCA degeneracy
    is not recorded.
    """
    records = summary.read_records(ROOT / "docs/results" / name)
    found = {(r["dataset"], r["data_sha256"], repr(r.get("label_bonds"))) for r in records}
    assert found == {(d, sha, repr(bonds)) for d, (sha, bonds) in datasets.items()}
    assert {bench.geometry_label(r) for r in records if r["arm"] == "A"} == geometries
    assert {r["n_splits"] for r in records} == {13}
    assert not any("pca" in r for r in records)
    text = summary.summarise(records, permutations=99, long=True)
    assert hashlib.sha256(_without_degeneracy(text, 1).encode()).hexdigest() == digest


def test_the_three_committed_controls_read_together_are_three_families() -> None:
    """
    #741: the three control files of #737 read as one input (refused by #742's guard before)
    print each file's own summary, pinned above, one after the other, each headed by its
    label bonds: three families of 190, not one of 570.
    """
    controls = GEOMETRY_RESULTS[:3]
    records = [
        r for name, *_ in controls for r in summary.read_records(ROOT / "docs/results" / name)
    ]
    text = _without_degeneracy(summary.summarise(records, permutations=99, long=True), 3)
    sections = text.split("\n## positive-control, label_bonds ")
    assert sections[0].startswith("## positive-control, label_bonds ")
    sections[0] = sections[0].removeprefix("## positive-control, label_bonds ")
    assert len(sections) == 3
    for section, (_, datasets, _, digest) in zip(sections, controls, strict=True):
        bonds = datasets["positive-control"][1]
        assert section.startswith(f"{bonds}\n")
        alone = "## positive-control" + section.removeprefix(str(bonds))
        assert hashlib.sha256(alone.encode()).hexdigest() == digest
    assert text.count("Holm family: 190 comparisons") == 3


# ---------------------------------------------------------------------------
# Iranian Churn with 15 folds (#746)
# ---------------------------------------------------------------------------

#: The rerun of Iranian Churn on the chain, the ring and the ``2 × 2`` grid with 15 folds
#: (#746), every other option as in the 13-fold file above.
CHURN_15_FOLDS = "rydberg_features_geometries_iranian_churn_15_folds.jsonl.xz"
CHURN_SHA = "1c24f5e361662ad22e66d998438378c873a403193804090212314ff0d7acae63"
#: Per geometry, the A − B comparisons won or lost in all 15 folds and the significant ones
#: (Holm, α = 0.05), as the note's *What the results show* states them: every one a loss.
CHURN_15_A_MINUS_B = {"chain": (3, 3), "ring": (14, 14), "grid-2x2": (17, 17)}
#: Significant comparisons of the whole family of 526, as the note's *Statistics* states.
CHURN_15_SIGNIFICANT = 109
#: SHA-256 of the file's ``--long`` summary with 99 permutations.
CHURN_15_DIGEST = "8e08785df76289cdcc1f31e2f7ab5916984e87b84611491317b6ac2073866119"


def _signed_rank_p(diffs: np.ndarray, tol: float = 1e-12) -> float:
    """
    Two-sided exact Wilcoxon signed-rank p-value of ``diffs``, by enumerating every sign.

    Differences with ``|d| <= tol`` are dropped.  The ``n`` left get the rank of ``|d_i|``
    among them, ties (within ``tol``) sharing their mean rank:
    ``r_i = #{j : |d_j| < |d_i| − tol} + (#{j : ||d_j| − |d_i|| <= tol} + 1) / 2``.
    Under H0 each sign is + or − with probability 1/2, independently, so each of the
    ``2^n`` assignments ``s ∈ {0, 1}^n`` (bit ``i`` of the row index: pair ``i`` positive) is
    equally likely and gives ``W+ = Σ_i s_i r_i``.  With ``w`` the observed ``W+``,
    ``p = min(1, 2 · min(P(W+ >= w), P(W+ <= w)))``, the convention of
    :func:`~hqnn_forge.evaluation.wilcoxon_signed_rank`; ranks are multiples of 1/2, so the
    comparisons are exact in floating point.  An independent route to the value the
    summariser gets from that function's counting recursion.
    """
    d = diffs[np.abs(diffs) > tol]
    a = np.abs(d)
    below = (a[None, :] < a[:, None] - tol).sum(axis=1)
    tied = (np.abs(a[None, :] - a[:, None]) <= tol).sum(axis=1)
    ranks = below + (tied + 1) / 2.0
    n = d.size
    signs = (np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1
    null = signs @ ranks
    w = float(ranks[d > 0].sum())
    return min(1.0, 2.0 * min(float(np.mean(null >= w)), float(np.mean(null <= w))))


def _holm(p: np.ndarray) -> np.ndarray:
    """
    Holm's step-down adjusted p-values: sorted ascending, the ``k``-th (from 0) becomes
    ``max_{j <= k} min(1, (m − j) · p_(j))``.
    """
    m = p.size
    order = np.argsort(p, kind="stable")
    steps = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.maximum.accumulate(steps)
    return out


@pytest.mark.slow
def test_the_committed_15_fold_churn_results_reach_alpha() -> None:
    """
    #746: the 15-fold Iranian Churn file holds one data fingerprint (Iranian Churn's, as in
    #502), A lines of the three geometries, 15 folds of every row and the PCA record of #525.
    Its one Holm family has ``m = 3 · 56 + 2 · 179 = 526`` comparisons, for which
    ``2/2^15 < α/m``, so a comparison won or lost in all 15 folds is significant.  Every
    comparison's exact p-value and Holm p are recomputed from the raw MCCs, paired by fold
    here, with :func:`_signed_rank_p` and :func:`_holm`, and the significant ones counted.
    The ``--long`` summary with 99 permutations is pinned, as for the files above.
    """
    records = summary.read_records(ROOT / "docs/results" / CHURN_15_FOLDS)
    assert {(r["dataset"], r["data_sha256"], r["label_bonds"]) for r in records} == {
        ("iranian-churn", CHURN_SHA, None)
    }
    assert {bench.geometry_label(r) for r in records if r["arm"] == "A"} == {
        "chain",
        "ring",
        "grid-2x2",
    }
    assert {r["n_splits"] for r in records} == {15}
    assert all(r["pca"] is not None for r in records)

    # MCC per row and fold from the raw lines, keyed as the summariser keys its rows:
    # (arm, head, geometry, V/Ω, γ/Ω), with None where an arm has no such coordinate.  Arm B
    # is written once per geometry and V/Ω with the same scores, so every copy must agree.
    mcc: dict[tuple[Any, ...], dict[int, float]] = {}
    for r in records:
        arm, head = r["arm"], r["head"]
        if arm == "A":
            geometry = bench.geometry_label(r)
            key = (arm, head, geometry, r["v_over_omega"], r["gamma_over_omega"])
        elif arm == "B":
            key = (arm, head, None, None, r["gamma_over_omega"])
        else:
            key = (arm, head, None, None, None)
        folds = mcc.setdefault(key, {})
        assert folds.setdefault(r["fold"], r["mcc"]) == r["mcc"]
    assert {len(f) for f in mcc.values()} == {15}
    a_rows = [k for k in mcc if k[0] == "A"]
    others = [k for k in mcc if k[0] in ("B", "D", "D-hybrid")]
    assert (len(a_rows), len(others)) == (3 * 2 * 7 * 4, 2 * 4 + 2 + 1)

    bases = [("C", head, None, None, None) for head in ("linear", "mlp")]
    pairs = [(k, ("B", k[1], None, None, k[4])) for k in a_rows]
    pairs += [(k, base) for k in a_rows + others for base in bases]
    m = len(pairs)
    assert m == 526
    assert 2 / 2**15 < summary.ALPHA / m < 2 / 2**14

    diffs = [np.array([mcc[a][f] - mcc[b][f] for f in range(15)]) for a, b in pairs]
    p = np.array([_signed_rank_p(d) for d in diffs])
    holm = _holm(p)
    ours = {pair: (pv, q) for pair, pv, q in zip(pairs, p, holm, strict=True)}

    family = summary.comparisons(summary._rows(records))
    assert {(c["a"], c["b"]) for c in family} == set(ours)
    for c in family:
        pv, q = ours[(c["a"], c["b"])]
        assert c["p"] == pytest.approx(pv, rel=1e-12, abs=0)
        assert c["p_holm"] == pytest.approx(q, rel=1e-12, abs=0)

    # Won or lost in all 15 folds: exact p at the floor 2/2^15, Holm p m · 2/2^15 < α.
    unanimous = np.array([bool(np.all(d > 0) or np.all(d < 0)) for d in diffs])
    assert np.allclose(p[unanimous], 2 / 2**15, rtol=1e-12, atol=0)
    assert np.allclose(holm[unanimous], m * 2 / 2**15, rtol=1e-12, atol=0)
    significant = holm <= summary.ALPHA
    # The note's *Statistics*: every significant comparison is won or lost in all 15 folds.
    assert np.array_equal(significant, unanimous)
    a_minus_b = np.arange(m) < len(a_rows)
    counts = {
        geometry: (
            int((unanimous & a_minus_b & in_geometry).sum()),
            int((significant & a_minus_b & in_geometry).sum()),
        )
        for geometry in ("chain", "ring", "grid-2x2")
        for in_geometry in [np.array([a[2] == geometry for a, _ in pairs])]
    }
    assert counts == CHURN_15_A_MINUS_B
    assert int(significant.sum()) == CHURN_15_SIGNIFICANT
    # No arm is significantly better than B or than a baseline: every significant one is a loss.
    assert all(float(d.mean()) < 0 for d, sig in zip(diffs, significant, strict=True) if sig)

    text = summary.summarise(records, permutations=99, long=True)
    assert hashlib.sha256(text.encode()).hexdigest() == CHURN_15_DIGEST


# ---------------------------------------------------------------------------
# One group, one split (#753)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_split`.
SPLIT_ADVICE = (
    "Its folds and Holm family would pair lines of different splits by fold index; "
    "summarise each run's lines on their own."
)


def _refusal(records: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]) -> str:
    """The message ``main`` refuses ``records`` with, read as one input, after printing nothing."""
    with pytest.raises(ValueError) as caught:
        summary.main(["joined.jsonl", "--permutations", "99"], read=lambda _: records)
    assert capsys.readouterr() == ("", "")
    return str(caught.value)


@pytest.mark.slow
def test_the_two_committed_churn_runs_read_together_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    #753: the 13-fold (#745) and the 15-fold (#746) Iranian Churn files have the same data
    and no label bonds, so #742's guard lets them through as one group, whose fold ``k`` would
    pair a fold of one split with a fold of another.  Read as one input, in either order, they
    are refused before anything is printed, naming the dataset and each ``n_splits`` with its
    number of lines (the files' lengths, counted here).
    """
    thirteen = summary.read_records(ROOT / "docs/results" / GEOMETRY_RESULTS[3][0])
    fifteen = summary.read_records(ROOT / "docs/results" / CHURN_15_FOLDS)
    assert (len(thirteen), len(fifteen)) == (4433, 5115)
    assert {r["n_splits"] for r in thirteen} == {13} and {r["n_splits"] for r in fifteen} == {15}
    # One fingerprint and one label over both: only the split tells the two runs apart.
    assert summary.data_fingerprints(thirteen + fifteen) == {CHURN_SHA: 4433 + 5115}
    assert list(summary.groups(thirteen + fifteen)) == [("iranian-churn", None)]
    for first, second in ((thirteen, fifteen), (fifteen, thirteen)):
        found = ", ".join(f"{r[0]['n_splits']} ({len(r)} lines)" for r in (first, second))
        assert _refusal(first + second, capsys) == (
            f"dataset 'iranian-churn' has lines of 2 fold counts (n_splits): {found}.  "
            + SPLIT_ADVICE
        )
    assert "13 (4433 lines), 15 (5115 lines)" in _refusal(thirteen + fifteen, capsys)


def _with_split(
    lines: list[dict[str, Any]], n_splits: int | None, test_idx: Any
) -> list[dict[str, Any]]:
    """
    ``lines`` with ``n_splits`` and, per line, ``test_idx(fold)`` as the runner writes them.

    ``None`` drops the field, as on a line written without it.
    """
    out = []
    for r in lines:
        split = {"n_splits": n_splits, "test_idx": test_idx(r["fold"])}
        line = {k: v for k, v in r.items() if k not in split}
        out.append({**line, **{k: v for k, v in split.items() if v is not None}})
    return out


def _partition(fold: int) -> list[int]:
    """Fold ``fold`` of 13 over 78 rows: rows ``fold, fold + 13, …, fold + 65``."""
    return list(range(fold, 78, 13))


def test_two_control_runs_of_different_fold_counts_are_refused_with_their_label_bonds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The same refusal in a group with label bonds, which it names as #742's guard does; a line
    without ``n_splits`` counts as one more fold count, ``not recorded``.
    """
    run, sha = _control_run(geometries=("chain",))
    thirteen = _with_split(run, 13, _partition)
    fifteen = _with_split(run, 15, lambda k: list(range(k, 78, 15)))
    assert summary.data_fingerprints(thirteen + fifteen) == {sha: 2 * LINES_PER_FOLD * N_FOLDS}
    lines = LINES_PER_FOLD * N_FOLDS
    assert _refusal(thirteen + fifteen, capsys) == (
        "dataset 'positive-control' (label_bonds [[0, 1], [1, 2], [2, 3]]) has lines of 2 fold "
        f"counts (n_splits): 13 ({lines} lines), 15 ({lines} lines).  " + SPLIT_ADVICE
    )
    old = _with_split(run, None, _partition)
    assert "n_splits" not in old[0]
    assert f"13 ({lines} lines), not recorded ({lines} lines)." in _refusal(thirteen + old, capsys)


def test_different_splits_in_different_groups_are_not_refused() -> None:
    """
    The check is per group: a 13-fold chain control and a 15-fold ring control, two labels and
    so two groups, differ in ``n_splits`` and in every fold's ``test_idx`` but are each one
    split, so they are summarised as each run on its own under a heading naming its bonds.
    A ``test_idx`` written in another order is the same test set.
    """
    chain, _ = _control_run(geometries=("chain",))
    ring, _ = _control_run(geometries=("ring",))
    thirteen = _with_split(chain, 13, _partition)
    fifteen = _with_split(ring, 15, lambda k: list(range(k, 78, 15)))
    alone = {
        "[[0, 1], [1, 2], [2, 3]]": summary.summarise(thirteen, permutations=99),
        "[[0, 1], [0, 3], [1, 2], [2, 3]]": summary.summarise(fifteen, permutations=99),
    }
    headed = [
        text.replace("## positive-control\n", f"## positive-control, label_bonds {bonds}\n", 1)
        for bonds, text in alone.items()
    ]
    assert summary.summarise(thirteen + fifteen, permutations=99) == "\n".join(headed)
    shuffled = _with_split(chain, 13, lambda k: _partition(k)[::-1])
    assert shuffled[0]["test_idx"] != thirteen[0]["test_idx"]
    assert summary.summarise(thirteen + shuffled, permutations=99) == next(iter(alone.values()))


def _digest(rows: list[int]) -> str:
    """The first 12 hex digits of the SHA-256 of ``rows`` written as ``"3,16,29"``."""
    return hashlib.sha256(",".join(map(str, rows)).encode()).hexdigest()[:12]


def test_lines_of_one_fold_count_but_other_test_sets_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Two runs of one UCI dataset (one fingerprint, no label bonds) with the same ``n_splits``
    but another split, as two ``--seed`` values draw: here the second swaps rows 68 and 72
    between folds 3 and 7.  Refused, naming the folds whose lines disagree and, for the first,
    each test set by its size and digest with its number of lines; a line without
    ``test_idx`` counts as one more test set, ``not recorded``.
    """
    first = _with_split([{**r, "data_sha256": "f" * 64} for r in _records()], 13, _partition)
    swap = {3: [3, 16, 29, 42, 55, 72], 7: [7, 20, 33, 46, 59, 68]}
    second = _with_split(first, 13, lambda k: swap.get(k, _partition(k)))
    assert _partition(3) == [3, 16, 29, 42, 55, 68] and _partition(7)[-1] == 72
    # Each run's folds partition the same 78 rows: only the assignment to folds differs.
    for run in (first, second):
        rows = sorted(i for k in range(N_FOLDS) for i in run[LINES_PER_FOLD * k]["test_idx"])
        assert rows == list(range(78))
    assert summary.data_fingerprints(first + second) == {"f" * 64: 2 * LINES_PER_FOLD * N_FOLDS}
    a, b = _digest(_partition(3)), _digest(swap[3])
    assert a != b
    assert _refusal(first + second, capsys) == (
        "dataset 'toy' has lines of 2 test sets (test_idx) for fold 3: "
        f"6 rows, sha256 {a} ({LINES_PER_FOLD} lines), "
        f"6 rows, sha256 {b} ({LINES_PER_FOLD} lines) "
        "(folds with more than one: [3, 7]).  " + SPLIT_ADVICE
    )
    # The same split, written twice, is one test set per fold: summarised as each run alone.
    assert summary.summarise(first + first, permutations=99) == summary.summarise(
        first, permutations=99
    )
    old = _with_split(first, 13, lambda k: None)
    assert "test_idx" not in old[0]
    assert (
        f"for fold 0: 6 rows, sha256 {_digest(_partition(0))} ({LINES_PER_FOLD} lines), "
        f"not recorded ({LINES_PER_FOLD} lines) (folds with more than one: "
        f"{list(range(N_FOLDS))})."
    ) in _refusal(first + old, capsys)


# ---------------------------------------------------------------------------
# One row, one measurement (#763)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_measurement`.
MEASUREMENT_ADVICE = (
    "Its spread, intervals and paired tests would pool lines whose features were measured "
    "differently; summarise each run's lines on their own."
)
#: ``(measurement, shots, shot_stream)`` of a line of arm A, B or D with ``--shots 16`` since
#: #762 (a stream per matrix), of one written before it (no ``shot_stream``), and of exact
#: features, which arms C and ``D-hybrid`` always have.
PER_MATRIX = ("shots", 16, "per-matrix")
SHARED = ("shots", 16, None)
EXACT = ("exact", None, None)


def _measured(lines: list[dict[str, Any]], sampled: tuple[Any, ...]) -> list[dict[str, Any]]:
    """
    ``lines`` as a run writes them whose arms A and B were measured as ``sampled``.

    ``sampled`` is ``(measurement, shots, shot_stream)``; a ``shot_stream`` of ``None`` is left
    out of ``feature_map``, as before #762 and in every exact config.  Arm C is exact with a
    ``feature_map`` of ``null``, as the runner writes it.
    """
    measurement, shots, stream = sampled
    out = []
    for r in lines:
        if r["arm"] == "C":
            fields: dict[str, Any] = {"measurement": "exact", "shots": None, "feature_map": None}
        else:
            config = {"n_atoms": 4, "shots": shots}
            if stream is not None:
                config["shot_stream"] = stream
            fields = {"measurement": measurement, "shots": shots, "feature_map": config}
        out.append({**r, **fields})
    return out


def test_an_old_and_a_new_shots_run_of_one_row_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    #763: a shots run from before #762 (every fold from the one ``shot_seed`` stream) and one
    since (a stream per matrix), of the same data, label and folds, pass the guards of #742 and
    #753, and every row of A and B would pool both kinds of line.  Refused before anything is
    printed, at the first such row of the scores table, naming each value with its number of
    lines in the order first seen and how many of the 5 rows have more than one: A at two
    ``V/Ω`` and B (keyed by ``γ/Ω`` alone), not C, exact in both runs.
    """
    new, old = _measured(_records(), PER_MATRIX), _measured(_records(), SHARED)
    # One fingerprint and one split (neither recorded): only the measurement tells them apart.
    assert summary.data_fingerprints(new + old) == {None: 2 * LINES_PER_FOLD * N_FOLDS}
    assert list(summary.groups(new + old)) == [("toy", None)]
    found = (
        f"measurement shots, shots 16, shot_stream per-matrix ({N_FOLDS} lines); "
        f"measurement shots, shots 16, shot_stream not recorded ({N_FOLDS} lines)"
    )
    assert _refusal(new + old, capsys) == (
        "dataset 'toy' has lines of 2 feature measurements (measurement, shots, shot_stream) "
        f"in row A/linear chain V/Ω=1 γ/Ω=0: {found} (rows with more than one: 3 of 5).  "
        + MEASUREMENT_ADVICE
    )
    assert (
        f"shot_stream not recorded ({N_FOLDS} lines); measurement shots, shots 16, "
        f"shot_stream per-matrix ({N_FOLDS} lines)"
    ) in _refusal(old + new, capsys)


def test_an_exact_and_a_shots_run_of_one_row_are_refused_with_their_label_bonds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The same for exact against shots lines, in a group with label bonds, which the refusal
    names as the guards of #742 and #753 do, and for two shots runs that differ only in
    ``--shots``.  A line without the fields counts as one more value, ``not recorded``, here
    beside exact lines: then C differs too, so all 5 rows do.
    """
    run, _ = _control_run(geometries=("chain",))
    exact, shots = _measured(run, EXACT), _measured(run, PER_MATRIX)
    assert _refusal(exact + shots, capsys) == (
        "dataset 'positive-control' (label_bonds [[0, 1], [1, 2], [2, 3]]) has lines of 2 "
        "feature measurements (measurement, shots, shot_stream) in row A/linear chain V/Ω=1 "
        f"γ/Ω=0: measurement exact, shots not recorded, shot_stream not recorded ({N_FOLDS} "
        f"lines); measurement shots, shots 16, shot_stream per-matrix ({N_FOLDS} lines) "
        "(rows with more than one: 3 of 5).  " + MEASUREMENT_ADVICE
    )
    # Two shots runs that differ only in --shots.
    assert (
        f"shots 16, shot_stream per-matrix ({N_FOLDS} lines); measurement shots, shots 32, "
        f"shot_stream per-matrix ({N_FOLDS} lines) (rows with more than one: 3 of 5)."
    ) in _refusal(shots + _measured(run, ("shots", 32, "per-matrix")), capsys)
    unrecorded = [
        {k: v for k, v in r.items() if k not in ("measurement", "shots", "feature_map")}
        for r in exact
    ]
    assert (
        f"shot_stream not recorded ({N_FOLDS} lines); measurement not recorded, shots not "
        f"recorded, shot_stream not recorded ({N_FOLDS} lines) (rows with more than one: 5 of 5)."
    ) in _refusal(exact + unrecorded, capsys)


def test_the_check_is_per_row_and_changes_no_output() -> None:
    """
    In one shots run arm C is exact and arms A and B are sampled, so a check over the whole
    group would refuse every shots run.  Per row it passes, and the run prints what the same
    lines print without the fields, as before #763; so does a run read twice.
    """
    run = _measured(_records(), PER_MATRIX)
    assert {summary.feature_measurement(r) for r in run} == {PER_MATRIX, EXACT}
    before = summary.summarise(_records(), permutations=99, long=True)
    assert summary.summarise(run, permutations=99, long=True) == before
    assert summary.summarise(run + run, permutations=99, long=True) == before


@pytest.fixture(scope="module")
def shots_run(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """
    The lines, as read back, of a quick positive-control run with ``--shots 16`` and every
    arm (A, B, C, D and with D ``D-hybrid``): two folds, no tuning.
    """
    settings = dataclasses.replace(bench.QUICK, shots=16, n_trials=0, max_folds=2)
    out = tmp_path_factory.mktemp("shots") / "shots.jsonl"
    data = {"positive-control": bench.load_dataset("positive-control", settings)}
    bench.run(data, settings, out, cache_dir=None)
    lines: list[dict[str, Any]] = bench.read_records(out)
    return lines


@pytest.mark.slow
def test_one_shots_run_with_every_arm_summarises(
    shots_run: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """
    A run of the runner with shots holds both kinds of line in one group and still
    summarises: each row of the scores table has both folds of its arm and head, its mean
    and sample spread those of their MCCs computed here.  The same run with ``shot_stream``
    removed from every config, as a run from before #762 writes it, keeps its fingerprint
    and split, and joined to the first is refused in the 6 rows of A, B and D, not in the 3
    of C and ``D-hybrid``.
    """
    measured = {(r["arm"], r["head"], summary.feature_measurement(r)) for r in shots_run}
    assert measured == {
        *((arm, head, PER_MATRIX) for arm in ("A", "B", "D") for head in ("linear", "mlp")),
        ("C", "linear", EXACT),
        ("C", "mlp", EXACT),
        ("D-hybrid", "hybrid", EXACT),
    }
    text = summary.summarise(shots_run, permutations=99)
    for arm, head, _ in measured:
        mcc = np.array([r["mcc"] for r in shots_run if (r["arm"], r["head"]) == (arm, head)])
        assert mcc.size == 2
        (row,) = [line for line in text.splitlines() if line.startswith(f"| {arm} | {head} |")]
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells[4:6] == ["2", f"{mcc.mean():.3f} ± {mcc.std(ddof=1):.3f}"]
    old = [
        {**r, "feature_map": {k: v for k, v in r["feature_map"].items() if k != "shot_stream"}}
        if r["feature_map"] is not None
        else r
        for r in shots_run
    ]
    assert summary.data_fingerprints(shots_run + old) == {
        shots_run[0]["data_sha256"]: 2 * len(shots_run)
    }
    assert (
        "in row A/linear chain V/Ω=1 γ/Ω=0.1: measurement shots, shots 16, shot_stream "
        "per-matrix (2 lines); measurement shots, shots 16, shot_stream not recorded (2 lines) "
        "(rows with more than one: 6 of 9)."
    ) in _refusal(shots_run + old, capsys)


# ---------------------------------------------------------------------------
# PCA degeneracy (#747)
# ---------------------------------------------------------------------------


def _pca_records() -> tuple[dict[str, Any], dict[str, Any]]:
    """
    ``(degenerate, regular)``: the runner's own ``pca`` record (``fit_inputs``) of two fits.

    The degenerate fit is on columns 1 to 6 of the ``8 × 8`` Sylvester-Hadamard matrix: each
    sums to 0 and has the same norm, and they are pairwise orthogonal, so after the runner's
    standardisation the covariance is the identity, every eigenvalue is 1 and every relative
    gap is 0.  The regular one is fold 0's training part of the default positive control,
    which #748 found far from degenerate.
    """
    h = np.array([[1.0]])
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    with pytest.warns(RuntimeWarning, match="degenerate"):
        _, degenerate = bench.fit_inputs(h[:, 1:7], np.arange(8), 4)
    settings = bench.Settings()
    X, y, _ = bench.load_dataset("positive-control", settings)
    split_seed, _ = bench.fold_seeds(settings.random_state, "positive-control", 13)
    train_part, _ = bench.stratified_kfold(y, 13, random_state=split_seed)[0]
    _, regular = bench.fit_inputs(X, train_part, settings.n_atoms)
    return degenerate, regular


def test_the_pca_records_are_one_degenerate_and_one_regular_fit() -> None:
    degenerate, regular = _pca_records()
    assert degenerate["degenerate"] is True
    assert degenerate["relative_gaps"] == pytest.approx([0.0] * 4, abs=1e-12)
    assert regular["degenerate"] is False
    assert regular["min_relative_gap"] > 1e-6


def _with_pca(
    degenerate_fold: int | None, degenerate_tuning: int | None, dataset: str = "toy"
) -> list[dict[str, Any]]:
    """
    :func:`_records` (13 folds, 6 lines per fold) with ``pca`` and ``tuning["pca"]`` as the
    runner writes them: every line of a fold carries the fold's fit and its two tuning folds'
    fits.  Fold ``degenerate_fold`` has a degenerate fit of its own, fold
    ``degenerate_tuning`` a degenerate second tuning fit; every other fit is regular.
    """
    degenerate, regular = _pca_records()
    lines = []
    for r in _records():
        fold = r["fold"]
        tuning = [regular, degenerate if fold == degenerate_tuning else regular]
        lines.append(
            {
                **r,
                "dataset": dataset,
                "pca": degenerate if fold == degenerate_fold else regular,
                "tuning": {"pca": tuning},
            }
        )
    return lines


def test_one_degenerate_fold_is_counted_once_not_once_per_line() -> None:
    """
    Fold 3's own fit and fold 7's second tuning fit are degenerate.  Each is on all six lines
    of its fold, so a count of lines would give 6; of the 13 folds, one each is affected.
    The line sits right under the scores table.
    """
    lines = _with_pca(degenerate_fold=3, degenerate_tuning=7)
    assert summary.degenerate_folds(lines) == {"folds": 13, "fold": (1, 13), "tuning": (1, 13)}
    text = summary.summarise(lines, permutations=99)
    expected = (
        "Degenerate PCA fits (#525): fold fit in 1 of 13 folds, a tuning fit in 1 of 13 folds."
    )
    assert text.count(expected) == 1
    assert f"|\n\n{expected}\n\n### A against B" in text
    # The tables are those of the same lines without the field.
    assert text.replace(f"{expected}\n\n", "") == _without_degeneracy(
        summary.summarise(_records(), permutations=99), 1
    )


@pytest.mark.parametrize("position", range(6))
def test_a_fold_is_degenerate_if_any_of_its_lines_says_so(position: int) -> None:
    """
    Fold 5's own fit, and its second tuning fit, flagged on one of its six lines alone, first,
    last or in between, still make one degenerate fold each: neither the first nor the last
    line of a fold decides for it.
    """
    degenerate, regular = _pca_records()
    lines = _with_pca(degenerate_fold=None, degenerate_tuning=None)
    fold_5 = [r for r in lines if r["fold"] == 5]
    assert len(fold_5) == 6
    fold_5[position]["pca"] = degenerate
    fold_5[position]["tuning"] = {"pca": [regular, degenerate]}
    assert summary.degenerate_folds(lines) == {"folds": 13, "fold": (1, 13), "tuning": (1, 13)}


def test_no_degenerate_fold_counts_zero() -> None:
    lines = _with_pca(degenerate_fold=None, degenerate_tuning=None)
    assert summary.degenerate_folds(lines) == {"folds": 13, "fold": (0, 13), "tuning": (0, 13)}
    assert (
        "Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds."
        in summary.summarise(lines, permutations=99)
    )


def test_lines_before_525_are_not_recorded_and_partial_records_say_so() -> None:
    """
    Lines without ``pca`` (written before #525) are not counted, and a fold none of whose lines
    records it is named as not recorded.  A run without tuning (``tuning`` null) records no
    tuning fit.
    """
    old = _records()
    assert summary.degenerate_folds(old) == {"folds": 13, "fold": None, "tuning": None}
    assert NOT_RECORDED in summary.summarise(old, permutations=99)
    # Folds 0 to 9 record their own fit (fold 3 degenerate) and ran no tuning; 10 to 12
    # predate the field.
    mixed: list[dict[str, Any]] = []
    for r in _with_pca(degenerate_fold=3, degenerate_tuning=None):
        if r["fold"] < 10:
            mixed.append({**r, "tuning": None})
        else:
            mixed.append({k: v for k, v in r.items() if k not in ("pca", "tuning")})
    assert summary.degenerate_folds(mixed) == {"folds": 13, "fold": (1, 10), "tuning": None}
    assert (
        "Degenerate PCA fits (#525): fold fit in 1 of 10 folds (3 folds not recorded), "
        "a tuning fit not recorded." in summary.summarise(mixed, permutations=99)
    )
    # Only fold 12 predates the field: one fold, in the singular.
    one_old = [
        r if r["fold"] < 12 else {k: v for k, v in r.items() if k not in ("pca", "tuning")}
        for r in _with_pca(degenerate_fold=None, degenerate_tuning=None)
    ]
    assert summary.degeneracy_line(one_old) == (
        "Degenerate PCA fits (#525): fold fit in 0 of 12 folds (1 fold not recorded), "
        "a tuning fit in 0 of 12 folds (1 fold not recorded)."
    )


def test_each_group_counts_its_own_folds() -> None:
    """Two datasets, only the second with degenerate fits: each section has its own line."""
    toy = _with_pca(degenerate_fold=None, degenerate_tuning=None)
    other = _with_pca(degenerate_fold=0, degenerate_tuning=12, dataset="other")
    first, second = summary.summarise(toy + other, permutations=99).split("## other")
    assert "fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds." in first
    assert "fold fit in 1 of 13 folds, a tuning fit in 1 of 13 folds." in second


# ---------------------------------------------------------------------------
# One row, one device model (#775)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_realism`.
REALISM_ADVICE = (
    "Its spread, intervals and paired tests would pool lines whose features come from "
    "different models; summarise each run's lines on their own."
)
#: The encoding config of a square pulse and of a global drive, as ``get_config()`` writes them.
SQUARE = {"n_features": 4, "omega": 4 * math.pi, "t": 0.25, "delta_max": 21.77}
RAMP = {
    "n_features": 4,
    "omega": 4 * math.pi,
    "t": 0.25,
    "delta_local": 21.77,
    "levels": 8,
    "t_ramp": 0.0503,
    "n_ramp_segments": 32,
}


def _modelled(lines: list[dict[str, Any]], **config: Any) -> list[dict[str, Any]]:
    """
    ``lines`` whose arms A and B carry a map config of the ideal model with ``config``; arm C
    has a ``feature_map`` of ``null``, as the runner writes it.
    """
    ideal = {
        "readout_error": None,
        "position_jitter": 0.0,
        "jitter_samples": None,
        "jitter_seed": None,
        "encoding": SQUARE,
    }
    out = []
    for r in lines:
        feature_map = (
            None
            if r["arm"] == "C"
            else {"feature_map": "RydbergFeatureMap", "config": {**ideal, **config}}
        )
        out.append({**r, "feature_map": feature_map})
    return out


IDEAL_TEXT = (
    "readout_error none, position_jitter 0, jitter_samples none, encoding square, "
    "detuning_jitter 0, rabi_spread 0, global_rabi_jitter 0, detuning_spread 0, "
    "global_detuning_jitter 0, global_detuning_offset 0"
)
#: The device models of the refusals' heading (#775, #889, #896, #897, #905).
MODELS = (
    "(readout_error, position_jitter, jitter_samples, encoding, detuning_jitter, rabi_spread, "
    "global_rabi_jitter, detuning_spread, global_detuning_jitter, global_detuning_offset)"
)


def test_a_detection_error_beside_an_ideal_run_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    An ideal run and one with ``--readout-error`` of the same data, label and folds pass every
    guard of #742, #753 and #763; each of the 3 rows of A and B would pool both.  Refused at
    the first row of the scores table, naming each value with its number of lines.
    """
    ideal = _modelled(_records())
    noisy = _modelled(_records(), readout_error=[0.01, 0.08])
    assert _refusal(ideal + noisy, capsys) == (
        f"dataset 'toy' has lines of 2 device models {MODELS} in row A/linear chain V/Ω=1 "
        f"γ/Ω=0: {IDEAL_TEXT} ({N_FOLDS} lines); readout_error [0.01, 0.08], position_jitter "
        "0, jitter_samples none, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0, "
        "global_detuning_offset 0 "
        f"({N_FOLDS} lines) (rows with more than one: 3 of 5).  " + REALISM_ADVICE
    )


def test_jitter_beside_an_ideal_run_is_refused_with_the_label_bonds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, _ = _control_run(geometries=("chain",))
    jittered = _modelled(run, position_jitter=0.2, jitter_samples=8, jitter_seed=3)
    assert _refusal(_modelled(run) + jittered, capsys) == (
        "dataset 'positive-control' (label_bonds [[0, 1], [1, 2], [2, 3]]) has lines of 2 "
        f"device models {MODELS} in row "
        f"A/linear chain V/Ω=1 γ/Ω=0: {IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, "
        f"position_jitter 0.2, jitter_samples 8, encoding square, detuning_jitter 0, "
        "rabi_spread 0, global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0, "
        "global_detuning_offset 0 "
        f"({N_FOLDS} lines) (rows with more than one: 3 of 5).  " + REALISM_ADVICE
    )
    # Another K is another model; another seed of the same model is not refused.
    assert "position_jitter 0.2, jitter_samples 4, encoding square" in _refusal(
        jittered + _modelled(run, position_jitter=0.2, jitter_samples=4, jitter_seed=3), capsys
    )
    reseeded = _modelled(run, position_jitter=0.2, jitter_samples=8, jitter_seed=4)
    assert summary.summarise(jittered + reseeded, permutations=99) == summary.summarise(
        jittered, permutations=99
    )


def test_another_encoding_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    ramped = _modelled(_records(), encoding=RAMP)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples none, encoding global-drive levels 8 t_ramp 0.0503 n_ramp_segments 32, "
        "detuning_jitter 0, rabi_spread 0, global_rabi_jitter 0, detuning_spread 0, "
        f"global_detuning_jitter 0, global_detuning_offset 0 ({N_FOLDS} lines) (rows with more "
        "than one: 3 of 5)."
    ) in _refusal(_modelled(_records()) + ramped, capsys)
    coarse = _modelled(_records(), encoding={**RAMP, "levels": 4})
    assert "encoding global-drive levels 4 t_ramp 0.0503 n_ramp_segments 32" in _refusal(
        ramped + coarse, capsys
    )


def test_lines_from_before_the_options_are_the_ideal_model_and_print_as_before() -> None:
    """
    A line written before #730, #731 and #732 has none of the keys: it was computed without
    the options, so it joins an ideal line of today, and the output is that of the lines
    without any config (the committed results file, read twice, checks the same on real
    lines in :func:`test_the_committed_results_summarise_as_before`).
    """
    old = [
        {**r, "feature_map": {"config": {"encoding": SQUARE}}} if r["arm"] != "C" else r
        for r in _modelled(_records())
    ]
    before = summary.summarise(_records(), permutations=99, long=True)
    assert summary.summarise(old + _modelled(_records()), permutations=99, long=True) == before
    assert {summary.feature_realism(r) for r in old} == {
        (None, 0.0, None, "square", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (None, 0.0, None, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }


def test_the_runner_and_the_summariser_read_one_model_alike() -> None:
    """The two readings of a line agree on lines of a preset run's every representation."""
    settings = dataclasses.replace(
        bench.QUICK,
        **bench.device_preset("aquila", 4 * math.pi),
        device="aquila",
        levels="continuous",
        jitter_samples=2,
    )
    for rep in bench.representations(settings):
        line = {"feature_map": rep.config}
        assert summary.feature_realism(line) == bench.feature_realism(line)
    (a,) = [r for r in bench.representations(settings) if r.arm == "A"]
    assert summary.feature_realism({"feature_map": a.config}) == (
        (0.01, 0.08),
        0.2,
        2,
        ("global-drive", None, 0.05, bench.AQUILA_RAMP_SEGMENTS),
        0.18,
        0.02,
        0.008,
        0.37,
        0.0,
        0.0,
    )


def test_the_detuning_jitter_and_the_rabi_spread_beside_an_ideal_run_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The two options of #889 are part of the device model, as the runner reads it."""
    offsets = _modelled(_records(), detuning_jitter=0.18, jitter_samples=8, jitter_seed=3)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples 8, encoding square, detuning_jitter 0.18, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0, "
        "global_detuning_offset 0 "
        f"({N_FOLDS} lines)"
    ) in _refusal(_modelled(_records()) + offsets, capsys)
    spread = _modelled(_records(), rabi_spread=0.02, jitter_seed=3)
    assert "encoding square, detuning_jitter 0, rabi_spread 0.02" in _refusal(
        _modelled(_records()) + spread, capsys
    )
    for line in offsets + spread:
        assert summary.feature_realism(line) == bench.feature_realism(line)


def test_the_global_rabi_jitter_beside_an_ideal_run_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The option of #896 is part of the device model, as the runner reads it."""
    fluctuation = _modelled(_records(), global_rabi_jitter=0.008, jitter_samples=8, jitter_seed=3)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples 8, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0.008, detuning_spread 0, global_detuning_jitter 0, "
        "global_detuning_offset 0 "
        f"({N_FOLDS} lines)"
    ) in _refusal(_modelled(_records()) + fluctuation, capsys)
    for line in fluctuation:
        assert summary.feature_realism(line) == bench.feature_realism(line)


def test_the_detuning_spread_beside_an_ideal_run_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The option of #897 is part of the device model, as the runner reads it."""
    spread = _modelled(_records(), detuning_spread=0.37, jitter_seed=3)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples none, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0.37, global_detuning_jitter 0, "
        "global_detuning_offset 0 "
        f"({N_FOLDS} lines)"
    ) in _refusal(_modelled(_records()) + spread, capsys)
    for line in spread:
        assert summary.feature_realism(line) == bench.feature_realism(line)


def test_the_global_detuning_jitter_beside_an_ideal_run_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The option of #905 is part of the device model, as the runner reads it: lines with a
    common offset are refused beside lines without it, and beside lines that draw the same
    variance per atom (another split of the 0.18 rad/µs).
    """
    common = _modelled(_records(), global_detuning_jitter=0.18, jitter_samples=8, jitter_seed=3)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples 8, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0.18, "
        f"global_detuning_offset 0 ({N_FOLDS} lines)"
    ) in _refusal(_modelled(_records()) + common, capsys)
    per_atom = _modelled(_records(), detuning_jitter=0.18, jitter_samples=8, jitter_seed=3)
    assert (
        "detuning_jitter 0.18, rabi_spread 0, global_rabi_jitter 0, detuning_spread 0, "
        f"global_detuning_jitter 0, global_detuning_offset 0 ({N_FOLDS} lines)"
    ) in _refusal(common + per_atom, capsys)
    for line in common:
        assert summary.feature_realism(line) == bench.feature_realism(line)


def test_the_global_detuning_offset_beside_an_ideal_run_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The option of #906 is part of the device model, as the runner reads it: lines with a
    fixed offset are refused beside lines without it, and the two ends of the bracket,
    ``+0.63`` and ``−0.63`` rad/µs, beside each other.
    """
    high = _modelled(_records(), global_detuning_offset=0.63)
    assert (
        f"{IDEAL_TEXT} ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples none, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0, "
        f"global_detuning_offset 0.63 ({N_FOLDS} lines)"
    ) in _refusal(_modelled(_records()) + high, capsys)
    low = _modelled(_records(), global_detuning_offset=-0.63)
    assert (
        f"global_detuning_offset 0.63 ({N_FOLDS} lines); readout_error none, position_jitter 0, "
        "jitter_samples none, encoding square, detuning_jitter 0, rabi_spread 0, "
        "global_rabi_jitter 0, detuning_spread 0, global_detuning_jitter 0, "
        f"global_detuning_offset -0.63 ({N_FOLDS} lines)"
    ) in _refusal(high + low, capsys)
    for line in high + low:
        assert summary.feature_realism(line) == bench.feature_realism(line)


# ---------------------------------------------------------------------------
# One row, one readout (#805)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_readout`.
READOUT_ADVICE = (
    "Its spread, intervals and paired tests would pool lines whose features were read at "
    "different times; summarise each run's lines on their own."
)
ONCE_TEXT = "readout_times none, once at the end of the pulse"


def test_lines_read_at_other_times_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    """
    A run without ``--readout-times`` and one with two times, of the same data, label, folds,
    measurement and device model: each of the 3 rows of A and B would pool both.  Refused at
    the first row of the scores table, naming each value with its number of lines.
    """
    once = _modelled(_records())
    timed = _modelled(_records(), readout_times=[0.125, 0.25])
    assert _refusal(once + timed, capsys) == (
        "dataset 'toy' has lines of 2 readouts (readout_times) in row A/linear chain V/Ω=1 "
        f"γ/Ω=0: {ONCE_TEXT} ({N_FOLDS} lines); readout_times [0.125, 0.25] µs ({N_FOLDS} "
        "lines) (rows with more than one: 3 of 5).  " + READOUT_ADVICE
    )
    five = _modelled(_records(), readout_times=[0.05, 0.1, 0.15, 0.2, 0.25])
    assert "readout_times [0.05, 0.1, 0.15, 0.2, 0.25] µs (13 lines)" in _refusal(
        timed + five, capsys
    )
    # The end of the pulse given as a time is kept apart from no time, as recorded.
    assert "readout_times [0.25] µs" in _refusal(
        once + _modelled(_records(), readout_times=[0.25]), capsys
    )


def test_one_run_with_times_summarises_as_its_lines_without_a_config() -> None:
    """
    Per row: in one run with times A and B read at them and C at none, and the output is
    that of the same lines without any config.  A line without the key, written before
    #805 or without the option, reads once at the end of the pulse.
    """
    timed = _modelled(_records(), readout_times=[0.125, 0.25])
    before = summary.summarise(_records(), permutations=99, long=True)
    assert summary.summarise(timed, permutations=99, long=True) == before
    assert {summary.feature_readout(r) for r in timed} == {(0.125, 0.25), None}
    assert {summary.feature_readout(r) for r in _modelled(_records()) + _records()} == {None}


def test_the_runner_and_the_summariser_read_one_readout_alike() -> None:
    settings = dataclasses.replace(bench.QUICK, readout_times=(0.05, 0.1, 0.25))
    found = {}
    for rep in bench.representations(settings):
        line = {"feature_map": rep.config}
        assert summary.feature_readout(line) == bench.feature_readout(line)
        found[rep.arm] = summary.feature_readout(line)
    assert found == {
        "A": (0.05, 0.1, 0.25),
        "B": (0.05, 0.1, 0.25),
        "C": None,
        "D": None,
        "D-hybrid": None,
    }


# ---------------------------------------------------------------------------
# One row, one pulse (#810)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_pulse`.
PULSE_ADVICE = (
    "Its spread, intervals and paired tests would pool lines whose features come from pulses "
    "of different lengths; summarise each run's lines on their own."
)


def _pulsed(omega_t: float) -> list[dict[str, Any]]:
    """
    ``_modelled(_records())`` as a run of the runner's ``--omega-t omega_t`` writes it at the
    reference Ω: arms A and B record ``omega_t`` and the encoding's ``t = ΩT/Ω``; arm C
    records ``null`` for both.
    """
    out = []
    for r in _modelled(_records()):
        if r["arm"] == "C":
            out.append({**r, "omega_t": None})
            continue
        config = {
            **r["feature_map"]["config"],
            "encoding": {**SQUARE, "t": omega_t / (4 * math.pi)},
        }
        out.append(
            {**r, "omega_t": omega_t, "feature_map": {**r["feature_map"], "config": config}}
        )
    return out


def test_two_runs_that_differ_only_in_omega_t_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    A run at the default ``ΩT = π`` and one at ``5π``, of the same data, label, folds,
    measurement, device model and readout: each of the 3 rows of A and B would pool both.
    Refused at the first row of the scores table, naming each pulse with its number of lines.
    """
    one, five = _pulsed(math.pi), _pulsed(5 * math.pi)
    assert _refusal(one + five, capsys) == (
        "dataset 'toy' has lines of 2 pulses (omega_t, T) in row A/linear chain V/Ω=1 γ/Ω=0: "
        f"omega_t 3.14159 (ΩT/π = 1), T 0.25 µs ({N_FOLDS} lines); omega_t 15.708 (ΩT/π = 5), "
        f"T 1.25 µs ({N_FOLDS} lines) (rows with more than one: 3 of 5).  " + PULSE_ADVICE
    )
    for check in (summary.feature_measurement, summary.feature_realism, summary.feature_readout):
        assert {check(r) for r in one} == {check(r) for r in five}


def test_one_pulse_summarises_as_before_and_a_line_without_omega_t_is_a_pi_pulse(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Per row: one run at ``5π`` summarises as its lines without any config, since C has no
    pulse.  A line without ``omega_t``, written before #810, has ``ΩT = π``: it joins a line
    of a default run of today and is refused beside a ``5π`` line.
    """
    before = summary.summarise(_records(), permutations=99, long=True)
    assert summary.summarise(_pulsed(5 * math.pi), permutations=99, long=True) == before
    old = [{k: v for k, v in r.items() if k != "omega_t"} for r in _pulsed(math.pi)]
    assert summary.summarise(old + _pulsed(math.pi), permutations=99, long=True) == (
        summary.summarise(_records() + _records(), permutations=99, long=True)
    )
    assert "omega_t 3.14159 (ΩT/π = 1), T 0.25 µs" in _refusal(old + _pulsed(5 * math.pi), capsys)
    assert {summary.feature_pulse(r) for r in old} == {(math.pi, 0.25), None}


def test_the_runner_and_the_summariser_read_one_pulse_alike() -> None:
    settings = dataclasses.replace(bench.QUICK, omega_t=5 * math.pi)
    found = {}
    for rep in bench.representations(settings):
        line = {"feature_map": rep.config, **bench._grid_fields(rep, settings)}
        assert summary.feature_pulse(line) == bench.feature_pulse(line)
        found[rep.arm] = summary.feature_pulse(line)
    pulse = (5 * math.pi, 1.25)
    assert found == {"A": pulse, "B": pulse, "C": None, "D": None, "D-hybrid": None}


# ---------------------------------------------------------------------------
# One row, one set of observables (#820)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_one_correlations`.
CORRELATIONS_ADVICE = (
    "Its spread, intervals and paired tests would pool lines whose features hold different "
    "observables; summarise each run's lines on their own."
)
ATOMS_TEXT = "correlations false, ⟨n_i⟩ only"
PAIRS_TEXT = "correlations true, ⟨n_i⟩ and ⟨n_i n_j⟩, i < j"


def test_lines_with_and_without_the_pairs_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    A run without ``--correlations`` and one with it, of the same data, label, folds,
    measurement, device model, readout times and pulse: each of the 3 rows of A and B would
    pool both.  Refused at the first row of the scores table, naming each value with its
    number of lines, for one input and for either file of ``--against``.
    """
    atoms = _modelled(_records(), correlations=False)
    pairs = _modelled(_records(), correlations=True)
    assert _refusal(atoms + pairs, capsys) == (
        "dataset 'toy' has lines of 2 feature sets (correlations) in row A/linear chain "
        f"V/Ω=1 γ/Ω=0: {ATOMS_TEXT} ({N_FOLDS} lines); {PAIRS_TEXT} ({N_FOLDS} lines) (rows "
        "with more than one: 3 of 5).  " + CORRELATIONS_ADVICE
    )
    for check in (
        summary.feature_measurement,
        summary.feature_realism,
        summary.feature_readout,
        summary.feature_pulse,
    ):
        assert {check(r) for r in atoms} == {check(r) for r in pairs}
    ideal, device = _ideal_and_device()
    mixed = [
        {
            **r,
            "feature_map": {
                **r["feature_map"],
                "config": {**r["feature_map"]["config"], "correlations": True},
            },
        }
        if r["feature_map"] is not None and r["fold"] == 0
        else r
        for r in device
    ]
    assert "2 feature sets (correlations)" in _paired_refusal(mixed, ideal, capsys)


def test_one_run_with_the_pairs_summarises_as_its_lines_without_a_config() -> None:
    """
    Per row: in one run with the option A and B read the pairs and C reads no map, and the
    output is that of the same lines without any config.  A line without the key, whose
    config predates it, reads no pairs and joins a line of today without the option.
    """
    before = summary.summarise(_records(), permutations=99, long=True)
    pairs = _modelled(_records(), correlations=True)
    assert summary.summarise(pairs, permutations=99, long=True) == before
    atoms = _modelled(_records(), correlations=False)
    assert summary.summarise(_modelled(_records()) + atoms, permutations=99, long=True) == (
        summary.summarise(_records() + _records(), permutations=99, long=True)
    )
    assert {summary.feature_correlations(r) for r in pairs} == {True, False}
    assert {summary.feature_correlations(r) for r in _modelled(_records()) + atoms} == {False}


def test_the_runner_and_the_summariser_read_one_set_of_observables_alike() -> None:
    for correlations in (False, True):
        settings = dataclasses.replace(bench.QUICK, correlations=correlations)
        found = {}
        for rep in bench.representations(settings):
            line = {"feature_map": rep.config}
            assert summary.feature_correlations(line) == bench.feature_correlations(line)
            found[rep.arm] = summary.feature_correlations(line)
        paired = {"A": correlations, "B": correlations}
        assert found == {**paired, "C": False, "D": False, "D-hybrid": False}


# ---------------------------------------------------------------------------
# Two runs on the same folds (#784)
# ---------------------------------------------------------------------------

#: The tail of every refusal of :func:`summary._check_same_folds`.
FOLDS_ADVICE = (
    "`--against` is paired by fold index, so both runs must rest on the same data and the "
    "same folds; run the second with the data, seeds and --folds of the first."
)


def _ideal_and_device(shift: float = 0.02) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    An ideal run of :func:`_records` on the 13 folds of :func:`_partition`, and the same run
    under the Aquila detection error whose arm A at ``V/Ω = 1`` scores ``shift`` more in
    every fold.  Both carry one fingerprint, as two runs of the same data and seeds do.
    """
    lines = _with_split([{**r, "data_sha256": "f" * 64} for r in _records()], 13, _partition)
    ideal = _modelled(lines)
    device = _modelled(lines, readout_error=[0.01, 0.08])
    for r in device:
        if r["arm"] == "A" and r["v_over_omega"] == 1.0:
            r["mcc"] += shift
    return ideal, device


def _paired_main(device: list[dict[str, Any]], ideal: list[dict[str, Any]], *extra: str) -> str:
    """``main`` on ``device.jsonl --against ideal.jsonl``, each path read as the given lines."""
    files = {"device.jsonl": device, "ideal.jsonl": ideal}
    text: str = summary.main(
        ["device.jsonl", "--against", "ideal.jsonl", *extra], read=lambda p: files[str(p)]
    )
    return text


def _paired_refusal(
    device: list[dict[str, Any]],
    ideal: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> str:
    """The message ``main`` refuses ``device --against ideal`` with, after printing nothing."""
    with pytest.raises(ValueError) as caught:
        _paired_main(device, ideal)
    assert capsys.readouterr() == ("", "")
    return str(caught.value)


def test_a_shift_of_one_row_pairs_to_the_shift_at_the_exact_floor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    The closed-form limit.  Arm A at ``V/Ω = 1`` scores 0.02 more in each of the 13 folds of
    the device run; every other line is the ideal run's.  That row's device − ideal is +0.02
    in every fold, and so is the A − B difference of differences there (B is unchanged): won
    in all 13 folds, the exact two-sided p is the floor ``2/2^13``.  The other 4 rows (A at
    ``V/Ω = 10``, B, C with both heads) and the other A − B cell differ by 0 in every fold,
    an undefined test that holds a ``p = 1`` slot: one Holm family of ``m = 5 + 2 = 7``,
    whose two smallest p become ``max(7 · 2/2^13, 6 · 2/2^13) = 7 · 2/2^13``.  The same two
    runs read as one input stay refused by #775's guard.
    """
    ideal, device = _ideal_and_device()
    assert "2 device models" in _refusal(ideal + device, capsys)
    floor = 2 / 2**N_FOLDS
    family = summary.paired_comparisons(summary._rows(device), summary._rows(ideal))
    assert [c["kind"] for c in family].count("row") == 5
    assert [c["kind"] for c in family].count("A − B") == 2
    won = [c for c in family if c["a"][3] == 1.0]
    assert [c["kind"] for c in won] == ["row", "A − B"]
    for c in won:
        assert (c["n_folds"], c["n_pairs"]) == (N_FOLDS, N_FOLDS)
        assert c["mean_diff"] == pytest.approx(0.02, abs=1e-12)
        assert (c["p"], c["min_p"], c["effect"]) == pytest.approx((floor, floor, 1.0))
        assert c["p_holm"] == pytest.approx(7 * floor)
    for c in family:
        if c["a"][3] != 1.0:
            assert math.isnan(c["p"]) and c["mean_diff"] == 0.0 and c["p_holm"] == 1.0
    text = _paired_main(device, ideal, "--long")
    assert capsys.readouterr().out == text + "\n"
    assert text.startswith("## toy\n")
    assert (
        "Paired by fold: `device.jsonl` − `ideal.jsonl` (`--against`).  "
        "Folds per comparison: [13].  Holm family: 7 comparisons at α = 0.05, first threshold "
        "α/m = 0.0071; its own, apart from the family of each file's summary."
    ) in text
    assert "Rows of one file only, not compared: none." in text
    assert (
        "| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.020 | 13 | 2.44e-04 | 2.44e-04 | "
        "0.0017 **✓** | +1.00 |"
    ) in text
    assert "| C/mlp | 13 | +0.000 | 0 | – | – | 1.0000 | +0.00 |" in text
    # The A − B grid of the difference of differences, and its row with --long.
    assert "| 1 | +0.020 (0.0017 ✓) |" in text
    assert "| 10 | +0.000 (1.0000) |" in text
    assert (
        "| A/linear chain V/Ω=1 γ/Ω=0 | B/linear γ/Ω=0 | 13 | +0.020 | 13 | 2.44e-04 | "
        "2.44e-04 | 0.0017 **✓** | +1.00 |"
    ) in text


def test_the_against_headings_name_the_two_files(capsys: pytest.CaptureFixture[str]) -> None:
    """
    #829: two ideal runs of the same folds, as #821's note pairs five readouts against one,
    are no device − ideal.  The section's first line and every table heading name the
    difference by the two files, the positional file first, and no line calls either run the
    device or the ideal one; ``--against`` takes ``OTHER``.  The numbers are those of
    :func:`test_a_shift_of_one_row_pairs_to_the_shift_at_the_exact_floor`, whose device run
    is this ``k5.jsonl`` under a device model: one row +0.02 in all 13 folds, Holm
    ``7 · 2/2^13 = 0.0017``.
    """
    ideal, _ = _ideal_and_device()
    k5 = [
        {**r, "mcc": r["mcc"] + 0.02} if r["arm"] == "A" and r["v_over_omega"] == 1.0 else r
        for r in ideal
    ]
    files = {"k5.jsonl": k5, "k1.jsonl": ideal}
    text: str = summary.main(
        ["k5.jsonl", "--against", "k1.jsonl", "--long"], read=lambda p: files[str(p)]
    )
    assert capsys.readouterr().out == text + "\n"
    lines = text.split("\n")
    assert lines[:3] == [
        "## toy",
        "",
        (
            "Paired by fold: `k5.jsonl` − `k1.jsonl` (`--against`).  Folds per comparison: "
            "[13].  Holm family: 7 comparisons at α = 0.05, first threshold α/m = 0.0071; its "
            "own, apart from the family of each file's summary."
        ),
    ]
    assert [line for line in lines if line.startswith("#")] == [
        "## toy",
        "### Every row: `k5.jsonl` − `k1.jsonl` (MCC, paired by fold)",
        "### A − B: `k5.jsonl` − `k1.jsonl` (MCC, paired by fold)",
        "### Every A − B comparison",
    ]
    assert "device" not in text.lower() and "ideal" not in text.lower()
    assert (
        "| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.020 | 13 | 2.44e-04 | 2.44e-04 | "
        "0.0017 **✓** | +1.00 |"
    ) in text
    assert "| 1 | +0.020 (0.0017 ✓) |" in text
    with pytest.raises(SystemExit):
        summary.main(["--help"])
    usage = capsys.readouterr().out
    assert "[--against OTHER]" in usage and "IDEAL" not in usage


@pytest.mark.parametrize("b_in", ["neither", "device"])
def test_runs_without_arm_b_in_both_say_so_in_one_line_and_print_no_empty_table(
    b_in: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    #843: arm A in both runs but B not (in neither run, as two runs of ``--arms A C``, or in
    the device run only, a row of one file only) gives no A − B cell, so the A − B section is
    the one line that says so, as without arm A in both, and no table is printed without
    rows, with ``--long`` too.

    Its Holm family is what it was before: the 4 rows in both, A at ``V/Ω = 1`` +0.02 in all
    13 folds (``p = 2/2^13``, Holm ``4 · 2/2^13 = 2^−10``), A at ``V/Ω = 10`` and C with both
    heads 0 in every fold (undefined, a ``p = 1`` slot), as in
    :func:`test_a_shift_of_one_row_pairs_to_the_shift_at_the_exact_floor` without its B row
    and A − B cells.
    """
    ideal, device = _ideal_and_device()
    ideal = [r for r in ideal if r["arm"] != "B"]
    if b_in == "neither":
        device = [r for r in device if r["arm"] != "B"]
    floor = 2 / 2**N_FOLDS
    family = summary.paired_comparisons(summary._rows(device), summary._rows(ideal))
    assert [(c["kind"], c["a"][0], c["a"][3]) for c in family] == [
        ("row", "A", 1.0),
        ("row", "A", 10.0),
        ("row", "C", None),
        ("row", "C", None),
    ]
    assert family[0]["p"] == pytest.approx(floor)
    assert all(math.isnan(c["p"]) for c in family[1:])
    assert [c["p_holm"] for c in family] == pytest.approx([4 * floor, 1.0, 1.0, 1.0])
    only = (
        "in `device.jsonl` 1 (B/linear γ/Ω=0), in `ideal.jsonl` none"
        if b_in == "device"
        else "none"
    )
    for extra in ([], ["--long"]):
        text = _paired_main(device, ideal, *extra)
        assert capsys.readouterr().out == text + "\n"
        assert (
            "Holm family: 4 comparisons at α = 0.05, first threshold α/m = 0.0125; its own"
        ) in text
        assert f"Rows of one file only, not compared: {only}." in text
        assert "| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.020 | 13 | 2.44e-04 | 2.44e-04 | " in text
        assert _section(
            text, "### A − B: `device.jsonl` − `ideal.jsonl` (MCC, paired by fold)"
        ) == (
            "Mean Δ(A − B) = (A − B in `device.jsonl`) − (A − B in `ideal.jsonl`) over the "
            "folds (Holm-adjusted p; ✓: at most α).\n\n"
            "(no arm B rows in both runs, so no A − B difference is compared)\n"
        )
        assert "Head `" not in text and "### Every A − B comparison" not in text
        assert _empty_tables(text) == []


def _six_folds(arm: str, mccs: list[float], **where: Any) -> list[dict[str, Any]]:
    """The lines of one row over 6 folds of 36 rows (fold ``k``: rows ``k, k + 6, …``)."""
    return [
        {
            **_line(arm, "linear", k, mcc, **where),
            "data_sha256": "e" * 64,
            "n_splits": 6,
            "test_idx": list(range(k, 36, 6)),
        }
        for k, mcc in enumerate(mccs)
    ]


def test_a_hand_built_difference_and_its_exact_p_are_reproduced() -> None:
    """
    Six folds, typed in by hand.  Per fold ``k``, ideal ``A_k`` and ``B_k``; the device run
    adds ``e = 0.1`` to B and ``d_k + e`` to A, with ``d = (0.05, −0.01, 0.03, 0.04, 0.02,
    0.06)``.  Then

    * row A: device − ideal is ``d_k + 0.1 > 0`` in every fold, mean ``0.1 + 0.19/6``, and
      ``p = 2/2^6`` (every sign positive);
    * row B: ``0.1`` in every fold, every ``|d|`` tied: ``W+`` is the maximum, ``p = 2/2^6``;
    * A − B: ``(A − B)_device − (A − B)_ideal = d_k``, mean ``0.19/6``; the ranks of ``|d|``
      are 5, 1, 3, 4, 2, 6 and the one negative has rank 1, so ``W− = 1``, and of the 2^6
      sign patterns two have ``W− ≤ 1`` (none negative, rank 1 negative):
      ``p = 2 · 2/2^6 = 1/16``, which ``scipy.stats.wilcoxon`` (exact) gives too.

    Holm over the three, ``(1/32, 1/32, 1/16)``: ``3/32``, ``max(3/32, 2/32)``,
    ``max(3/32, 1/16)``, so ``3/32`` each.  The device run's extra row (A at ``V/Ω = 10``)
    and the ideal run's C row are listed, not compared, and not in the family; the ideal
    run's second dataset, ``other``, is listed as a group of one file only.  Swapping the
    files negates every mean and keeps every p.
    """
    from scipy import stats  # a core dependency (pyproject.toml): never skipped

    ideal_a = [0.30, 0.25, 0.40, 0.35, 0.20, 0.45]
    ideal_b = [0.10, 0.12, 0.08, 0.11, 0.09, 0.10]
    d = [0.05, -0.01, 0.03, 0.04, 0.02, 0.06]
    device_a = [a + dk + 0.1 for a, dk in zip(ideal_a, d, strict=True)]
    device_b = [b + 0.1 for b in ideal_b]
    ideal = (
        _six_folds("A", ideal_a, v=1.0, gamma=0.0)
        + _six_folds("B", ideal_b, v=1.0, gamma=0.0)
        + _six_folds("C", [0.2] * 6)
        + [{**r, "dataset": "other"} for r in _six_folds("C", [0.2] * 6)]
    )
    device = (
        _six_folds("A", device_a, v=1.0, gamma=0.0)
        + _six_folds("A", ideal_a, v=10.0, gamma=0.0)
        + _six_folds("B", device_b, v=1.0, gamma=0.0)
    )
    assert stats.wilcoxon(d, method="exact").pvalue == pytest.approx(1 / 16)
    assert stats.wilcoxon([x + 0.1 for x in d], method="exact").pvalue == pytest.approx(1 / 32)
    device_rows = summary._rows(summary.groups(device)[("toy", None)])
    ideal_rows = summary._rows(summary.groups(ideal)[("toy", None)])
    family = summary.paired_comparisons(device_rows, ideal_rows)
    found = {(c["kind"], c["a"][0]): c for c in family}
    assert sorted(found) == [("A − B", "A"), ("row", "A"), ("row", "B")]
    expected = {
        ("row", "A"): (0.1 + 0.19 / 6, 1 / 32),
        ("row", "B"): (0.1, 1 / 32),
        ("A − B", "A"): (0.19 / 6, 1 / 16),
    }
    for kind, (mean, p) in expected.items():
        assert found[kind]["n_folds"] == 6
        assert found[kind]["mean_diff"] == pytest.approx(mean, abs=1e-12)
        assert found[kind]["p"] == pytest.approx(p)
        assert found[kind]["p_holm"] == pytest.approx(3 / 32)
    raw = np.array([c["p"] for c in family])
    assert [c["p_holm"] for c in family] == pytest.approx(_holm(raw).tolist())
    # Paired by the fold index, not by the order of the lines: the device file read backwards
    # (fold 5 first) gives the same family.  Paired by position, row A would differ by 0.31,
    # 0.07, 0.09, 0.18, 0.14 and 0, and its p would be 2/2^5.
    backwards = summary._rows(summary.groups(device[::-1])[("toy", None)])
    assert summary.paired_comparisons(backwards, ideal_rows) == family
    swapped = summary.paired_comparisons(ideal_rows, device_rows)
    for c, s in zip(family, swapped, strict=True):
        assert (s["kind"], s["a"]) == (c["kind"], c["a"])
        assert s["mean_diff"] == pytest.approx(-c["mean_diff"], abs=1e-12)
        assert s["p"] == pytest.approx(c["p"])
    text = summary.summarise_paired(device, ideal, names=("aquila.jsonl", "ideal.jsonl"))
    assert text.startswith("## toy\n") and "Holm family: 3 comparisons" in text
    assert (
        "Rows of one file only, not compared: in `aquila.jsonl` 1 (A/linear chain V/Ω=10 "
        "γ/Ω=0), in `ideal.jsonl` 1 (C/linear)."
    ) in text
    assert (
        "| A/linear chain V/Ω=1 γ/Ω=0 | 6 | +0.132 | 6 | 0.0312 | 0.0312 | 0.0938 | +1.00 |"
    ) in text
    assert "| 1 | +0.032 (0.0938) |" in text
    assert text.endswith("## other\n\nIn `ideal.jsonl` only, not compared.\n")


CHAIN = [[0, 1], [1, 2], [2, 3]]
RING = [[0, 1], [1, 2], [2, 3], [3, 0]]


def _labelled(lines: list[dict[str, Any]], bonds: list[list[int]]) -> list[dict[str, Any]]:
    """``lines`` as one label's group: its ``label_bonds`` and a fingerprint of its own."""
    return [{**r, "label_bonds": bonds, "data_sha256": str(len(bonds)) * 64} for r in lines]


def test_a_label_of_one_file_only_is_listed_and_the_shared_label_is_compared(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    #741 across the files: an ideal file holds the chain and the ring control of one
    dataset, the device file the chain control only.  The chain groups pair; the ring group
    is a group of one file only, listed and not compared, not a reason to refuse the chain.
    Chain, 6 folds: the device run adds ``0.01 k`` (``k = 1, …, 6``) to A in fold ``k − 1``
    and leaves B as it is.  Row A and its A − B cell: every ``d_k > 0``, mean ``0.035``,
    ``p = 2/2^6 = 1/32``; row B differs by 0 in every fold, undefined, a ``p = 1`` slot.
    Holm over ``(1/32, 1/32, 1)``: ``3/32``, ``max(3/32, 2/32)``, ``1``.  A dataset with no
    label in both files, and a group of both on other data, are still refused.
    """
    ideal_a = [0.30, 0.25, 0.40, 0.35, 0.20, 0.45]
    ideal_b = [0.10, 0.12, 0.08, 0.11, 0.09, 0.10]
    shift = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    device_a = [a + s for a, s in zip(ideal_a, shift, strict=True)]
    chain_ideal = _labelled(
        _six_folds("A", ideal_a, v=1.0, gamma=0.0) + _six_folds("B", ideal_b, v=1.0, gamma=0.0),
        CHAIN,
    )
    chain_device = _labelled(
        _six_folds("A", device_a, v=1.0, gamma=0.0) + _six_folds("B", ideal_b, v=1.0, gamma=0.0),
        CHAIN,
    )
    ring = _labelled(
        _six_folds("A", [0.5] * 6, v=1.0, gamma=0.0)
        + _six_folds("B", [0.4] * 6, v=1.0, gamma=0.0),
        RING,
    )
    ideal = chain_ideal + ring
    text = _paired_main(chain_device, ideal)
    assert capsys.readouterr().out == text + "\n"
    chain_heading = f"## toy, label_bonds {CHAIN}\n\n"
    ring_section = f"## toy, label_bonds {RING}\n\nIn `ideal.jsonl` only, not compared.\n"
    assert text.startswith(chain_heading) and text.endswith(ring_section)
    chain_text = text[: -len(ring_section)]
    assert "Holm family: 3 comparisons" in chain_text
    assert "Rows of one file only, not compared: none." in chain_text
    assert (
        "| A/linear chain V/Ω=1 γ/Ω=0 | 6 | +0.035 | 6 | 0.0312 | 0.0312 | 0.0938 | +1.00 |"
    ) in chain_text
    assert "| B/linear γ/Ω=0 | 6 | +0.000 | 0 | – | – | 1.0000 | +0.00 |" in chain_text
    assert "| 1 | +0.035 (0.0938) |" in chain_text
    family = summary.paired_comparisons(summary._rows(chain_device), summary._rows(chain_ideal))
    found = {(c["kind"], c["a"][0]): c for c in family}
    for kind in (("row", "A"), ("A − B", "A")):
        assert found[kind]["mean_diff"] == pytest.approx(0.035, abs=1e-12)
        assert (found[kind]["p"], found[kind]["p_holm"]) == pytest.approx((1 / 32, 3 / 32))
    assert math.isnan(found[("row", "B")]["p"]) and found[("row", "B")]["p_holm"] == 1.0
    # Read the other way round, the ring group is the device file's only.
    assert _paired_main(ideal, chain_device).endswith(
        f"## toy, label_bonds {RING}\n\nIn `device.jsonl` only, not compared.\n"
    )
    capsys.readouterr()
    # No label in both files: refused, naming the dataset and each file's labels.
    assert _paired_refusal(ring, chain_device, capsys) == (
        f"dataset 'toy' has label_bonds {RING} in `device.jsonl` but {CHAIN} in "
        "`ideal.jsonl`.  " + FOLDS_ADVICE
    )
    # The chain group of both on other data: refused, naming the group, ring or no ring.
    other = [{**r, "data_sha256": "0" * 64} for r in chain_device]
    assert _paired_refusal(other, ideal, capsys) == (
        f"dataset 'toy' (label_bonds {CHAIN}) has data_sha256 {'0' * 64} in `device.jsonl` "
        f"but {'3' * 64} in `ideal.jsonl`.  " + FOLDS_ADVICE
    )


def test_runs_on_other_folds_are_refused_naming_the_group_and_the_first_fold(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    #742 and #753 across the two files: the device run swaps rows 68 and 72 between folds 3
    and 7 (as another ``--seed`` of a UCI dataset draws), each file one split on its own.
    Refused before anything is printed, naming the group, the first fold whose test sets
    differ with each file's set, and every such fold.  Another ``n_splits``, another
    ``data_sha256`` (or none) and other ``label_bonds`` are refused too, and so is a file
    that fails a guard of its own (#775), with that guard's message.
    """
    ideal, device = _ideal_and_device()
    swap = {3: [3, 16, 29, 42, 55, 72], 7: [7, 20, 33, 46, 59, 68]}
    reshuffled = _with_split(device, 13, lambda k: swap.get(k, _partition(k)))
    assert summary.summarise(reshuffled, permutations=99)
    assert _paired_refusal(reshuffled, ideal, capsys) == (
        "dataset 'toy' has other test sets (test_idx) in the two runs for fold 3: "
        f"6 rows, sha256 {_digest(swap[3])} in `device.jsonl`, "
        f"6 rows, sha256 {_digest(_partition(3))} in `ideal.jsonl` "
        "(folds that differ: [3, 7]).  " + FOLDS_ADVICE
    )
    fifteen = _with_split(device, 15, lambda k: list(range(k, 78, 15)))
    assert _paired_refusal(fifteen, ideal, capsys) == (
        "dataset 'toy' has n_splits 15 in `device.jsonl` but 13 in `ideal.jsonl`.  " + FOLDS_ADVICE
    )
    other_data = [{**r, "data_sha256": "0" * 64} for r in device]
    assert _paired_refusal(other_data, ideal, capsys) == (
        f"dataset 'toy' has data_sha256 {'0' * 64} in `device.jsonl` but {'f' * 64} in "
        "`ideal.jsonl`.  " + FOLDS_ADVICE
    )
    unrecorded = [{k: v for k, v in r.items() if k != "data_sha256"} for r in device]
    assert "data_sha256 not recorded in `device.jsonl` but " in _paired_refusal(
        unrecorded, ideal, capsys
    )
    chain = [{**r, "label_bonds": [[0, 1], [1, 2], [2, 3]]} for r in device]
    assert _paired_refusal(chain, ideal, capsys) == (
        "dataset 'toy' has label_bonds [[0, 1], [1, 2], [2, 3]] in `device.jsonl` but not "
        "recorded in `ideal.jsonl`.  " + FOLDS_ADVICE
    )
    mixed = device + _modelled(device, readout_error=[0.02, 0.05])
    assert "2 device models" in _paired_refusal(mixed, ideal, capsys)
    assert "2 device models" in _paired_refusal(ideal, mixed, capsys)


def test_the_fold_refusals_name_neither_run_device_nor_ideal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    #845: two ideal runs, as #821 pairs five readouts against one, refused on other folds
    (:func:`summary._check_same_folds`) or without a label in common
    (:func:`summary._check_same_labels`).  Each message names the two files, as the
    ``--against`` headings do (#829), and ends with the tail every such refusal shares, written
    out here: it calls neither run the device or the ideal one.
    """
    ideal, _ = _ideal_and_device()

    def refusal(k5: list[dict[str, Any]], k1: list[dict[str, Any]]) -> str:
        files = {"k5.jsonl": k5, "k1.jsonl": k1}
        with pytest.raises(ValueError) as caught:
            summary.main(["k5.jsonl", "--against", "k1.jsonl"], read=lambda p: files[str(p)])
        assert capsys.readouterr() == ("", "")
        return str(caught.value)

    tail = (
        "`--against` is paired by fold index, so both runs must rest on the same data and the "
        "same folds; run the second with the data, seeds and --folds of the first."
    )
    fifteen = refusal(_with_split(ideal, 15, lambda k: list(range(k, 78, 15))), ideal)
    assert fifteen == "dataset 'toy' has n_splits 15 in `k5.jsonl` but 13 in `k1.jsonl`.  " + tail
    chain = refusal([{**r, "label_bonds": CHAIN} for r in ideal], ideal)
    assert chain == (
        f"dataset 'toy' has label_bonds {CHAIN} in `k5.jsonl` but not recorded in `k1.jsonl`.  "
        + tail
    )
    for message in (fifteen, chain):
        assert "device" not in message.lower() and "ideal" not in message.lower()


def test_the_committed_control_against_a_shifted_copy_pairs_every_row() -> None:
    """
    The chain control of #737 against a copy of itself whose arm A lines score 0.01 more:
    every row of the file is in both and compared, and every A row has its A − B cell.  A's
    rows and cells differ by +0.01 in all 13 folds (p at the floor ``2/2^13``), every other
    row by 0 (undefined, ``p = 1``), so each Holm p of A is ``min(1, m · 2/2^13)``, ``m`` the
    rows plus the cells.  Without ``--against`` the file still summarises to its pinned
    digest (:func:`test_the_committed_geometry_results_summarise`).
    """
    name, *_ = GEOMETRY_RESULTS[0]
    ideal = summary.read_records(ROOT / "docs/results" / name)
    device = [{**r, "mcc": r["mcc"] + 0.01} if r["arm"] == "A" else r for r in ideal]
    rows = summary._rows(ideal)
    family = summary.paired_comparisons(summary._rows(device), rows)
    assert [c["kind"] for c in family].count("row") == len(rows)
    assert [c["kind"] for c in family].count("A − B") == sum(1 for k in rows if k[0] == "A")
    m = len(family)
    for c in family:
        if c["a"][0] == "A":
            assert c["mean_diff"] == pytest.approx(0.01, abs=1e-12)
            assert (c["n_folds"], c["p"]) == (N_FOLDS, pytest.approx(2 / 2**N_FOLDS))
            assert c["p_holm"] == pytest.approx(min(1.0, m * 2 / 2**N_FOLDS))
        else:
            assert c["mean_diff"] == 0.0 and math.isnan(c["p"]) and c["p_holm"] == 1.0
    text = summary.summarise_paired(device, ideal)
    assert f"Holm family: {m} comparisons" in text
    assert "Rows of one file only, not compared: none." in text


# ---------------------------------------------------------------------------
# The trained analog arms (#891)
# ---------------------------------------------------------------------------

#: Every arm of the runner, the trained analog ones last.
EVERY_ARM = ("A", "B", "C", "D", "A-hybrid", "B-hybrid")


def _trained() -> list[dict[str, Any]]:
    """
    :func:`_records` and the trained analog arms at its grid points, as the runner writes
    them: ``A-hybrid`` at both ``V/Ω``, ``B-hybrid`` computed at the first and reused at the
    second.  ``A-hybrid`` beats A's linear head by 0.2 in every fold at ``V/Ω = 1`` and is
    within ±0.01 of it at ``V/Ω = 10``; ``B-hybrid`` is B's score less 0.05.
    """
    out = _records()
    for r in list(out):
        if r["arm"] == "A":
            shift = 0.2 if r["v_over_omega"] == 1.0 else (-1) ** r["fold"] * 0.01
            out.append({**r, "arm": "A-hybrid", "head": "hybrid", "mcc": r["mcc"] + shift})
        if r["arm"] == "B":
            out.append({**r, "arm": "B-hybrid", "head": "hybrid", "mcc": r["mcc"] - 0.05})
    return out


def _mcc(records: list[dict[str, Any]], arm: str, v: float | None) -> np.ndarray:
    """MCC by fold of the computed lines of ``arm`` at ``V/Ω = v`` (any ``v`` for B)."""
    found = {
        r["fold"]: r["mcc"]
        for r in records
        if r["arm"] == arm
        and r["reused_from_v_over_omega"] is None
        and (v is None or r["v_over_omega"] == v)
    }
    return np.array([found[k] for k in range(N_FOLDS)])


def test_the_trained_arms_are_paired_with_arm_a_and_with_each_other() -> None:
    """
    ``A-hybrid − A`` pairs A's linear head at the same geometry and grid point, and
    ``A-hybrid − B-hybrid`` the one ``B-hybrid`` row of its γ/Ω; both join the family.
    """
    records = _trained()
    rows = summary._rows(records)
    hybrid_b = rows[("B-hybrid", "hybrid", None, None, 0.0)]
    assert len(hybrid_b) == N_FOLDS  # computed once, the reused lines left out
    assert all(r["reused_from_v_over_omega"] is None for r in hybrid_b.values())
    family = summary.comparisons(rows)
    kinds = [c["kind"] for c in family]
    assert kinds.count("A − B") == 2
    assert kinds.count("A-hybrid − A") == 2
    assert kinds.count("A-hybrid − B-hybrid") == 2
    # A at two V/Ω, B once, A-hybrid at two, B-hybrid once, each against two baselines.
    assert kinds.count("arm − baseline") == (2 + 1 + 2 + 1) * 2
    raw = [c["p"] for c in family]
    assert [c["p_holm"] for c in family] == pytest.approx(holm_correction(raw).tolist())
    for v in (1.0, 10.0):
        trained = _mcc(records, "A-hybrid", v)
        against_a = next(c for c in family if c["kind"] == "A-hybrid − A" and c["a"][3] == v)
        assert against_a["a"] == ("A-hybrid", "hybrid", "chain", v, 0.0)
        assert against_a["b"] == ("A", "linear", "chain", v, 0.0)
        assert against_a["mean_diff"] == pytest.approx(np.mean(trained - _mcc(records, "A", v)))
        against_b = next(
            c for c in family if c["kind"] == "A-hybrid − B-hybrid" and c["a"][3] == v
        )
        assert against_b["b"] == ("B-hybrid", "hybrid", None, None, 0.0)
        assert against_b["mean_diff"] == pytest.approx(
            np.mean(trained - _mcc(records, "B-hybrid", None))
        )
    won = next(c for c in family if c["kind"] == "A-hybrid − A" and c["a"][3] == 1.0)
    # +0.2 in all 13 folds: the exact floor 2/2^13, Holm-adjusted over the whole family.
    assert won["mean_diff"] == pytest.approx(0.2)
    assert won["p"] == pytest.approx(2 / 2**N_FOLDS)
    assert won["p_holm"] == pytest.approx(len(family) * 2 / 2**N_FOLDS)


def test_the_trained_arms_print_their_grids_and_a_file_without_them_prints_none() -> None:
    before = summary.summarise(_records(), permutations=99, long=True)
    assert "Trained pulses" not in before and "A-hybrid" not in before
    text = summary.summarise(_trained(), permutations=99, long=True)
    assert "Holm family: 18 comparisons" in text
    section = text.split("### Trained pulses (MCC, paired by fold)")[1].split("### Every arm")[0]
    assert section.count("A-hybrid/hybrid against A/linear:") == 1
    assert section.count("A-hybrid/hybrid against B-hybrid/hybrid:") == 1
    grid = section.split("A-hybrid/hybrid against A/linear:")[1].split("\n\n")[1].splitlines()
    assert grid[0] == "| V/Ω | γ/Ω = 0 |"
    assert grid[2].startswith("| 1 | +0.200 (0.0044 ✓) |")  # 18 · 2/2^13
    assert "| A-hybrid | hybrid | 1 | 0 |" in text
    assert "| B-hybrid | hybrid | – | 0 |" in text
    assert "| A-hybrid/hybrid V/Ω=1 γ/Ω=0 | A/linear V/Ω=1 γ/Ω=0 |" in text
    assert "| A-hybrid/hybrid V/Ω=1 γ/Ω=0 | B-hybrid/hybrid γ/Ω=0 |" in text
    # The separation measures stay those of A and B.
    assert text.split("### Separation measures")[1] == before.split("### Separation measures")[1]


def test_a_trained_arm_on_two_geometries_prints_a_grid_per_geometry() -> None:
    records = _trained()
    for r in list(records):
        if r["arm"] in ("A", "A-hybrid"):
            records.append({**r, "geometry": "grid", "grid_shape": [2, 2]})
    rows = summary._rows(records)
    assert summary._geometries(rows) == ["chain", "grid-2x2"]
    family = summary.comparisons(rows)
    pairs = [(c["a"][2], c["b"][2]) for c in family if c["kind"] == "A-hybrid − A"]
    assert sorted(pairs) == [("chain", "chain")] * 2 + [("grid-2x2", "grid-2x2")] * 2
    text = summary.summarise(records, permutations=99)
    assert text.count("A-hybrid/hybrid against A/linear, geometry `grid-2x2`:") == 1
    assert text.count("A-hybrid/hybrid against B-hybrid/hybrid, geometry `chain`:") == 1
    assert "| A-hybrid/hybrid grid-2x2 V/Ω=1 γ/Ω=0 |" in text


def test_the_runner_and_the_summariser_read_a_trained_pulse_alike() -> None:
    """A trained arm's pulse is ``(ΩT, K τ)``: two runs of other ``--omega-t`` are refused."""
    pulses = {}
    for omega_t in (math.pi, 5 * math.pi):
        settings = dataclasses.replace(bench.QUICK, omega_t=omega_t, arms=EVERY_ARM)
        for rep in bench.representations(settings):
            line = {"feature_map": rep.config, **bench._grid_fields(rep, settings)}
            assert summary.feature_pulse(line) == bench.feature_pulse(line)
            if rep.arm in ("A", "A-hybrid", "B-hybrid"):
                pulses[(rep.arm, omega_t)] = summary.feature_pulse(line)
    for omega_t, t in ((math.pi, 0.25), (5 * math.pi, 1.25)):
        assert pulses[("A", omega_t)] == (omega_t, pytest.approx(t, rel=1e-15))
        assert pulses[("A-hybrid", omega_t)] == pulses[("B-hybrid", omega_t)]
        assert pulses[("A-hybrid", omega_t)] == (omega_t, pytest.approx(t, rel=1e-15))


def test_two_trained_runs_of_other_pulses_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    lines = []
    for omega_t in (math.pi, 5 * math.pi):
        config = {"n_segments": 2, "segment_duration": omega_t / (4 * math.pi) / 2}
        for r in _trained():
            if r["arm"] in ("A-hybrid", "B-hybrid"):
                lines.append(
                    {
                        **r,
                        "omega_t": omega_t,
                        "feature_map": {"feature_map": "AnalogRydbergLayer", "config": config},
                    }
                )
    message = _refusal(lines, capsys)
    assert message.startswith(
        "dataset 'toy' has lines of 2 pulses (omega_t, T) in row A-hybrid/hybrid chain "
        f"V/Ω=1 γ/Ω=0: omega_t 3.14159 (ΩT/π = 1), T 0.25 µs ({N_FOLDS} lines); omega_t "
        f"15.708 (ΩT/π = 5), T 1.25 µs ({N_FOLDS} lines)"
    )
