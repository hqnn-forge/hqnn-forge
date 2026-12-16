"""
hqnn_forge.preprocessing.standardise
====================================
Column standardisation fitted on some rows and applied to all of them, with a
constant-column rule that allows for the rounding of its own statistics.

:func:`standardise_features` is the one standardisation of the library:
:func:`~hqnn_forge.benchmark.run_benchmark` scales every fold with it, and the
examples that standardise by hand import it rather than repeat the rule.
:func:`standardise_with_centred_columns` is the same computation and also
returns the columns it only centred by that rule, read off the mask the
features were divided with.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def standardise_features(features: npt.ArrayLike, fit_rows: npt.ArrayLike) -> FloatArray:
    """
    Every column of ``features`` centred and scaled by its statistics on ``fit_rows``.

    :func:`~hqnn_forge.benchmark.run_benchmark` passes each outer fold's
    training part and each tuning trial's fitting rows, so a fold's test
    rows and a trial's validation rows enter neither statistic.

    Definition
    ----------
    For the matrix ``F`` (row ``r`` a sample, column ``j`` a feature) and
    the ``n`` rows ``R = fit_rows``,

    ::

        μ_j  = (1/n) Σ_{r ∈ R} F[r, j]
        σ_j² = (1/n) Σ_{r ∈ R} (F[r, j] − μ_j)²
        Z[r, j] = (F[r, j] − μ_j) / σ_j          for every row r

    with the population variance (``1/n``, not ``1/(n − 1)``).  A column
    that is constant on the fitting rows is only centred (``σ_j`` is
    replaced by 1; see "Constant columns" below).  ``Z`` is dimensionless
    whatever the unit of ``F``; on the fitting rows each column of ``Z`` has
    mean 0 and, unless it is constant there, variance 1.  Rows outside ``R``
    enter neither ``μ`` nor ``σ``: changing one changes that row of ``Z``
    and no other.

    What it removes
    ---------------
    Replace column ``j`` by ``a_j + ε_j F[·, j]`` with ``ε_j > 0``.  Then
    ``μ_j → a_j + ε_j μ_j`` and ``σ_j → ε_j σ_j``, so

    ::

        Z[r, j] → (a_j + ε_j F[r, j] − a_j − ε_j μ_j) / (ε_j σ_j) = Z[r, j]

    ``Z`` does not depend on the offset or the scale of a column (a negative
    ``ε_j`` flips the column's sign).  Features of the form ``½ + ε g``, the
    shape of excitation probabilities collapsing under strong dephasing
    (``docs/rydberg-model.md``, "Strong dephasing"), therefore give the
    standardisation of ``g`` for every ``ε``.

    That holds up to rounding.  The arithmetic is in float64: ``½ + ε g`` is
    stored with an absolute error of up to ``2⁻⁵³ ≈ 1.1e-16``, which the
    division turns into ``1.1e-16/(ε σ_g)`` in units of ``Z``.  Done after
    the float32 cast the models are trained on
    (:func:`~hqnn_forge.benchmark.fit_and_predict`) instead, the error would
    be ``2⁻²⁵ ≈ 3.0e-8`` at ½, divided by ``ε σ_g`` likewise.

    Errors of the features
    ----------------------
    Let the features carry an error ``δ`` (a solver error, say): ``F + δ``.
    Split it over the fitting rows into its least-squares fit on the
    feature and a rest,

    ::

        δ[r, j] = c_j + b_j (F[r, j] − μ_j) + e[r, j]

    so that ``e[·, j]`` has mean 0 on ``R`` and no covariance with
    ``F[·, j]`` there.  Then ``F + δ = (μ_j + c_j) + (1 + b_j)(F − μ_j) + e``:
    its mean on ``R`` is ``μ_j + c_j`` and its variance
    ``(1 + b_j)² σ_j² + var_R(e[·, j])`` (no cross term), so for
    ``1 + b_j > 0``

    ::

        Z'[r, j] = Z[r, j] + e[r, j] / ((1 + b_j) σ_j) + O(e²/σ_j²)

    The part of ``δ`` that is an offset or a scale of the column drops out
    exactly, as above; only the rest ``e`` reaches the head, magnified by
    ``1/σ_j``.  On the positive control of
    ``examples/benchmark_rydberg_features.py`` (fold 0, ``V/Ω = 1``, 200
    steps against 6400) the largest ``|δ|/σ_j`` of arm A was ``2.1e-2`` at
    ``γ = 10 Ω`` and ``1.3e2`` at ``γ = 100 Ω``, but the largest
    ``|Z' − Z|`` was ``9.3e-5`` and ``6.4e-4``: the stepping error there is
    almost a scale of ``F − ½`` (#518).

    Constant columns
    ----------------
    The fitting columns are copied as rows, so their sums run along a
    contiguous axis, where NumPy sums pairwise: blocks of at most 128
    values, each summed with eight interleaved accumulators that are then
    combined pairwise, plus a remainder of up to 7 values added one at a
    time; the blocks are combined pairwise.  A value thus enters at most
    ``k = 24 + max(0, ceil(log2(n/128)))`` additions, each with relative
    error at most ``ε/2`` (``ε = 2⁻⁵²``), and the division by ``n`` adds
    one more rounding, so the computed mean is off by at most about
    ``δ = (k + 1)(ε/2)|μ_j|`` for values near ``μ_j``.  For every
    ``n ≥ 2`` this is at most
    ``2 ceil(log2(n)) ε |μ_j|``: up to 128 rows by direct count (closest at
    ``n = 127``, 25 against 28), and above that because
    ``k + 1 ≤ ceil(log2(n)) + 18 ≤ 4 ceil(log2(n))``.  A mean off by
    ``δ`` adds ``δ²`` to the computed variance; the sum of squares keeps
    the conservative ``n ε σ_j²`` term.  For values this close to the mean,
    ``x - mean`` is exact by Sterbenz's lemma, so the subtraction adds no
    rounding term.  A column whose computed variance is at most
    ``n ε σ_j² + (2 ceil(log2(n)) ε |μ_j|)²`` is treated as constant.
    This is tighter than the ``(n ε |μ_j|)²`` term of
    scikit-learn's ``StandardScaler``.  Scaled instead, its rounding noise
    could become a feature of unit variance.

    Parameters
    ----------
    features:
        Shape ``(n_rows, d)``.
    fit_rows:
        Indices of the rows the statistics are taken over, at least one.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_rows, d)``, float64; row ``r`` and column ``j`` are those
        of ``features``.

    Raises
    ------
    ValueError
        If ``features`` is not two-dimensional, ``fit_rows`` is empty, or a
        fitting row holds a value that is not finite.
    """
    return standardise_with_centred_columns(features, fit_rows).features


class StandardisedFeatures(NamedTuple):
    """
    What :func:`standardise_with_centred_columns` returns.

    Attributes
    ----------
    features:
        :func:`standardise_features` of the same arguments: shape
        ``(n_rows, d)``, float64.
    centred_columns:
        In increasing order, the columns ``j`` whose computed variance on the
        fitting rows is above 0 but at or below the rounding bound of
        "Constant columns" (:func:`standardise_features`), so that
        ``features[:, j]`` is only centred, ``F[:, j] − μ_j``, although
        dividing by ``σ_j`` would have been possible.  A column of computed
        variance exactly 0 is only centred too, by any rule, and is not
        listed.
    """

    features: FloatArray
    centred_columns: list[int]


def standardise_with_centred_columns(
    features: npt.ArrayLike, fit_rows: npt.ArrayLike
) -> StandardisedFeatures:
    """
    :func:`standardise_features`, and the columns it only centred despite a nonzero variance.

    Both come from one computation: the list is read off the same mask that
    decides which columns of ``features`` are divided by their ``σ_j``, so it
    names exactly the columns of the returned matrix the rounding rule only
    centred, with no second computation of the statistics (#692).
    ``examples/benchmark_rydberg_features.py`` records the list as a line's
    ``raw_constant_columns`` and ``feature_constant_columns``.

    Parameters
    ----------
    features, fit_rows:
        As :func:`standardise_features`.

    Returns
    -------
    StandardisedFeatures
        ``features``: the result of :func:`standardise_features`;
        ``centred_columns``: the columns it only centred although their
        computed variance on ``fit_rows`` is not 0.

    Raises
    ------
    ValueError
        As :func:`standardise_features`.
    """
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"features must have shape (n_rows, d); got {matrix.shape}.")
    rows = np.asarray(fit_rows)
    if rows.size == 0:
        raise ValueError("fit_rows must name at least one row.")
    fitted = matrix[rows]
    if not np.isfinite(fitted).all():
        raise ValueError("features are not finite on the fitting rows.")
    mean, var, constant = _standardisation_stats(fitted)
    std = np.where(constant, 1.0, np.sqrt(var))
    result: FloatArray = (matrix - mean) / std
    return StandardisedFeatures(result, np.flatnonzero(constant & (var > 0)).tolist())


def _standardisation_stats(
    fitted: FloatArray,
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Mean, variance and constant mask for fitting rows, summed pairwise by column."""
    columns = np.ascontiguousarray(fitted.T)
    n = fitted.shape[0]
    eps = np.finfo(np.float64).eps
    mean = columns.mean(axis=1)
    var = columns.var(axis=1)
    depth = math.ceil(math.log2(n)) if n > 1 else 0
    mean_error = 2 * depth * eps * mean
    constant = var <= n * eps * var + mean_error**2
    return mean, var, constant
