"""
tests/test_standardise.py
=========================
hqnn_forge.preprocessing.standardise_features (#615): every column centred and
scaled by its statistics on the fitting rows, and a column constant there up
to rounding only centred.  Expected values are written out by hand or come
from scikit-learn's ``StandardScaler`` fitted on the same rows.
standardise_with_centred_columns also lists the columns that rule only
centred, from the mask that divided the features (#692, #749).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hqnn_forge.preprocessing import (
    StandardisedFeatures,
    standardise_features,
    standardise_with_centred_columns,
)

EPS = 2.0**-52
#: One unit in the last place of 1.5 (and of every float64 in [1, 2)).
ULP = 2.0**-52


def _bound(n: int, mean: float, var: float) -> float:
    """The rounding bound of the docstring's "Constant columns", written out."""
    depth = math.ceil(math.log2(n)) if n > 1 else 0
    return n * EPS * var + (2 * depth * EPS * abs(mean)) ** 2


class TestByHand:
    def test_a_matrix_by_hand(self) -> None:
        # Column 0 on the fitting rows: 1, 2, 3, so μ = 2 and σ² = (1 + 0 + 1)/3.
        # Column 1 is constant there (σ = 0) and is only centred.
        features = np.array([[1.0, 0.5], [2.0, 0.5], [3.0, 0.5], [5.0, 0.7]])
        result = standardise_features(features, np.array([0, 1, 2]))
        s = math.sqrt(2.0 / 3.0)
        expected = np.array([[-1 / s, 0.0], [0.0, 0.0], [1 / s, 0.0], [3 / s, 0.2]])
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-15)
        assert result.dtype == np.float64

    def test_a_column_of_one_and_a_half_and_its_neighbours_is_only_centred(self) -> None:
        """
        The case of #615: on the fitting rows the column is ``1.5 + 2⁻⁵²`` and
        ``1.5 − 2⁻⁵²``, whose sum 3 and mean 1.5 are exact.  Its computed
        variance is ``(2⁻⁵²)² = 2⁻¹⁰⁴ > 0``, at most the bound
        ``2 ε σ² + (2 · 1 · ε · 1.5)² ≈ 9 · 2⁻¹⁰⁴``, so the column is only
        centred: every row becomes ``x − 1.5`` exactly.  Divided by
        ``σ = 2⁻⁵²`` instead (the ``σ == 0`` rule), the fitting rows would be
        ``±1`` and the row 2.5 would be ``2⁵²``.
        """
        column = np.array([1.5 + ULP, 1.5 - ULP, 1.5, 1.5 + ULP, 2.5])
        features = np.column_stack([column, [0.0, 2.0, 7.0, 1.0, -1.0]])
        rows = np.array([0, 1])
        fitted = column[rows]
        assert fitted.mean() == 1.5 and fitted.var() == ULP**2
        assert 0 < fitted.var() <= _bound(2, 1.5, fitted.var())
        result = standardise_features(features, rows)
        np.testing.assert_array_equal(result[:, 0], [ULP, -ULP, 0.0, ULP, 1.0])
        # Column 1 is scaled: μ = 1, σ = 1 on the fitting rows.
        np.testing.assert_array_equal(result[:, 1], [-1.0, 1.0, 6.0, 0.0, -2.0])

    def test_a_constant_column_is_only_centred(self) -> None:
        # σ = 0 on the fitting rows: no division by zero, the column becomes F − μ.
        features = np.array([[0.5, 0.0], [0.5, 1.0], [0.5, 2.0], [0.75, 3.0], [0.25, 4.0]])
        result = standardise_features(features, np.array([0, 1, 2]))
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[:, 0], [0.0, 0.0, 0.0, 0.25, -0.25])
        np.testing.assert_allclose(result[:, 1], (features[:, 1] - 1.0) / math.sqrt(2 / 3))

    def test_a_variance_just_above_the_bound_is_scaled(self) -> None:
        """
        ``1.5 ± 4 · 2⁻⁵²`` on two rows: mean 1.5 and variance ``16 · 2⁻¹⁰⁴``,
        above the bound ``≈ 9 · 2⁻¹⁰⁴``, so the column is scaled to ``±1``,
        where ``± 2⁻⁵²`` (the case above) is only centred.
        """
        column = np.array([1.5 + 4 * ULP, 1.5 - 4 * ULP, 1.5])
        rows = np.array([0, 1])
        fitted = column[rows]
        assert fitted.mean() == 1.5 and fitted.var() == 16 * ULP**2
        assert fitted.var() > _bound(2, 1.5, fitted.var())
        result = standardise_features(column[:, None], rows)
        np.testing.assert_array_equal(result[:, 0], [1.0, -1.0, 0.0])

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_up_to_three_ulps_either_side_on_two_rows_is_only_centred(self, k: int) -> None:
        """
        ``1.5 ± k · 2⁻⁵²`` on two rows: mean 1.5 and variance ``k² · 2⁻¹⁰⁴``
        exactly, at most the bound ``(9 + 2 k² ε) · 2⁻¹⁰⁴`` for ``k ≤ 3`` (``k = 4``
        above is scaled).  Without the factor 2 of the mean-error term the bound
        would be ``2.25 · 2⁻¹⁰⁴`` and ``k = 2`` would be scaled to ``±1``.
        """
        column = np.array([1.5 + k * ULP, 1.5 - k * ULP, 1.5])
        rows = np.array([0, 1])
        assert column[rows].var() == k**2 * ULP**2 <= _bound(2, 1.5, k**2 * ULP**2)
        result = standardise_with_centred_columns(column[:, None], rows)
        np.testing.assert_array_equal(result.features[:, 0], [k * ULP, -k * ULP, 0.0])
        assert result.centred_columns == [0]

    def test_a_column_of_zeros_and_a_single_fitting_row_are_only_centred(self) -> None:
        # Column 0 is 0 on the fitting rows: μ = 0, σ = 0 and the bound is 0 as well,
        # so the comparison must be "at most", or the column is divided by 0.
        features = np.array([[0.0, 1.0], [0.0, 3.0], [2.0, 5.0]])
        result = standardise_with_centred_columns(features, np.array([0, 1]))
        np.testing.assert_array_equal(result.features, [[0.0, -1.0], [0.0, 1.0], [2.0, 3.0]])
        assert result.centred_columns == []
        # One fitting row: every column has σ = 0 there and is only centred on it.
        one = standardise_with_centred_columns(features, np.array([2]))
        np.testing.assert_array_equal(one.features, features - features[2])
        assert one.centred_columns == []

    def test_the_column_means_are_summed_pairwise(self) -> None:
        # 5000 copies of one float64 next to a second column: summed row by row,
        # the mean of column 0 is off by about 1.8e-5, above the pairwise bound,
        # and the column would be scaled to -1 instead of only centred.
        rows = np.arange(5000)
        features = np.column_stack([np.full(rows.size, 1e9 + 1 / 3), rows.astype(float)])
        result = standardise_features(features, rows)
        np.testing.assert_array_equal(result[:, 0], 0.0)

    def test_a_large_mean_with_real_variation_is_scaled(self) -> None:
        # 1e9 ± 1e-4 is a variation, not rounding: above the pairwise bound,
        # though below scikit-learn's (n ε μ)².
        rows = np.arange(5000)
        values = 1e9 + np.where(rows % 2 == 0, -1e-4, 1e-4)
        assert values.var() <= (rows.size * EPS * values.mean()) ** 2
        result = standardise_features(values[:, None], rows)
        np.testing.assert_allclose(result.std(), 1.0, rtol=1e-12)


class TestCentredColumns:
    def test_the_list_is_the_mask_that_divided_the_features(self) -> None:
        """
        Four columns on the fitting rows 0 and 1, row 2 outside the fit:

        * 0: ``0.5`` twice, σ = 0: only centred, not listed (any rule centres it);
        * 1: ``1.5 ± 2⁻⁵²``, variance ``2⁻¹⁰⁴`` at most the bound ``≈ 9 · 2⁻¹⁰⁴``:
          only centred, listed;
        * 2: ``0`` and ``4``, μ = 2, σ = 2: scaled, not listed;
        * 3: ``1.5 ± 4 · 2⁻⁵²``, variance ``16 · 2⁻¹⁰⁴`` above the bound: scaled
          to ``±1``, not listed.

        So the list is ``[1]``, and column ``j`` of the result is ``F − μ_j``
        exactly for ``j`` in ``{0, 1}`` and ``(F − μ_j)/σ_j`` otherwise.
        """
        features = np.array(
            [
                [0.5, 1.5 + ULP, 0.0, 1.5 + 4 * ULP],
                [0.5, 1.5 - ULP, 4.0, 1.5 - 4 * ULP],
                [0.75, 2.5, 6.0, 1.5],
            ]
        )
        rows = np.array([0, 1])
        assert features[rows, 1].var() == ULP**2 <= _bound(2, 1.5, ULP**2)
        assert features[rows, 3].var() == 16 * ULP**2 > _bound(2, 1.5, 16 * ULP**2)
        result = standardise_with_centred_columns(features, rows)
        assert isinstance(result, StandardisedFeatures)
        assert result.centred_columns == [1]
        expected = np.array(
            [
                [0.0, ULP, -1.0, 1.0],
                [0.0, -ULP, 1.0, -1.0],
                [0.25, 1.0, 2.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(result.features, expected)
        np.testing.assert_array_equal(result.features, standardise_features(features, rows))
        features_out, centred = result
        assert features_out is result.features and centred == [1]

    def test_a_variance_only_the_looser_bound_would_call_constant_is_not_listed(self) -> None:
        """
        ``1e9 ± 1e-4`` on 5000 rows: its variance ``1e-8`` is at or below
        scikit-learn's ``(n ε μ)² ≈ 1.2e-8`` but far above this rule's bound, so
        the column is scaled to ``±1`` and not listed.  A list taken from a mask
        other than the one that divided the features would name it.
        """
        rows = np.arange(5000)
        values = 1e9 + np.where(rows % 2 == 0, -1e-4, 1e-4)
        assert values.var() <= (rows.size * EPS * values.mean()) ** 2
        assert values.var() > _bound(rows.size, values.mean(), values.var())
        result = standardise_with_centred_columns(values[:, None], rows)
        assert result.centred_columns == []
        np.testing.assert_allclose(np.abs(result.features[:, 0]), 1.0, rtol=1e-6)

    def test_several_columns_constant_up_to_rounding_are_listed_in_order(self) -> None:
        # Columns 3 and 1 are 1e9 or its float64 neighbour (one ulp, 2⁻²³), column 0
        # is exactly 3.0 (σ = 0) and column 2 varies: the list is [1, 3].
        rows = np.arange(10)
        ulp9 = np.spacing(1e9)
        assert ulp9 == 2.0**-23
        neighbours = 1e9 + (rows % 2) * ulp9
        features = np.column_stack([np.full(10, 3.0), neighbours, rows * 1.0, neighbours[::-1]])
        result = standardise_with_centred_columns(features, rows)
        assert result.centred_columns == [1, 3]
        np.testing.assert_array_equal(result.features[:, 0], 0.0)
        # Only centred, by the computed mean 1e9: the exact mean 1e9 + 2⁻²⁴ is no
        # float64, and the ulps are lost in the sum (spacing 2⁻¹⁹ at 1e10).
        np.testing.assert_array_equal(result.features[:, 1], (rows % 2) * ulp9)
        np.testing.assert_array_equal(result.features[:, 3], (rows[::-1] % 2) * ulp9)
        np.testing.assert_allclose(result.features[:, 2], (rows - 4.5) / np.sqrt(8.25))


class TestAgainstScikitLearn:
    def test_ordinary_columns_agree_with_standard_scaler(self) -> None:
        """
        Columns of every scale and offset, fitted on 120 of 200 rows: within
        ``1e-12`` of ``StandardScaler`` fitted on the same rows (the two sum in
        a different order, so they agree to rounding, not bit for bit).
        """
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(615)
        features = rng.standard_normal((200, 5)) * [1.0, 5.0, 1e-3, 50.0, 1e4] + [
            0.0,
            3.0,
            0.5,
            -20.0,
            1e6,
        ]
        rows = rng.permutation(200)[:120]
        expected = StandardScaler().fit(features[rows]).transform(features)
        result = standardise_features(features, rows)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result[rows].mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(result[rows].std(axis=0), 1.0, atol=1e-12)

    def test_rows_outside_the_fit_enter_no_statistic(self) -> None:
        rng = np.random.default_rng(1)
        features = rng.standard_normal((50, 3))
        rows = np.arange(30)
        before = standardise_features(features, rows)
        changed = features.copy()
        changed[30:] += 1e3
        after = standardise_features(changed, rows)
        np.testing.assert_array_equal(after[rows], before[rows])
        shift = np.broadcast_to(1e3 / features[rows].std(axis=0), (20, 3))
        np.testing.assert_allclose(after[30:] - before[30:], shift, rtol=1e-12)


@pytest.mark.parametrize(
    ("features", "rows", "message"),
    [
        (np.zeros(4), np.array([0, 1]), "features must have shape"),
        (np.zeros((4, 2)), np.array([], dtype=np.intp), "fit_rows must name at least one row"),
        (
            np.array([[0.0, 1.0], [np.nan, 2.0], [1.0, 3.0]]),
            np.array([0, 1]),
            "not finite on the fitting rows",
        ),
    ],
)
def test_what_is_refused(features: np.ndarray, rows: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        standardise_features(features, rows)


def test_a_value_that_is_not_finite_outside_the_fitting_rows_is_carried_through() -> None:
    features = np.array([[0.0], [2.0], [np.inf]])
    result = standardise_features(features, np.array([0, 1]))
    np.testing.assert_array_equal(result[:, 0], [-1.0, 1.0, np.inf])
