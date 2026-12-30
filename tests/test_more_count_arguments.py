"""
tests/test_more_count_arguments.py
==================================
#949: the integer arguments that only checked a bound and that #693 did not
list go through :func:`hqnn_forge._validation.check_int` (#662), so a
``bool`` or a value that is not an integer is refused up front with the
shared ``ValueError``, and a NumPy integer is taken as the ``int`` it equals.

Before, each of them compared the value with its minimum and nothing else: a
``bool`` above the minimum was taken as 1 (``smote(..., k_neighbors=True)``
used one neighbour), and a float got through to fail later with an error
naming no argument, or to work by accident (``stratified_kfold(y, 3.0)``
until ``range`` refused it; ``QuantumKernelClassifier(align_steps=2.0)``,
refused only by :func:`~hqnn_forge.kernels.train_kernel_alignment`, under the
name ``steps``).  The minimum of each count is the one it had; an upper bound,
where one exists (``subset_size <= len(y)``, ``n_features <= 2**n_qubits``),
is still checked, on the ``int``.

Each class pins the full message for a ``bool`` and a float (a fractional
one and a whole one), then checks that a NumPy integer gives the same numbers
as the ``int``, compared element by element, and that where the count is kept
(a result field, an attribute) it is kept as an ``int``.  ``np.uint8`` is
among the NumPy types: where a count was multiplied before, it wrapped
(``np.uint8(16) * np.uint8(16) == 0``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from hqnn_forge.benchmark import sample_configs
from hqnn_forge.diagnostics import (
    effective_dimension,
    effective_dimension_from_spectra,
    expressibility,
)
from hqnn_forge.diagnostics.expressibility import (
    expressibility_from_fidelities,
    haar_fidelity_bin_probabilities,
)
from hqnn_forge.encoding import AmplitudeEncodingLayer, DataReuploadingLayer, QuantumEncodingLayer
from hqnn_forge.evaluation import (
    bootstrap_ci,
    classwise_ece,
    expected_calibration_error,
    friedman_from_ranks,
    nemenyi_critical_difference,
    paired_bootstrap_ci,
    reliability_curve,
    top_label_ece,
)
from hqnn_forge.initializers import block_local_init_, restricted_normal_init_
from hqnn_forge.kernels import train_kernel_alignment
from hqnn_forge.preprocessing import PCANormalizer, smote, stratified_kfold

EXACT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "backprop"}

#: A bool (a flag, not a count, though it is an ``int``), a fractional float
#: and a whole one.  Before #949 the bool counted as 1 where 1 was allowed,
#: and the floats got through the bound.
NOT_INTEGERS = [
    pytest.param(True, id="True"),
    pytest.param(2.5, id="2.5"),
    pytest.param(3.0, id="3.0"),
]

#: NumPy integers, which are counts (``numbers.Integral``) and are used as
#: the ``int`` they equal.
NUMPY = [np.int64, np.int32, np.uint8]


def refusal(name: str, value: object, minimum: int, *, allow_none: bool = False) -> str:
    """The shared message of :func:`hqnn_forge._validation.check_int`."""
    count = "a positive int" if minimum == 1 else f"an int >= {minimum}"
    requirement = f"None or {count}" if allow_none else count
    return f"{name} must be {requirement}; got {value!r}."


# ---------------------------------------------------------------------------
# sample_configs: n_trials (minimum 1)
# ---------------------------------------------------------------------------

SPACE: dict[str, list[Any]] = {"lr": [0.1, 0.01, 0.001], "width": [2, 4], "dropout": [0.0, 0.5]}


class TestSampleConfigsTrials:
    @pytest.mark.parametrize("n_trials", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_trials: Any) -> None:
        with pytest.raises(ValueError) as refused:
            sample_configs(SPACE, n_trials, seed=0)
        assert str(refused.value) == refusal("n_trials", n_trials, 1)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_draws_as_the_int(self, integer: Any) -> None:
        drawn = sample_configs(SPACE, integer(5), seed=3)
        assert drawn == sample_configs(SPACE, 5, seed=3)
        assert len(drawn) == 5  # a draw, not the whole grid


# ---------------------------------------------------------------------------
# train_kernel_alignment: subset_size (None, or 2 to len(y))
# ---------------------------------------------------------------------------


def _reuploading() -> DataReuploadingLayer:
    torch.manual_seed(0)
    layer = DataReuploadingLayer(n_qubits=2, n_layers=2, trainable_input_scaling=True, **EXACT)
    return layer.to(torch.float64)


def _task() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(5)
    X = torch.rand(6, 2, generator=g, dtype=torch.float64) * 2 - 1
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    return X, y


class TestKernelAlignmentSubset:
    @pytest.mark.parametrize("subset_size", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, subset_size: Any) -> None:
        layer = _reuploading()
        before = {k: v.clone() for k, v in layer.state_dict().items()}
        with pytest.raises(ValueError) as refused:
            train_kernel_alignment(layer, *_task(), steps=1, subset_size=subset_size)
        assert str(refused.value) == refusal("subset_size", subset_size, 2, allow_none=True)
        for name, value in layer.state_dict().items():
            assert torch.equal(value, before[name])

    @pytest.mark.parametrize("subset_size", [7, np.int64(7)])
    def test_the_upper_bound_is_kept(self, subset_size: Any) -> None:
        with pytest.raises(ValueError) as refused:
            train_kernel_alignment(_reuploading(), *_task(), steps=1, subset_size=subset_size)
        assert str(refused.value) == "subset_size must lie in [2, 6]; got 7."

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_trains_as_the_int(self, integer: Any) -> None:
        given, plain = _reuploading(), _reuploading()
        history = train_kernel_alignment(
            given,
            *_task(),
            steps=2,
            subset_size=integer(4),
            generator=torch.Generator().manual_seed(2),
        )
        expected = train_kernel_alignment(
            plain, *_task(), steps=2, subset_size=4, generator=torch.Generator().manual_seed(2)
        )
        assert history == expected
        assert len(history) == 2
        for name, value in given.state_dict().items():
            assert torch.equal(value, plain.state_dict()[name])


# ---------------------------------------------------------------------------
# QuantumKernelClassifier: align_steps (minimum 0)
# ---------------------------------------------------------------------------


def _kernel_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.5, 1.5, (10, 2))
    y = np.array([0, 1] * 5)
    return X, y


class TestKernelClassifierAlignSteps:
    @pytest.mark.parametrize(
        "align_steps",
        [pytest.param(False, id="False"), *NOT_INTEGERS, pytest.param(2.0, id="2.0")],
    )
    def test_a_value_that_is_not_an_integer_is_refused_by_its_own_name(
        self, align_steps: Any
    ) -> None:
        pytest.importorskip("sklearn")
        from hqnn_forge.sklearn import QuantumKernelClassifier

        # encoding="reuploading", so that before #949 a float got as far as
        # train_kernel_alignment and was refused there as steps.
        est = QuantumKernelClassifier(encoding="reuploading", align_steps=align_steps)
        with pytest.raises(ValueError) as refused:
            est.fit(*_kernel_data())
        assert str(refused.value) == refusal("align_steps", align_steps, 0)
        assert est.align_steps is align_steps  # the parameter is left as given

    @pytest.mark.parametrize("integer", NUMPY)
    @pytest.mark.parametrize("steps", [0, 2])
    def test_a_numpy_integer_fits_as_the_int(self, integer: Any, steps: int) -> None:
        pytest.importorskip("sklearn")
        from hqnn_forge.sklearn import QuantumKernelClassifier

        X, y = _kernel_data()
        given = QuantumKernelClassifier(
            encoding="reuploading", align_steps=integer(steps), random_state=0
        ).fit(X, y)
        plain = QuantumKernelClassifier(
            encoding="reuploading", align_steps=steps, random_state=0
        ).fit(X, y)
        assert given.alignment_history_ == plain.alignment_history_
        assert len(given.alignment_history_) == steps
        np.testing.assert_array_equal(given.decision_function(X), plain.decision_function(X))
        for name, value in given.layer_.state_dict().items():
            assert torch.equal(value, plain.layer_.state_dict()[name])


# ---------------------------------------------------------------------------
# expressibility: n_pairs, n_bins (minimum 1)
# ---------------------------------------------------------------------------


def _layer() -> QuantumEncodingLayer:
    torch.manual_seed(0)
    return QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)


class TestExpressibilityCounts:
    @pytest.mark.parametrize("value", NOT_INTEGERS)
    @pytest.mark.parametrize("name", ["n_pairs", "n_bins"])
    def test_a_value_that_is_not_an_integer_is_refused(self, name: str, value: Any) -> None:
        counts: dict[str, Any] = {"n_pairs": 10, "n_bins": 5, name: value}
        with pytest.raises(ValueError) as refused:
            expressibility(_layer(), **counts)
        assert str(refused.value) == refusal(name, value, 1)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_measures_and_records_the_int(self, integer: Any) -> None:
        given = expressibility(
            _layer(), integer(20), integer(10), generator=torch.Generator().manual_seed(1)
        )
        plain = expressibility(_layer(), 20, 10, generator=torch.Generator().manual_seed(1))
        assert type(given.n_pairs) is int and type(given.n_bins) is int
        assert (given.n_pairs, given.n_bins) == (20, 10)
        assert given.expressibility == plain.expressibility
        assert given.maximum == plain.maximum == 3 * math.log(10)
        torch.testing.assert_close(given.fidelities, plain.fidelities, rtol=0, atol=0)


class TestFidelityFormulaCounts:
    FIDELITIES = torch.tensor([0.05, 0.2, 0.31, 0.5, 0.74, 0.9, 1.0], dtype=torch.float64)

    @pytest.mark.parametrize("value", NOT_INTEGERS)
    @pytest.mark.parametrize("name", ["n_qubits", "n_bins"])
    def test_a_value_that_is_not_an_integer_is_refused(self, name: str, value: Any) -> None:
        counts: dict[str, Any] = {"n_qubits": 2, "n_bins": 5, name: value}
        with pytest.raises(ValueError) as refused:
            expressibility_from_fidelities(self.FIDELITIES, **counts)
        assert str(refused.value) == refusal(name, value, 1)
        with pytest.raises(ValueError) as refused:
            haar_fidelity_bin_probabilities(**counts)
        assert str(refused.value) == refusal(name, value, 1)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_gives_the_value_of_the_int(self, integer: Any) -> None:
        given = expressibility_from_fidelities(self.FIDELITIES, integer(3), integer(4))
        assert given == expressibility_from_fidelities(self.FIDELITIES, 3, 4)
        torch.testing.assert_close(
            haar_fidelity_bin_probabilities(integer(3), integer(4)),
            haar_fidelity_bin_probabilities(3, 4),
            rtol=0,
            atol=0,
        )


# ---------------------------------------------------------------------------
# effective_dimension, effective_dimension_from_spectra: n_data (minimum 2)
# ---------------------------------------------------------------------------


def _angles(n: int, n_qubits: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(n, n_qubits) * 2 * torch.pi - torch.pi


SPECTRA = torch.tensor([[2.0, 0.5, 0.1], [1.5, 0.7, 0.0]], dtype=torch.float64)


class TestEffectiveDimensionData:
    @pytest.mark.parametrize(
        "n_data", [*NOT_INTEGERS, pytest.param(100.0, id="100.0"), pytest.param(100.5, id="100.5")]
    )
    def test_a_value_that_is_not_an_integer_is_refused(self, n_data: Any) -> None:
        with pytest.raises(ValueError) as refused:
            effective_dimension(_layer(), _angles(80, 2), n_data=n_data, n_theta_samples=1)
        assert str(refused.value) == refusal("n_data", n_data, 2, allow_none=True)
        with pytest.raises(ValueError) as refused:
            effective_dimension_from_spectra(SPECTRA, n_data)
        assert str(refused.value) == refusal("n_data", n_data, 2)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_gives_the_value_of_the_int(self, integer: Any) -> None:
        given = effective_dimension_from_spectra(SPECTRA, integer(100))
        assert given == effective_dimension_from_spectra(SPECTRA, 100)
        assert given > 0.0

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_measures_and_records_the_int(self, integer: Any) -> None:
        layer = _layer()
        X = _angles(20, 2)  # n_data, not the rows, sets κ
        given = effective_dimension(layer, X, n_data=integer(200), n_theta_samples=2)
        plain = effective_dimension(layer, X, n_data=200, n_theta_samples=2)
        assert type(given.n_data) is int
        assert given.to_dict() == plain.to_dict()
        assert type(given.to_dict()["n_data"]) is int
        torch.testing.assert_close(
            given.mean_normalized_spectrum, plain.mean_normalized_spectrum, rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# AmplitudeEncodingLayer: n_features (None, or 1 to 2**n_qubits)
# ---------------------------------------------------------------------------


class TestAmplitudeFeatures:
    @pytest.mark.parametrize("n_features", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_features: Any) -> None:
        with pytest.raises(ValueError) as refused:
            AmplitudeEncodingLayer(n_qubits=2, n_layers=1, n_features=n_features, **EXACT)
        assert str(refused.value) == refusal("n_features", n_features, 1, allow_none=True)

    @pytest.mark.parametrize("n_features", [5, np.int64(5), np.uint8(5)])
    def test_the_upper_bound_is_kept(self, n_features: Any) -> None:
        with pytest.raises(ValueError) as refused:
            AmplitudeEncodingLayer(n_qubits=2, n_layers=1, n_features=n_features, **EXACT)
        assert str(refused.value) == "n_features must lie in [1, 2**n_qubits] = [1, 4]; got 5."

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_builds_and_records_the_int(self, integer: Any) -> None:
        torch.manual_seed(0)
        given = AmplitudeEncodingLayer(n_qubits=2, n_layers=1, n_features=integer(3), **EXACT)
        torch.manual_seed(0)
        plain = AmplitudeEncodingLayer(n_qubits=2, n_layers=1, n_features=3, **EXACT)
        assert type(given.n_features) is int and given.n_features == 3
        x = torch.rand(4, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        torch.testing.assert_close(given(x), plain(x), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# bootstrap_ci, paired_bootstrap_ci: n_resamples (minimum 2)
# ---------------------------------------------------------------------------

Y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1])
A = np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1])
B = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1])


class TestBootstrapResamples:
    @pytest.mark.parametrize("n_resamples", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_resamples: Any) -> None:
        with pytest.raises(ValueError) as refused:
            bootstrap_ci(Y, A, n_resamples=n_resamples)
        assert str(refused.value) == refusal("n_resamples", n_resamples, 2)
        with pytest.raises(ValueError) as refused:
            paired_bootstrap_ci(Y, A, B, n_resamples=n_resamples)
        assert str(refused.value) == refusal("n_resamples", n_resamples, 2)

    @pytest.mark.parametrize("integer", NUMPY)
    @pytest.mark.parametrize("method", ["bca", "percentile"])
    def test_a_numpy_integer_resamples_as_the_int(self, integer: Any, method: Any) -> None:
        for interval in (
            lambda n: bootstrap_ci(Y, A, n_resamples=n, method=method, rng=4),
            lambda n: paired_bootstrap_ci(Y, A, B, n_resamples=n, method=method, rng=4),
        ):
            given, plain = interval(integer(200)), interval(200)
            assert given.distribution.shape == (200,)
            np.testing.assert_array_equal(given.distribution, plain.distribution)
            assert (given.estimate, given.low, given.high) == (
                plain.estimate,
                plain.low,
                plain.high,
            )


# ---------------------------------------------------------------------------
# reliability_curve and the ECEs: n_bins (minimum 1)
# ---------------------------------------------------------------------------

LABELS = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
PROB = torch.tensor(
    [0.1, 0.8, 0.35, 0.6, 0.95, 0.2, 0.45, 0.7, 0.05, 0.55, 0.9, 0.3], dtype=torch.float64
)
CLASSES = torch.tensor([0, 2, 1, 1, 0, 2, 2, 0])
MULTI = torch.tensor(
    [
        [0.7, 0.2, 0.1],
        [0.1, 0.3, 0.6],
        [0.2, 0.5, 0.3],
        [0.4, 0.4, 0.2],
        [0.5, 0.1, 0.4],
        [0.3, 0.3, 0.4],
        [0.1, 0.1, 0.8],
        [0.6, 0.3, 0.1],
    ],
    dtype=torch.float64,
)


class TestCalibrationBins:
    @pytest.mark.parametrize("n_bins", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_bins: Any) -> None:
        for measure, data in (
            (reliability_curve, (LABELS, PROB)),
            (expected_calibration_error, (LABELS, PROB)),
            (top_label_ece, (CLASSES, MULTI)),
            (classwise_ece, (CLASSES, MULTI)),
        ):
            with pytest.raises(ValueError) as refused:
                measure(*data, n_bins=n_bins)  # type: ignore[operator]
            assert str(refused.value) == refusal("n_bins", n_bins, 1), measure.__name__

    @pytest.mark.parametrize("integer", NUMPY)
    @pytest.mark.parametrize("strategy", ["uniform", "quantile"])
    def test_a_numpy_integer_bins_as_the_int(self, integer: Any, strategy: Any) -> None:
        given = reliability_curve(LABELS, PROB, n_bins=integer(4), strategy=strategy)
        plain = reliability_curve(LABELS, PROB, n_bins=4, strategy=strategy)
        for a, b in zip(given, plain, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for measure, data in (
            (expected_calibration_error, (LABELS, PROB)),
            (top_label_ece, (CLASSES, MULTI)),
            (classwise_ece, (CLASSES, MULTI)),
        ):
            value = measure(*data, n_bins=integer(4), strategy=strategy)  # type: ignore[operator]
            assert value == measure(*data, n_bins=4, strategy=strategy), measure.__name__  # type: ignore[operator]
            assert value > 0.0


# ---------------------------------------------------------------------------
# friedman_from_ranks: n_datasets (minimum 2); nemenyi_critical_difference:
# n_models (minimum 2) and n_datasets (minimum 1)
# ---------------------------------------------------------------------------

RANKS = [1.4, 2.1, 2.5]  # sums to k(k+1)/2 = 6


class TestRankTestCounts:
    @pytest.mark.parametrize("n_datasets", NOT_INTEGERS)
    def test_friedman_refuses_a_value_that_is_not_an_integer(self, n_datasets: Any) -> None:
        with pytest.raises(ValueError) as refused:
            friedman_from_ranks(RANKS, n_datasets)
        assert str(refused.value) == refusal("n_datasets", n_datasets, 2)

    def test_friedman_still_needs_two_models(self) -> None:
        with pytest.raises(
            ValueError, match=r"need at least 2 datasets and 2 models; got 10 and 1"
        ):
            friedman_from_ranks([1.0], 10)

    @pytest.mark.parametrize("value", NOT_INTEGERS)
    def test_nemenyi_refuses_a_value_that_is_not_an_integer(self, value: Any) -> None:
        with pytest.raises(ValueError) as refused:
            nemenyi_critical_difference(value, 10)
        assert str(refused.value) == refusal("n_models", value, 2)
        with pytest.raises(ValueError) as refused:
            nemenyi_critical_difference(3, value)
        assert str(refused.value) == refusal("n_datasets", value, 1)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_friedman_with_a_numpy_integer_tests_and_records_the_int(self, integer: Any) -> None:
        given = friedman_from_ranks(RANKS, integer(12))
        plain = friedman_from_ranks(RANKS, 12)
        assert type(given.n_datasets) is int and given.n_datasets == 12
        for field in ("statistic", "p_value", "iman_davenport", "iman_davenport_p_value"):
            assert getattr(given, field) == getattr(plain, field), field
        np.testing.assert_array_equal(given.average_ranks, plain.average_ranks)
        # chi2_F = 12 N / (k (k+1)) * (sum R^2 - k (k+1)^2 / 4), by hand.
        assert given.statistic == pytest.approx(
            12 * 12 / 12 * (1.96 + 4.41 + 6.25 - 12), rel=1e-12
        )

    @pytest.mark.parametrize("integer", NUMPY)
    def test_nemenyi_with_a_numpy_integer_gives_the_value_of_the_int(self, integer: Any) -> None:
        # 20 models: k (k + 1) = 420 wrapped to 164 in np.uint8 before #949.
        given = nemenyi_critical_difference(integer(20), integer(10))
        plain = nemenyi_critical_difference(20, 10)
        assert given == plain
        q = plain / math.sqrt(20 * 21 / 60)
        assert nemenyi_critical_difference(20, 40) == pytest.approx(q * math.sqrt(20 * 21 / 240))


# ---------------------------------------------------------------------------
# restricted_normal_init_: n_qubits, n_layers; block_local_init_: n_qubits
# (minimum 1)
# ---------------------------------------------------------------------------


class TestInitialiserCounts:
    @pytest.mark.parametrize("value", NOT_INTEGERS)
    @pytest.mark.parametrize("name", ["n_qubits", "n_layers"])
    def test_restricted_refuses_a_value_that_is_not_an_integer(
        self, name: str, value: Any
    ) -> None:
        counts: dict[str, Any] = {"n_qubits": 4, "n_layers": 2, name: value}
        weights = torch.zeros(2, 4, 3)
        with pytest.raises(ValueError) as refused:
            restricted_normal_init_(weights, **counts)
        assert str(refused.value) == refusal(name, value, 1)
        assert torch.equal(weights, torch.zeros(2, 4, 3))

    @pytest.mark.parametrize("n_qubits", NOT_INTEGERS)
    def test_block_local_refuses_a_value_that_is_not_an_integer(self, n_qubits: Any) -> None:
        weights = torch.zeros(2, 4, 3)
        with pytest.raises(ValueError) as refused:
            block_local_init_(weights, n_qubits)
        assert str(refused.value) == refusal("n_qubits", n_qubits, 1)
        assert torch.equal(weights, torch.zeros(2, 4, 3))

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_draws_as_the_int(self, integer: Any) -> None:
        # 16 * 16 = 256 wrapped to 0 in np.uint8: σ = π / sqrt(0) raised
        # ZeroDivisionError before #949.
        for n_qubits, n_layers in ((4, 2), (16, 16)):
            torch.manual_seed(0)
            given = restricted_normal_init_(
                torch.empty(n_layers, n_qubits, 3), integer(n_qubits), integer(n_layers)
            )
            torch.manual_seed(0)
            plain = restricted_normal_init_(torch.empty(n_layers, n_qubits, 3), n_qubits, n_layers)
            torch.testing.assert_close(given, plain, rtol=0, atol=0)
            torch.manual_seed(0)
            unit = torch.empty(n_layers, n_qubits, 3).normal_()
            sigma = math.pi / math.sqrt(n_qubits * n_layers)
            torch.testing.assert_close(given, unit * sigma)

            torch.manual_seed(0)
            given = block_local_init_(torch.empty(n_layers, n_qubits, 3), integer(n_qubits))
            torch.manual_seed(0)
            plain = block_local_init_(torch.empty(n_layers, n_qubits, 3), n_qubits)
            torch.testing.assert_close(given, plain, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# stratified_kfold: n_splits (minimum 2); smote: k_neighbors (minimum 1)
# ---------------------------------------------------------------------------

LABELS_CV = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0])


def _imbalanced() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((14, 3))
    y = np.array([0] * 9 + [1] * 5)
    return X, y


class TestCrossValidationCounts:
    @pytest.mark.parametrize("n_splits", NOT_INTEGERS)
    def test_stratified_kfold_refuses_a_value_that_is_not_an_integer(self, n_splits: Any) -> None:
        with pytest.raises(ValueError) as refused:
            stratified_kfold(LABELS_CV, n_splits)
        assert str(refused.value) == refusal("n_splits", n_splits, 2)

    @pytest.mark.parametrize("k_neighbors", NOT_INTEGERS)
    def test_smote_refuses_a_value_that_is_not_an_integer(self, k_neighbors: Any) -> None:
        with pytest.raises(ValueError) as refused:
            smote(*_imbalanced(), k_neighbors=k_neighbors)
        assert str(refused.value) == refusal("k_neighbors", k_neighbors, 1)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_stratified_kfold_with_a_numpy_integer_splits_as_the_int(self, integer: Any) -> None:
        given = stratified_kfold(LABELS_CV, integer(3), random_state=2)
        plain = stratified_kfold(LABELS_CV, 3, random_state=2)
        assert len(given) == 3
        for (train, val), (train_int, val_int) in zip(given, plain, strict=True):
            np.testing.assert_array_equal(train, train_int)
            np.testing.assert_array_equal(val, val_int)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_smote_with_a_numpy_integer_oversamples_as_the_int(self, integer: Any) -> None:
        given = smote(*_imbalanced(), k_neighbors=integer(2), random_state=1)
        plain = smote(*_imbalanced(), k_neighbors=2, random_state=1)
        assert given.X.shape == (18, 3)
        np.testing.assert_array_equal(given.X, plain.X)
        np.testing.assert_array_equal(given.y, plain.y)
        np.testing.assert_array_equal(given.sources, plain.sources)


# ---------------------------------------------------------------------------
# PCANormalizer: n_components (minimum 1)
# ---------------------------------------------------------------------------


def _features() -> np.ndarray:
    return np.random.default_rng(3).standard_normal((20, 4)) @ np.diag([3.0, 2.0, 1.0, 0.5])


class TestPCAComponents:
    @pytest.mark.parametrize("n_components", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_components: Any) -> None:
        pca = PCANormalizer(n_components=n_components)
        with pytest.raises(ValueError) as refused:
            pca.fit(_features())
        assert str(refused.value) == refusal("n_components", n_components, 1)
        assert not hasattr(pca, "components_")

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_fits_as_the_int(self, integer: Any) -> None:
        X = _features()
        given = PCANormalizer(n_components=integer(2)).fit(X)
        plain = PCANormalizer(n_components=2).fit(X)
        assert given.components_.shape == (2, 4)
        for name in ("components_", "mean_", "std_", "explained_variance_"):
            np.testing.assert_array_equal(getattr(given, name), getattr(plain, name), name)
        torch.testing.assert_close(given.transform(X), plain.transform(X), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# The minimum of each site is unchanged.  The sites whose own test files do
# not already pin the message one below it: the count just below the minimum
# is refused with the shared message, and the minimum itself is accepted.
# ---------------------------------------------------------------------------

BELOW_MINIMUM = [
    pytest.param(lambda: friedman_from_ranks(RANKS, 1), "n_datasets", 1, 2, id="friedman"),
    pytest.param(lambda: nemenyi_critical_difference(1, 10), "n_models", 1, 2, id="nemenyi-k"),
    pytest.param(lambda: nemenyi_critical_difference(3, 0), "n_datasets", 0, 1, id="nemenyi-N"),
    pytest.param(
        lambda: restricted_normal_init_(torch.empty(1, 1, 3), 0, 1), "n_qubits", 0, 1, id="rv-q"
    ),
    pytest.param(
        lambda: restricted_normal_init_(torch.empty(1, 1, 3), 1, 0), "n_layers", 0, 1, id="rv-l"
    ),
    pytest.param(lambda: block_local_init_(torch.empty(1, 1, 3), 0), "n_qubits", 0, 1, id="bl"),
    pytest.param(lambda: haar_fidelity_bin_probabilities(0, 4), "n_qubits", 0, 1, id="haar-q"),
    pytest.param(lambda: haar_fidelity_bin_probabilities(2, 0), "n_bins", 0, 1, id="haar-b"),
    pytest.param(
        lambda: effective_dimension_from_spectra(SPECTRA, 1), "n_data", 1, 2, id="spectra"
    ),
]


class TestMinimaUnchanged:
    @pytest.mark.parametrize(("call", "name", "value", "minimum"), BELOW_MINIMUM)
    def test_one_below_the_minimum_is_refused(
        self, call: Any, name: str, value: int, minimum: int
    ) -> None:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == refusal(name, value, minimum)

    def test_the_minimum_is_accepted(self) -> None:
        assert friedman_from_ranks([1.5, 1.5], 2).n_datasets == 2
        assert nemenyi_critical_difference(2, 1) > 0.0
        torch.manual_seed(0)
        unit = torch.empty(1, 1, 3).normal_()
        # σ = π / sqrt(1 * 1) = π, which the initialisers warn restricts nothing.
        torch.manual_seed(0)
        with pytest.warns(UserWarning, match="restricts nothing"):
            drawn = restricted_normal_init_(torch.empty(1, 1, 3), 1, 1)
        torch.testing.assert_close(drawn, unit * math.pi)
        torch.manual_seed(0)
        with pytest.warns(UserWarning, match="restricts nothing"):
            drawn = block_local_init_(torch.empty(1, 1, 3), 1)
        torch.testing.assert_close(drawn, unit * math.pi)
        # One qubit, one bin: the whole Haar mass in the single bin.
        torch.testing.assert_close(
            haar_fidelity_bin_probabilities(1, 1), torch.ones(1, dtype=torch.float64)
        )
