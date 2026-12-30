"""
tests/test_count_arguments.py
=============================
#693: the integer arguments that only checked a bound go through
:func:`hqnn_forge._validation.check_int` (#662), so a ``bool`` or a value that
is not an integer is refused up front with the shared ``ValueError``, and a
NumPy integer is taken as the ``int`` it equals.

Before, each of them compared the value with its minimum and nothing else: a
``bool`` above the minimum was taken as 1 (``shot_sweep(..., n_repeats=True)``
ran once), and a float got through to fail later with an error naming no
argument (``n_repeats=2.5``: ``'float' object cannot be interpreted as an
integer``).  The minimum of each count is the one it had: 1, or 2 for the
fold counts, the variance and standard-error sample counts and ``n_qubits``.

Each class pins the full message for a ``bool``, a fractional float and a
whole one, and for the value just below the minimum (worded as every other
count now is), then checks that a NumPy integer gives the same result as the
``int`` and that where the count is kept (a result field, an attribute, a
benchmark record) it is kept as an ``int``.
"""

from __future__ import annotations

import inspect
import math
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from hqnn_forge.benchmark import BenchmarkResult, Tuning, run_benchmark
from hqnn_forge.diagnostics import effective_dimension, entangling_capability, gradient_variance
from hqnn_forge.encoding import (
    AmplitudeEncodingLayer,
    DataReuploadingLayer,
    IQPEncodingLayer,
    QuantumEncodingLayer,
)
from hqnn_forge.encoding.amplitude_embedding import build_amplitude_qnode
from hqnn_forge.encoding.angle_embedding import build_encoding_qnode
from hqnn_forge.encoding.data_reuploading import build_data_reuploading_qnode
from hqnn_forge.encoding.iqp_embedding import build_iqp_qnode
from hqnn_forge.experiment import load_record, rerun_benchmark
from hqnn_forge.kernels import train_kernel_alignment
from hqnn_forge.models import (
    ClassicalBaseline,
    ClassifierBase,
    FullyQuantumClassifier,
    HybridBinaryClassifier,
    LinearClassifier,
    MulticlassHybridClassifier,
    ParallelHybridClassifier,
)
from hqnn_forge.noise import shot_sweep
from hqnn_forge.utils import load_checkpoint, save_checkpoint

EXACT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "backprop"}

#: A bool (a flag, not a count, though it is an ``int``), a fractional float
#: and a whole one, each above every minimum here, so only the type refuses
#: them.  Before #693 the bool counted as 1 where 1 was allowed, and the floats
#: failed later naming no argument.
NOT_INTEGERS = [
    pytest.param(True, id="True"),
    pytest.param(2.5, id="2.5"),
    pytest.param(3.0, id="3.0"),
]

#: NumPy integers, which are counts (``numbers.Integral``) and are used as
#: the ``int`` they equal.
NUMPY = [np.int64, np.int32, np.uint8]


def positive(name: str, value: object) -> str:
    """The message of a count whose minimum is 1."""
    return f"{name} must be a positive int; got {value!r}."


def at_least_2(name: str, value: object) -> str:
    """The message of a count whose minimum is 2."""
    return f"{name} must be an int >= 2; got {value!r}."


# ---------------------------------------------------------------------------
# shot_sweep: n_repeats (minimum 1)
# ---------------------------------------------------------------------------


def _model() -> HybridBinaryClassifier:
    torch.manual_seed(0)
    return HybridBinaryClassifier(
        n_input_features=4, n_qubits=2, n_layers=1, seed=7, init_strategy="normal", **EXACT
    )


class TestShotSweepRepeats:
    X = torch.randn(5, 4, generator=torch.Generator().manual_seed(3))

    @pytest.mark.parametrize("n_repeats", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_repeats: Any) -> None:
        with pytest.raises(ValueError) as refused:
            shot_sweep(_model(), self.X, [10], n_repeats=n_repeats)
        assert str(refused.value) == positive("n_repeats", n_repeats)

    @pytest.mark.parametrize("n_repeats", [0, -1, np.int64(0)])
    def test_a_value_below_1_is_refused(self, n_repeats: Any) -> None:
        with pytest.raises(ValueError) as refused:
            shot_sweep(_model(), self.X, [10], n_repeats=n_repeats)
        assert str(refused.value) == positive("n_repeats", n_repeats)

    def test_it_is_refused_before_any_prediction(self) -> None:
        model = _model()
        model.predict_proba = None  # type: ignore[assignment]
        with pytest.raises(ValueError, match="n_repeats must be"):
            shot_sweep(model, self.X, [10], n_repeats=True)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_sweeps_as_the_int(self, integer: Any) -> None:
        shots = [None, 40]
        given = shot_sweep(_model(), self.X, shots, n_repeats=integer(3))
        plain = shot_sweep(_model(), self.X, shots, n_repeats=3)
        for a, b in zip(given, plain, strict=True):
            assert a.shots == b.shots
            assert a.probabilities.shape[0] == 3
            torch.testing.assert_close(a.probabilities, b.probabilities, rtol=0, atol=0)
        assert not torch.equal(given[1].probabilities[0], given[1].probabilities[1])  # sampled


# ---------------------------------------------------------------------------
# train_kernel_alignment: steps (minimum 1)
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


class TestKernelAlignmentSteps:
    @pytest.mark.parametrize("steps", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, steps: Any) -> None:
        with pytest.raises(ValueError) as refused:
            train_kernel_alignment(_reuploading(), *_task(), steps=steps)
        assert str(refused.value) == positive("steps", steps)

    @pytest.mark.parametrize("steps", [0, -1, np.int64(0)])
    def test_a_value_below_1_is_refused(self, steps: Any) -> None:
        with pytest.raises(ValueError) as refused:
            train_kernel_alignment(_reuploading(), *_task(), steps=steps)
        assert str(refused.value) == positive("steps", steps)

    def test_it_is_refused_before_the_layer_changes(self) -> None:
        layer = _reuploading()
        before = {k: v.clone() for k, v in layer.state_dict().items()}
        with pytest.raises(ValueError, match="steps must be"):
            train_kernel_alignment(layer, *_task(), steps=2.5)  # type: ignore[arg-type]
        for name, value in layer.state_dict().items():
            assert torch.equal(value, before[name])

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_trains_as_the_int(self, integer: Any) -> None:
        given, plain = _reuploading(), _reuploading()
        history = train_kernel_alignment(given, *_task(), steps=integer(2))
        assert history == train_kernel_alignment(plain, *_task(), steps=2)
        assert len(history) == 2
        for name, value in given.state_dict().items():
            assert torch.equal(value, plain.state_dict()[name])


# ---------------------------------------------------------------------------
# effective_dimension: n_theta_samples (minimum 1)
# ---------------------------------------------------------------------------


def _angles(n: int, n_qubits: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(n, n_qubits) * 2 * torch.pi - torch.pi


class TestEffectiveDimensionDraws:
    @pytest.mark.parametrize("n_theta_samples", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_theta_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            effective_dimension(layer, _angles(80, 2), n_theta_samples=n_theta_samples)
        assert str(refused.value) == positive("n_theta_samples", n_theta_samples)

    @pytest.mark.parametrize("n_theta_samples", [0, -1, np.int64(0)])
    def test_a_value_below_1_is_refused(self, n_theta_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            effective_dimension(layer, _angles(80, 2), n_theta_samples=n_theta_samples)
        assert str(refused.value) == positive("n_theta_samples", n_theta_samples)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_measures_and_records_the_int(self, integer: Any) -> None:
        torch.manual_seed(0)
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        X = _angles(80, 2)
        given = effective_dimension(layer, X, n_theta_samples=integer(2))
        plain = effective_dimension(layer, X, n_theta_samples=2)
        assert type(given.n_theta_samples) is int
        assert given.to_dict() == plain.to_dict()
        assert type(given.to_dict()["n_theta_samples"]) is int
        torch.testing.assert_close(
            given.mean_normalized_spectrum, plain.mean_normalized_spectrum, rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# gradient_variance and entangling_capability: n_samples (minimum 2)
# ---------------------------------------------------------------------------


class TestGradientVarianceSamples:
    @pytest.mark.parametrize("n_samples", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            gradient_variance(layer, n_samples=n_samples)
        assert str(refused.value) == at_least_2("n_samples", n_samples)

    @pytest.mark.parametrize("n_samples", [1, 0, False, np.int64(1)])
    def test_a_value_below_2_is_refused(self, n_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            gradient_variance(layer, n_samples=n_samples)
        assert str(refused.value) == at_least_2("n_samples", n_samples)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_measures_and_records_the_int(self, integer: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        given = gradient_variance(
            layer, n_samples=integer(3), generator=torch.Generator().manual_seed(1)
        )
        plain = gradient_variance(layer, n_samples=3, generator=torch.Generator().manual_seed(1))
        assert type(given.n_samples) is int
        assert given.to_dict() == plain.to_dict()
        assert type(given.to_dict()["n_samples"]) is int
        torch.testing.assert_close(given.per_parameter, plain.per_parameter, rtol=0, atol=0)


class TestEntanglingCapabilitySamples:
    @pytest.mark.parametrize("n_samples", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(self, n_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            entangling_capability(layer, n_samples)
        assert str(refused.value) == at_least_2("n_samples", n_samples)

    @pytest.mark.parametrize("n_samples", [1, 0, False, np.int64(1)])
    def test_a_value_below_2_is_refused(self, n_samples: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        with pytest.raises(ValueError) as refused:
            entangling_capability(layer, n_samples)
        assert str(refused.value) == at_least_2("n_samples", n_samples)

    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_measures_and_records_the_int(self, integer: Any) -> None:
        layer = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
        given = entangling_capability(layer, integer(4))
        plain = entangling_capability(layer, 4)
        assert type(given.n_samples) is int
        assert given.n_samples == 4
        assert given.entangling_capability == plain.entangling_capability
        assert given.standard_error == plain.standard_error
        torch.testing.assert_close(given.values, plain.values, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# run_benchmark: n_splits, validation_folds (minimum 2), n_seeds (minimum 1)
# ---------------------------------------------------------------------------


def _hybrid(n_input_features: int) -> nn.Module:
    return HybridBinaryClassifier(n_input_features, 2, 1, init_strategy="normal", **EXACT)


def _data(n: int = 80) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 3))
    y = (X[:, 0] + rng.standard_normal(n) * 0.5 > 0.8).astype(int)
    return X, y


#: The run every benchmark test here makes, apart from the counts it varies.
RUN: dict[str, Any] = {"max_epochs": 1, "batch_size": 32, "smote_kwargs": {"k_neighbors": 3}}

#: Each count with its message.  ``n_splits`` and ``validation_folds`` need
#: two folds, ``n_seeds`` one seed.
BENCHMARK_COUNTS = [
    pytest.param("n_splits", at_least_2, id="n_splits"),
    pytest.param("validation_folds", at_least_2, id="validation_folds"),
    pytest.param("n_seeds", positive, id="n_seeds"),
]


class _Unread(dict[str, Any]):
    """A dataset mapping that fails if the runner reads it."""

    def __bool__(self) -> bool:
        raise AssertionError("the datasets were read before the counts were checked")


class TestBenchmarkCounts:
    @pytest.mark.parametrize(("name", "message"), BENCHMARK_COUNTS)
    @pytest.mark.parametrize("value", NOT_INTEGERS)
    def test_a_value_that_is_not_an_integer_is_refused(
        self, name: str, message: Any, value: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            run_benchmark(_Unread(), _hybrid, **{name: value})
        assert str(refused.value) == message(name, value)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("n_splits", 1),
            ("n_splits", np.int64(1)),
            ("validation_folds", 1),
            ("validation_folds", False),
            ("n_seeds", 0),
            ("n_seeds", np.int64(0)),
        ],
    )
    def test_a_value_below_the_minimum_is_refused(self, name: str, value: Any) -> None:
        message = positive if name == "n_seeds" else at_least_2
        with pytest.raises(ValueError) as refused:
            run_benchmark(_Unread(), _hybrid, **{name: value})
        assert str(refused.value) == message(name, value)

    def test_numpy_counts_run_record_and_rerun_as_the_ints(self, tmp_path: Path) -> None:
        tuning: dict[str, Any] = {
            "search_spaces": {"hybrid": {"lr": [0.01]}, "control": {"lr": [0.01]}}
        }
        counts: dict[str, Any] = {
            "n_splits": np.int64(2),
            "validation_folds": np.int32(2),
            "n_seeds": np.uint8(2),
        }
        tuning_counts: dict[str, Any] = {"n_trials": np.int64(1), "inner_folds": np.uint8(2)}
        given = run_benchmark(
            {"a": _data()},
            _hybrid,
            tuning=Tuning(**tuning_counts, **tuning),
            record_path=tmp_path / "given.json",
            **counts,
            **RUN,
        )
        plain = run_benchmark(
            {"a": _data()},
            _hybrid,
            n_splits=2,
            validation_folds=2,
            n_seeds=2,
            tuning=Tuning(n_trials=1, inner_folds=2, **tuning),
            **RUN,
        )
        assert len(given.folds) == len(plain.folds) == 2 * 2 * 2  # folds x models x seeds
        _assert_same_scores(given, plain)
        for name in ("n_splits", "validation_folds", "n_seeds"):
            assert type(given.settings[name]) is int
        assert given.settings == plain.settings
        for key in ("n_trials", "inner_folds"):
            assert type(given.settings["tuning"][key]) is int
        for row in given.records:
            assert type(row["n_folds"]) is int and row["n_folds"] == 2
            assert type(row["n_seeds"]) is int and row["n_seeds"] == 2

        record, _ = load_record(tmp_path / "given.json")
        assert record["config"]["settings"]["n_splits"] == 2
        assert record["config"]["settings"]["tuning"]["n_trials"] == 1
        _assert_same_scores(rerun_benchmark(record, {"a": _data()}), plain)


def _assert_same_scores(a: BenchmarkResult, b: BenchmarkResult) -> None:
    def scores(result: BenchmarkResult) -> list[tuple[int, str, int, float]]:
        return [(f.fold, f.model, f.seed_index, f.mcc) for f in result.folds]

    assert scores(a) == scores(b)
    for row_a, row_b in zip(a.records, b.records, strict=True):
        assert row_a["fold_mcc"] == row_b["fold_mcc"]
        assert row_a["mcc_mean"] == row_b["mcc_mean"]


# ---------------------------------------------------------------------------
# Tuning: n_trials (minimum 1), inner_folds (minimum 2)
# ---------------------------------------------------------------------------

SPACES: dict[str, dict[str, list[Any]]] = {
    "hybrid": {"lr": [0.01, 0.05]},
    "control": {"lr": [0.01, 0.05]},
}


class TestTuningCounts:
    @pytest.mark.parametrize("value", NOT_INTEGERS)
    def test_n_trials_that_is_not_an_integer_is_refused(self, value: Any) -> None:
        with pytest.raises(ValueError) as refused:
            Tuning(n_trials=value, search_spaces=SPACES)
        assert str(refused.value) == positive("n_trials", value)

    @pytest.mark.parametrize("value", NOT_INTEGERS)
    def test_inner_folds_that_is_not_an_integer_is_refused(self, value: Any) -> None:
        with pytest.raises(ValueError) as refused:
            Tuning(n_trials=2, search_spaces=SPACES, inner_folds=value)
        assert str(refused.value) == at_least_2("inner_folds", value)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"n_trials": 0}, positive("n_trials", 0)),
            ({"n_trials": np.int64(0)}, positive("n_trials", np.int64(0))),
            ({"n_trials": 2, "inner_folds": 1}, at_least_2("inner_folds", 1)),
            ({"n_trials": 2, "inner_folds": True}, at_least_2("inner_folds", True)),
        ],
    )
    def test_a_value_below_the_minimum_is_refused(
        self, kwargs: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError) as refused:
            Tuning(search_spaces=SPACES, **kwargs)
        assert str(refused.value) == message

    @pytest.mark.parametrize("integer", NUMPY)
    def test_numpy_counts_are_kept_and_recorded_as_ints(self, integer: Any) -> None:
        given = Tuning(n_trials=integer(3), search_spaces=SPACES, inner_folds=integer(4))
        plain = Tuning(n_trials=3, search_spaces=SPACES, inner_folds=4)
        assert type(given.n_trials) is int and type(given.inner_folds) is int
        assert given == plain
        assert given.as_dict() == plain.as_dict()
        assert type(given.as_dict()["n_trials"]) is int
        assert type(given.as_dict()["inner_folds"]) is int
        assert Tuning(**given.as_dict()) == plain


# ---------------------------------------------------------------------------
# The gate-model encodings: n_qubits (minimum 2)
# ---------------------------------------------------------------------------

#: The gate-model layers, each as ``factory(n_qubits, **options)``, with the
#: width of their input.
LAYERS = [
    pytest.param(partial(QuantumEncodingLayer, n_layers=1), lambda n: n, id="angle"),
    pytest.param(partial(IQPEncodingLayer, n_layers=1), lambda n: n, id="iqp"),
    pytest.param(
        partial(AmplitudeEncodingLayer, n_layers=1, n_features=3), lambda n: 3, id="amplitude"
    ),
    pytest.param(partial(AmplitudeEncodingLayer, n_layers=1), lambda n: 2**n, id="amplitude-full"),
    pytest.param(partial(DataReuploadingLayer, n_layers=1), lambda n: n, id="reuploading"),
]

#: The builders the layers call.
BUILDERS = [
    pytest.param(build_encoding_qnode, id="angle"),
    pytest.param(build_iqp_qnode, id="iqp"),
    pytest.param(build_amplitude_qnode, id="amplitude"),
    pytest.param(build_data_reuploading_qnode, id="reuploading"),
]


class TestEncodingQubits:
    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("n_qubits", NOT_INTEGERS)
    def test_a_layer_refuses_a_value_that_is_not_an_integer(
        self, factory: Any, width: Any, n_qubits: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            factory(n_qubits=n_qubits, **EXACT)
        assert str(refused.value) == at_least_2("n_qubits", n_qubits)

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("n_qubits", [1, 0, False, np.int64(1)])
    def test_a_layer_refuses_a_value_below_2(
        self, factory: Any, width: Any, n_qubits: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            factory(n_qubits=n_qubits, **EXACT)
        assert str(refused.value) == at_least_2("n_qubits", n_qubits)

    @pytest.mark.parametrize("builder", BUILDERS)
    @pytest.mark.parametrize("n_qubits", [*NOT_INTEGERS, 1, np.int64(1)])
    def test_the_builders_refuse_it_too(self, builder: Any, n_qubits: Any) -> None:
        with pytest.raises(ValueError) as refused:
            builder(n_qubits=n_qubits, n_layers=1, **EXACT)
        assert str(refused.value) == at_least_2("n_qubits", n_qubits)

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_builds_the_same_layer_with_an_int_width(
        self, factory: Any, width: Any, integer: Any
    ) -> None:
        torch.manual_seed(0)
        plain = factory(n_qubits=2, **EXACT)
        torch.manual_seed(0)
        given = factory(n_qubits=integer(2), **EXACT)
        assert type(given.n_qubits) is int and given.n_qubits == 2
        assert type(given.n_features) is int and given.n_features == plain.n_features
        assert repr(given) == repr(plain)
        for name, value in plain.state_dict().items():
            assert torch.equal(given.state_dict()[name], value)
        x = torch.rand(3, width(2), generator=torch.Generator().manual_seed(1)) + 0.1
        with torch.no_grad():
            torch.testing.assert_close(given(x), plain(x), rtol=0, atol=0)

    @pytest.mark.parametrize("builder", BUILDERS)
    def test_a_builder_takes_a_numpy_integer_as_the_int(self, builder: Any) -> None:
        given = builder(n_qubits=np.int64(2), n_layers=1, **EXACT)
        plain = builder(n_qubits=2, n_layers=1, **EXACT)
        assert len(given.device.wires) == 2
        assert given.device.wires == plain.device.wires


# ---------------------------------------------------------------------------
# The classifiers: n_qubits through the shared trunk (#952)
# ---------------------------------------------------------------------------

#: Each classifier the trunk builds, with the options it needs besides the
#: counts.  FullyQuantumClassifier has no classical encoder.
CLASSIFIERS = {
    "hybrid": (HybridBinaryClassifier, {}),
    "parallel": (ParallelHybridClassifier, {}),
    "multiclass": (MulticlassHybridClassifier, {"n_classes": 3}),
    "fully": (FullyQuantumClassifier, None),
}


def _classifier_cases() -> list[Any]:
    """Every classifier and encoding at 3 qubits, the amplitude ones at 8, and two initialisers.

    At 8 qubits ``2**np.uint8(8)`` is ``np.uint8(0)``: the amplitude width
    wrapped, and the model was refused for a width of 0.  At 2 qubits and 129
    layers ``np.uint8(2) * 129`` wraps to 2 in ``restricted_normal_init_``'s
    ``n_qubits * n_layers`` (σ about 2.2 instead of 0.19) and overflows in
    ``block_local_init_``.
    """
    cases = []
    for model, (_, extra) in CLASSIFIERS.items():
        for encoder in [True, False] if extra is not None else [False]:
            for encoding in ("angle", "iqp", "amplitude", "reuploading", "analog"):
                for k in (3, 8) if encoding == "amplitude" else (3,):
                    case = (model, encoder, encoding, k, 2, "restricted")
                    cases.append(pytest.param(*case, id=f"{model}-{encoding}-{encoder=}-{k}"))
    for init in ("restricted", "block_local"):
        cases.append(
            pytest.param(
                "hybrid", True, "angle", 2, 129, init, id=f"hybrid-angle-{init}-129-layers"
            )
        )
    return cases


def _classifier(
    model: str, encoder: bool, encoding: str, n_qubits: Any, n_layers: int, init: str
) -> tuple[nn.Module, int]:
    cls, extra = CLASSIFIERS[model]
    options = dict(extra or {})
    if extra is not None:
        options["use_classical_encoder"] = encoder
    n_input_features = 5 if encoder or encoding == "amplitude" else int(n_qubits)
    model_ = cls(
        n_input_features=n_input_features,
        n_qubits=n_qubits,
        n_layers=n_layers,
        encoding_type=encoding,
        init_strategy=init,
        init_seed=3,
        **options,
        **EXACT,
    )
    return model_.eval(), n_input_features


def _assert_same_model(given: nn.Module, plain: nn.Module, x: torch.Tensor) -> None:
    expected = plain.state_dict()
    assert list(given.state_dict()) == list(expected)
    for name, value in given.state_dict().items():
        assert value.shape == expected[name].shape, name
        assert torch.equal(value, expected[name]), name
    with torch.no_grad():
        torch.testing.assert_close(given(x), plain(x), rtol=0, atol=0)


class TestClassifierQubits:
    @pytest.mark.parametrize(
        ("model", "encoder", "encoding", "k", "n_layers", "init"), _classifier_cases()
    )
    @pytest.mark.parametrize("integer", NUMPY)
    def test_a_numpy_integer_builds_and_saves_the_same_model_as_the_int(
        self,
        model: str,
        encoder: bool,
        encoding: str,
        k: int,
        n_layers: int,
        init: str,
        integer: Any,
        tmp_path: Path,
    ) -> None:
        plain, width = _classifier(model, encoder, encoding, k, n_layers, init)
        given, _ = _classifier(model, encoder, encoding, integer(k), n_layers, init)
        assert type(given.n_qubits) is int and given.n_qubits == k
        config = given.get_config()
        assert type(config["n_qubits"]) is int
        assert config == plain.get_config()
        x = torch.rand(3, width, generator=torch.Generator().manual_seed(1)) * 0.5
        _assert_same_model(given, plain, x)
        save_checkpoint(given, tmp_path / "given.pt")
        loaded = load_checkpoint(tmp_path / "given.pt").eval()
        assert loaded.get_config() == plain.get_config()
        _assert_same_model(loaded, plain, x)

    @pytest.mark.parametrize("model", list(CLASSIFIERS))
    @pytest.mark.parametrize(("encoding", "minimum"), [("angle", 2), ("analog", 1)])
    @pytest.mark.parametrize("n_qubits", [*NOT_INTEGERS, "below"])
    def test_the_trunk_refuses_what_the_layer_refuses(
        self, model: str, encoding: str, minimum: int, n_qubits: Any
    ) -> None:
        value = minimum - 1 if n_qubits == "below" else n_qubits
        message = at_least_2 if minimum == 2 else positive
        cls, extra = CLASSIFIERS[model]
        with pytest.raises(ValueError) as refused:
            cls(
                n_input_features=3,
                n_qubits=value,
                n_layers=1,
                encoding_type=encoding,
                **(extra or {}),
                **EXACT,
            )
        assert str(refused.value) == message("n_qubits", value)


# ---------------------------------------------------------------------------
# The classifiers: n_layers through the shared trunk (#953)
# ---------------------------------------------------------------------------

#: The gate-model encodings, whose weights ``init_strategy="restricted"``
#: draws with σ = π / sqrt(n_qubits * n_layers).
GATE_ENCODINGS = ("angle", "iqp", "amplitude", "reuploading")

#: ``(n_layers, NumPy type)``.  At 2 qubits ``n_qubits * n_layers`` is
#: computed in the NumPy type: ``2 * np.uint8(129)`` is ``np.uint8(2)`` (258
#: mod 256), so σ was π / sqrt(2) ≈ 2.22 instead of π / sqrt(258) ≈ 0.196, and
#: ``2 * np.int8(100)`` is ``np.int8(-56)`` (200 - 256), which ``math.sqrt``
#: refused.  ``np.int64`` does not wrap here, but stayed NumPy in the config.
NUMPY_LAYERS = [
    pytest.param(129, np.uint8, id="uint8-129"),
    pytest.param(100, np.int8, id="int8-100"),
    pytest.param(100, np.int64, id="int64-100"),
]


def _layered(model: str, encoding: str, n_layers: Any) -> nn.Module:
    """``model`` at 2 qubits, ``n_layers`` layers and ``init_strategy="restricted"``.

    The classifiers with a classical encoder use it, on 3 features.
    ``FullyQuantumClassifier`` has none: its angle-type encodings take one
    feature per qubit (2), and the amplitude one takes 3 of its ``2**2 = 4``.
    """
    cls, extra = CLASSIFIERS[model]
    n_input_features = 3 if extra is not None or encoding == "amplitude" else 2
    return cls(
        n_input_features=n_input_features,
        n_qubits=2,
        n_layers=n_layers,
        encoding_type=encoding,
        init_strategy="restricted",
        init_seed=3,
        **(extra or {}),
        **EXACT,
    ).eval()


class TestClassifierLayers:
    @pytest.mark.parametrize("model", list(CLASSIFIERS))
    @pytest.mark.parametrize("encoding", GATE_ENCODINGS)
    @pytest.mark.parametrize(("n_layers", "integer"), NUMPY_LAYERS)
    def test_a_numpy_integer_draws_the_restricted_weights_of_the_int(
        self, model: str, encoding: str, n_layers: int, integer: Any, tmp_path: Path
    ) -> None:
        plain = _layered(model, encoding, n_layers)
        given = _layered(model, encoding, integer(n_layers))
        assert type(given.n_layers) is int and given.n_layers == n_layers
        config = given.get_config()
        assert type(config["n_layers"]) is int
        assert config == plain.get_config()
        # The σ the weights were drawn with, against the closed form
        # π / sqrt(n_qubits * n_layers): the sample standard deviation of N
        # normal draws has a relative standard error of about 1 / sqrt(2(N - 1)),
        # 5 of those is 0.13 at 129 layers, against the wrapped σ of 2.22, 11
        # times the right 0.196.
        weights = given.quantum_layer.qlayer.weights.detach()
        sigma = math.pi / math.sqrt(2 * n_layers)
        bound = 5 / math.sqrt(2 * (weights.numel() - 1))
        assert abs(float(weights.std()) / sigma - 1) < bound
        x = torch.rand(3, given.n_input_features, generator=torch.Generator().manual_seed(1))
        _assert_same_model(given, plain, x * 0.5)
        save_checkpoint(given, tmp_path / "given.pt")
        loaded = load_checkpoint(tmp_path / "given.pt").eval()
        assert loaded.get_config() == plain.get_config()
        _assert_same_model(loaded, plain, x * 0.5)

    @pytest.mark.parametrize("model", list(CLASSIFIERS))
    @pytest.mark.parametrize("integer", NUMPY)
    def test_an_analog_model_records_the_int(
        self, model: str, integer: Any, tmp_path: Path
    ) -> None:
        # The analog layer takes n_layers as its n_segments and kept the int
        # already (its weights start at zero, not from the restricted σ); the
        # model kept the NumPy value in n_layers and get_config.
        plain = _layered(model, "analog", 3)
        given = _layered(model, "analog", integer(3))
        assert type(given.n_layers) is int and given.n_layers == 3
        assert type(given.get_config()["n_layers"]) is int
        assert given.get_config() == plain.get_config()
        x = torch.rand(3, given.n_input_features, generator=torch.Generator().manual_seed(1))
        _assert_same_model(given, plain, x)
        save_checkpoint(given, tmp_path / "given.pt")
        loaded = load_checkpoint(tmp_path / "given.pt").eval()
        _assert_same_model(loaded, plain, x)

    @pytest.mark.parametrize("model", list(CLASSIFIERS))
    @pytest.mark.parametrize("encoding", ["angle", "analog"])
    @pytest.mark.parametrize(
        "n_layers", [*NOT_INTEGERS, 0, -1, pytest.param(np.int64(0), id="np.int64(0)")]
    )
    def test_the_trunk_refuses_what_the_layer_refuses(
        self, model: str, encoding: str, n_layers: Any
    ) -> None:
        # The gate-model layers' rule (validate_n_layers) and the analog
        # layer's for n_segments are both check_int's with minimum 1; the
        # trunk's check names the argument the classifier was given.
        with pytest.raises(ValueError) as refused:
            _layered(model, encoding, n_layers)
        assert str(refused.value) == positive("n_layers", n_layers)


# ---------------------------------------------------------------------------
# The classifiers' checkpoints: every integer in get_config (#943)
# ---------------------------------------------------------------------------

#: Each classifier ``save_checkpoint`` writes, with small options that build
#: it: 2 qubits and 2 layers, the smallest ``n_qubits * n_layers`` the
#: restricted init restricts (above 3).  ``FullyQuantumClassifier`` has no
#: encoder, so its features are its qubits.
CHECKPOINTED: dict[str, tuple[type[ClassifierBase], dict[str, Any]]] = {
    "hybrid": (HybridBinaryClassifier, dict(n_input_features=3, n_qubits=2, n_layers=2, **EXACT)),
    "parallel": (
        ParallelHybridClassifier,
        dict(n_input_features=3, n_qubits=2, n_layers=2, classical_hidden_dim=2, **EXACT),
    ),
    "multiclass": (
        MulticlassHybridClassifier,
        dict(n_input_features=3, n_qubits=2, n_layers=2, n_classes=3, **EXACT),
    ),
    "fully": (FullyQuantumClassifier, dict(n_input_features=2, n_qubits=2, n_layers=2, **EXACT)),
    "baseline": (ClassicalBaseline, dict(n_input_features=3, hidden_dims=[2])),
    "linear": (LinearClassifier, dict(n_input_features=3)),
}

#: The options an integer argument needs to be in use, beyond the model's own.
#: ``shots`` and ``seed`` sample the circuit, ``noise_trajectories`` averages
#: Pauli trajectories in train mode, ``n_steps`` splits the analog pulse when
#: it dephases.  The other counts are in every model's options already.
COUNT_OPTIONS: dict[str, dict[str, Any]] = {
    "shots": dict(shots=50, seed=7, diff_method="parameter-shift"),
    "seed": dict(shots=50, seed=7, diff_method="parameter-shift"),
    "noise_trajectories": dict(noise_level=0.1, noise_method="trajectories", noise_trajectories=2),
    "n_steps": dict(encoding_type="analog", gamma=0.1, n_steps=2),
    "init_seed": dict(init_seed=3),
}


def _integer_arguments(cls: type[ClassifierBase]) -> list[str]:
    """The constructor arguments of ``cls`` annotated as an integer, or a sequence of them."""
    return [
        name
        for name, parameter in inspect.signature(cls).parameters.items()
        if parameter.annotation in ("int", "int | None", "Sequence[int]")
    ]


#: ``(model, argument)`` for every integer argument of every checkpointed
#: classifier, read from the constructors' signatures, so a count added later
#: is tested without being listed here.
CHECKPOINT_COUNTS = [
    pytest.param(model, name, id=f"{model}-{name}")
    for model, (cls, _) in CHECKPOINTED.items()
    for name in _integer_arguments(cls)
]


def _tagged(value: Any) -> Any:
    """``value`` with each leaf paired with its exact type, so ``3`` and ``np.int64(3)`` differ."""
    if isinstance(value, dict):
        return {key: _tagged(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tagged(item) for item in value)
    return (type(value), value)


def _counted(model: str, name: str, convert: Any) -> ClassifierBase:
    """``model`` with the integer ``name`` in use, passed through ``convert``."""
    cls, options = CHECKPOINTED[model]
    options = {**options, "init_seed": 3, **COUNT_OPTIONS.get(name, {})}
    value = options[name]
    options[name] = [convert(v) for v in value] if isinstance(value, list) else convert(value)
    return cls(**options).eval()


class TestClassifierCheckpoints:
    def test_every_integer_argument_is_in_the_round_trip(self) -> None:
        # The parametrisation below is read from the signatures; this pins what
        # it reads, so an annotation it misses (``np.integer``, ``Integral``)
        # cannot drop a count from the test without failing here.
        assert {model: _integer_arguments(cls) for model, (cls, _) in CHECKPOINTED.items()} == {
            "hybrid": [
                *("n_input_features", "n_qubits", "n_layers", "init_seed"),
                *("noise_trajectories", "shots", "seed", "n_steps"),
            ],
            "parallel": [
                *("n_input_features", "n_qubits", "n_layers", "classical_hidden_dim"),
                *("init_seed", "noise_trajectories", "shots", "seed", "n_steps"),
            ],
            "multiclass": [
                *("n_input_features", "n_qubits", "n_layers", "n_classes"),
                *("noise_trajectories", "init_seed", "shots", "seed", "n_steps"),
            ],
            "fully": [
                *("n_input_features", "n_qubits", "n_layers", "init_seed"),
                *("noise_trajectories", "shots", "seed", "n_steps"),
            ],
            "baseline": ["n_input_features", "hidden_dims", "init_seed"],
            "linear": ["n_input_features", "init_seed"],
        }

    @pytest.mark.parametrize(("model", "name"), CHECKPOINT_COUNTS)
    def test_a_numpy_integer_saves_a_checkpoint_that_loads(
        self, model: str, name: str, tmp_path: Path
    ) -> None:
        # The reference is the model built with the Python int: the same
        # weights under the same init_seed, the same outputs, and a config of
        # plain ints.  load_checkpoint reads the config with weights_only=True,
        # which refuses a NumPy scalar, so a count kept as given saved without
        # error and then failed to load as "not a torch archive".
        plain = _counted(model, name, int)
        given = _counted(model, name, np.int64)
        config = given.get_config()
        stored = config[name]
        assert (
            all(type(v) is int for v in stored)
            if isinstance(stored, list)
            else type(stored) is int
        )
        assert _tagged(config) == _tagged(plain.get_config())
        width = plain.get_config()["n_input_features"]
        x = torch.rand(4, width, generator=torch.Generator().manual_seed(1)) * 0.5
        # Every model runs once on x: with shots, a second forward draws new samples.
        with torch.no_grad():
            expected = plain(x)
            outputs = given(x)
        torch.testing.assert_close(outputs, expected, rtol=0, atol=0)
        assert list(given.state_dict()) == list(plain.state_dict())
        for key, tensor in plain.state_dict().items():
            assert torch.equal(given.state_dict()[key], tensor), key

        save_checkpoint(given, tmp_path / "given.pt")
        loaded = load_checkpoint(tmp_path / "given.pt")
        assert type(loaded) is type(plain)
        assert _tagged(loaded.get_config()) == _tagged(plain.get_config())
        assert list(loaded.state_dict()) == list(plain.state_dict())
        for key, tensor in plain.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], tensor), key
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("model", ["hybrid", "parallel", "multiclass", "fully", "baseline"])
    @pytest.mark.parametrize(
        "n_input_features",
        [*NOT_INTEGERS, -1, pytest.param(np.int64(-1), id="np.int64(-1)")],
    )
    def test_n_input_features_is_refused_by_name(self, model: str, n_input_features: Any) -> None:
        # Before, a bool was taken as 1 feature, and a float or negative width
        # failed in nn.Linear naming no argument; without an encoder the
        # mismatch with n_qubits was named instead.
        cls, options = CHECKPOINTED[model]
        with pytest.raises(ValueError) as refused:
            cls(**{**options, "n_input_features": n_input_features})
        assert str(refused.value) == (
            f"n_input_features must be an int >= 0; got {n_input_features!r}."
        )

    @pytest.mark.filterwarnings("ignore:Initializing zero-element tensors:UserWarning")
    @pytest.mark.parametrize("model", ["hybrid", "parallel", "multiclass", "baseline"])
    def test_n_input_features_0_still_builds_and_loads(self, model: str, tmp_path: Path) -> None:
        # #943 asks for the int in the config, not for a new minimum: 0 built an
        # encoder (or MLP) from no features before and still does, and a NumPy
        # 0 is recorded as the int 0, so its checkpoint loads.
        cls, options = CHECKPOINTED[model]
        given = cls(**{**options, "n_input_features": np.int64(0)})
        assert type(given.get_config()["n_input_features"]) is int
        save_checkpoint(given, tmp_path / "given.pt")
        loaded = load_checkpoint(tmp_path / "given.pt")
        assert _tagged(loaded.get_config()) == _tagged(given.get_config())
        assert loaded.get_config()["n_input_features"] == 0

    def test_n_input_features_0_without_an_encoder_is_the_mismatch_as_before(self) -> None:
        cls, options = CHECKPOINTED["fully"]
        with pytest.raises(ValueError, match=r"n_input_features \(0\) must equal"):
            cls(**{**options, "n_input_features": 0})

    @pytest.mark.parametrize(
        "n_classes", [*NOT_INTEGERS, 1, 0, pytest.param(np.int64(1), id="np.int64(1)")]
    )
    def test_n_classes_is_refused_by_name(self, n_classes: Any) -> None:
        # The minimum stays 2; a float above it used to fail in nn.Linear.
        cls, options = CHECKPOINTED["multiclass"]
        with pytest.raises(ValueError) as refused:
            cls(**{**options, "n_classes": n_classes})
        assert str(refused.value) == at_least_2("n_classes", n_classes)
