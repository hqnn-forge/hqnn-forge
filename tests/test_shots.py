"""
tests/test_shots.py
===================
Finite shots and any PennyLane device (#314).

Sampled outputs are random, so they are checked statistically against the
exact values of an identical shot-free layer: the mean within ``Z`` standard
errors, and the variance against the binomial ``(1 − ⟨Z⟩²) / shots``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

from hqnn_forge.encoding import AmplitudeEncodingLayer, DataReuploadingLayer, QuantumEncodingLayer
from hqnn_forge.encoding._common import resolve_device, validate_device_shots
from hqnn_forge.encoding.iqp_embedding import IQPEncodingLayer
from hqnn_forge.models import (
    HybridBinaryClassifier,
    MulticlassHybridClassifier,
    ParallelHybridClassifier,
)
from hqnn_forge.noise import apply_depolarizing_noise, apply_shots, qnode_shots, shot_sweep
from hqnn_forge.utils import load_checkpoint, save_checkpoint

Z = 5.0
SHIFT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "parameter-shift"}
EXACT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "backprop"}

LAYERS = [
    pytest.param(QuantumEncodingLayer, 3, id="angle"),
    pytest.param(IQPEncodingLayer, 3, id="iqp"),
    pytest.param(partial(AmplitudeEncodingLayer, n_features=5), 5, id="amplitude"),
    pytest.param(partial(DataReuploadingLayer, trainable_input_scaling=True), 3, id="reuploading"),
]


def _on_shot_lattice(values: torch.Tensor, shots: int) -> bool:
    """Whether every ⟨Z⟩ in ``values`` is ``(2k − shots) / shots``: a sampled estimate."""
    k = (values.detach().double() * shots + shots) / 2
    return bool(torch.allclose(k, k.round(), rtol=0, atol=1e-6))


def _pair(factory: Any, shots: int, seed: int | None = None) -> tuple[Any, Any]:
    """
    A sampled layer and an exact one with the same weights.  ``seed`` seeds the
    sampled layer's device; ``None`` leaves its draws unseeded.
    """
    torch.manual_seed(0)
    sampled = factory(n_qubits=3, n_layers=2, shots=shots, seed=seed, **SHIFT)
    exact = factory(n_qubits=3, n_layers=2, **EXACT)
    exact.load_state_dict(sampled.state_dict())
    return sampled, exact


@pytest.mark.parametrize("factory, width", LAYERS)
class TestSampledLayers:
    def test_mean_and_variance_are_the_binomial_ones(self, factory: Any, width: int) -> None:
        # The device seed makes the runs one fixed draw, the same in any test
        # order, so a failure reproduces (#951).
        shots, repeats = 200, 300
        sampled, exact = _pair(factory, shots, seed=5)
        x = torch.rand(1, width, generator=torch.Generator().manual_seed(1)) + 0.1
        with torch.no_grad():
            z = exact(x)[0].double()
            runs = torch.stack([sampled(x)[0] for _ in range(repeats)]).double()
        # Each output of a run is the mean of ``shots`` outcomes ±1 with mean
        # ⟨Z⟩, so its variance is σ² = (1 − ⟨Z⟩²) / shots exactly, and the mean
        # of ``repeats`` runs has standard error sqrt(σ² / repeats).
        expected_var = (1 - z**2) / shots
        se_mean = expected_var.sqrt() / math.sqrt(repeats)
        assert ((runs.mean(0) - z).abs() <= Z * se_mean + 1e-9).all()
        # The sample variance s² of the runs has Var(s²) = σ⁴ (2 / (repeats − 1)
        # + κ / repeats), where κ = (1 − 6pq) / (shots·pq), p = (1 + ⟨Z⟩) / 2 and
        # q = 1 − p, is the excess kurtosis of one run.  Here |κ| < 0.011, which
        # moves the relative standard error sqrt(2 / (repeats − 1)) by under
        # 0.3 %, so the bound leaves κ out.
        #
        # With Z = 5, a correct layer fails one of its six checks for about
        # 1e-5 of all seeds: 1.3e-5 from the tails, nearly all of it the upper
        # tail of s², which is close to a scaled chi-square and much heavier
        # than a normal one (3.9e-6 per output, against 2.9e-7); 2e6 trials of
        # exact binomial draws at each layer's ⟨Z⟩ give 1.0e-5 to 1.5e-5.
        # Seed 5 passes with every deviation within 2.2 standard errors.  The
        # bound only resolves a variance off by about 41 % or more, but that is
        # enough for a wrong formula: at this seed it fails for p·q / shots,
        # (1 − ⟨Z⟩²) / (2·shots) and 2·σ², and for a layer that samples 100 or
        # 400 shots instead of 200.
        ratio = runs.var(0) / expected_var
        assert ((ratio - 1).abs() <= Z * math.sqrt(2 / (repeats - 1))).all(), ratio

    def test_repr_shows_the_shots(self, factory: Any, width: int) -> None:
        sampled, exact = _pair(factory, 123)
        assert "shots=123" in repr(sampled) and "shots" not in repr(exact)
        assert sampled.shots == 123 and exact.shots is None


def test_sampled_gradients_are_unbiased() -> None:
    shots, repeats = 500, 60
    sampled, exact = _pair(QuantumEncodingLayer, shots)
    x = torch.rand(2, 3, generator=torch.Generator().manual_seed(2))
    (g_exact,) = torch.autograd.grad(exact(x).sum(), exact.qlayer.weights)
    grads = torch.stack(
        [torch.autograd.grad(sampled(x).sum(), sampled.qlayer.weights)[0] for _ in range(repeats)]
    )
    se = grads.std(0) / math.sqrt(repeats)
    assert ((grads.mean(0) - g_exact).abs() <= Z * se + 1e-6).all()


class TestValidation:
    @pytest.mark.parametrize("diff_method", ["adjoint", "backprop", "finite-diff"])
    @pytest.mark.parametrize("factory, width", LAYERS)
    def test_exact_value_methods_are_refused(
        self, diff_method: str, factory: Any, width: int
    ) -> None:
        with pytest.raises(ValueError, match="use diff_method='parameter-shift'"):
            factory(
                n_qubits=3,
                n_layers=1,
                shots=100,
                device_name="default.qubit",
                diff_method=diff_method,
            )

    @pytest.mark.parametrize("shots", [0, -5, True, 2.5])
    def test_shots_must_be_a_positive_int(self, shots: Any) -> None:
        with pytest.raises(ValueError, match="shots must be None or a positive int"):
            QuantumEncodingLayer(n_qubits=3, n_layers=1, shots=shots, **SHIFT)

    @pytest.mark.parametrize(
        "cls", [HybridBinaryClassifier, ParallelHybridClassifier, MulticlassHybridClassifier]
    )
    def test_classifiers_validate_too(self, cls: type) -> None:
        with pytest.raises(ValueError, match="needs exact ones"):
            cls(n_input_features=4, n_qubits=3, shots=100, **EXACT)

    def test_density_training_noise_ignores_shots_and_is_refused(self) -> None:
        with pytest.raises(ValueError, match="use noise_method='trajectories'"):
            QuantumEncodingLayer(n_qubits=3, n_layers=1, shots=100, noise_level=0.1, **SHIFT)

    def test_trajectory_training_noise_samples_on_the_shot_qnode(self) -> None:
        # Five shots put every sampled ⟨Z⟩ on a coarse lattice no exact value
        # of random weights lands on.
        layer = QuantumEncodingLayer(
            n_qubits=3,
            n_layers=1,
            shots=5,
            noise_level=0.1,
            noise_method="trajectories",
            **SHIFT,
        )
        layer.train()
        out = layer(torch.rand(4, 3))
        assert _on_shot_lattice(out, 5)
        out.sum().backward()
        assert layer.qlayer.weights.grad is not None


@pytest.mark.parametrize(
    "cls, extra",
    [
        (HybridBinaryClassifier, {}),
        (ParallelHybridClassifier, {}),
        (MulticlassHybridClassifier, {"n_classes": 3}),
    ],
)
class TestClassifiers:
    def test_the_quantum_layer_is_sampled(self, cls: type, extra: dict[str, Any]) -> None:
        torch.manual_seed(0)
        model = cls(n_input_features=4, n_qubits=3, n_layers=1, shots=50, **SHIFT, **extra)
        assert model.quantum_layer.shots == 50 and model.get_config()["shots"] == 50
        x = torch.randn(6, 4)
        with torch.no_grad():
            assert not torch.equal(model.eval()(x), model(x))  # two samples differ

    def test_checkpoint_round_trip_and_a_weight_safe_shots_override(
        self, cls: type, extra: dict[str, Any], tmp_path: Path
    ) -> None:
        torch.manual_seed(0)
        model = cls(n_input_features=4, n_qubits=3, n_layers=1, **EXACT, **extra)
        save_checkpoint(model, tmp_path / "m.pt")
        # Running a model trained on exact values with shots is an override,
        # like a device change, not an architecture change.
        sampled: Any = load_checkpoint(
            tmp_path / "m.pt", shots=4000, diff_method="parameter-shift"
        )
        assert sampled.quantum_layer.shots == 4000
        for key, value in model.state_dict().items():
            torch.testing.assert_close(sampled.state_dict()[key], value, rtol=0, atol=0)
        x = torch.randn(5, 4)
        with torch.no_grad():
            torch.testing.assert_close(sampled(x), model.eval()(x), atol=0.15, rtol=0)

    @pytest.mark.parametrize("shots", [np.int64(50), np.uint16(50)], ids=repr)
    def test_a_numpy_shot_count_is_recorded_as_the_int_and_round_trips(
        self, cls: type, extra: dict[str, Any], shots: Any, tmp_path: Path
    ) -> None:
        # #662: the config records the int the layer runs with, so the
        # checkpoint loads (weights_only=True refuses a NumPy scalar, #943).
        torch.manual_seed(0)
        model = cls(n_input_features=4, n_qubits=3, n_layers=1, shots=shots, **SHIFT, **extra)
        assert type(model.get_config()["shots"]) is int
        torch.manual_seed(0)
        plain = cls(n_input_features=4, n_qubits=3, n_layers=1, shots=50, **SHIFT, **extra)
        assert model.get_config() == plain.get_config()
        save_checkpoint(model, tmp_path / "m.pt")
        loaded: Any = load_checkpoint(tmp_path / "m.pt")
        assert loaded.get_config() == plain.get_config()
        assert type(loaded.quantum_layer.shots) is int and loaded.quantum_layer.shots == 50
        for key, value in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)


class TestApplyShots:
    def _model(self) -> Any:
        torch.manual_seed(0)
        return HybridBinaryClassifier(n_input_features=4, n_qubits=3, n_layers=2, **EXACT)

    def test_samples_inside_and_restores_the_exact_model(self) -> None:
        model = self._model()
        x = torch.randn(8, 4)
        before = model.predict_proba(x)
        original = model.quantum_layer.qlayer.qnode
        with apply_shots(model, 30):
            a, b = model.predict_proba(x), model.predict_proba(x)
            assert not torch.equal(a, b)
        assert model.quantum_layer.qlayer.qnode is original
        torch.testing.assert_close(model.predict_proba(x), before, rtol=0, atol=0)

    def test_none_is_the_exact_reference(self) -> None:
        model = self._model()
        x = torch.randn(8, 4)
        with apply_shots(model, None):
            inside = model.predict_proba(x)
        torch.testing.assert_close(inside, model.predict_proba(x), atol=1e-6, rtol=0)

    def test_restored_when_the_block_raises(self) -> None:
        model = self._model()
        original = model.quantum_layer.qlayer.qnode
        with pytest.raises(KeyError), apply_shots(model, 10):
            raise KeyError("inside")
        assert model.quantum_layer.qlayer.qnode is original

    def test_nesting_and_combining_with_noise_are_refused(self) -> None:
        model = self._model()
        with apply_shots(model, 10), pytest.raises(RuntimeError, match="cannot be nested"):
            with apply_shots(model, 20):
                pass
        with (
            apply_depolarizing_noise(model, 0.1),
            pytest.raises(RuntimeError, match="exact channel"),
        ):
            with apply_shots(model, 20):
                pass

    def test_noise_block_refuses_a_sampled_layer(self) -> None:
        # The noise block's default.mixed QNode is exact, so it would silently
        # drop the shots of a layer built with them or inside apply_shots.
        model = self._model()
        original = model.quantum_layer.qlayer.qnode
        with (
            apply_shots(model, 20),
            pytest.raises(RuntimeError, match="ignore the layer's shots=20"),
        ):
            with apply_depolarizing_noise(model, 0.1):
                pass
        assert model.quantum_layer.qlayer.qnode is original
        layer = QuantumEncodingLayer(n_qubits=3, n_layers=1, shots=50, **SHIFT)
        with pytest.raises(RuntimeError, match="ignore the layer's shots=50"):
            with apply_depolarizing_noise(layer, 0.1):
                pass
        assert getattr(layer.qlayer, "_hqnn_noise_depth", 0) == 0
        # p = 0 replaces nothing, so it stays allowed.
        with apply_depolarizing_noise(layer, 0.0):
            pass

    def test_train_mode_trajectory_noise_samples_with_the_block_shots(self) -> None:
        torch.manual_seed(0)
        layer = QuantumEncodingLayer(
            n_qubits=3, n_layers=1, noise_level=0.05, noise_method="trajectories", **EXACT
        )
        noise_qnode = layer._training_noise_qnode
        x = torch.rand(4, 3)
        layer.train()
        assert not _on_shot_lattice(layer(x), 5)
        with apply_shots(layer, 5):
            out = layer(x)
            assert _on_shot_lattice(out, 5)
            out.sum().backward()
            assert layer.qlayer.weights.grad is not None
        assert layer._training_noise_qnode is noise_qnode

    def test_train_mode_density_noise_is_refused_inside(self) -> None:
        torch.manual_seed(0)
        layer = QuantumEncodingLayer(n_qubits=3, n_layers=1, noise_level=0.05, **EXACT)
        x = torch.rand(4, 3)
        with apply_shots(layer, 5):
            assert _on_shot_lattice(layer.eval()(x), 5)
            with pytest.raises(RuntimeError, match="would ignore apply_shots"):
                layer.train()(x)

    def test_amplitude_input_gradients_stay_refused(self) -> None:
        # Built under backprop, whose input gradient is exact; inside the
        # block parameter-shift would differentiate the state preparation.
        torch.manual_seed(0)
        model = HybridBinaryClassifier(
            n_input_features=4, n_qubits=2, n_layers=1, encoding_type="amplitude", **EXACT
        )
        x = torch.randn(4, 4)
        with apply_shots(model, 50):
            model.predict_proba(x)  # no input gradient: allowed
            with pytest.raises(RuntimeError, match="cannot differentiate with respect"):
                model(x)
        model(x).sum().backward()  # backprop again outside

    def test_shots_attribute_follows_the_block(self) -> None:
        model = self._model()
        assert model.quantum_layer.shots is None
        with apply_shots(model, 40):
            assert model.quantum_layer.shots == 40
            assert "shots=40" in repr(model.quantum_layer)
        assert model.quantum_layer.shots is None

    def test_errors_name_apply_shots(self) -> None:
        with (
            pytest.raises(TypeError, match="apply_shots expects"),
            apply_shots(torch.nn.Linear(2, 1), 5),
        ):
            pass
        with pytest.raises(ValueError, match="positive int"), apply_shots(self._model(), 0):
            pass


class TestShotSweep:
    @pytest.mark.parametrize("n_repeats", [1, 5])
    @pytest.mark.parametrize("multiclass", [False, True], ids=["binary", "multiclass"])
    def test_exact_reference_is_evaluated_and_scored_once(
        self, monkeypatch: pytest.MonkeyPatch, n_repeats: int, multiclass: bool
    ) -> None:
        model: Any
        if multiclass:
            model = MulticlassHybridClassifier(
                n_input_features=2, n_qubits=2, n_layers=1, n_classes=3, **EXACT
            )
            # Zero head weights give softmax(log(1), log(2), log(5)) = (1, 2, 5) / 8.
            biases = torch.tensor([0.0, math.log(2), math.log(5)])
            expected_row = torch.tensor([[0.125, 0.25, 0.625]] * 4)
            y = torch.tensor([0, 2, 2, 1])
        else:
            model = HybridBinaryClassifier(n_input_features=2, n_qubits=2, n_layers=1, **EXACT)
            # Zero head weights give sigmoid(log(3)) = 3 / (1 + 3).
            biases = torch.tensor([math.log(3)])
            expected_row = torch.tensor([0.75] * 4)
            y = torch.tensor([0, 1, 1, 0])
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(biases)
        x = torch.zeros(4, 2)
        original = model.quantum_layer.qlayer.qnode
        predict = model.predict_proba
        predict_counts: list[int | None] = []
        score_calls = 0

        def counted_predict(inputs: torch.Tensor) -> torch.Tensor:
            predict_counts.append(model.quantum_layer.shots)
            return predict(inputs)

        def accuracy(labels: torch.Tensor, probabilities: torch.Tensor) -> float:
            nonlocal score_calls
            score_calls += 1
            predicted = probabilities.argmax(-1) if multiclass else probabilities > 0.5
            return float(predicted.eq(labels).float().mean())

        monkeypatch.setattr(model, "predict_proba", counted_predict)
        counts = [40, None, 400, None]
        points = shot_sweep(model, x, counts, n_repeats=n_repeats, y=y, score_fn=accuracy)
        assert predict_counts == [40] * n_repeats + [None] + [400] * n_repeats + [None]
        assert score_calls == 2 * n_repeats + 2
        assert [point.shots for point in points] == counts
        for point in points:
            # Axis 0 is repetition, axis 1 is sample, and multiclass axis 2 is class.
            torch.testing.assert_close(
                point.probabilities, torch.stack([expected_row] * n_repeats), rtol=0, atol=1e-7
            )
            # Each set of labels contains exactly two correct predictions out of four.
            assert point.scores == [0.5] * n_repeats
        if n_repeats > 1:
            # The repeated exact rows are copies, not views of one row.
            exact = points[1].probabilities
            exact[0] = 0.0
            torch.testing.assert_close(exact[1], expected_row, rtol=0, atol=1e-7)
        assert model.quantum_layer.qlayer.qnode is original

    def test_spread_falls_like_one_over_root_shots(self) -> None:
        torch.manual_seed(0)
        model = HybridBinaryClassifier(n_input_features=4, n_qubits=3, n_layers=2, **EXACT)
        x = torch.randn(20, 4)
        exact, few, many = shot_sweep(model, x, [None, 40, 4000], n_repeats=6)
        assert exact.probabilities.shape == (6, 20)
        # Every exact row matches a separate exact call, sample for sample (up
        # to float rounding: the sweep runs its own parameter-shift QNode).
        reference = model.predict_proba(x)
        torch.testing.assert_close(exact.probabilities, reference.expand(6, -1), rtol=0, atol=1e-6)
        spread_few = few.probabilities.std(0).mean()
        spread_many = many.probabilities.std(0).mean()
        # sqrt(4000 / 40) = 10; the estimate of a mean std over 6 repeats is
        # rough, so ask for half of it.
        assert spread_few > 5 * spread_many > 0

    def test_scores_per_repeat_and_validation_up_front(self) -> None:
        torch.manual_seed(0)
        model = HybridBinaryClassifier(n_input_features=4, n_qubits=3, n_layers=1, **EXACT)
        x, y = torch.randn(10, 4), torch.randint(0, 2, (10,))
        (point,) = shot_sweep(
            model,
            x,
            [100],
            n_repeats=3,
            y=y,
            score_fn=lambda y, p: float((p > 0.5).eq(y).float().mean()),
        )
        assert point.scores is not None and len(point.scores) == 3
        with pytest.raises(ValueError, match="positive int"):
            shot_sweep(model, x, [100, 0])
        with pytest.raises(ValueError, match="both y and score_fn"):
            shot_sweep(model, x, [100], y=y)

    def test_no_quantum_layer_names_shot_sweep(self) -> None:
        # Resolved up front for any count (#919), where a finite one used to
        # reach apply_shots first and the TypeError named it instead.
        class _NoLayer(torch.nn.Module):
            def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
                return x[..., 0]

        for counts in ([10], [None]):
            with pytest.raises(TypeError, match="^shot_sweep expects"):
                shot_sweep(_NoLayer(), torch.zeros(1, 2), counts)
        assert shot_sweep(_NoLayer(), torch.zeros(1, 2), []) == []


# ---------------------------------------------------------------------------
# A NumPy integer shot count (#662)
# ---------------------------------------------------------------------------

NUMPY_SHOTS = [np.int64(123), np.int32(123), np.uint16(123)]


class TestNumpyIntegerShots:
    """
    #662: ``shots`` takes a NumPy integer as the ``int`` it equals, as every
    other count of the package does; before, ``validate_shots`` refused it.
    Each run is compared with the same run at the plain ``int``, with the
    same device seed, so the draws must be the same bit for bit.
    """

    @pytest.mark.parametrize("shots", NUMPY_SHOTS, ids=repr)
    @pytest.mark.parametrize("factory, width", LAYERS)
    def test_a_layer_samples_as_with_the_int(self, factory: Any, width: int, shots: Any) -> None:
        layers = []
        for count in (shots, 123):
            torch.manual_seed(0)
            layers.append(factory(n_qubits=3, n_layers=2, shots=count, seed=5, **SHIFT))
        given, plain = layers
        assert given.shots == 123
        assert type(given.shots) is int
        assert repr(given) == repr(plain)
        x = torch.rand(4, width, generator=torch.Generator().manual_seed(1)) + 0.1
        with torch.no_grad():
            out = given(x)
            # Sampled: each ⟨Z⟩ is (2k − 123) / 123, up to float32 rounding.
            k = (out.double() + 1) * 123 / 2
            torch.testing.assert_close(k, k.round(), rtol=0, atol=1e-3)
            torch.testing.assert_close(out, plain(x), rtol=0, atol=0)

    def _model(self) -> Any:
        torch.manual_seed(0)
        return HybridBinaryClassifier(n_input_features=4, n_qubits=3, n_layers=2, seed=7, **EXACT)

    @pytest.mark.parametrize("shots", NUMPY_SHOTS, ids=repr)
    def test_apply_shots_samples_as_with_the_int(self, shots: Any) -> None:
        x = torch.randn(6, 4, generator=torch.Generator().manual_seed(2))
        given, plain = self._model(), self._model()
        with apply_shots(given, shots):
            assert given.quantum_layer.shots == 123
            assert type(given.quantum_layer.shots) is int
            sampled = given.predict_proba(x)
        with apply_shots(plain, 123):
            torch.testing.assert_close(sampled, plain.predict_proba(x), rtol=0, atol=0)

    @pytest.mark.parametrize("shots", NUMPY_SHOTS, ids=repr)
    def test_shot_sweep_samples_and_records_the_int(self, shots: Any) -> None:
        x = torch.randn(6, 4, generator=torch.Generator().manual_seed(3))
        (given,) = shot_sweep(self._model(), x, [shots], n_repeats=2)
        (plain,) = shot_sweep(self._model(), x, [123], n_repeats=2)
        assert given.shots == 123
        assert type(given.shots) is int
        assert not torch.equal(given.probabilities[0], given.probabilities[1])  # sampled
        torch.testing.assert_close(given.probabilities, plain.probabilities, rtol=0, atol=0)

    @pytest.mark.parametrize(
        ("shots", "shown"),
        [
            (np.True_, "np.True_"),
            (np.float64(3.0), "np.float64(3.0)"),
            (np.int64(0), "np.int64(0)"),
        ],
    )
    def test_anything_else_is_still_refused(self, shots: Any, shown: str) -> None:
        message = f"shots must be None or a positive int; got {shown}."
        with pytest.raises(ValueError) as layer_error:
            QuantumEncodingLayer(n_qubits=3, n_layers=1, shots=shots, **SHIFT)
        assert str(layer_error.value) == message
        with pytest.raises(ValueError) as block_error, apply_shots(self._model(), shots):
            pass
        assert str(block_error.value) == message
        with pytest.raises(ValueError) as sweep_error:
            shot_sweep(self._model(), torch.zeros(2, 4), [10, shots])
        assert str(sweep_error.value) == message


# ---------------------------------------------------------------------------
# The most shots apply_shots and shot_sweep take (#919)
# ---------------------------------------------------------------------------


def _most_shots(n_wires: int) -> int:
    # The (shots, n_wires) int64 samples of a sampled run, which NumPy and
    # std::vector hold up to 2^63 − 1 bytes of (validate_shots, #895).
    return (2**63 - 1) // (8 * n_wires)


def _shots_message(shots: int, n_wires: int) -> str:
    return (
        f"shots must be at most (2^63 - 1) // {8 * n_wires} = {_most_shots(n_wires)}, the most "
        f"shots whose (shots, {n_wires}) int64 samples PennyLane's simulators hold; "
        f"got {shots!r}."
    )


class _AncillaLayer(torch.nn.Module):
    """
    A circuit layer whose device has one wire more than its ``n_qubits``, or no wires.

    Without device wires the circuit stays on its ``n_qubits`` wires, as the
    encoding contract has it: default.qubit then samples the circuit's wires,
    so an ancilla would put a third wire into the samples that the device
    cannot report.
    """

    def __init__(self, n_qubits: int, *, device_wires: bool = True) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        device = (
            qml.device("default.qubit", wires=n_qubits + 1)
            if device_wires
            else qml.device("default.qubit")
        )
        target = n_qubits if device_wires else n_qubits - 1

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> Any:
            for i in range(n_qubits):
                qml.RY(inputs[..., i] + weights[i], wires=i)
            qml.CNOT(wires=[0, target])
            return [qml.expval(qml.Z(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (n_qubits,)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.qlayer(x)
        return out


class _AncillaModel(torch.nn.Module):
    """The least shot_sweep takes: a ``predict_proba`` and a ``quantum_layer``."""

    def __init__(self, n_qubits: int) -> None:
        super().__init__()
        self.quantum_layer = _AncillaLayer(n_qubits)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return (1 - self.quantum_layer(x)[..., 0]) / 2


class TestTheMostShots:
    def test_the_bound_is_the_one_of_the_layers(self) -> None:
        # Written out, so that a wrong formula in the helpers fails too.
        assert _most_shots(2) == 576460752303423487 == 2**59 - 1
        assert _most_shots(3) == 384307168202282325

    @pytest.mark.parametrize("n_qubits", [2, 3])
    def test_apply_shots_takes_the_most_shots(self, n_qubits: int) -> None:
        # Entering the block runs nothing: the device samples only in a forward.
        most = _most_shots(n_qubits)
        layer = QuantumEncodingLayer(n_qubits, 1, **EXACT)
        with apply_shots(layer, most):
            assert layer.shots == most
        assert layer.shots is None

    @pytest.mark.parametrize("n_qubits", [2, 3])
    @pytest.mark.parametrize("beyond", [1, 10**30], ids=["most+1", "1e30"])
    def test_apply_shots_refuses_one_more_and_leaves_the_layer(
        self, n_qubits: int, beyond: int
    ) -> None:
        shots = _most_shots(n_qubits) + 1 if beyond == 1 else beyond
        model = HybridBinaryClassifier(n_input_features=4, n_qubits=n_qubits, n_layers=2, **EXACT)
        qlayer = model.quantum_layer.qlayer
        original = qlayer.qnode
        noise_qnode = model.quantum_layer._training_noise_qnode
        message = _shots_message(shots, n_qubits)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"), apply_shots(model, shots):
            pass
        assert qlayer.qnode is original
        assert getattr(qlayer, "_hqnn_shots_original", None) is None
        assert model.quantum_layer._training_noise_qnode is noise_qnode

    @pytest.mark.parametrize("n_qubits", [2, 3])
    def test_shot_sweep_checks_every_count_before_the_first_evaluation(
        self, monkeypatch: pytest.MonkeyPatch, n_qubits: int
    ) -> None:
        # The most shots pass the check, and the next count stops the sweep
        # before predict_proba runs at either of them.
        most = _most_shots(n_qubits)
        model = HybridBinaryClassifier(n_input_features=4, n_qubits=n_qubits, n_layers=2, **EXACT)
        original = model.quantum_layer.qlayer.qnode
        calls: list[int | None] = []
        predict = model.predict_proba

        def counted_predict(inputs: torch.Tensor) -> torch.Tensor:
            calls.append(model.quantum_layer.shots)
            return predict(inputs)

        monkeypatch.setattr(model, "predict_proba", counted_predict)
        message = _shots_message(most + 1, n_qubits)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            shot_sweep(model, torch.zeros(2, 4), [None, 10, most, most + 1])
        assert calls == []
        assert model.quantum_layer.qlayer.qnode is original

    def test_the_bound_counts_the_wires_of_the_device(self) -> None:
        # Two qubits read out on a three-wire device sample (shots, 3).
        layer = _AncillaLayer(2)
        assert len(layer.qlayer.qnode.device.wires) == 3
        most = _most_shots(3)
        with apply_shots(layer, most):
            assert qnode_shots(layer.qlayer.qnode) == most
        message = _shots_message(most + 1, 3)
        with (
            pytest.raises(ValueError, match=f"^{re.escape(message)}$"),
            apply_shots(layer, most + 1),
        ):
            pass
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            shot_sweep(_AncillaModel(2), torch.zeros(1, 2), [most, most + 1])
        # Below the bound the ancilla layer samples as any other.
        with apply_shots(layer, 7), torch.no_grad():
            assert _on_shot_lattice(layer(torch.zeros(1, 2)), 7)

    def test_a_device_without_wires_takes_the_layer_width(self) -> None:
        layer = _AncillaLayer(2, device_wires=False)
        assert layer.qlayer.qnode.device.wires is None
        # The two wires default.qubit samples are the circuit's.
        tape = qml.workflow.construct_tape(layer.qlayer.qnode)(
            torch.zeros(2), layer.qlayer.weights
        )
        assert len(tape.wires) == 2
        most = _most_shots(2)
        with apply_shots(layer, most):
            assert qnode_shots(layer.qlayer.qnode) == most
        message = _shots_message(most + 1, 2)
        with (
            pytest.raises(ValueError, match=f"^{re.escape(message)}$"),
            apply_shots(layer, most + 1),
        ):
            pass


def test_any_pennylane_device_runs_a_layer() -> None:
    # default.mixed is outside the fallback chain: constructed as given.
    torch.manual_seed(0)
    mixed = QuantumEncodingLayer(
        n_qubits=2, n_layers=1, device_name="default.mixed", diff_method="parameter-shift"
    )
    exact = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
    exact.load_state_dict(mixed.state_dict())
    assert mixed.qlayer.qnode.device.name == "default.mixed"
    x = torch.rand(3, 2)
    with torch.no_grad():
        torch.testing.assert_close(mixed(x), exact(x), atol=1e-6, rtol=0)


@pytest.mark.filterwarnings("ignore:Setting shots on device is deprecated")
@pytest.mark.parametrize(
    "layer_cls, module_name, kwargs, in_features",
    [
        (
            QuantumEncodingLayer,
            "hqnn_forge.encoding.angle_embedding",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
        (
            IQPEncodingLayer,
            "hqnn_forge.encoding.iqp_embedding",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
        (
            AmplitudeEncodingLayer,
            "hqnn_forge.encoding.amplitude_embedding",
            {"n_features": 4, "n_qubits": 2, "n_layers": 1},
            4,
        ),
        (
            DataReuploadingLayer,
            "hqnn_forge.encoding.data_reuploading",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
    ],
)
def test_finite_shot_device_rejection_and_sampled_execution(
    monkeypatch: pytest.MonkeyPatch,
    layer_cls: Any,
    module_name: str,
    kwargs: dict[str, Any],
    in_features: int,
) -> None:
    def fake_resolve(
        device_name: str, n_qubits: int, *, seed: int | None = None
    ) -> qml.devices.Device:
        if device_name == "custom.sampling.device":
            return qml.device("default.qubit", wires=n_qubits, shots=10_000)
        return resolve_device(device_name, n_qubits, seed=seed)

    monkeypatch.setattr(f"{module_name}.resolve_device", fake_resolve)

    with pytest.raises(ValueError, match="has finite shots"):
        layer_cls(**kwargs, device_name="custom.sampling.device")

    torch.manual_seed(0)
    exact = layer_cls(**kwargs)
    sampled = layer_cls(
        **kwargs,
        device_name="custom.sampling.device",
        shots=10_000,
        diff_method="parameter-shift",
    )
    sampled.load_state_dict(exact.state_dict())
    x = torch.rand(2, in_features)
    with torch.no_grad():
        # each <Z> estimate has standard deviation <= 1/sqrt(10 000) = 0.01; allow 5 sigma
        torch.testing.assert_close(sampled(x), exact(x), atol=0.05, rtol=0)


class StubSamplingDevice(qml.devices.Device):
    """Stub device refusing analytic execution via no_analytic without device-level shots."""

    def __init__(self, wires: int) -> None:
        super().__init__(wires=wires, shots=None)
        self._inner = qml.device("default.qubit", wires=wires)

    @property
    def name(self) -> str:
        return "custom.sampling.device"

    def preprocess(
        self, execution_config: qml.devices.ExecutionConfig | None = None
    ) -> tuple[qml.transforms.core.CompilePipeline, qml.devices.ExecutionConfig]:
        program, config = self._inner.preprocess(execution_config)
        program.add_transform(qml.devices.preprocess.no_analytic, name=self.name)
        return program, config

    def execute(self, circuits: Any, execution_config: Any = None) -> Any:
        return self._inner.execute(circuits, execution_config)


@pytest.mark.parametrize(
    "layer_cls, module_name, kwargs, in_features",
    [
        (
            QuantumEncodingLayer,
            "hqnn_forge.encoding.angle_embedding",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
        (
            IQPEncodingLayer,
            "hqnn_forge.encoding.iqp_embedding",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
        (
            AmplitudeEncodingLayer,
            "hqnn_forge.encoding.amplitude_embedding",
            {"n_features": 4, "n_qubits": 2, "n_layers": 1},
            4,
        ),
        (
            DataReuploadingLayer,
            "hqnn_forge.encoding.data_reuploading",
            {"n_qubits": 3, "n_layers": 1},
            3,
        ),
    ],
)
def test_sampling_only_device_without_device_shots_rejection_and_sampled_execution(
    monkeypatch: pytest.MonkeyPatch,
    layer_cls: Any,
    module_name: str,
    kwargs: dict[str, Any],
    in_features: int,
) -> None:
    def fake_resolve(
        device_name: str, n_qubits: int, *, seed: int | None = None
    ) -> qml.devices.Device:
        if device_name == "custom.sampling.device":
            return StubSamplingDevice(wires=n_qubits)
        return resolve_device(device_name, n_qubits, seed=seed)

    monkeypatch.setattr(f"{module_name}.resolve_device", fake_resolve)

    with pytest.raises(ValueError, match="does not support analytic execution"):
        layer_cls(**kwargs, device_name="custom.sampling.device")

    torch.manual_seed(0)
    exact = layer_cls(**kwargs)
    sampled = layer_cls(
        **kwargs,
        device_name="custom.sampling.device",
        shots=10_000,
        diff_method="parameter-shift",
    )
    sampled.load_state_dict(exact.state_dict())
    x = torch.rand(2, in_features)
    with torch.no_grad():
        torch.testing.assert_close(sampled(x), exact(x), atol=0.05, rtol=0)
    original = sampled.qlayer.qnode
    with pytest.raises(ValueError, match="does not support analytic execution"):
        with apply_shots(sampled, None):
            pytest.fail("the block must not start")
    assert sampled.qlayer.qnode is original
    monkeypatch.setattr(sampled, "predict_proba", lambda X: sampled(X).detach(), raising=False)
    (point,) = shot_sweep(sampled, x, [10_000], n_repeats=1)
    with torch.no_grad():
        torch.testing.assert_close(point.probabilities[0], exact(x), atol=0.05, rtol=0)
    assert sampled.qlayer.qnode is original
    monkeypatch.setattr(
        sampled, "predict_proba", lambda _: pytest.fail("prediction ran"), raising=False
    )
    with pytest.raises(ValueError, match="does not support analytic execution"):
        shot_sweep(sampled, x, [100, None])


@pytest.mark.requires_lightning
def test_analytic_plugin_device_is_accepted_with_shots_none() -> None:
    """An analytic plugin device (lightning.qubit) passes the probe and runs exactly."""
    torch.manual_seed(0)
    layer = QuantumEncodingLayer(
        n_qubits=2,
        n_layers=1,
        device_name="lightning.qubit",
        diff_method="adjoint",
        shots=None,
    )
    exact = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
    exact.load_state_dict(layer.state_dict())
    assert layer.qlayer.qnode.device.name == "lightning.qubit"
    x = torch.rand(2, 2)
    with torch.no_grad():
        torch.testing.assert_close(layer(x), exact(x), atol=1e-6, rtol=0)


class StubRejectingProbeDevice(qml.devices.Device):
    """Stub device that rejects the probe tape with DeviceError regardless of shots."""

    def __init__(self, wires: int) -> None:
        super().__init__(wires=wires, shots=None)
        self._inner = qml.device("default.qubit", wires=wires)

    @property
    def name(self) -> str:
        return "custom.probe_rejecting.device"

    def preprocess(
        self, execution_config: qml.devices.ExecutionConfig | None = None
    ) -> tuple[qml.transforms.core.CompilePipeline, qml.devices.ExecutionConfig]:
        @qml.transform
        def fail_probe(
            tape: qml.tape.QuantumScript,
        ) -> tuple[Sequence[qml.tape.QuantumScript], Callable[[Any], Any]]:
            if len(tape.operations) == 0:
                raise DeviceError("Circuits with 0 operations are not supported on this device.")
            return [tape], lambda res: res[0]

        program, config = self._inner.preprocess(execution_config)
        program.add_transform(fail_probe)
        return program, config

    def execute(self, circuits: Any, execution_config: Any = None) -> Any:
        return self._inner.execute(circuits, execution_config)


def test_device_rejecting_probe_for_other_reason_still_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device rejecting the probe for a reason unrelated to analytic shots still constructs."""

    def fake_resolve(
        device_name: str, n_qubits: int, *, seed: int | None = None
    ) -> qml.devices.Device:
        if device_name == "custom.probe_rejecting.device":
            return StubRejectingProbeDevice(wires=n_qubits)
        return resolve_device(device_name, n_qubits, seed=seed)

    monkeypatch.setattr("hqnn_forge.encoding.angle_embedding.resolve_device", fake_resolve)

    torch.manual_seed(0)
    layer = QuantumEncodingLayer(
        n_qubits=2,
        n_layers=1,
        device_name="custom.probe_rejecting.device",
        diff_method="parameter-shift",
        shots=None,
    )
    exact = QuantumEncodingLayer(n_qubits=2, n_layers=1, **EXACT)
    exact.load_state_dict(layer.state_dict())
    x = torch.rand(2, 2)
    with torch.no_grad():
        torch.testing.assert_close(layer(x), exact(x), atol=1e-6, rtol=0)


class StubCheckingDevice(qml.devices.Device):
    """Stub device whose preprocessing runs *check* on every tape, which may raise."""

    def __init__(
        self, wires: Sequence[Any], check: Callable[[qml.tape.QuantumScript], None]
    ) -> None:
        super().__init__(wires=wires, shots=None)
        self._inner = qml.device("default.qubit", wires=wires)
        self._check = check

    @property
    def name(self) -> str:
        return "custom.checking.device"

    def preprocess(
        self, execution_config: qml.devices.ExecutionConfig | None = None
    ) -> tuple[qml.transforms.core.CompilePipeline, qml.devices.ExecutionConfig]:
        check = self._check

        @qml.transform
        def run_check(
            tape: qml.tape.QuantumScript,
        ) -> tuple[Sequence[qml.tape.QuantumScript], Callable[[Any], Any]]:
            check(tape)
            return [tape], lambda res: res[0]

        program, config = self._inner.preprocess(execution_config)
        program.add_transform(run_check)
        return program, config

    def execute(self, circuits: Any, execution_config: Any = None) -> Any:
        return self._inner.execute(circuits, execution_config)


def _reject_analytic(tape: qml.tape.QuantumScript) -> None:
    if not tape.shots:
        raise ValueError("analytic mode not supported")


def _reject_always(tape: qml.tape.QuantumScript) -> None:
    raise ValueError("unsupported circuit")


@pytest.mark.parametrize("wires", [[0, 1], ["a", "b"], [3, 5]])
def test_sampling_only_device_is_rejected_whatever_the_exception_and_wire_labels(
    wires: list[Any],
) -> None:
    """Only the analytic probe failing marks the device sampling-only, on its own first wire."""
    device = StubCheckingDevice(wires, _reject_analytic)
    with pytest.raises(ValueError, match="does not support analytic execution"):
        validate_device_shots(device, None)
    validate_device_shots(device, 100)


def test_device_rejecting_both_probes_is_not_diagnosed_as_sampling() -> None:
    """When the finite-shot probe fails too, the failure says nothing about shots."""
    validate_device_shots(StubCheckingDevice([0, 1], _reject_always), None)
