"""
tests/test_fully_quantum_classifier.py
======================================
``FullyQuantumClassifier`` (#917): the circuit alone, with the readout
``logit = −2 atanh((1 − 2ε) ⟨Z_0⟩)`` and no trainable classical parameter.

Every number is checked against a value obtained another way: ⟨Z_0⟩, the
logit and its gradient worked out by hand on wire 0, P(qubit 0 reads 1) from
an independent NumPy state vector, the finite-shot edges where every shot
agrees, the closed-form gradient bound the edge margin ``ε`` sets, the
readout-error map, and the parameter count of the circuit's own weights.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hqnn_forge.models import (
    BinaryClassifierBase,
    FullyQuantumClassifier,
    HybridBinaryClassifier,
)
from hqnn_forge.noise import apply_readout_error
from hqnn_forge.utils import load_checkpoint, save_checkpoint
from hqnn_forge.utils.modes import eval_mode

CPU: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "backprop"}
EPS = 1e-6
C = 1.0 - 2.0 * EPS


def _model(**kwargs: Any) -> FullyQuantumClassifier:
    # init_strategy="normal": the restricted init warns that it restricts nothing
    # at n_qubits * n_layers <= 3, and most tests set the weights by hand anyway.
    options: dict[str, Any] = {
        "n_input_features": 2,
        "n_qubits": 2,
        "n_layers": 1,
        "init_strategy": "normal",
        **CPU,
    }
    return FullyQuantumClassifier(**{**options, **kwargs})


def _set_weights(model: FullyQuantumClassifier, weights: Any) -> None:
    with torch.no_grad():
        model.quantum_layer.qlayer.weights.copy_(torch.as_tensor(weights))


class TestReadoutMap:
    def test_epsilon_is_the_documented_value(self) -> None:
        assert FullyQuantumClassifier.epsilon == EPS

    @pytest.mark.parametrize(
        ("x0", "theta"),
        [(0.3, 0.7), (math.pi / 2, 0.4), (2.0, -1.1), (-2.5, 2.9), (1.0, math.pi), (0.0, 0.0)],
    )
    def test_logit_and_its_gradient_by_hand(self, x0: float, theta: float) -> None:
        """
        Wire 0 of a two-qubit ``hardware_efficient`` circuit at one layer, by hand.

        The encoders refuse ``n_qubits = 1`` (a CNOT ring needs two wires), so the
        one-qubit case is wire 0 here: ``RX(x_0) ⊗ RX(x_1)``, ``CZ(0, 1)``, then
        ``RY(θ_0) ⊗ RY(θ_1)``.  Backwards from the measurement, ``RY(θ_0)`` maps
        ``Z_0`` to ``cos θ_0 Z_0 − sin θ_0 X_0`` and ``CZ`` maps that to
        ``cos θ_0 Z_0 − sin θ_0 X_0 Z_1``; on ``RX(x_0)|0⟩`` (Bloch vector
        ``(0, −sin x_0, cos x_0)``) ``⟨X_0⟩ = 0``, so ``⟨Z_0⟩ = cos x_0 cos θ_0``,
        the one-qubit ``RY(θ_0) RX(x_0)|0⟩`` value, whatever ``x_1`` and ``θ_1``.
        Then ``logit = −2 atanh(c z)`` with ``c = 1 − 2ε`` and
        ``∂logit/∂θ_0 = −2c (∂z/∂θ_0) / (1 − c² z²)``, ``∂z/∂θ_0 = −cos x_0 sin θ_0``.
        """
        model = _model(entangler="hardware_efficient")
        _set_weights(model, [[theta, 0.8]])
        x = torch.tensor([[x0, 1.3]])
        z = math.cos(x0) * math.cos(theta)
        logit = -2.0 * math.atanh(C * z)
        dz = -math.cos(x0) * math.sin(theta)
        dlogit = -2.0 * C * dz / (1.0 - (C * z) ** 2)

        out = model(x)
        assert out.shape == (1, 1)
        assert model.quantum_layer(x).item() == pytest.approx(z, abs=1e-6)
        assert out.item() == pytest.approx(logit, abs=2e-5)
        assert model.predict_proba(x).item() == pytest.approx((1 - C * z) / 2, abs=1e-6)
        out.sum().backward()
        grad = model.quantum_layer.qlayer.weights.grad
        assert grad is not None
        assert grad[0, 0].item() == pytest.approx(dlogit, abs=2e-5)
        assert grad[0, 1].item() == pytest.approx(0.0, abs=1e-6)  # θ_1 is outside the light cone

    def test_the_other_wire_does_not_reach_the_logit_at_one_layer(self) -> None:
        """The same circuit: ``x_1`` and ``θ_1`` drop out of ``cos x_0 cos θ_0``."""
        model = _model(entangler="hardware_efficient")
        _set_weights(model, [[0.6, -0.4]])
        reference = model(torch.tensor([[0.9, 0.0]]))
        _set_weights(model, [[0.6, 2.2]])
        moved = model(torch.tensor([[0.9, -2.7]]))
        torch.testing.assert_close(moved, reference, rtol=0, atol=1e-6)

    def test_class_one_is_qubit_zero_reading_one(self) -> None:
        """``|1⟩`` on wire 0 (``Z = −1``) is class 1, ``|0⟩`` class 0: the sign of the map."""
        model = _model(entangler="hardware_efficient")
        _set_weights(model, [[0.0, 0.0]])
        x = torch.tensor([[math.pi, 0.0], [0.0, 0.0], [math.pi / 2, 0.0]])
        assert model.predict(x).tolist() == [1, 0, 1]  # p = 1 − ε, ε, ½ (½ ≥ 0.5)
        torch.testing.assert_close(
            model.predict_proba(x),
            torch.tensor([1 - EPS, EPS, 0.5]),
            rtol=0,
            atol=1e-6,
        )

    def test_the_weight_gradient_is_bounded_by_one_over_two_root_epsilon(self) -> None:
        """
        ``|∂L/∂θ| ≤ √(1 − 2ε) / (2√ε)`` per sample, and the bound is reached.

        On wire 0 with ``x_0 = 0``, ``p_1 = sin²(θ/2)`` and the BCE of label 1 is
        ``L = −ln(ε + (1 − 2ε) sin²(θ/2))``.  Its slope is largest near
        ``(1 − 2ε) sin²(θ/2) = ε``, i.e. ``θ ≈ 2√ε``, where it is
        ``≈ 1/(2√ε) = 500`` for ``ε = 1e-6``; without ``ε`` it would be
        ``cot(θ/2)``, unbounded as ``θ → 0``.  Float32 resolves ``1 − ⟨Z_0⟩``
        near ``θ = 2√ε`` (``4e-6``) to about 1.5 %, hence the tolerance.
        """
        model = _model(entangler="hardware_efficient")
        x = torch.zeros(1, 2)
        target = torch.ones(1, 1)
        grads = []
        for theta in np.linspace(0.5, 2.0, 31) * 2 * math.sqrt(EPS):
            _set_weights(model, [[float(theta), 0.0]])
            model.zero_grad()
            F.binary_cross_entropy_with_logits(model(x), target).backward()
            grad = model.quantum_layer.qlayer.weights.grad
            assert grad is not None
            grads.append(abs(grad[0, 0].item()))
        bound = math.sqrt(1 - 2 * EPS) / (2 * math.sqrt(EPS))
        assert max(grads) == pytest.approx(bound, rel=0.05)


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(angle: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def _p1_two_qubit_ring(x: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """
    ``(P(qubit 0 reads 1), P(qubit 1 reads 1))`` of the two-qubit ring circuit, in NumPy.

    ``RX(x_0) ⊗ RX(x_1)`` on ``|00⟩``, then per layer ``CNOT(0 → 1)``,
    ``CNOT(1 → 0)`` and ``Rot(φ, θ, ω) = RZ(ω) RY(θ) RZ(φ)`` on each wire.
    Wire 0 is the most significant bit of the basis index (PennyLane's
    ordering), so qubit 0 reads 1 in ``|10⟩`` and ``|11⟩``.
    """
    cnot01 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    cnot10 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    state = np.kron(_rx(x[0]) @ [1, 0], _rx(x[1]) @ [1, 0])
    for layer in weights:
        state = cnot10 @ (cnot01 @ state)
        rots = [_rz(w[2]) @ _ry(w[1]) @ _rz(w[0]) for w in layer]
        state = np.kron(rots[0], rots[1]) @ state
    probs = np.abs(state) ** 2
    assert probs.sum() == pytest.approx(1.0)
    return float(probs[2] + probs[3]), float(probs[1] + probs[3])


class TestPredictProba:
    def test_is_the_probability_that_qubit_zero_reads_one(self) -> None:
        """``predict_proba = ε + (1 − 2ε) P(qubit 0 reads 1)``, P from a NumPy state vector."""
        model = _model(n_layers=2)
        generator = torch.Generator().manual_seed(3)
        _set_weights(model, (torch.rand(2, 2, 3, generator=generator) * 2 - 1) * math.pi)
        weights = model.quantum_layer.qlayer.weights.detach().double().numpy()
        x = torch.tensor([[0.4, -1.9], [2.6, 0.3], [-1.2, 1.1], [0.05, 2.9]])
        reference = [_p1_two_qubit_ring(row, weights) for row in x.double().numpy()]
        p_qubit0 = torch.tensor([p0 for p0, _ in reference], dtype=torch.float64)
        p_qubit1 = torch.tensor([p1 for _, p1 in reference], dtype=torch.float64)
        # The case tells the wires apart, so reading the wrong one would fail.
        assert torch.all((p_qubit0 - p_qubit1).abs() > 0.05)

        with eval_mode(model), torch.no_grad():
            z = model.quantum_layer(x).squeeze(-1).double()  # the circuit's own ⟨Z_0⟩
        torch.testing.assert_close(z, 1 - 2 * p_qubit0, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            model.predict_proba(x).double(), EPS + (1 - 2 * EPS) * p_qubit0, rtol=0, atol=1e-6
        )
        torch.testing.assert_close(
            model.predict_proba(x).double(), (1 - C * z) / 2, rtol=0, atol=1e-7
        )

    def test_bce_is_the_negative_log_likelihood_of_the_measured_bit(self) -> None:
        """BCE on the logit is ``−ln p'`` for label 1 and ``−ln(1 − p')`` for label 0."""
        model = _model(n_layers=2, init_seed=5)
        x = torch.tensor([[0.7, -0.2], [-2.1, 1.4]])
        y = torch.tensor([[1.0], [0.0]])
        with torch.no_grad():
            z = model.quantum_layer(x).double()
            loss = F.binary_cross_entropy_with_logits(model(x), y, reduction="none").double()
        p = (1 - C * z) / 2
        torch.testing.assert_close(loss, torch.cat([-p[:1].log(), -(1 - p[1:]).log()]))


class TestFiniteShotEdges:
    def test_every_shot_agreeing_gives_a_finite_logit_loss_and_gradient(self) -> None:
        """
        ``p̂_1 ∈ {0, 1}``: wire 0 in ``|0⟩`` or ``|1⟩`` exactly, so all 64 shots agree.

        ``x_0 = 0`` leaves wire 0 in ``|0⟩`` (``ẑ = 1``, ``p̂_1 = 0``) and
        ``x_0 = π`` puts it in ``|1⟩`` (``ẑ = −1``, ``p̂_1 = 1``), with zero
        weights.  The logits are ``∓ln((1 − ε)/ε) = ∓13.8155``, and labelling both
        wrong costs ``−ln ε`` each, the largest loss a sample can have.
        """
        model = _model(
            entangler="hardware_efficient",
            diff_method="parameter-shift",
            shots=64,
            seed=0,
        )
        _set_weights(model, [[0.0, 0.0]])
        x = torch.tensor([[0.0, 0.5], [math.pi, 0.5]])
        assert model.quantum_layer(x).squeeze(-1).tolist() == [1.0, -1.0]

        logits = model(x)
        edge = math.log((1 - EPS) / EPS)
        assert logits.squeeze(-1).tolist() == pytest.approx([-edge, edge], rel=1e-6)

        wrong = F.binary_cross_entropy_with_logits(logits, torch.tensor([[1.0], [0.0]]))
        assert wrong.item() == pytest.approx(-math.log(EPS), rel=1e-6)
        wrong.backward()
        grad = model.quantum_layer.qlayer.weights.grad
        assert grad is not None and bool(torch.isfinite(grad).all())

        # −ln(1 − ε) ≈ ε; float32 BCE resolves 1 + ε to about 2 %.
        right = F.binary_cross_entropy_with_logits(model(x), torch.tensor([[0.0], [1.0]]))
        assert right.item() == pytest.approx(-math.log1p(-EPS), rel=0.05)


class TestTrainingNoise:
    def test_readout_error_trains_on_the_probability_of_the_flipped_bit(self) -> None:
        """
        In train mode ``readout_error=(p01, p10)`` maps ``p_1`` to ``p01 + (1 − p01 − p10) p_1``.

        From ``readout_error_map``, ``z → (1 − p01 − p10) z + (p10 − p01)``; with
        ``p_1 = (1 − z)/2`` that is the probability above, and there is no head
        to absorb the shift.  Eval mode runs the clean circuit, and evaluating
        inside ``apply_readout_error`` with the same pair, as the docstring
        advises (#488), scores the probabilities the circuit was trained on.
        """
        p01, p10 = 0.02, 0.2
        model = _model(n_layers=2, init_seed=1, readout_error=(p01, p10))
        x = torch.tensor([[0.3, -0.8], [2.2, 1.7], [-1.4, 0.1]])
        clean = model.predict_proba(x).double()  # eval mode: no readout error
        p1 = (clean - EPS) / (1 - 2 * EPS)
        model.train()
        with torch.no_grad():
            trained = torch.sigmoid(model(x)).squeeze(-1).double()
        flipped = p01 + (1 - p01 - p10) * p1
        torch.testing.assert_close(trained, EPS + (1 - 2 * EPS) * flipped, rtol=0, atol=1e-6)
        with apply_readout_error(model, p01, p10):
            evaluated = model.predict_proba(x).double()
        torch.testing.assert_close(evaluated, trained, rtol=0, atol=1e-7)


class TestParameters:
    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({"n_qubits": 3, "n_layers": 2}, 2 * 3 * 3),  # Rot: 3 angles per qubit per layer
            ({"n_qubits": 3, "n_layers": 2, "entangler": "hardware_efficient"}, 2 * 3),
            ({"n_qubits": 3, "n_layers": 2, "encoding_type": "iqp"}, 2 * 3 * 3),
            # Re-uploading with input scaling: + one scale per qubit per upload.
            (
                {"n_qubits": 3, "n_layers": 2, "encoding_type": "reuploading"},
                2 * 3 * 3,
            ),
            (
                {
                    "n_qubits": 3,
                    "n_layers": 2,
                    "encoding_type": "reuploading",
                    "trainable_input_scaling": True,
                },
                2 * 3 * 3 + 2 * 3,
            ),
            # The analog pulse: (Ω, Δ, φ) per segment.
            ({"n_qubits": 3, "n_layers": 2, "encoding_type": "analog"}, 2 * 3),
        ],
    )
    def test_only_the_circuit_weights_are_parameters(
        self, options: dict[str, Any], expected: int
    ) -> None:
        options = {"n_input_features": options["n_qubits"], **options}
        model = FullyQuantumClassifier(**{**CPU, **options})
        assert model.count_parameters() == expected
        assert model.count_parameters(trainable_only=False) == expected
        assert all(
            name.startswith("quantum_layer.qlayer.") for name, _ in model.named_parameters()
        )
        # The hybrid with the same circuit and no encoder has a Linear(1 → 1) head on top.
        hybrid = HybridBinaryClassifier(
            **{**CPU, **options}, use_classical_encoder=False, readout="first"
        )
        assert hybrid.count_parameters() == expected + 2

    def test_amplitude_encoding_takes_up_to_two_to_the_n_features(self) -> None:
        model = FullyQuantumClassifier(
            n_input_features=3, n_qubits=2, n_layers=2, encoding_type="amplitude", **CPU
        )
        assert model.count_parameters() == 2 * 2 * 3
        assert model(torch.tensor([[0.2, -0.5, 1.0]])).shape == (1, 1)


class TestValidation:
    def test_is_a_binary_classifier(self) -> None:
        """``predict_proba`` is the base's sigmoid of ``forward``, not a copy."""
        assert issubclass(FullyQuantumClassifier, BinaryClassifierBase)
        for name in ("predict_proba", "predict", "count_parameters", "get_config"):
            assert name not in vars(FullyQuantumClassifier), name
        assert not hasattr(_model(), "head")

    def test_input_width_must_be_the_circuit_width(self) -> None:
        with pytest.raises(ValueError, match=r"n_input_features \(3\) must equal n_qubits \(2\)"):
            _model(n_input_features=3)

    def test_amplitude_width_is_bounded_by_two_to_the_n(self) -> None:
        with pytest.raises(ValueError, match=r"1 to 2\*\*n_qubits = 4 features"):
            _model(n_input_features=5, encoding_type="amplitude")

    def test_the_layer_options_are_validated_as_in_the_hybrid(self) -> None:
        with pytest.raises(ValueError, match='rotation="Z" would make the layer ignore'):
            _model(embedding_rotation="Z")
        with pytest.raises(ValueError, match="init_std applies to init_strategy='normal' only"):
            _model(init_strategy="restricted", init_std=0.3)

    def test_inputs_reach_the_circuit_unscaled(self) -> None:
        """``forward`` is the readout of ``quantum_layer(x)`` on ``x`` itself, not ``π·x``."""
        model = _model(n_layers=2, init_seed=0)
        x = torch.tensor([[0.4, -2.0]])
        with torch.no_grad():
            z = model.quantum_layer(x).double()
            torch.testing.assert_close(
                model(x).double(), -2 * torch.atanh(C * z), atol=1e-6, rtol=0
            )


class TestBookkeeping:
    def test_config_rebuilds_the_same_architecture(self) -> None:
        model = _model(
            n_qubits=3, n_input_features=3, n_layers=2, entangler="brickwork", init_seed=7
        )
        config = model.get_config()
        assert config["entangler"] == "brickwork" and config["init_seed"] == 7
        twin = FullyQuantumClassifier(**config)
        torch.testing.assert_close(
            twin.quantum_layer.qlayer.weights, model.quantum_layer.qlayer.weights
        )

    def test_checkpoint_round_trip(self, tmp_path: Path) -> None:
        model = _model(
            n_layers=2, init_seed=2, encoding_type="reuploading", trainable_input_scaling=True
        )
        with torch.no_grad():
            model.quantum_layer.qlayer.input_scaling.mul_(1.7)  # differ from the init
        path = tmp_path / "fq.pt"
        save_checkpoint(model, path)
        loaded = load_checkpoint(path)
        assert isinstance(loaded, FullyQuantumClassifier)
        assert loaded.get_config() == model.get_config()
        x = torch.tensor([[0.3, -1.2], [2.0, 0.7]])
        torch.testing.assert_close(loaded.predict_proba(x), model.predict_proba(x), rtol=0, atol=0)
