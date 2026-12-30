"""
tests/test_kernels.py
=====================
Unit tests for hqnn_forge.kernels.

Two of the encoders have closed-form kernels, which serve as oracles:

* Angle embedding (RX, product state): ``k(x, y) = Π_i cos²((x_i − y_i) / 2)``.
* Amplitude embedding: ``k(x, y) = (x·y)² / (‖x‖² ‖y‖²)``.

The IQP and re-uploading kernels are checked two ways: against the overlap
circuit ``|⟨0| U†(x) U(y) |0⟩|²`` built from the layer's own tape, and against
states from circuits written out in this file from the documented topology,
which do not go through the replayed tape at all.  ``TestMatchesForward``
also checks that the replayed states reproduce ``layer(x)``: ⟨Z_i⟩ computed
from ``encoded_states`` must equal what the layer's own forward returns.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import torch

from hqnn_forge import kernels
from hqnn_forge.diagnostics import fisher_discriminant_ratio
from hqnn_forge.encoding import (
    AmplitudeEncodingLayer,
    AnalogRydbergLayer,
    DataReuploadingLayer,
    QuantumEncodingLayer,
    analog_rydberg,
)
from hqnn_forge.encoding.iqp_embedding import IQPEncodingLayer
from hqnn_forge.kernels import (
    _binary_labels,
    encoded_states,
    kernel_from_states,
    kernel_target_alignment,
    quantum_kernel_matrix,
    train_kernel_alignment,
)
from hqnn_forge.noise import CHANNELS, Position

N_QUBITS = 3
M = 7  # samples


def _angles(n: int, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.rand(n, N_QUBITS, dtype=torch.float64) * 2 * math.pi - math.pi


def _angle_layer(n_layers: int = 2) -> QuantumEncodingLayer:
    torch.manual_seed(0)
    return QuantumEncodingLayer(
        n_qubits=N_QUBITS, n_layers=n_layers, device_name="default.qubit", diff_method="backprop"
    )


ALL_LAYERS = [
    pytest.param(lambda: _angle_layer(), id="angle"),
    pytest.param(
        lambda: IQPEncodingLayer(
            n_qubits=N_QUBITS, n_layers=1, device_name="default.qubit", diff_method="backprop"
        ),
        id="iqp",
    ),
    pytest.param(
        lambda: AmplitudeEncodingLayer(
            n_qubits=N_QUBITS, n_layers=1, device_name="default.qubit", diff_method="backprop"
        ),
        id="amplitude",
    ),
    pytest.param(
        lambda: DataReuploadingLayer(
            n_qubits=N_QUBITS, n_layers=2, device_name="default.qubit", diff_method="backprop"
        ),
        id="reuploading",
    ),
    pytest.param(lambda: AnalogRydbergLayer(n_qubits=N_QUBITS, n_segments=2), id="analog-rydberg"),
]


def _inputs_for(layer: torch.nn.Module) -> torch.Tensor:
    if isinstance(layer, AmplitudeEncodingLayer):
        torch.manual_seed(0)
        return torch.randn(M, layer.n_features, dtype=torch.float64)
    return _angles(M)


# ---------------------------------------------------------------------------
# Kernel matrix properties (the issue's acceptance criteria)
# ---------------------------------------------------------------------------


class TestKernelMatrixProperties:
    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_shape_symmetry_psd_and_unit_diagonal(self, build) -> None:
        layer = build()
        X = _inputs_for(layer)
        K = quantum_kernel_matrix(X, layer)
        assert K.shape == (M, M)
        assert K.dtype == torch.float64
        torch.testing.assert_close(K, K.T, rtol=0, atol=0)
        torch.testing.assert_close(
            K.diagonal(), torch.ones(M, dtype=torch.float64), atol=1e-10, rtol=0
        )
        eigenvalues = torch.linalg.eigvalsh(K)
        assert eigenvalues.min().item() >= -1e-10
        # No clamping in the implementation, so these bound the actual values.
        assert K.min().item() >= 0.0
        assert K.max().item() <= 1.0 + 1e-12

    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_rectangular_matrix_matches_square_blocks(self, build) -> None:
        """K(X, Y) is the off-diagonal block of K([X; Y])."""
        layer = build()
        XY = _inputs_for(layer)
        X, Y = XY[:4], XY[4:]
        full = quantum_kernel_matrix(XY, layer)
        rect = quantum_kernel_matrix(X, layer, Y=Y)
        assert rect.shape == (4, M - 4)
        torch.testing.assert_close(rect, full[:4, 4:], atol=1e-12, rtol=0)

    def test_identical_rows_give_kernel_one(self) -> None:
        layer = _angle_layer()
        X = _angles(3)
        X[2] = X[0]
        K = quantum_kernel_matrix(X, layer)
        assert K[0, 2].item() == pytest.approx(1.0, abs=1e-12)

    def test_states_are_normalised(self) -> None:
        for param in ALL_LAYERS:
            build = param.values[0]
            assert callable(build)
            layer = build()
            states = encoded_states(_inputs_for(layer), layer)
            assert states.shape == (M, 2**N_QUBITS)
            norms = torch.linalg.vector_norm(states, dim=1)
            torch.testing.assert_close(
                norms, torch.ones(M, dtype=torch.float64), atol=1e-12, rtol=0
            )


# ---------------------------------------------------------------------------
# The replayed circuit is the layer's circuit
# ---------------------------------------------------------------------------


def _z_expectations(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """⟨Z_i⟩ per row of a state batch; wire 0 is the most significant bit."""
    probs = states.abs().pow(2)
    index = torch.arange(2**n_qubits)
    signs = torch.stack(
        [
            1.0 - 2.0 * ((index >> (n_qubits - 1 - i)) & 1).to(torch.float64)
            for i in range(n_qubits)
        ]
    )
    return probs @ signs.T


def _reuploading_with_random_scaling(**kwargs) -> DataReuploadingLayer:
    torch.manual_seed(1)
    layer = DataReuploadingLayer(
        n_qubits=N_QUBITS, n_layers=2, trainable_input_scaling=True, **kwargs
    )
    with torch.no_grad():
        layer.qlayer.input_scaling.uniform_(0.5, 2.0)
    return layer


LIGHTNING: dict[str, Any] = {"device_name": "lightning.qubit", "diff_method": "adjoint"}

FORWARD_LAYERS = [
    *ALL_LAYERS,
    pytest.param(
        lambda: _reuploading_with_random_scaling(
            device_name="default.qubit", diff_method="backprop"
        ),
        id="reuploading-scaled",
    ),
    # lightning.qubit with adjoint (the default until #349, and what "auto"
    # picks above 12 qubits), whose QNodes are wrapped in a batch-expanding
    # transform the replay must see through.
    pytest.param(
        lambda: QuantumEncodingLayer(n_qubits=N_QUBITS, **LIGHTNING), id="angle-lightning"
    ),
    pytest.param(lambda: IQPEncodingLayer(n_qubits=N_QUBITS, **LIGHTNING), id="iqp-lightning"),
    pytest.param(
        lambda: AmplitudeEncodingLayer(n_qubits=N_QUBITS, n_features=5, **LIGHTNING),
        id="amplitude-lightning",
    ),
    pytest.param(
        lambda: _reuploading_with_random_scaling(**LIGHTNING), id="reuploading-lightning"
    ),
    # The library default, "auto": default.qubit with backprop at this size.
    pytest.param(lambda: QuantumEncodingLayer(n_qubits=N_QUBITS), id="angle-auto"),
]


class TestMatchesForward:
    @pytest.mark.parametrize("build", FORWARD_LAYERS)
    def test_states_reproduce_forward(self, build) -> None:
        layer = build()
        with torch.no_grad():
            layer.qlayer.weights.uniform_(0, 2 * math.pi)
        X = _inputs_for(layer)
        with torch.no_grad():
            expected = layer(X.to(torch.float32)).to(torch.float64)
        actual = _z_expectations(encoded_states(X, layer), N_QUBITS)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# Closed-form oracles
# ---------------------------------------------------------------------------


class TestClosedForms:
    def test_angle_kernel_is_product_of_cosines(self) -> None:
        """RX(x_i)|0⟩ is a product state, so the fidelity factorises per qubit."""
        X = _angles(M)
        K = quantum_kernel_matrix(X, _angle_layer())
        diff = X[:, None, :] - X[None, :, :]
        expected = torch.cos(diff / 2).pow(2).prod(dim=-1)
        torch.testing.assert_close(K, expected, atol=1e-12, rtol=0)

    @pytest.mark.parametrize("n_layers", [1, 3])
    def test_angle_kernel_is_independent_of_the_ansatz(self, n_layers: int) -> None:
        """The variational unitary cancels in |⟨Φ(x)|V†V|Φ(y)⟩|²."""
        X = _angles(M)
        layer = _angle_layer(n_layers)
        with torch.no_grad():
            layer.qlayer.weights.uniform_(0, 2 * math.pi)
        K = quantum_kernel_matrix(X, layer)
        expected = torch.cos((X[:, None, :] - X[None, :, :]) / 2).pow(2).prod(dim=-1)
        torch.testing.assert_close(K, expected, atol=1e-12, rtol=0)

    def test_amplitude_kernel_is_squared_cosine_similarity(self) -> None:
        layer = AmplitudeEncodingLayer(
            n_qubits=N_QUBITS, n_layers=1, n_features=5, device_name="default.qubit"
        )
        torch.manual_seed(0)
        X = torch.randn(M, 5, dtype=torch.float64)
        K = quantum_kernel_matrix(X, layer)
        unit = X / torch.linalg.vector_norm(X, dim=1, keepdim=True)
        expected = (unit @ unit.T).pow(2)
        torch.testing.assert_close(K, expected, atol=1e-12, rtol=0)

    def test_amplitude_kernel_uses_the_layers_padding(self) -> None:
        """n_features < 2**n_qubits goes through prepare_inputs, not a raw QNode call."""
        layer = AmplitudeEncodingLayer(
            n_qubits=N_QUBITS, n_layers=1, n_features=2, device_name="default.qubit"
        )
        X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
        K = quantum_kernel_matrix(X, layer)
        expected = torch.tensor(
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, 0.5, 1.0]], dtype=torch.float64
        )
        torch.testing.assert_close(K, expected, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Overlap-circuit reference for the entangling encoders
# ---------------------------------------------------------------------------


def _overlap_kernel(layer: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    """|⟨0|U†(x_i)U(x_j)|0⟩|² from the layer's own tape, via qml.adjoint."""
    qlayer = layer.qlayer
    assert isinstance(qlayer, qml.qnn.TorchLayer)
    weights = {k: p.detach().to(torch.float64) for k, p in qlayer.qnode_weights.items()}
    build = qml.workflow.construct_tape(qlayer.qnode, level=0)
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def overlap(x: torch.Tensor, y: torch.Tensor) -> qml.measurements.ProbabilityMP:
        for op in build(y, **weights).operations:
            qml.apply(op)
        for op in reversed(build(x, **weights).operations):
            qml.adjoint(op)
        return qml.probs(wires=range(N_QUBITS))

    K = torch.empty(M, M, dtype=torch.float64)
    for i in range(M):
        for j in range(M):
            K[i, j] = torch.as_tensor(overlap(X[i], X[j]))[0]
    return K


def _written_out_kernel(states: list[torch.Tensor]) -> torch.Tensor:
    S = torch.stack([torch.as_tensor(s).to(torch.complex128) for s in states])
    return (S @ S.conj().T).abs().pow(2)


def _iqp_reference(X: torch.Tensor) -> torch.Tensor:
    """qml.IQPEmbedding's own decomposition; the ansatz after it cancels."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def state(x: torch.Tensor) -> qml.measurements.StateMP:
        qml.IQPEmbedding(x, wires=range(N_QUBITS))
        return qml.state()

    return _written_out_kernel([state(x) for x in X])


def _reuploading_reference(X: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """RX(x) upload, CNOT ring, Rot on every qubit, repeated per layer."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def state(x: torch.Tensor) -> qml.measurements.StateMP:
        for layer in range(weights.shape[0]):
            for q in range(N_QUBITS):
                qml.RX(x[q], wires=q)
            for q in range(N_QUBITS):
                qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
            for q in range(N_QUBITS):
                qml.Rot(*weights[layer, q], wires=q)
        return qml.state()

    return _written_out_kernel([state(x) for x in X])


def _layers(*ids: str) -> list:
    selected = [p for p in ALL_LAYERS if p.id in ids]
    assert [p.id for p in selected] == list(ids)
    return selected


class TestOverlapCircuitReference:
    @pytest.mark.parametrize("build", _layers("iqp", "reuploading"))
    def test_matches_overlap_circuit(self, build) -> None:
        layer = build()
        X = _angles(M)
        K = quantum_kernel_matrix(X, layer)
        torch.testing.assert_close(K, _overlap_kernel(layer, X), atol=1e-10, rtol=0)

    def test_iqp_matches_a_written_out_circuit(self) -> None:
        layer = IQPEncodingLayer(
            n_qubits=N_QUBITS, n_layers=1, device_name="default.qubit", diff_method="backprop"
        )
        X = _angles(M)
        K = quantum_kernel_matrix(X, layer)
        torch.testing.assert_close(K, _iqp_reference(X), atol=1e-10, rtol=0)

    def test_reuploading_matches_a_written_out_circuit(self) -> None:
        layer = DataReuploadingLayer(
            n_qubits=N_QUBITS, n_layers=3, device_name="default.qubit", diff_method="backprop"
        )
        torch.manual_seed(2)
        with torch.no_grad():
            layer.qlayer.weights.uniform_(0, 2 * math.pi)
        weights = layer.qlayer.weights.detach().to(torch.float64)
        X = _angles(M)
        K = quantum_kernel_matrix(X, layer)
        torch.testing.assert_close(K, _reuploading_reference(X, weights), atol=1e-10, rtol=0)

    def test_reuploading_kernel_depends_on_the_weights(self) -> None:
        """Unlike the single-upload encoders, the weights sit between uploads."""
        X = _angles(M)
        layer = DataReuploadingLayer(
            n_qubits=N_QUBITS, n_layers=2, device_name="default.qubit", diff_method="backprop"
        )
        torch.manual_seed(0)
        with torch.no_grad():
            layer.qlayer.weights.uniform_(0, 2 * math.pi)
        K1 = quantum_kernel_matrix(X, layer)
        with torch.no_grad():
            layer.qlayer.weights.uniform_(0, 2 * math.pi)
        K2 = quantum_kernel_matrix(X, layer)
        assert not torch.allclose(K1, K2, atol=1e-3)

    def test_reuploading_last_block_cancels(self) -> None:
        """weights[-1] follows the last upload, so it drops out as V†V does."""
        X = _angles(M)
        torch.manual_seed(0)
        layer = DataReuploadingLayer(
            n_qubits=N_QUBITS, n_layers=2, device_name="default.qubit", diff_method="backprop"
        )
        K1 = quantum_kernel_matrix(X, layer)
        with torch.no_grad():
            layer.qlayer.weights[-1].uniform_(0, 2 * math.pi)
        torch.testing.assert_close(quantum_kernel_matrix(X, layer), K1, atol=1e-12, rtol=0)
        with torch.no_grad():
            layer.qlayer.weights[0].uniform_(0, 2 * math.pi)
        assert not torch.allclose(quantum_kernel_matrix(X, layer), K1, atol=1e-3)


# ---------------------------------------------------------------------------
# sklearn integration and validation
# ---------------------------------------------------------------------------


class TestUsage:
    def test_precomputed_svm_separates_a_toy_problem(self) -> None:
        pytest.importorskip("sklearn")
        from sklearn.svm import SVC

        torch.manual_seed(0)
        layer = _angle_layer(1)
        # Two clusters of angles, one around -π/2 and one around +π/2.
        X = torch.cat(
            [
                torch.randn(20, N_QUBITS) * 0.3 - math.pi / 2,
                torch.randn(20, N_QUBITS) * 0.3 + math.pi / 2,
            ]
        )
        y = torch.cat([torch.zeros(20), torch.ones(20)]).numpy()
        X_train, X_test = X[::2], X[1::2]
        y_train, y_test = y[::2], y[1::2]
        svm = SVC(kernel="precomputed")
        svm.fit(quantum_kernel_matrix(X_train, layer).numpy(), y_train)
        pred = svm.predict(quantum_kernel_matrix(X_test, layer, Y=X_train).numpy())
        assert (pred == y_test).mean() == 1.0

    def test_reused_states_match_the_rectangular_matrix(self) -> None:
        layer = _angle_layer()
        X_train, X_test = _angles(5, seed=0), _angles(3, seed=1)
        S_train = encoded_states(X_train, layer)
        torch.testing.assert_close(
            kernel_from_states(S_train), quantum_kernel_matrix(X_train, layer), atol=0, rtol=0
        )
        torch.testing.assert_close(
            kernel_from_states(encoded_states(X_test, layer), S_train),
            quantum_kernel_matrix(X_test, layer, Y=X_train),
            atol=0,
            rtol=0,
        )

    def test_unnormalised_state_is_not_hidden(self) -> None:
        """The diagonal is not clamped, so a bad state shows up as K[i, i] != 1."""
        states = encoded_states(_angles(3), _angle_layer())
        states[1] *= 1.1
        K = kernel_from_states(states)
        assert K[1, 1].item() == pytest.approx(1.1**4, abs=1e-12)
        assert K[0, 0].item() == pytest.approx(1.0, abs=1e-12)

    def test_does_not_touch_gradients_or_weights(self) -> None:
        layer = _angle_layer()
        before = layer.qlayer.weights.detach().clone()
        X = _angles(M).requires_grad_(True)
        K = quantum_kernel_matrix(X, layer)
        assert not K.requires_grad
        assert torch.equal(layer.qlayer.weights.detach(), before)

    def test_rejects_non_layers(self) -> None:
        with pytest.raises(TypeError, match="encoding layer"):
            quantum_kernel_matrix(_angles(2), torch.nn.Linear(3, 3))

    def test_rejects_wrong_shapes(self) -> None:
        layer = _angle_layer()
        with pytest.raises(ValueError, match="n_samples, n_features"):
            quantum_kernel_matrix(torch.zeros(N_QUBITS), layer)
        with pytest.raises(ValueError, match="no samples"):
            quantum_kernel_matrix(torch.zeros(0, N_QUBITS), layer)
        with pytest.raises(ValueError, match="state dimension"):
            kernel_from_states(torch.zeros(2, 4, dtype=torch.complex128), torch.zeros(2, 8))

    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_rejects_inputs_of_the_wrong_width_for_the_layer(self, build) -> None:
        """The layer's own width check applies, as it does in forward."""
        layer = build()
        width = _inputs_for(layer).shape[1]
        too_narrow = torch.rand(4, width - 1, dtype=torch.float64)
        with pytest.raises(ValueError, match="does not match"):
            layer(too_narrow)
        with pytest.raises(ValueError, match="does not match"):
            quantum_kernel_matrix(too_narrow, layer)
        with pytest.raises(ValueError, match="does not match"):
            encoded_states(too_narrow, layer)
        with pytest.raises(ValueError, match="does not match"):
            quantum_kernel_matrix(_inputs_for(layer), layer, Y=too_narrow)

    def test_validates_y_before_simulating_x(self, monkeypatch) -> None:
        calls: list[int] = []
        real = kernels._simulate

        def counting(*args: Any) -> torch.Tensor:
            calls.append(1)
            return real(*args)

        monkeypatch.setattr(kernels, "_simulate", counting)
        with pytest.raises(ValueError, match="does not match"):
            quantum_kernel_matrix(_angles(2), _angle_layer(), Y=torch.zeros(2, N_QUBITS + 1))
        assert calls == []

    @pytest.mark.parametrize("build", ALL_LAYERS)
    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_inputs(self, build, bad: float) -> None:
        layer = build()
        X = _inputs_for(layer)
        X[1, 0] = bad
        with pytest.raises(ValueError, match="NaN or ±inf"):
            quantum_kernel_matrix(X, layer)
        with pytest.raises(ValueError, match="NaN or ±inf"):
            quantum_kernel_matrix(_inputs_for(layer), layer, Y=X)

    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_forward_rejects_the_same_non_finite_inputs(self, build) -> None:
        layer = build()
        X = _inputs_for(layer)
        X[1, 0] = math.nan
        with pytest.raises(ValueError, match="NaN or ±inf"):
            layer(X)

    def test_refuses_a_foreign_transform_on_the_qnode(self) -> None:
        layer = _angle_layer()
        layer.qlayer.qnode = qml.transforms.cancel_inverses(layer.qlayer.qnode)
        with pytest.raises(RuntimeError, match="cancel_inverses"):
            quantum_kernel_matrix(_angles(3), layer)

    def test_allows_the_encoders_own_broadcast_expand(self) -> None:
        """Non-backprop layers carry broadcast_expand; the kernel is unchanged."""
        X = _angles(M)
        torch.manual_seed(0)
        layer = QuantumEncodingLayer(
            n_qubits=N_QUBITS, n_layers=2, device_name="default.qubit", diff_method="adjoint"
        )
        assert len(layer.qlayer.qnode.compile_pipeline) == 1
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer),
            quantum_kernel_matrix(X, _angle_layer()),
            atol=1e-12,
            rtol=0,
        )

    def test_refuses_to_run_inside_the_noise_block(self) -> None:
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = _angle_layer()
        X = _angles(3)
        with apply_depolarizing_noise(layer, 0.1):
            with pytest.raises(RuntimeError, match="apply_depolarizing_noise"):
                quantum_kernel_matrix(X, layer)
            with pytest.raises(RuntimeError, match="apply_depolarizing_noise"):
                encoded_states(X, layer)
        # p = 0 replaces nothing, and the layer is usable again after the block.
        with apply_depolarizing_noise(layer, 0.0):
            quantum_kernel_matrix(X, layer)
        quantum_kernel_matrix(X, layer)

    def test_promotes_lower_precision_and_real_states(self) -> None:
        S = encoded_states(_angles(M), _angle_layer())
        expected = kernel_from_states(S)
        S64 = S.to(torch.complex64)
        torch.testing.assert_close(kernel_from_states(S64, S), expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(kernel_from_states(S64), expected, atol=1e-6, rtol=0)
        real = S.real
        assert kernel_from_states(real, S).dtype == torch.float64
        torch.testing.assert_close(
            kernel_from_states(real, real), (real @ real.T).pow(2), atol=1e-12, rtol=0
        )

    def test_simulates_x_and_y_in_one_replay(self, monkeypatch) -> None:
        calls: list[int] = []
        real = kernels._simulate

        def counting(*args: Any) -> torch.Tensor:
            calls.append(1)
            return real(*args)

        monkeypatch.setattr(kernels, "_simulate", counting)
        quantum_kernel_matrix(_angles(3, seed=0), _angle_layer(), Y=_angles(4, seed=1))
        assert calls == [1]


# ---------------------------------------------------------------------------
# Trainable kernel: kernel-target alignment (#214)
# ---------------------------------------------------------------------------


def _reuploading(scaling: bool = True, n_layers: int = 3) -> DataReuploadingLayer:
    torch.manual_seed(0)
    layer = DataReuploadingLayer(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        trainable_input_scaling=scaling,
        device_name="default.qubit",
        diff_method="backprop",
    )
    return layer.to(torch.float64)


def _toy_task(n: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    """Two classes that differ in the sign of feature 0 only."""
    g = torch.Generator().manual_seed(5)
    X = torch.rand(n, N_QUBITS, generator=g, dtype=torch.float64) * 2 - 1
    y = (X[:, 0] > 0).to(torch.float64)
    y[0], y[1] = 1.0, 0.0
    return X, y


class TestKernelTargetAlignment:
    def test_ideal_kernel_has_alignment_one(self) -> None:
        y = torch.tensor([1.0, -1, -1, 1, -1])
        assert float(kernel_target_alignment(torch.outer(y, y), y)) == pytest.approx(1.0)
        assert float(kernel_target_alignment(-torch.outer(y, y), y)) == pytest.approx(-1.0)

    def test_label_encodings_agree_and_centring_ignores_offsets(self) -> None:
        K = quantum_kernel_matrix(_angles(M), _angle_layer())
        y01 = torch.tensor([1, 0, 0, 1, 1, 0, 0])
        a = kernel_target_alignment(K, y01)
        assert float(a) == pytest.approx(float(kernel_target_alignment(K, 2 * y01 - 1)))
        # Centred alignment does not see a constant added to every entry.
        assert float(kernel_target_alignment(K + 3.0, y01)) == pytest.approx(float(a))

    @pytest.mark.parametrize(
        ("K", "y", "match"),
        [
            (torch.eye(3), torch.tensor([0, 1]), "3 labels"),
            (torch.eye(3), torch.tensor([1, 1, 1]), "both classes"),
            (torch.eye(3), torch.tensor([0, 1, 2]), "both classes"),
            (torch.ones(2, 3), torch.tensor([0, 1]), "square"),
        ],
    )
    def test_rejected(self, K: torch.Tensor, y: torch.Tensor, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            kernel_target_alignment(K, y)

    @pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad=True:UserWarning")
    @pytest.mark.parametrize("kind", ["list", "tuple", "ndarray", "zero_dim_tensors"])
    def test_array_like_labels_match_tensor_labels(self, kind: str) -> None:
        A = _angles(M)
        K = A @ A.T
        labels = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        y: Any
        if kind == "list":
            y = labels
        elif kind == "tuple":
            y = tuple(labels)
        elif kind == "ndarray":
            y = np.array(labels)
        else:
            # A list of 0-d tensors is read by torch.as_tensor, not by np.asarray, which
            # refuses a tensor that requires grad.
            y = [torch.tensor(v, requires_grad=(i == 1)) for i, v in enumerate(labels)]
        expected = kernel_target_alignment(K, torch.tensor(labels))
        assert float(kernel_target_alignment(K, y)) == pytest.approx(float(expected))


class TestBinaryLabels:
    def test_maps_both_encodings_to_plus_minus_one(self) -> None:
        for y in (
            [0, 1, 1, 0],
            [-1, 1, 1, -1],
            torch.tensor([0, 1, 1, 0]),
            np.array([0, 1, 1, 0]),
        ):
            out = _binary_labels(y, 4)
            assert out.dtype == torch.float64
            assert out.tolist() == [-1.0, 1.0, 1.0, -1.0]

    @pytest.mark.parametrize("values", [[-1.0, 1.0], [0.0, 1.0]])
    def test_keeps_the_graph_for_both_encodings(self, values: list[float]) -> None:
        y = torch.tensor(values, requires_grad=True)
        assert _binary_labels(y, 2).requires_grad

    @pytest.mark.parametrize(
        ("y", "n_samples", "match"),
        [
            ([0, 1], 3, "3 labels"),
            ([1, 1], 2, "both classes"),
            ([0, 2], 2, "both classes"),
        ],
    )
    def test_rejected(self, y: list[int], n_samples: int, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _binary_labels(y, n_samples)

    def test_separation_accepts_labels_that_require_grad(self) -> None:
        torch.manual_seed(0)
        F = torch.randn(8, 3, dtype=torch.float64)
        y = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        expected = fisher_discriminant_ratio(F, y)
        assert fisher_discriminant_ratio(F, y.clone().requires_grad_()) == expected


class TestDifferentiableKernel:
    def test_values_equal_the_detached_path(self) -> None:
        layer = _reuploading()
        X = _angles(M)
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer, differentiable=True).detach(),
            quantum_kernel_matrix(X, layer),
            rtol=0,
            atol=1e-12,
        )
        assert not quantum_kernel_matrix(X, layer).requires_grad

    def test_alignment_gradient_matches_finite_differences(self) -> None:
        layer = _reuploading()
        X, y = _toy_task(8)

        def alignment() -> torch.Tensor:
            return kernel_target_alignment(quantum_kernel_matrix(X, layer, differentiable=True), y)

        alignment().backward()
        eps = 1e-6
        for name, param in layer.named_parameters():
            assert param.grad is not None, name
            flat, grad = param.data.view(-1), param.grad.view(-1)
            for i in (0, flat.numel() // 2, flat.numel() - 1):
                old = float(flat[i])
                with torch.no_grad():
                    flat[i] = old + eps
                    up = float(alignment())
                    flat[i] = old - eps
                    down = float(alignment())
                    flat[i] = old
                assert float(grad[i]) == pytest.approx((up - down) / (2 * eps), abs=1e-7), (
                    name,
                    i,
                )

    @pytest.mark.parametrize("build", _layers("angle", "iqp", "amplitude"))
    def test_single_upload_ansatz_cancels(self, build) -> None:
        layer = build().to(torch.float64)
        X = _inputs_for(layer)
        y = torch.tensor([1, 0, 1, 0, 0, 1, 0])
        kernel_target_alignment(quantum_kernel_matrix(X, layer, differentiable=True), y).backward()
        for name, param in layer.named_parameters():
            assert param.grad is not None and param.grad.abs().max() < 1e-10, name

    def test_only_the_last_reuploading_block_cancels(self) -> None:
        layer = _reuploading(scaling=False)
        X, y = _toy_task(8)
        kernel_target_alignment(quantum_kernel_matrix(X, layer, differentiable=True), y).backward()
        grad = layer.qlayer.weights.grad
        assert grad is not None
        assert grad[-1].abs().max() < 1e-10
        assert grad[:-1].abs().max() > 1e-4


class TestTrainKernelAlignment:
    def test_alignment_increases(self) -> None:
        layer = _reuploading()
        X, y = _toy_task(12)
        before = float(kernel_target_alignment(quantum_kernel_matrix(X, layer), y))
        history = train_kernel_alignment(layer, X, y, steps=15, lr=0.1)
        after = float(kernel_target_alignment(quantum_kernel_matrix(X, layer), y))
        assert len(history) == 15 and history[0] == pytest.approx(before)
        assert after > before + 0.05, (before, after)

    def test_subsets_keep_both_classes(self) -> None:
        # 2 positives out of 12: an unstratified subset of 4 would often hold
        # none, and the alignment would refuse it.
        layer = _reuploading()
        X, _ = _toy_task(12)
        y = torch.zeros(12, dtype=torch.float64)
        y[:2] = 1.0
        history = train_kernel_alignment(
            layer, X, y, steps=10, subset_size=4, generator=torch.Generator().manual_seed(0)
        )
        assert len(history) == 10

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"steps": 0}, r"steps must be a positive int; got 0\."),
            ({"subset_size": 1}, "subset_size must lie"),
        ],
    )
    def test_rejected(self, kwargs: dict, match: str) -> None:
        X, y = _toy_task(6)
        with pytest.raises(ValueError, match=match):
            train_kernel_alignment(_reuploading(), X, y, **kwargs)


# ---------------------------------------------------------------------------
# Overlap-circuit estimate (#213)
# ---------------------------------------------------------------------------


def _count_executions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record how many tapes each qml.execute call inside kernels runs."""
    counts: list[int] = []
    real = kernels.qml.execute

    def counting(tapes, *args, **kwargs):  # type: ignore[no-untyped-def]
        counts.append(len(tapes))
        return real(tapes, *args, **kwargs)

    monkeypatch.setattr(kernels.qml, "execute", counting)
    return counts


class TestOverlapKernel:
    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_exact_probabilities_agree_with_the_state_vector_kernel(self, build) -> None:
        layer = build()
        X = _inputs_for(layer)
        exact = quantum_kernel_matrix(X, layer)
        estimate = kernels.overlap_kernel_matrix(X, layer)
        torch.testing.assert_close(estimate, exact, rtol=0, atol=1e-10)
        torch.testing.assert_close(estimate.diagonal(), torch.ones(M, dtype=torch.float64))
        assert torch.equal(estimate, estimate.T)

    @pytest.mark.parametrize("build", _layers("angle", "amplitude"))
    def test_rectangular_agrees_too(self, build) -> None:
        layer = build()
        X = _inputs_for(layer)
        Y = X[:3] * 0.5 + 0.1
        torch.testing.assert_close(
            kernels.overlap_kernel_matrix(X, layer, Y),
            quantum_kernel_matrix(X, layer, Y),
            rtol=0,
            atol=1e-10,
        )

    def test_circuit_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        counts = _count_executions(monkeypatch)
        layer = _angle_layer()
        kernels.overlap_kernel_matrix(_angles(M), layer)
        kernels.overlap_kernel_matrix(_angles(M), layer, _angles(4, seed=1))
        assert counts == [M * (M - 1) // 2, M * 4]

    def test_finite_shots_are_binomial_estimates(self) -> None:
        layer = _angle_layer()
        X = _angles(M)
        exact = quantum_kernel_matrix(X, layer)
        shots = 4000
        estimate = kernels.overlap_kernel_matrix(X, layer, shots=shots, seed=11)
        upper = torch.triu(torch.ones(M, M, dtype=torch.bool), 1)
        k = exact[upper]
        se = torch.sqrt(k * (1 - k) / shots).clamp(min=1.0 / shots)
        z = (estimate[upper] - k).abs() / se
        assert z.max() < 5.0, z.max()
        # Estimates move with the shot noise: not the exact values, and on the
        # grid of multiples of 1/shots.
        assert not torch.allclose(estimate[upper], k, atol=1e-6)
        torch.testing.assert_close(
            estimate[upper] * shots, (estimate[upper] * shots).round(), rtol=0, atol=1e-6
        )

    def test_seeded_sampling_is_reproducible(self) -> None:
        layer = _angle_layer()
        X = _angles(4)
        a = kernels.overlap_kernel_matrix(X, layer, shots=100, seed=3)
        b = kernels.overlap_kernel_matrix(X, layer, shots=100, seed=3)
        c = kernels.overlap_kernel_matrix(X, layer, shots=100, seed=4)
        assert torch.equal(a, b) and not torch.equal(a, c)

    def test_projection_to_psd(self) -> None:
        layer = _angle_layer()
        X = _angles(10)
        rough = kernels.overlap_kernel_matrix(X, layer, shots=5, seed=0)
        assert torch.linalg.eigvalsh(rough).min() < -1e-6  # 5 shots: not PSD
        projected = kernels.overlap_kernel_matrix(X, layer, shots=5, seed=0, project_psd=True)
        assert torch.linalg.eigvalsh(projected).min() > -1e-12
        assert torch.equal(projected, projected.T)
        # The nearest PSD matrix: no worse than the rough matrix's own PSD part
        # from any other eigenvalue treatment, e.g. shifting the spectrum up.
        shift = rough - torch.linalg.eigvalsh(rough).min() * torch.eye(10, dtype=torch.float64)
        assert torch.linalg.norm(projected - rough) <= torch.linalg.norm(shift - rough)

    def test_nearest_psd_worked_example(self) -> None:
        # Eigenvalues 3 and -1; dropping -1 leaves 3·vvᵀ with v = (1, 1)/√2.
        K = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
        torch.testing.assert_close(
            kernels.nearest_psd(K), torch.full((2, 2), 1.5, dtype=torch.float64)
        )
        psd = quantum_kernel_matrix(_angles(5), _angle_layer())
        torch.testing.assert_close(kernels.nearest_psd(psd), psd, rtol=0, atol=1e-12)

    def test_user_device(self) -> None:
        layer = _angle_layer()
        X = _angles(4)
        on_device = kernels.overlap_kernel_matrix(
            X, layer, device=qml.device("default.qubit", wires=N_QUBITS)
        )
        torch.testing.assert_close(on_device, quantum_kernel_matrix(X, layer), rtol=0, atol=1e-10)

    def test_single_sample(self, monkeypatch: pytest.MonkeyPatch) -> None:
        counts = _count_executions(monkeypatch)
        K = kernels.overlap_kernel_matrix(_angles(1), _angle_layer())
        assert K.tolist() == [[1.0]] and counts == []

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"shots": 0}, "shots must be None or a positive int"),
            ({"project_psd": True, "Y": "same"}, "square matrix only"),
        ],
    )
    def test_rejected_arguments(self, kwargs: dict, match: str) -> None:
        X = _angles(3)
        if kwargs.get("Y") == "same":
            kwargs = {**kwargs, "Y": X}
        with pytest.raises(ValueError, match=match):
            kernels.overlap_kernel_matrix(X, _angle_layer(), **kwargs)

    def test_transformed_qnode_is_refused(self) -> None:
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = _angle_layer()
        with apply_depolarizing_noise(layer, 0.1):
            with pytest.raises(RuntimeError, match="apply_depolarizing_noise"):
                kernels.overlap_kernel_matrix(_angles(3), layer)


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


class _Reached(Exception):
    """Raised in place of ``qml.execute``: the count got through to the device."""


def _stop_at_execute(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any]]:
    """Record the tapes and the device ``qml.execute`` gets, and run nothing."""
    seen: list[tuple[Any, Any]] = []

    def record(tapes, device, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append((list(tapes), device))
        raise _Reached

    monkeypatch.setattr(kernels.qml, "execute", record)
    return seen


def _overlap_layer(n_qubits: int) -> QuantumEncodingLayer:
    torch.manual_seed(0)
    return QuantumEncodingLayer(
        n_qubits=n_qubits, n_layers=1, device_name="default.qubit", diff_method="backprop"
    )


class TestTheMostShots:
    """
    ``overlap_kernel_matrix`` holds ``shots`` to the bound of the layers
    (#895, #934): ``(2^63 − 1) // (8 n)``, ``n`` the wires of the device the
    compute-uncompute circuits run on.  The largest count accepted is shown
    reaching ``qml.execute``, which is replaced so that nothing samples.
    """

    def test_the_bound_is_the_one_of_the_layers(self) -> None:
        # Written out, so that a wrong formula in the helpers fails too.
        assert _most_shots(2) == 576460752303423487 == 2**59 - 1
        assert _most_shots(3) == 384307168202282325
        assert _most_shots(5) == 230584300921369395

    @pytest.mark.parametrize("n_qubits", [2, 3])
    def test_the_most_shots_reach_the_default_device(
        self, monkeypatch: pytest.MonkeyPatch, n_qubits: int
    ) -> None:
        seen = _stop_at_execute(monkeypatch)
        most = _most_shots(n_qubits)
        with pytest.raises(_Reached):
            kernels.overlap_kernel_matrix(
                torch.zeros(3, n_qubits), _overlap_layer(n_qubits), shots=most
            )
        [(tapes, device)] = seen
        assert len(tapes) == 3
        assert all(tape.shots.total_shots == most for tape in tapes)
        assert all(len(tape.wires) == n_qubits for tape in tapes)
        assert device.name == "default.qubit" and len(device.wires) == n_qubits

    @pytest.mark.parametrize("n_qubits", [2, 3])
    @pytest.mark.parametrize("beyond", [1, 10**30], ids=["most+1", "1e30"])
    def test_one_more_is_refused_naming_shots(
        self, monkeypatch: pytest.MonkeyPatch, n_qubits: int, beyond: int
    ) -> None:
        seen = _stop_at_execute(monkeypatch)
        shots = _most_shots(n_qubits) + 1 if beyond == 1 else beyond
        message = _shots_message(shots, n_qubits)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            kernels.overlap_kernel_matrix(
                torch.zeros(3, n_qubits), _overlap_layer(n_qubits), shots=shots
            )
        assert seen == []

    def test_the_rectangular_matrix_is_held_to_it_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = _stop_at_execute(monkeypatch)
        most = _most_shots(2)
        layer = _overlap_layer(2)
        with pytest.raises(_Reached):
            kernels.overlap_kernel_matrix(torch.zeros(2, 2), layer, torch.ones(3, 2), shots=most)
        message = _shots_message(most + 1, 2)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            kernels.overlap_kernel_matrix(
                torch.zeros(2, 2), layer, torch.ones(3, 2), shots=most + 1
            )
        assert len(seen) == 1

    def test_a_single_sample_is_held_to_it_although_no_circuit_runs(self) -> None:
        # One sample is only the diagonal: refused all the same, as the layers
        # refuse a count at construction whether or not they ever sample.
        layer = _overlap_layer(2)
        most = _most_shots(2)
        assert kernels.overlap_kernel_matrix(torch.zeros(1, 2), layer, shots=most).tolist() == [
            [1.0]
        ]
        message = _shots_message(most + 1, 2)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            kernels.overlap_kernel_matrix(torch.zeros(1, 2), layer, shots=most + 1)

    def test_the_bound_counts_the_wires_of_a_given_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A two-qubit layer on a five-wire device: held to five wires, the
        # most a simulator of that device samples, not to the layer's two.
        device = qml.device("default.qubit", wires=5)
        layer = _overlap_layer(2)
        X = torch.zeros(2, 2)
        seen = _stop_at_execute(monkeypatch)
        most = _most_shots(5)
        with pytest.raises(_Reached):
            kernels.overlap_kernel_matrix(X, layer, shots=most, device=device)
        [(tapes, run_on)] = seen
        assert run_on is device and [tape.shots.total_shots for tape in tapes] == [most]
        for shots in (most + 1, _most_shots(2)):
            message = _shots_message(shots, 5)
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                kernels.overlap_kernel_matrix(X, layer, shots=shots, device=device)
        assert len(seen) == 1

    def test_a_device_without_wires_takes_the_layer_width(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Without wires the device simulates the circuit's, the layer's n_qubits.
        device = qml.device("default.qubit")
        assert device.wires is None
        layer = _overlap_layer(3)
        X = torch.zeros(2, 3)
        seen = _stop_at_execute(monkeypatch)
        most = _most_shots(3)
        with pytest.raises(_Reached):
            kernels.overlap_kernel_matrix(X, layer, shots=most, device=device)
        message = _shots_message(most + 1, 3)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            kernels.overlap_kernel_matrix(X, layer, shots=most + 1, device=device)
        assert len(seen) == 1

    @pytest.mark.parametrize("shots", [np.int64(7), np.int32(7), np.uint8(7)], ids=repr)
    def test_a_numpy_integer_samples_as_the_int(self, shots: Any) -> None:
        # #662: the int it equals, with the same draws on an equally seeded
        # device; refused before, as by validate_shots.
        layer = _overlap_layer(2)
        X = torch.rand(4, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
        given, plain = (
            kernels.overlap_kernel_matrix(
                X, layer, shots=count, device=qml.device("default.qubit", wires=2, seed=0)
            )
            for count in (shots, 7)
        )
        torch.testing.assert_close(given * 7, (given * 7).round(), rtol=0, atol=1e-9)
        torch.testing.assert_close(given, plain, rtol=0, atol=0)

    def test_a_wider_device_still_estimates_the_kernel(self) -> None:
        # The circuits run on the layer's wires of the wider device; below the
        # bound it gives the exact kernel, and with shots the sampled one.
        layer = _overlap_layer(2)
        X = torch.rand(4, 2, dtype=torch.float64)
        exact = quantum_kernel_matrix(X, layer)
        wide = kernels.overlap_kernel_matrix(X, layer, device=qml.device("default.qubit", wires=5))
        torch.testing.assert_close(wide, exact, rtol=0, atol=1e-10)
        sampled = kernels.overlap_kernel_matrix(
            X, layer, shots=7, device=qml.device("default.qubit", wires=5, seed=0)
        )
        torch.testing.assert_close(sampled * 7, (sampled * 7).round(), rtol=0, atol=1e-9)

    @pytest.mark.parametrize(
        "shots",
        [0, -1, True, False, np.True_, 2.5, 100.0, np.float64(100.0), np.int64(0), "100"],
        ids=[
            "zero",
            "negative",
            "True",
            "False",
            "np.True_",
            "float",
            "integral-float",
            "np.float64",
            "np.int64-zero",
            "str",
        ],
    )
    def test_anything_but_a_positive_int_is_refused_as_the_layers_refuse_it(
        self, monkeypatch: pytest.MonkeyPatch, shots: Any
    ) -> None:
        # The layers' message (validate_shots), naming shots, where a bool
        # and a float reached PennyLane before and got its TypeError or
        # ValueError, which names no argument.  A NumPy integer is a count
        # since #662 (test_a_numpy_integer_samples_as_the_int).
        seen = _stop_at_execute(monkeypatch)
        message = f"shots must be None or a positive int; got {shots!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            kernels.overlap_kernel_matrix(torch.zeros(3, 2), _overlap_layer(2), shots=shots)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            QuantumEncodingLayer(2, 1, shots=shots, device_name="default.qubit")
        assert seen == []


class TestConstantKernelIsRefused:
    """
    A single RZ embedding would map every input to one state, so its kernel
    would be all ones and a precomputed-kernel SVM a constant classifier
    (#212).  The layer is refused at construction instead.
    """

    def test_rotation_z_layer_cannot_be_built(self) -> None:
        with pytest.raises(ValueError, match="global phase"):
            QuantumEncodingLayer(
                n_qubits=N_QUBITS, n_layers=1, rotation="Z", device_name="default.qubit"
            )

    def test_accepted_axes_give_a_kernel_that_depends_on_the_data(self) -> None:
        for rotation in ("X", "Y"):
            layer = QuantumEncodingLayer(
                n_qubits=N_QUBITS,
                n_layers=1,
                rotation=rotation,  # type: ignore[arg-type]
                device_name="default.qubit",
            )
            K = quantum_kernel_matrix(_angles(M), layer)
            off_diagonal = K[~torch.eye(M, dtype=torch.bool)]
            assert off_diagonal.max() < 1 - 1e-6, rotation


# ---------------------------------------------------------------------------
# Simulating in batches (#222)
# ---------------------------------------------------------------------------


def _count_passes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Rows in each broadcast tape the kernels module executes."""
    rows: list[int] = []
    real = kernels.qml.execute

    def counting(tapes, *args, **kwargs):  # type: ignore[no-untyped-def]
        rows.extend(t.batch_size or 1 for t in tapes)
        return real(tapes, *args, **kwargs)

    monkeypatch.setattr(kernels.qml, "execute", counting)
    return rows


class TestBatchedSimulation:
    @pytest.mark.parametrize("build", ALL_LAYERS)
    @pytest.mark.parametrize(
        "batch_size", [1, 3, M, 50], ids=["one", "non-divisor", "M", "over-M"]
    )
    def test_states_and_kernel_are_unchanged(self, build, batch_size: int) -> None:
        layer = build()
        X = _inputs_for(layer)
        torch.testing.assert_close(
            encoded_states(X, layer, batch_size=batch_size),
            encoded_states(X, layer),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer, batch_size=batch_size),
            quantum_kernel_matrix(X, layer),
            rtol=0,
            atol=0,
        )
        Y = X[:2]
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer, Y, batch_size=batch_size),
            quantum_kernel_matrix(X, layer, Y),
            rtol=0,
            atol=0,
        )

    def test_rows_are_replayed_in_batches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = _count_passes(monkeypatch)
        encoded_states(_angles(M), _angle_layer(), batch_size=3)
        assert rows == [3, 3, 1]
        rows.clear()
        encoded_states(_angles(M), _angle_layer())
        assert rows == [M]

    def test_y_is_rejected_before_any_batch_runs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = _count_passes(monkeypatch)
        bad_y = torch.zeros(2, N_QUBITS + 1, dtype=torch.float64)
        with pytest.raises(ValueError, match="does not match"):
            quantum_kernel_matrix(_angles(M), _angle_layer(), bad_y, batch_size=2)
        assert rows == []

    def test_gradients_are_unchanged(self) -> None:
        def grads(batch_size: int | None) -> torch.Tensor:
            layer = _reuploading()
            X, y = _toy_task(7)
            K = quantum_kernel_matrix(X, layer, differentiable=True, batch_size=batch_size)
            kernel_target_alignment(K, y).backward()
            assert layer.qlayer.weights.grad is not None
            return layer.qlayer.weights.grad

        torch.testing.assert_close(grads(2), grads(None), rtol=0, atol=1e-15)

    @pytest.mark.parametrize(
        ("batch_size", "shown"),
        [(0, "0"), (-3, "-3"), (True, "True"), (2.5, "2.5"), (np.int64(0), "np.int64(0)")],
    )
    def test_rejected_batch_size(self, batch_size: Any, shown: str) -> None:
        message = f"batch_size must be None or a positive int; got {shown}."
        with pytest.raises(ValueError) as states_error:
            encoded_states(_angles(3), _angle_layer(), batch_size=batch_size)
        assert str(states_error.value) == message
        with pytest.raises(ValueError) as kernel_error:
            quantum_kernel_matrix(_angles(3), _angle_layer(), batch_size=batch_size)
        assert str(kernel_error.value) == message

    def test_a_numpy_batch_size_replays_as_the_int(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = _count_passes(monkeypatch)
        batch_size: Any = np.int64(3)
        given = encoded_states(_angles(M), _angle_layer(), batch_size=batch_size)
        assert rows == [3, 3, 1]
        torch.testing.assert_close(
            given, encoded_states(_angles(M), _angle_layer(), batch_size=3), rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# Under depolarising noise (#221)
# ---------------------------------------------------------------------------

_PAULIS = [
    torch.eye(2, dtype=torch.complex128),
    torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
    torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128),
    torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128),
]


def _z_on(wire: int, n: int) -> torch.Tensor:
    op = torch.ones(1, 1, dtype=torch.complex128)
    for w in range(n):
        op = torch.kron(op, _PAULIS[3] if w == wire else _PAULIS[0])
    return op


class TestNoisyKernel:
    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_zero_noise_density_path_equals_the_noiseless_kernel(self, build) -> None:
        layer = build()
        X = _inputs_for(layer)
        rho = kernels.encoded_density_matrices(X, layer, noise_level=0.0)
        states = encoded_states(X, layer)
        torch.testing.assert_close(
            rho, torch.einsum("ia,ib->iab", states, states.conj()), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            kernels.kernel_from_density_matrices(rho),
            quantum_kernel_matrix(X, layer),
            rtol=0,
            atol=1e-12,
        )
        # noise_level=0 on quantum_kernel_matrix is the state-vector path itself.
        assert torch.equal(
            quantum_kernel_matrix(X, layer, noise_level=0.0), quantum_kernel_matrix(X, layer)
        )

    @pytest.mark.parametrize("position", ["all", "end"])
    def test_the_models_noise_is_the_kernels_noise(self, position: str) -> None:
        # <Z_i> read off the kernel's density matrices equals the layer's own
        # output inside apply_depolarizing_noise: the same channels, inserted
        # the same way.
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = _angle_layer()
        X = _angles(4)
        rho = kernels.encoded_density_matrices(
            X,
            layer,
            noise_level=0.1,
            noise_position=position,  # type: ignore[arg-type]
        )
        from_rho = torch.stack(
            [torch.einsum("iab,ba->i", rho, _z_on(w, N_QUBITS)).real for w in range(N_QUBITS)],
            dim=1,
        )
        with apply_depolarizing_noise(layer, 0.1, position=position), torch.no_grad():  # type: ignore[arg-type]
            expected = layer(X).to(torch.float64)
        torch.testing.assert_close(from_rho, expected, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("p", [0.03, 0.2])
    def test_end_position_closed_form(self, p: float) -> None:
        # Channels only before measurement: with λ = 1 − 4p/3 per qubit,
        # Tr[D(ρ)D(σ)] = 2⁻ⁿ Σ_P λ^(2·wt P) Tr[ρP] Tr[σP] over Pauli strings P,
        # computed here from the noiseless states.
        layer = _angle_layer()
        X = _angles(5)
        states = encoded_states(X, layer)
        lam = 1 - 4 * p / 3
        expected = torch.zeros(5, 5, dtype=torch.float64)
        for combo in itertools.product(range(4), repeat=N_QUBITS):
            P = torch.ones(1, 1, dtype=torch.complex128)
            for c in combo:
                P = torch.kron(P, _PAULIS[c])
            e = torch.einsum("ia,ab,ib->i", states.conj(), P, states).real
            weight = sum(c != 0 for c in combo)
            expected += lam ** (2 * weight) * torch.outer(e, e) / 2**N_QUBITS
        got = quantum_kernel_matrix(X, layer, noise_level=p, noise_position="end")
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)

    def test_symmetric_psd_with_purity_on_the_diagonal(self) -> None:
        layer = _reuploading()
        X = _angles(M)
        K = quantum_kernel_matrix(X, layer, noise_level=0.1)
        assert torch.equal(K, K.T)
        assert torch.linalg.eigvalsh(K).min() > -1e-12
        rho = kernels.encoded_density_matrices(X, layer, noise_level=0.1)
        purity = torch.einsum("iab,iba->i", rho, rho).real
        torch.testing.assert_close(K.diagonal(), purity, rtol=0, atol=1e-12)
        assert K.diagonal().max() < 1.0
        torch.testing.assert_close(
            torch.einsum("iaa->i", rho).real, torch.ones(M, dtype=torch.float64)
        )
        torch.testing.assert_close(rho, rho.conj().transpose(1, 2), rtol=0, atol=1e-12)

    def test_diagonal_falls_with_the_noise_level(self) -> None:
        layer = _angle_layer()
        X = _angles(4)
        diagonals = [
            quantum_kernel_matrix(X, layer, noise_level=p).diagonal()
            for p in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)
        ]
        for lower, higher in itertools.pairwise(diagonals):
            assert torch.all(higher < lower)

    def test_rectangular_and_batched(self) -> None:
        layer = _angle_layer()
        X, Y = _angles(5), _angles(3, seed=1)
        full = quantum_kernel_matrix(torch.cat([X, Y]), layer, noise_level=0.1)
        rect = quantum_kernel_matrix(X, layer, Y, noise_level=0.1)
        torch.testing.assert_close(rect, full[:5, 5:], rtol=0, atol=1e-12)
        # Not bit-exact: the density matrices of a batch are evolved together,
        # so the batch size changes the contraction order and the last bits of
        # the result (5.6e-17 seen on CI).  The state-vector kernel, which
        # simulates every state on its own, is exact at any batch size.
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer, Y, noise_level=0.1, batch_size=2),
            rect,
            rtol=0,
            atol=1e-15,
        )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"noise_level": 0.8}, r"noise_level must lie in \[0, 0.75\]"),
            ({"noise_level": 0.1, "noise_position": "middle"}, "noise_position must be"),
        ],
    )
    def test_rejected_noise_arguments(self, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            quantum_kernel_matrix(_angles(3), _angle_layer(), **kwargs)
        with pytest.raises(ValueError, match=match):
            kernels.encoded_density_matrices(_angles(3), _angle_layer(), **kwargs)

    def test_inside_the_noise_block_it_points_to_noise_level(self) -> None:
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = _angle_layer()
        with apply_depolarizing_noise(layer, 0.1):
            with pytest.raises(RuntimeError, match="pass noise_level="):
                quantum_kernel_matrix(_angles(3), layer, noise_level=0.1)

    def test_density_kernel_shape_checks(self) -> None:
        with pytest.raises(ValueError, match="stacks of equal square matrices"):
            kernels.kernel_from_density_matrices(torch.zeros(2, 4, 4), torch.zeros(2, 2, 2))


#: Every layer of ``ALL_LAYERS``, one with CZ gates for ``"cz"`` to place a
#: channel after, and the dephased analog layer, whose noisy circuit at
#: ``"all"`` is its own (#717).
BLOCK_LAYERS: dict[str, Callable[[], torch.nn.Module]] = {
    **{str(param.id): param.values[0] for param in ALL_LAYERS},  # type: ignore[misc]
    "rydberg-entangler": lambda: QuantumEncodingLayer(
        n_qubits=N_QUBITS,
        n_layers=1,
        entangler="rydberg",
        device_name="default.qubit",
        diff_method="backprop",
    ),
    "analog-rydberg-dephased": lambda: AnalogRydbergLayer(
        n_qubits=N_QUBITS, n_segments=2, gamma=1.0, n_steps=3
    ),
}

#: Every ``(layer, position)`` cell of ``BLOCK_LAYERS``.  In all but the
#: dephased layer at ``"all"`` the block's QNode carries ``_insert_noise``; in
#: that one it is the layer's own circuit without a transform (#717), and was
#: replayed until #937.
BLOCK_CELLS = [(name, position) for name in BLOCK_LAYERS for position in ("all", "end", "cz")]


def _block_refusal(caller: str) -> str:
    """The message of ``_resolve_layer`` inside a ``p > 0`` block, typed in here."""
    advice = (
        ", and pass noise_level=p with noise_position= the block's position for the same "
        "depolarising noise (the kernels have no other channel)."
        if caller in ("quantum_kernel_matrix", "encoded_density_matrices")
        else f"; {caller} takes no noise argument."
    )
    return (
        f"{caller} cannot run inside apply_depolarizing_noise with p > 0: the kernels replay "
        f"the layer's own circuit and refuse the block's QNode on every layer and at every "
        f"position.  Call it outside the block{advice}"
    )


class TestInsideANoiseBlock:
    """
    The kernels inside ``apply_depolarizing_noise(layer, p > 0)`` (#937).

    The block swaps a noisy QNode into ``qlayer``.  Whatever that QNode is
    (``_insert_noise`` on the circuit, or the dephased analog layer's own
    circuit with the channel between the segments at ``"all"``), every
    function that resolves a layer through ``_resolve_layer`` refuses it,
    before running any circuit, with one message per caller.  Outside the
    block, ``noise_level`` gives the block's states for the depolarising
    channel.
    """

    @pytest.mark.parametrize("channel", list(CHANNELS))
    @pytest.mark.parametrize(
        ("name", "position"), BLOCK_CELLS, ids=[f"{n}-{p}" for n, p in BLOCK_CELLS]
    )
    def test_every_cell_is_refused_before_any_circuit_runs(
        self, name: str, position: str, channel: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from hqnn_forge.diagnostics import entangling_capability, expressibility
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = BLOCK_LAYERS[name]()
        X = _inputs_for(layer)[:3]
        executions = _count_executions(monkeypatch)
        # The replay runs tapes through qml.execute; a call of the QNode (the
        # layer's forward) does not, so it is recorded separately.
        qnode_calls: list[qml.QNode] = []
        real_call = qml.QNode.__call__

        def recording_call(qnode: qml.QNode, *args: object, **kwargs: object) -> object:
            qnode_calls.append(qnode)
            return real_call(qnode, *args, **kwargs)

        monkeypatch.setattr(qml.QNode, "__call__", recording_call)
        # The dephased analog layer computes ρ(T) in torch, through no QNode.
        evolutions: list[object] = []
        real_final = analog_rydberg._final_density_matrix

        def recording_final(*args: Any) -> torch.Tensor:
            evolutions.append(args)
            return real_final(*args)

        monkeypatch.setattr(analog_rydberg, "_final_density_matrix", recording_final)
        weights = [p.detach().clone() for p in layer.parameters()]
        calls: list[tuple[str, Callable[[], object]]] = [
            ("quantum_kernel_matrix", lambda: quantum_kernel_matrix(X, layer)),
            ("encoded_density_matrices", lambda: kernels.encoded_density_matrices(X, layer)),
            ("encoded_states", lambda: kernels.encoded_states(X, layer)),
            ("overlap_kernel_matrix", lambda: kernels.overlap_kernel_matrix(X, layer)),
            ("expressibility", lambda: expressibility(layer, n_pairs=2)),
            ("entangling_capability", lambda: entangling_capability(layer, n_samples=2)),
            (
                "train_kernel_alignment",
                lambda: train_kernel_alignment(layer, X, torch.tensor([0, 1, 0]), steps=1),
            ),
        ]
        with apply_depolarizing_noise(layer, 0.1, position=position, channel=channel):  # type: ignore[arg-type]
            for caller, call in calls:
                with pytest.raises(RuntimeError) as raised:
                    call()
                assert str(raised.value) == _block_refusal(caller)
            # noise_level= inside the block is refused too: it would replace the
            # block's p at "all" on the dephased layer, and stack on it elsewhere.
            with pytest.raises(
                RuntimeError, match=re.escape(_block_refusal(caller="quantum_kernel_matrix"))
            ):
                quantum_kernel_matrix(X, layer, noise_level=0.2, noise_position="end")
        assert executions == []
        assert qnode_calls == []
        assert evolutions == []
        assert all(torch.equal(w, p) for w, p in zip(weights, layer.parameters(), strict=True))

    @pytest.mark.parametrize("build", ALL_LAYERS)
    def test_outside_the_block_and_at_p_zero_nothing_changes(self, build) -> None:
        """
        A ``p = 0`` block swaps no QNode, so the kernels inside it are those
        outside it, bit for bit, and so are they after a ``p > 0`` block has
        closed.
        """
        from hqnn_forge.noise import apply_depolarizing_noise

        layer = build()
        X = _inputs_for(layer)[:3]
        outside = quantum_kernel_matrix(X, layer)
        with apply_depolarizing_noise(layer, 0.0):
            inside = quantum_kernel_matrix(X, layer)
            noisy_inside = quantum_kernel_matrix(X, layer, noise_level=0.1)
        with apply_depolarizing_noise(layer, 0.1, position="end"):
            pass
        assert torch.equal(inside, outside)
        assert torch.equal(noisy_inside, quantum_kernel_matrix(X, layer, noise_level=0.1))
        assert torch.equal(quantum_kernel_matrix(X, layer), outside)

    @pytest.mark.parametrize(
        ("name", "position"),
        [(n, p) for n in BLOCK_LAYERS for p in ("all", "end")] + [("rydberg-entangler", "cz")],
        ids=lambda v: str(v),
    )
    def test_noise_level_gives_the_states_of_the_blocks_circuit(
        self, name: str, position: Position
    ) -> None:
        """
        What the refusal points to: ``noise_level=p`` at the block's
        position outside the block equals the density matrices of the
        circuit the block swaps in, its tape at the ``"user"`` level (the
        inserted channels included) run per row on ``default.mixed`` with
        ``qml.density_matrix``, and so does the kernel ``Tr[ρ(x) ρ(y)]``.
        """
        from hqnn_forge.noise import apply_depolarizing_noise

        p = 0.1
        layer: Any = BLOCK_LAYERS[name]()
        X = _inputs_for(layer)[:3]
        prepared = layer.prepare_inputs(X.to(torch.float64))
        qlayer = layer.qlayer
        weights = {k: v.detach().to(torch.float64) for k, v in qlayer.qnode_weights.items()}
        n = layer.n_qubits
        with apply_depolarizing_noise(layer, p, position=position):
            tapes = [
                qml.workflow.construct_tape(qlayer.qnode, level="user")(row, **weights).copy(
                    measurements=[qml.density_matrix(wires=range(n))]
                )
                for row in prepared
            ]
        device = qml.device("default.mixed", wires=n, seed=None)
        block = torch.stack(
            [
                torch.as_tensor(r).to(torch.complex128).reshape(2**n, 2**n)
                for r in qml.execute(tapes, device)
            ]
        )
        level = kernels.encoded_density_matrices(X, layer, noise_level=p, noise_position=position)
        torch.testing.assert_close(level, block, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            quantum_kernel_matrix(X, layer, noise_level=p, noise_position=position),
            torch.einsum("aij,bji->ab", block, block).real,
            rtol=0,
            atol=1e-12,
        )
        # The channel acted: the states are not those without it.
        assert (level - kernels.encoded_density_matrices(X, layer)).abs().max() > 1e-3


#: The two kinds of transform a user puts on a QNode: a noise model and a
#: compile pass.  Neither is a block of hqnn_forge's, and since #937 a ``p > 0``
#: ``apply_depolarizing_noise`` block is refused before the transform check.
FOREIGN_TRANSFORMS: dict[str, Callable[[qml.QNode], qml.QNode]] = {
    "add_noise": lambda qnode: qml.add_noise(
        qnode,
        qml.NoiseModel(
            {qml.noise.wires_in(range(N_QUBITS)): qml.noise.partial_wires(qml.BitFlip, 0.1)}
        ),
    ),
    "cancel_inverses": qml.transforms.cancel_inverses,
}


@contextmanager
def _transformed(layer: QuantumEncodingLayer, transform: str) -> Iterator[list[object]]:
    """
    ``layer`` with ``FOREIGN_TRANSFORMS[transform]`` on its QNode inside the block.

    Yields the transforms on the QNode, whose repr the refusal quotes; the
    original QNode is restored on exit.
    """
    original = layer.qlayer.qnode
    layer.qlayer.qnode = FOREIGN_TRANSFORMS[transform](original)
    try:
        yield list(layer.qlayer.qnode.compile_pipeline)
    finally:
        layer.qlayer.qnode = original


def _transform_refusal(caller: str, transforms: list[object]) -> str:
    """The message of ``_resolve_layer`` for a transformed QNode, typed in here (#954)."""
    computes = {
        "quantum_kernel_matrix": "computes the kernel of the untransformed circuit",
        "encoded_states": "computes the state vectors of the untransformed circuit",
        "encoded_density_matrices": "computes the density matrices of the untransformed circuit",
        "overlap_kernel_matrix": (
            "estimates the kernel from compute-uncompute circuits built from the untransformed "
            "circuit"
        ),
        "expressibility": "computes the expressibility of the untransformed circuit",
        "entangling_capability": "computes the entangling capability of the untransformed circuit",
        "train_kernel_alignment": "trains the layer on the kernel of the untransformed circuit",
    }[caller]
    advice = (
        "  For depolarising noise, pass noise_level= and noise_position= instead of a noise "
        "transform (the kernels have no other channel)."
        if caller in ("quantum_kernel_matrix", "encoded_density_matrices")
        else ""
    )
    return (
        f"{caller} {computes}, but the layer's QNode carries {transforms}, which the replay "
        f"would drop.{advice}"
    )


class TestTransformedQNode:
    """
    The refusal of a QNode that carries a transform names the function called (#954).

    Until #954 every caller of ``_resolve_layer`` raised the message of
    ``quantum_kernel_matrix``, which spoke of a state-vector kernel and
    pointed to a ``noise_level=`` that only it and
    ``encoded_density_matrices`` take.
    """

    @pytest.mark.parametrize("transform", list(FOREIGN_TRANSFORMS))
    def test_each_caller_names_itself_before_any_circuit_runs(
        self, transform: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from hqnn_forge.diagnostics import entangling_capability, expressibility

        layer = _angle_layer()
        X = _angles(3)
        # The replay runs tapes through qml.execute (the diagnostics through the
        # same function); a call of the QNode does not, so it is recorded too.
        ran: list[object] = []
        real_execute = qml.execute
        real_call = qml.QNode.__call__

        def recording_execute(*args: object, **kwargs: object) -> object:
            ran.append(args)
            return real_execute(*args, **kwargs)

        def recording_call(qnode: qml.QNode, *args: object, **kwargs: object) -> object:
            ran.append(qnode)
            return real_call(qnode, *args, **kwargs)

        monkeypatch.setattr(qml, "execute", recording_execute)
        monkeypatch.setattr(qml.QNode, "__call__", recording_call)
        weights = [p.detach().clone() for p in layer.parameters()]
        calls: list[tuple[str, Callable[[], object]]] = [
            ("quantum_kernel_matrix", lambda: quantum_kernel_matrix(X, layer)),
            (
                "quantum_kernel_matrix",
                lambda: quantum_kernel_matrix(X, layer, noise_level=0.1, noise_position="end"),
            ),
            ("encoded_states", lambda: encoded_states(X, layer)),
            ("encoded_density_matrices", lambda: kernels.encoded_density_matrices(X, layer)),
            (
                "encoded_density_matrices",
                lambda: kernels.encoded_density_matrices(X, layer, noise_level=0.1),
            ),
            ("overlap_kernel_matrix", lambda: kernels.overlap_kernel_matrix(X, layer)),
            ("expressibility", lambda: expressibility(layer, n_pairs=2)),
            ("entangling_capability", lambda: entangling_capability(layer, n_samples=2)),
            (
                "train_kernel_alignment",
                lambda: train_kernel_alignment(layer, X, torch.tensor([0, 1, 0]), steps=1),
            ),
        ]
        with _transformed(layer, transform) as transforms:
            assert len(transforms) == 1
            for caller, call in calls:
                with pytest.raises(RuntimeError) as raised:
                    call()
                assert str(raised.value) == _transform_refusal(caller, transforms)
        assert ran == []
        assert all(torch.equal(w, p) for w, p in zip(weights, layer.parameters(), strict=True))
        # The layer is usable again once the transform is gone.
        monkeypatch.undo()
        quantum_kernel_matrix(X, layer)

    def test_the_encoders_own_broadcast_expand_is_not_quoted(self) -> None:
        """Only the foreign transform is named, not the ``broadcast_expand`` beside it."""
        torch.manual_seed(0)
        layer = QuantumEncodingLayer(
            n_qubits=N_QUBITS, n_layers=2, device_name="default.qubit", diff_method="adjoint"
        )
        with _transformed(layer, "cancel_inverses") as transforms:
            assert len(transforms) == 2
            (foreign,) = [t for t in transforms if "cancel_inverses" in repr(t)]
            with pytest.raises(RuntimeError) as raised:
                encoded_states(_angles(3), layer)
        assert str(raised.value) == _transform_refusal("encoded_states", [foreign])


#: The two layers of #956: a gate layer and the dephased analog layer, whose
#: circuit prepares one density matrix per sample.
SHOT_LAYERS: dict[str, Callable[[], Any]] = {
    "gate": lambda: QuantumEncodingLayer(n_qubits=2, n_layers=1),
    "analog-rydberg-dephased": lambda: AnalogRydbergLayer(2, 2, gamma=1.0, n_steps=3),
}


def _shot_inputs() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.rand(3, 2, dtype=torch.float64) * 2 * math.pi - math.pi


def _shots_refusal(caller: str, shots: int) -> str:
    """The message of ``_resolve_layer`` inside ``apply_shots`` with a finite count, typed in."""
    computes = {
        "quantum_kernel_matrix": "computes the kernel of the circuit",
        "encoded_states": "computes the state vectors of the circuit",
        "encoded_density_matrices": "computes the density matrices of the circuit",
        "train_kernel_alignment": "trains the layer on the kernel of the circuit",
    }[caller]
    noise = (
        ", at every noise_level,"
        if caller in ("quantum_kernel_matrix", "encoded_density_matrices")
        else ""
    )
    return (
        f"{caller} cannot run inside apply_shots with {shots} shots: it {computes} exactly{noise} "
        f"and does not sample.  Call it outside the block, or use "
        f"overlap_kernel_matrix(..., shots={shots}) for a kernel estimated from shots."
    )


def _replayed_density_matrices(layer: Any, X: torch.Tensor, noise_level: float) -> torch.Tensor:
    """
    ``ρ(x)`` of ``layer``'s own QNode replayed one row at a time on ``default.mixed``.

    What the kernels compute for the dephased analog layer while a QNode is
    swapped into its ``qlayer`` (``_density_in_torch`` is false then): the
    tape at level 0, or with the depolarising channel at ``"all"`` at the
    ``"user"`` level, each row its own tape, measured with
    ``qml.density_matrix``.
    """
    from hqnn_forge.noise import _noisy_qnode

    qlayer, n = layer.qlayer, layer.n_qubits
    prepared = layer.prepare_inputs(X.to(torch.float64))
    weights = {k: v.detach().to(torch.float64) for k, v in qlayer.qnode_weights.items()}
    if noise_level > 0.0:
        qnode = _noisy_qnode(qlayer.qnode, n, noise_level, "all", "depolarizing")
        level: str | int = "user"
    else:
        qnode, level = qlayer.qnode, 0
    tapes = [
        qml.workflow.construct_tape(qnode, level=level)(row, **weights).copy(
            measurements=[qml.density_matrix(wires=range(n))]
        )
        for row in prepared
    ]
    device = qml.device("default.mixed", wires=n, seed=None)
    return torch.cat(
        [
            torch.as_tensor(r).to(torch.complex128).reshape(-1, 2**n, 2**n)
            for r in qml.execute(tapes, device)
        ]
    )


class TestInsideApplyShots:
    """
    The kernels inside ``apply_shots(layer, shots)`` (#956).

    The block swaps a sampled QNode into ``qlayer``.  The kernels compute
    exact states from its tape and have no shots to sample with: until #956
    the level-0 replay kept the QNode's shots and PennyLane refused
    ``qml.state()`` / ``qml.density_matrix`` with a ``DeviceError`` naming
    no argument, while ``noise_level > 0`` built a new QNode without them and
    returned the exact kernel.  With a finite count they now refuse before
    any circuit runs, at every ``noise_level``, as #937 made them refuse a
    ``p > 0`` noise block.  ``shots=None`` and ``overlap_kernel_matrix``,
    which samples with its own ``shots=``, are unchanged.
    """

    @pytest.mark.parametrize("noise_level", [0.0, 0.1])
    @pytest.mark.parametrize("name", list(SHOT_LAYERS))
    def test_a_finite_count_is_refused_before_any_circuit_runs(
        self, name: str, noise_level: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from hqnn_forge.noise import apply_shots

        layer = SHOT_LAYERS[name]()
        X = _shot_inputs()
        # The replay runs tapes through qml.execute; a call of the QNode (the
        # layer's forward) does not, and the dephased analog layer computes
        # ρ(T) in torch through no QNode, so both are recorded too.
        ran: list[object] = []
        real_execute = qml.execute
        real_call = qml.QNode.__call__
        real_final = analog_rydberg._final_density_matrix

        def recording_execute(*args: object, **kwargs: object) -> object:
            ran.append(("execute", args))
            return real_execute(*args, **kwargs)

        def recording_call(qnode: qml.QNode, *args: object, **kwargs: object) -> object:
            ran.append(("call", qnode))
            return real_call(qnode, *args, **kwargs)

        def recording_final(*args: Any) -> torch.Tensor:
            ran.append(("final_density_matrix", args))
            return real_final(*args)

        weights = [p.detach().clone() for p in layer.parameters()]
        calls: list[tuple[str, Callable[[], object]]] = [
            (
                "quantum_kernel_matrix",
                lambda: quantum_kernel_matrix(X, layer, noise_level=noise_level),
            ),
            (
                "quantum_kernel_matrix",
                lambda: quantum_kernel_matrix(X, layer, X, noise_level=noise_level, batch_size=2),
            ),
            (
                "encoded_density_matrices",
                lambda: kernels.encoded_density_matrices(X, layer, noise_level=noise_level),
            ),
            ("encoded_states", lambda: encoded_states(X, layer)),
            (
                "train_kernel_alignment",
                lambda: train_kernel_alignment(layer, X, torch.tensor([0, 1, 0]), steps=1),
            ),
        ]
        with apply_shots(layer, 50):
            monkeypatch.setattr(qml, "execute", recording_execute)
            monkeypatch.setattr(qml.QNode, "__call__", recording_call)
            monkeypatch.setattr(analog_rydberg, "_final_density_matrix", recording_final)
            for caller, call in calls:
                with pytest.raises(RuntimeError) as raised:
                    call()
                assert str(raised.value) == _shots_refusal(caller, 50)
            monkeypatch.undo()
        assert ran == []
        assert all(torch.equal(w, p) for w, p in zip(weights, layer.parameters(), strict=True))

    @pytest.mark.parametrize("noise_level", [0.0, 0.1])
    @pytest.mark.parametrize("name", list(SHOT_LAYERS))
    def test_no_shots_keeps_the_result(self, name: str, noise_level: float) -> None:
        """
        ``apply_shots(layer, None)`` swaps in an exact QNode and is not
        refused.  On the gate layer the kernel, the density matrices and the
        states are those outside the block, bit for bit.  On the dephased
        analog layer the swapped QNode is replayed one row at a time, as
        before #956: bit for bit the replay of the layer's own QNode, and the
        batched torch computation outside the block to ``1e-12`` (#928).
        """
        from hqnn_forge.noise import apply_shots

        layer = SHOT_LAYERS[name]()
        X = _shot_inputs()
        outside_k = quantum_kernel_matrix(X, layer, noise_level=noise_level)
        outside_rho = kernels.encoded_density_matrices(X, layer, noise_level=noise_level)
        with apply_shots(layer, None):
            inside_k = quantum_kernel_matrix(X, layer, noise_level=noise_level)
            inside_rho = kernels.encoded_density_matrices(X, layer, noise_level=noise_level)
            inside_states = None if name != "gate" else encoded_states(X, layer)
        if name == "gate":
            assert torch.equal(inside_k, outside_k)
            assert torch.equal(inside_rho, outside_rho)
            assert inside_states is not None
            assert torch.equal(inside_states, encoded_states(X, layer))
        else:
            replayed = _replayed_density_matrices(layer, X, noise_level)
            assert torch.equal(inside_rho, replayed)
            assert torch.equal(inside_k, kernels.kernel_from_density_matrices(replayed))
            torch.testing.assert_close(inside_rho, outside_rho, rtol=0, atol=1e-12)
            torch.testing.assert_close(inside_k, outside_k, rtol=0, atol=1e-12)
        # The noise acted, so the two noise levels are not the same computation.
        if noise_level > 0.0:
            assert (inside_k - quantum_kernel_matrix(X, layer)).abs().max() > 1e-3

    @pytest.mark.parametrize("block", [50, None])
    def test_overlap_kernel_matrix_is_unaffected(self, block: int | None) -> None:
        """
        ``overlap_kernel_matrix`` builds its own circuits from the layer's
        operations and samples with its own ``shots=``, so a block's count
        changes nothing: the same estimate inside and outside, bit for bit,
        with shots and without.  On the dephased analog layer it refuses the
        mixed states inside the block as outside it.
        """
        from hqnn_forge.noise import apply_shots

        layer = SHOT_LAYERS["gate"]()
        X = _shot_inputs()
        sampled = kernels.overlap_kernel_matrix(X, layer, shots=100, seed=3)
        exact = kernels.overlap_kernel_matrix(X, layer)
        with apply_shots(layer, block):
            assert torch.equal(kernels.overlap_kernel_matrix(X, layer, shots=100, seed=3), sampled)
            assert torch.equal(kernels.overlap_kernel_matrix(X, layer), exact)
        # The estimate is a sampled one: entries on the grid of 1/100, not the exact kernel.
        upper = torch.triu_indices(3, 3, 1)
        torch.testing.assert_close(
            sampled[upper[0], upper[1]] * 100,
            (sampled[upper[0], upper[1]] * 100).round(),
            rtol=0,
            atol=1e-9,
        )
        assert not torch.equal(sampled, exact)

        dephased = SHOT_LAYERS["analog-rydberg-dephased"]()
        with pytest.raises(ValueError) as outside:
            kernels.overlap_kernel_matrix(X, dephased, shots=100, seed=3)
        with apply_shots(dephased, block), pytest.raises(ValueError) as inside:
            kernels.overlap_kernel_matrix(X, dephased, shots=100, seed=3)
        assert str(inside.value) == str(outside.value)
        assert str(outside.value).startswith("overlap_kernel_matrix needs the pure state")


class TestGlobalNumpyRng:
    """The analytic simulators leave NumPy's global RNG alone (#417)."""

    @pytest.mark.parametrize(
        "compute",
        [
            pytest.param(lambda X, layer: kernels.encoded_states(X, layer), id="states"),
            pytest.param(lambda X, layer: quantum_kernel_matrix(X, layer), id="kernel"),
            pytest.param(
                lambda X, layer: kernels.encoded_density_matrices(X, layer, noise_level=0.05),
                id="density-noisy",
            ),
            pytest.param(
                lambda X, layer: kernels.encoded_density_matrices(X, layer, noise_level=0.0),
                id="density-exact",
            ),
        ],
    )
    def test_left_exactly_as_it_was(
        self,
        compute: Callable[[torch.Tensor, DataReuploadingLayer], torch.Tensor],
        numpy_rng_untouched: Callable[[], AbstractContextManager[None]],
    ) -> None:
        layer, X = _reuploading(), _angles(3)
        with numpy_rng_untouched():
            compute(X, layer)
