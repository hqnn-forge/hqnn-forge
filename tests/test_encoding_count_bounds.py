"""
tests/test_encoding_count_bounds.py
===================================
#895: ``n_layers``, ``shots`` and ``noise_trajectories`` of the gate-model
encoding layers beyond what torch or PennyLane's simulators hold are refused
with a ``ValueError`` naming the count, where torch, NumPy or lightning failed
before with an error naming no argument.

Each bound comes from the tensor or array the count becomes, as in #868 and
#884: torch, NumPy and ``std::vector`` all refuse more than ``2^63 − 1``
bytes, so a count that is the first dimension of one whose other dimensions
hold ``b`` bytes is held up to ``(2^63 − 1) // b``.

* ``n_layers``: the ``(n_layers, n_qubits, 3)`` weights (``(n_layers,
  n_qubits)`` for ``"hardware_efficient"``), 8 bytes per angle, the most a
  default dtype takes.  Checked in ``variational_weight_shape``.
* ``shots``: the ``(shots, n_qubits)`` 64-bit samples of a sampled run.
  Checked in ``validate_shots``, which every builder calls.
* ``noise_trajectories``: the ``noise_trajectories``-fold repeat of the
  batch in a train-mode forward.  Checked at that use, in
  ``run_with_training_noise``.

#920 adds the lower end of ``n_layers``: a count that is not an integer, is a
``bool`` or is below 1 is
refused with a ``ValueError`` naming it, in the form ``shots`` and
``noise_trajectories`` use, where torch failed in ``TorchLayer`` naming no
argument.  Checked in ``validate_n_layers``, which every builder calls.

#933 does the same for the IQP layer's ``n_repeats``, the number of
embeddings, in ``build_iqp_qnode``: it reached ``range(n_repeats)``
unchecked, and at 0 no input entered the circuit.

Each class first checks the bound against torch, NumPy or lightning, then
that the largest count accepted reaches them with exactly that size, then
the full message for the smallest refused one and for every count that failed
without a name before.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import torch

from hqnn_forge.encoding import (
    AmplitudeEncodingLayer,
    AnalogRydbergLayer,
    DataReuploadingLayer,
    QuantumEncodingLayer,
)
from hqnn_forge.encoding.amplitude_embedding import build_amplitude_qnode
from hqnn_forge.encoding.angle_embedding import build_encoding_qnode, variational_weight_shape
from hqnn_forge.encoding.data_reuploading import build_data_reuploading_qnode
from hqnn_forge.encoding.iqp_embedding import (
    IQPEncodingLayer,
    _make_iqp_embedding_circuit,
    build_iqp_qnode,
)
from hqnn_forge.noise import apply_depolarizing_noise, run_with_training_noise

MOST_BYTES = 2**63 - 1
F64 = torch.float64
EXACT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "backprop"}
SHIFT: dict[str, Any] = {"device_name": "default.qubit", "diff_method": "parameter-shift"}

#: The gate-model layers, each as ``factory(n_qubits, n_layers, **options)``,
#: with the width of their input.
LAYERS = [
    pytest.param(QuantumEncodingLayer, lambda n: n, id="angle"),
    pytest.param(IQPEncodingLayer, lambda n: n, id="iqp"),
    pytest.param(DataReuploadingLayer, lambda n: n, id="reuploading"),
    pytest.param(
        partial(DataReuploadingLayer, trainable_input_scaling=True),
        lambda n: n,
        id="reuploading-scaled",
    ),
    pytest.param(
        partial(AmplitudeEncodingLayer, n_features=3), lambda n: 3, id="amplitude-padded"
    ),
]

#: Counts at or beyond ``int64`` that torch, NumPy or lightning failed on
#: with an error naming no argument.
BEYOND = [
    pytest.param(2**62, id="2^62"),
    pytest.param(2**63 - 1, id="2^63-1"),
    pytest.param(2**64, id="2^64"),
    pytest.param(10**30, id="10^30"),
]


@pytest.fixture
def float64_default() -> Iterator[None]:
    """torch's default dtype at ``float64``, its widest, for the duration of a test."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class _Built(Exception):
    """Raised by a stand-in for ``TorchLayer``, holding the weight shapes it was given."""


# ---------------------------------------------------------------------------
# n_layers: the (n_layers, n_qubits, 3) or (n_layers, n_qubits) weights
# ---------------------------------------------------------------------------


def most_layers(n_qubits: int, angles: int = 3) -> int:
    """``(2^63 − 1) // (8 · n_qubits · angles)``, written out independently of the library."""
    return MOST_BYTES // (8 * n_qubits * angles)


def layers_message(value: object, n_qubits: int = 2, angles: int = 3) -> str:
    row = f"{n_qubits}, 3" if angles == 3 else f"{n_qubits}"
    return (
        f"n_layers must be at most (2^63 - 1) // {8 * n_qubits * angles} = "
        f"{most_layers(n_qubits, angles)}, the most layers whose (n_layers, {row}) float64 "
        f"weights torch holds; got {value}."
    )


class TestLayersBeyondWhatTorchHolds:
    @pytest.mark.parametrize(
        ("row", "most"),
        [
            ((2, 3), 192153584101141162),
            ((3, 3), 128102389400760775),
            ((2,), 576460752303423487),
        ],
    )
    def test_torch_holds_the_most_layers_and_not_one_more(
        self, row: tuple[int, ...], most: int
    ) -> None:
        angles = row[1] if len(row) == 2 else 1
        assert most == most_layers(row[0], angles)
        assert 8 * row[0] * angles * most <= MOST_BYTES < 8 * row[0] * angles * (most + 1)
        for dtype in (torch.float16, torch.float32, F64):  # a default dtype takes 8 bytes at most
            held = torch.empty((most, *row), dtype=dtype, device="meta")
            assert held.shape == (most, *row)
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((most + 1, *row), dtype=F64, device="meta")

    def test_the_default_dtype_takes_8_bytes_at_most(self, float64_default: None) -> None:
        # TorchLayer creates the weights with torch.Tensor(*shape), in the default dtype.
        assert torch.Tensor(1, 2, 3).dtype == F64
        for wider in (torch.complex64, torch.complex128):
            with pytest.raises(TypeError, match="only floating-point types"):
                torch.set_default_dtype(wider)

    def test_torch_fails_one_layer_above_the_bound_naming_no_argument(
        self, float64_default: None
    ) -> None:
        """What TorchLayer did with one layer more than the bound, before #895."""
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.Tensor(most_layers(2) + 1, 2, 3)

    @pytest.mark.parametrize(
        ("entangler", "n_qubits", "angles"),
        [("ring", 2, 3), ("ring", 3, 3), ("brickwork", 2, 3), ("hardware_efficient", 2, 1)],
    )
    def test_the_shape_of_the_most_layers_is_returned(
        self, entangler: Any, n_qubits: int, angles: int
    ) -> None:
        most = most_layers(n_qubits, angles)
        expected = (most, n_qubits, 3) if angles == 3 else (most, n_qubits)
        assert variational_weight_shape(entangler, n_qubits, most) == expected

    @pytest.mark.parametrize(
        ("entangler", "n_qubits", "angles"),
        [("ring", 2, 3), ("ring", 3, 3), ("rydberg", 2, 3), ("hardware_efficient", 2, 1)],
    )
    @pytest.mark.parametrize(
        "n_layers",
        [
            pytest.param(None, id="most+1"),
            *BEYOND,
            pytest.param(np.uint64(2**64 - 1), id="np.uint64(2^64-1)"),
        ],
    )
    def test_more_layers_are_refused_by_the_shape(
        self, entangler: Any, n_qubits: int, angles: int, n_layers: Any
    ) -> None:
        n_layers = most_layers(n_qubits, angles) + 1 if n_layers is None else n_layers
        message = layers_message(repr(n_layers), n_qubits, angles)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            variational_weight_shape(entangler, n_qubits, n_layers)

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("entangler", ["ring", "hardware_efficient"])
    def test_the_most_layers_reach_the_weights(
        self, factory: Any, width: Any, entangler: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def torch_layer(qnode: object, weight_shapes: dict[str, tuple[int, ...]]) -> None:
            raise _Built(weight_shapes)

        angles = 3 if entangler == "ring" else 1
        most = most_layers(2, angles)
        monkeypatch.setattr(qml.qnn, "TorchLayer", torch_layer)
        with pytest.raises(_Built) as built:
            factory(2, most, entangler=entangler, **EXACT)
        shapes = built.value.args[0]
        assert shapes["weights"] == ((most, 2, 3) if angles == 3 else (most, 2))
        # The input scaling of the re-uploading layer is (n_layers, n_qubits), never wider.
        assert set(shapes) <= {"weights", "input_scaling"}
        if "input_scaling" in shapes:
            assert shapes["input_scaling"] == (most, 2)

    def test_at_the_most_layers_torch_fails_only_to_allocate(self, float64_default: None) -> None:
        """The bound itself reaches torch, which states the bytes: 48 per layer."""
        most = most_layers(2)
        with pytest.raises(RuntimeError, match=f"you tried to allocate {48 * most} bytes"):
            QuantumEncodingLayer(2, most, **EXACT)

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("n_layers", [pytest.param(None, id="most+1"), *BEYOND])
    def test_more_layers_are_refused_naming_n_layers(
        self, factory: Any, width: Any, n_layers: Any
    ) -> None:
        n_layers = most_layers(2) + 1 if n_layers is None else n_layers
        with pytest.raises(ValueError, match=f"^{re.escape(layers_message(repr(n_layers)))}$"):
            factory(2, n_layers, **EXACT)

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        message = layers_message("an int of 5001 digits")
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            QuantumEncodingLayer(2, 10**5000, **EXACT)


# ---------------------------------------------------------------------------
# n_layers below its range or not an integer (#920)
# ---------------------------------------------------------------------------


def below_message(value: object) -> str:
    """The message a count of the wrong type or below its range gets, as ``shots``'s does."""
    return f"n_layers must be a positive int; got {value}."


#: The gate-model layers.  Each takes at least one layer: re-uploading uploads
#: once per layer, and the single-upload layers refuse 0, where only the
#: embedding ran (constant 0 in the default IQP layer; #920).
LEAST_LAYERS = [
    pytest.param(QuantumEncodingLayer, id="angle"),
    pytest.param(IQPEncodingLayer, id="iqp"),
    pytest.param(partial(AmplitudeEncodingLayer, n_features=3), id="amplitude-padded"),
    pytest.param(DataReuploadingLayer, id="reuploading"),
    pytest.param(
        partial(DataReuploadingLayer, trainable_input_scaling=True), id="reuploading-scaled"
    ),
]

#: The builders of the same circuits, which the layers call first.
LEAST_LAYERS_BUILDERS = [
    pytest.param(build_encoding_qnode, id="angle"),
    pytest.param(build_iqp_qnode, id="iqp"),
    pytest.param(build_amplitude_qnode, id="amplitude"),
    pytest.param(build_data_reuploading_qnode, id="reuploading"),
]

#: Counts that are not integers: torch failed on each in ``TorchLayer`` with a
#: ``TypeError`` naming no argument (``new() received an invalid combination
#: of arguments - got (float, int, int)``).  ``False`` is 0 and ``True`` is 1,
#: but a bool is a flag, not a count, as for ``shots`` and ``noise_trajectories``.
NOT_INTEGERS = [
    pytest.param(1.5, id="1.5"),
    pytest.param(2.0, id="2.0"),
    pytest.param(True, id="True"),
    pytest.param(False, id="False"),
    pytest.param("2", id="str"),
    pytest.param(None, id="None"),
    pytest.param(np.float64(2.0), id="np.float64(2.0)"),
]

#: Counts below the range.  Before #920 the single-upload layers built 0 with
#: no variational block and failed on a negative count in torch
#: (``Trying to create tensor with negative dimension``).  A NumPy integer is
#: a count (see below), so its 0 is refused as below the range too.
BELOW = [0, -1, -(2**70), np.int32(0)]


class TestLayersBelowTheRangeOrNotAnInteger:
    @pytest.mark.parametrize("factory", LEAST_LAYERS)
    @pytest.mark.parametrize("n_layers", NOT_INTEGERS)
    def test_a_count_that_is_not_an_integer_is_refused_naming_n_layers(
        self, factory: Any, n_layers: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            factory(2, n_layers, **EXACT)
        assert str(refused.value) == below_message(repr(n_layers))

    @pytest.mark.parametrize("factory", LEAST_LAYERS)
    @pytest.mark.parametrize("n_layers", BELOW)
    def test_a_count_below_1_is_refused_naming_n_layers(self, factory: Any, n_layers: int) -> None:
        with pytest.raises(ValueError) as refused:
            factory(2, n_layers, **EXACT)
        assert str(refused.value) == below_message(repr(n_layers))

    @pytest.mark.parametrize("builder", LEAST_LAYERS_BUILDERS)
    @pytest.mark.parametrize("n_layers", [1.5, True, None, *BELOW])
    def test_the_builders_refuse_it_too(self, builder: Any, n_layers: Any) -> None:
        with pytest.raises(ValueError) as refused:
            builder(n_qubits=2, n_layers=n_layers, **EXACT)
        assert str(refused.value) == below_message(repr(n_layers))

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        with pytest.raises(ValueError) as refused:
            QuantumEncodingLayer(2, -(10**5000), **EXACT)
        assert str(refused.value) == below_message("a negative int of 5001 digits")

    def test_the_iqp_embedding_alone_measures_zero_for_every_input(self) -> None:
        """
        Why 0 is refused (#920): with ``n_repeats=1`` and no block, ``⟨Z_i⟩``
        is read off ``D(x) H^{⊗n} |0…0⟩`` with ``D(x)`` diagonal, whose
        Z-basis populations are uniform, so the layer would be constant.
        """
        circuit = _make_iqp_embedding_circuit(3, 0)
        qnode = qml.QNode(circuit, qml.device("default.qubit", wires=3), interface="torch")
        x = torch.tensor([[0.4, -1.1, 0.7], [2.0, 0.3, -0.5], [3.1, 1.7, -2.6]], dtype=F64)
        outputs = torch.stack(list(qnode(x, torch.empty(0, 3, 3, dtype=F64))), dim=-1)
        assert outputs.shape == (3, 3)
        assert torch.allclose(outputs, torch.zeros_like(outputs), atol=1e-12)

    @pytest.mark.parametrize("factory", LEAST_LAYERS)
    def test_one_layer_is_the_least_accepted(self, factory: Any) -> None:
        layer = factory(2, 1, **EXACT)
        assert layer.qlayer.weights.shape == (1, 2, 3)

    @pytest.mark.parametrize("factory", LEAST_LAYERS)
    @pytest.mark.parametrize("integer", [int, np.int64, np.uint8])
    def test_python_and_numpy_integers_are_still_counts(self, factory: Any, integer: Any) -> None:
        """A NumPy integer was accepted before #920 and gives the same layer as an ``int``."""
        torch.manual_seed(0)
        reference = factory(2, 2, **EXACT)
        layer = factory(2, integer(2), **EXACT)
        assert layer.qlayer.weights.shape == (2, 2, 3)
        layer.load_state_dict(reference.state_dict())
        x = torch.tensor([[0.4, -1.1, 0.7], [2.0, 0.3, -0.5]])[:, : reference.n_features]
        assert torch.equal(layer(x), reference(x))


# ---------------------------------------------------------------------------
# n_repeats of the IQP layer below its range or not an integer (#933)
# ---------------------------------------------------------------------------


def repeats_message(value: object) -> str:
    """The message ``n_repeats`` gets, in the form of ``n_layers``'s and ``shots``'s."""
    return f"n_repeats must be a positive int; got {value}."


#: The two entry points: the layer, and the builder it calls first.
IQP_REPEATS = [
    pytest.param(
        lambda n_repeats: IQPEncodingLayer(2, 1, n_repeats=n_repeats, **EXACT), id="layer"
    ),
    pytest.param(
        lambda n_repeats: build_iqp_qnode(n_qubits=2, n_layers=1, n_repeats=n_repeats, **EXACT),
        id="builder",
    ),
]


class TestRepeatsBelowTheRangeOrNotAnInteger:
    """
    ``n_repeats``, the number of IQP embeddings, reached ``range(n_repeats)``
    unchecked: a float raised ``TypeError: 'float' object cannot be
    interpreted as an integer``, a ``bool`` was taken as 1 or 0, and at 0 or
    below no input entered the circuit, noticed only at the first forward
    (``RuntimeError: shape '[3, -1]' is invalid for input of size 1``).
    """

    @pytest.mark.parametrize("build", IQP_REPEATS)
    @pytest.mark.parametrize("n_repeats", NOT_INTEGERS)
    def test_a_count_that_is_not_an_integer_is_refused_naming_n_repeats(
        self, build: Any, n_repeats: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            build(n_repeats)
        assert str(refused.value) == repeats_message(repr(n_repeats))

    @pytest.mark.parametrize("build", IQP_REPEATS)
    @pytest.mark.parametrize("n_repeats", BELOW)
    def test_a_count_below_1_is_refused_naming_n_repeats(self, build: Any, n_repeats: Any) -> None:
        with pytest.raises(ValueError) as refused:
            build(n_repeats)
        assert str(refused.value) == repeats_message(repr(n_repeats))

    @pytest.mark.parametrize(
        ("n_repeats", "message"),
        [
            (1.5, "n_repeats must be a positive int; got 1.5."),
            (True, "n_repeats must be a positive int; got True."),
            (0, "n_repeats must be a positive int; got 0."),
            (-1, "n_repeats must be a positive int; got -1."),
            (np.int64(0), "n_repeats must be a positive int; got np.int64(0)."),
        ],
    )
    def test_the_issues_cases_written_out(self, n_repeats: Any, message: str) -> None:
        """The issue's cases, the messages written out rather than built from ``repr``."""
        with pytest.raises(ValueError) as refused:
            IQPEncodingLayer(2, 1, n_repeats=n_repeats, **EXACT)
        assert str(refused.value) == message

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        with pytest.raises(ValueError) as refused:
            IQPEncodingLayer(2, 1, n_repeats=-(10**5000), **EXACT)
        assert str(refused.value) == repeats_message("a negative int of 5001 digits")

    @pytest.mark.parametrize("build", IQP_REPEATS)
    def test_it_is_refused_before_the_circuit_is_made(
        self, build: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def made(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the circuit was made before n_repeats was checked")

        monkeypatch.setattr("hqnn_forge.encoding.iqp_embedding._make_iqp_embedding_circuit", made)
        monkeypatch.setattr("hqnn_forge.encoding.iqp_embedding.resolve_device", made)
        with pytest.raises(ValueError) as refused:
            build(0)
        assert str(refused.value) == repeats_message("0")

    @pytest.mark.parametrize("integer", [int, np.int64, np.uint8])
    def test_python_and_numpy_integers_build_the_same_layer(self, integer: Any) -> None:
        """
        A NumPy integer is a count, as for ``n_layers``: the layer it builds
        has the same parameters and outputs as with the ``int``, at the same
        seed, and they are those of two embeddings, not one.
        """
        x = torch.tensor([[0.4, -1.1, 0.7], [2.0, 0.3, -0.5]])
        torch.manual_seed(0)
        reference = IQPEncodingLayer(3, 1, n_repeats=2, **EXACT)
        torch.manual_seed(0)
        layer = IQPEncodingLayer(3, 1, n_repeats=integer(2), **EXACT)
        torch.manual_seed(0)
        once = IQPEncodingLayer(3, 1, n_repeats=1, **EXACT)

        shapes = {name: p.shape for name, p in layer.named_parameters()}
        assert shapes == {name: p.shape for name, p in reference.named_parameters()}
        assert shapes == {"qlayer.weights": torch.Size([1, 3, 3])}
        assert torch.equal(layer.qlayer.weights, reference.qlayer.weights)
        assert torch.equal(layer.qlayer.weights, once.qlayer.weights)
        with torch.no_grad():
            outputs, expected, single = layer(x), reference(x), once(x)
        assert outputs.shape == (2, 3)
        assert torch.equal(outputs, expected)
        assert not torch.allclose(outputs, single, atol=1e-3)

    @pytest.mark.parametrize("integer", [np.int64, np.uint8])
    def test_the_builder_takes_a_numpy_integer_as_the_count(self, integer: Any) -> None:
        x = torch.tensor([0.4, -1.1, 0.7], dtype=F64)
        weights = torch.tensor([[[0.3, -0.8, 1.2], [0.5, 0.1, -0.4], [-1.0, 0.9, 0.2]]], dtype=F64)
        build = partial(build_iqp_qnode, n_qubits=3, n_layers=1, **EXACT)
        expected = torch.stack(list(build(n_repeats=2)(x, weights)))
        outputs = torch.stack(list(build(n_repeats=integer(2))(x, weights)))
        assert torch.equal(outputs, expected)
        assert not torch.allclose(outputs, torch.stack(list(build(n_repeats=1)(x, weights))))

    def test_one_embedding_is_the_least_accepted(self) -> None:
        assert IQPEncodingLayer(2, 1, n_repeats=1, **EXACT).n_repeats == 1


# ---------------------------------------------------------------------------
# shots: the (shots, n_qubits) 64-bit samples
# ---------------------------------------------------------------------------


def most_shots(n_qubits: int) -> int:
    return MOST_BYTES // (8 * n_qubits)


def shots_message(value: object, n_qubits: int = 2) -> str:
    return (
        f"shots must be at most (2^63 - 1) // {8 * n_qubits} = {most_shots(n_qubits)}, the most "
        f"shots whose (shots, {n_qubits}) int64 samples PennyLane's simulators hold; "
        f"got {value}."
    )


def _expval_qnode(device: Any, n_qubits: int, shots: int) -> Any:
    @qml.qnode(device, diff_method=None, shots=shots)
    def circuit() -> Any:
        return [qml.expval(qml.Z(i)) for i in range(n_qubits)]

    return circuit


class TestShotsBeyondWhatTheSimulatorsHold:
    @pytest.mark.parametrize(
        ("n_qubits", "most"), [(1, 2**60 - 1), (2, 2**59 - 1), (3, 384307168202282325)]
    )
    def test_numpy_holds_the_most_samples_and_not_one_more(self, n_qubits: int, most: int) -> None:
        assert most == most_shots(n_qubits)
        shape = re.escape(f"shape ({most}, {n_qubits})")
        with pytest.raises(
            MemoryError, match=f"Unable to allocate .* {shape} and data type int64"
        ):
            np.empty((most, n_qubits), dtype=np.int64)
        with pytest.raises(ValueError, match="array is too big"):
            np.empty((most + 1, n_qubits), dtype=np.int64)

    def test_default_qubit_samples_every_wire_as_int64(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The samples are ``(shots, n_qubits)`` ``int64`` even when one wire is read out."""
        from pennylane.devices.qubit import sampling

        seen: list[tuple[tuple[int, ...], Any]] = []
        sample_state = sampling.sample_state

        def spy(*args: Any, **kwargs: Any) -> Any:
            samples = sample_state(*args, **kwargs)
            seen.append((samples.shape, samples.dtype))
            return samples

        monkeypatch.setattr(sampling, "sample_state", spy)
        layer = QuantumEncodingLayer(3, 1, readout="first", shots=7, seed=0, **SHIFT)
        with torch.no_grad():
            layer(torch.zeros(1, 3))
        assert seen == [((7, 3), np.dtype(np.int64))]

    @pytest.mark.requires_lightning
    @pytest.mark.parametrize("n_qubits", [2, 3])
    def test_lightning_holds_the_most_samples_and_not_one_more(self, n_qubits: int) -> None:
        # lightning keeps shots · (wires read out) samples in one std::vector of
        # 8-byte size_t, which holds at most (2^63 − 1) // 8 elements.
        device = qml.device("lightning.qubit", wires=n_qubits)
        most = most_shots(n_qubits)
        with pytest.raises(MemoryError, match="bad_alloc"):
            _expval_qnode(device, n_qubits, most)()
        with pytest.raises(ValueError, match=re.escape("larger than max_size()")):
            _expval_qnode(device, n_qubits, most + 1)()

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    def test_the_most_shots_reach_numpy(self, factory: Any, width: Any) -> None:
        """default.qubit draws the shots as one ``(shots,)`` array first, stating its shape."""
        most = most_shots(2)
        layer = factory(2, 1, shots=most, seed=0, **SHIFT)
        with (
            torch.no_grad(),
            pytest.raises(MemoryError, match=re.escape(f"array with shape ({most},)")),
        ):
            layer(torch.full((1, width(2)), 0.3))

    @pytest.mark.requires_lightning
    def test_the_most_shots_reach_lightning(self) -> None:
        most = most_shots(2)
        layer = QuantumEncodingLayer(
            2, 1, shots=most, device_name="lightning.qubit", diff_method="parameter-shift"
        )
        with torch.no_grad(), pytest.raises(MemoryError, match="bad_alloc"):
            layer(torch.zeros(1, 2))

    @pytest.mark.parametrize(("factory", "width"), LAYERS)
    @pytest.mark.parametrize("shots", [pytest.param(None, id="most+1"), *BEYOND])
    def test_more_shots_are_refused_naming_shots(
        self, factory: Any, width: Any, shots: Any
    ) -> None:
        shots = most_shots(2) + 1 if shots is None else shots
        with pytest.raises(ValueError, match=f"^{re.escape(shots_message(repr(shots)))}$"):
            factory(2, 1, shots=shots, **SHIFT)

    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(build_encoding_qnode, id="angle"),
            pytest.param(build_iqp_qnode, id="iqp"),
            pytest.param(build_data_reuploading_qnode, id="reuploading"),
            pytest.param(build_amplitude_qnode, id="amplitude"),
        ],
    )
    @pytest.mark.parametrize("n_qubits", [2, 3])
    def test_the_builders_refuse_them_too(
        self, builder: Callable[..., Any], n_qubits: int
    ) -> None:
        shots = most_shots(n_qubits) + 1
        message = shots_message(repr(shots), n_qubits)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            builder(n_qubits=n_qubits, n_layers=1, shots=shots, **SHIFT)

    def test_the_bound_comes_before_the_method(self) -> None:
        with pytest.raises(ValueError, match=f"^{re.escape(shots_message(repr(10**30)))}$"):
            QuantumEncodingLayer(2, 1, shots=10**30, **EXACT)

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        message = shots_message("an int of 5001 digits")
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            QuantumEncodingLayer(2, 1, shots=10**5000, **SHIFT)


# ---------------------------------------------------------------------------
# noise_trajectories: the repeat of the batch in a train-mode forward
# ---------------------------------------------------------------------------

TRAJECTORIES: dict[str, Any] = {"noise_level": 0.1, "noise_method": "trajectories", **EXACT}

#: The layers with trajectory noise, each as ``factory(noise_trajectories)``,
#: with an input of width 2 (3 for the amplitude layer, padded to 4).
NOISY = [
    pytest.param(
        lambda k: QuantumEncodingLayer(2, 1, noise_trajectories=k, **TRAJECTORIES),
        2,
        2,
        id="angle",
    ),
    pytest.param(
        lambda k: IQPEncodingLayer(2, 1, noise_trajectories=k, **TRAJECTORIES), 2, 2, id="iqp"
    ),
    pytest.param(
        lambda k: DataReuploadingLayer(2, 1, noise_trajectories=k, **TRAJECTORIES),
        2,
        2,
        id="reuploading",
    ),
    pytest.param(
        lambda k: AmplitudeEncodingLayer(2, 1, n_features=3, noise_trajectories=k, **TRAJECTORIES),
        3,
        4,
        id="amplitude-padded",
    ),
    pytest.param(
        lambda k: AnalogRydbergLayer(
            2, 1, noise_level=0.1, noise_method="trajectories", noise_trajectories=k
        ),
        2,
        2,
        id="analog-rydberg",
    ),
]


def draws_message(value: object, shape: tuple[int, ...], dtype: str, row_bytes: int) -> str:
    return (
        f"noise_trajectories must be at most (2^63 - 1) // {row_bytes} = "
        f"{MOST_BYTES // row_bytes}, the most draws whose repeat of the {shape} {dtype} inputs "
        f"torch holds; got {value}."
    )


class TestDrawsBeyondWhatTorchHolds:
    @pytest.mark.parametrize(
        ("shape", "dtype"),
        [((1, 2), torch.float32), ((1, 2), F64), ((3, 2), F64), ((1, 4), F64), ((2, 5, 3), F64)],
    )
    def test_torch_repeats_the_most_draws_and_not_one_more(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        x = torch.zeros(shape, dtype=dtype, device="meta")
        most = MOST_BYTES // (x.numel() * x.element_size())
        repeated = x.repeat_interleave(most, dim=0)
        assert repeated.shape == (shape[0] * most, *shape[1:])
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            x.repeat_interleave(most + 1, dim=0)

    @pytest.mark.parametrize(("factory", "width", "prepared"), NOISY)
    @pytest.mark.parametrize("batch", [1, 3])
    def test_the_most_draws_reach_the_repeat(
        self, factory: Any, width: int, prepared: int, batch: int
    ) -> None:
        """The bound itself reaches torch, which states the bytes of the repeat."""
        nbytes = 8 * batch * prepared
        most = MOST_BYTES // nbytes
        layer = factory(most).train()
        with pytest.raises(RuntimeError, match=f"you tried to allocate {most * nbytes} bytes"):
            layer(torch.full((batch, width), 0.3, dtype=F64))

    @pytest.mark.parametrize(("factory", "width", "prepared"), NOISY)
    @pytest.mark.parametrize("batch", [1, 3])
    @pytest.mark.parametrize("count", [pytest.param(None, id="most+1"), *BEYOND])
    def test_more_draws_are_refused_naming_noise_trajectories(
        self, factory: Any, width: int, prepared: int, batch: int, count: Any
    ) -> None:
        nbytes = 8 * batch * prepared
        count = MOST_BYTES // nbytes + 1 if count is None else count
        layer = factory(count).train()  # built: the count is used in a train-mode forward
        message = draws_message(repr(count), (batch, prepared), "float64", nbytes)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            layer(torch.full((batch, width), 0.3, dtype=F64))

    def test_the_bound_follows_the_dtype_of_the_inputs(self) -> None:
        most = MOST_BYTES // 8  # (1, 2) float32: 8 bytes per draw
        layer = QuantumEncodingLayer(2, 1, noise_trajectories=most + 1, **TRAJECTORIES).train()
        message = draws_message(repr(most + 1), (1, 2), "float32", 8)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            layer(torch.zeros(1, 2))
        layer = QuantumEncodingLayer(2, 1, noise_trajectories=most, **TRAJECTORIES).train()
        with pytest.raises(RuntimeError, match=f"you tried to allocate {8 * most} bytes"):
            layer(torch.zeros(1, 2))

    def test_a_single_sample_is_bounded_as_a_batch_of_one(self) -> None:
        most = MOST_BYTES // 16  # (2,) float64
        layer = QuantumEncodingLayer(2, 1, noise_trajectories=most, **TRAJECTORIES).train()
        with pytest.raises(RuntimeError, match=f"you tried to allocate {16 * most} bytes"):
            layer(torch.full((2,), 0.3, dtype=F64))
        layer = QuantumEncodingLayer(2, 1, noise_trajectories=most + 1, **TRAJECTORIES).train()
        message = draws_message(repr(most + 1), (2,), "float64", 16)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            layer(torch.full((2,), 0.3, dtype=F64))

    @pytest.mark.parametrize("k", [1, 4])
    def test_a_single_sample_draws_as_a_batch_of_one(self, k: int) -> None:
        layer = QuantumEncodingLayer(2, 2, noise_trajectories=k, **TRAJECTORIES).train()
        x = torch.tensor([0.4, -1.1], dtype=F64)
        torch.manual_seed(5)
        single = layer(x)
        torch.manual_seed(5)
        batch_of_one = layer(x[None])
        assert single.shape == (2,)
        assert torch.equal(single, batch_of_one[0])

    def test_the_count_takes_any_value_where_no_draw_is_repeated(self) -> None:
        """Eval mode and a noise block do not repeat the batch, so the count is not used."""
        torch.manual_seed(0)
        reference = QuantumEncodingLayer(2, 2, noise_trajectories=1, **TRAJECTORIES)
        layer = QuantumEncodingLayer(2, 2, noise_trajectories=10**30, **TRAJECTORIES)
        layer.load_state_dict(reference.state_dict())
        x = torch.tensor([[0.4, -1.1], [2.0, 0.3]], dtype=F64)
        assert torch.equal(layer.eval()(x), reference.eval()(x))
        layer.train()
        reference.train()
        with apply_depolarizing_noise(layer, 0.0), apply_depolarizing_noise(reference, 0.0):
            assert torch.equal(layer(x), reference(x))

    def test_run_with_training_noise_names_its_own_argument(self) -> None:
        layer = QuantumEncodingLayer(2, 1, **TRAJECTORIES)
        x = torch.zeros(1, 2, dtype=F64)
        message = draws_message(repr(10**30), (1, 2), "float64", 16).replace(
            "noise_trajectories", "n_trajectories", 1
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            run_with_training_noise(layer.qlayer, layer._training_noise_qnode, x, 10**30)
