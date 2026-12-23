"""
tests/test_classifier_analog_options.py
=======================================
The register, ``C6``, interactions and pulse bounds of the classifiers'
analog encoding (#899): ``atom_register``, ``c6``, ``interactions``,
``omega_max``, ``detuning_max``, ``local_detuning_max`` and
``segment_duration`` with ``encoding_type="analog"``.

Each option is checked against values obtained another way: the
:class:`~hqnn_forge.encoding.AnalogRydbergLayer` built with it, and
``scipy.linalg.expm`` of the piecewise Hamiltonian of the layer's module
docstring, built here from Kronecker products with the stated values (not
read back from the model).  The models are converted to ``float64`` before
their weights are set, so the comparisons can be tight.
"""

from __future__ import annotations

import inspect
import math
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.linalg
import torch

from hqnn_forge.circuits import rydberg_chain
from hqnn_forge.encoding import AnalogRydbergLayer
from hqnn_forge.models import (
    HybridBinaryClassifier,
    MulticlassHybridClassifier,
    ParallelHybridClassifier,
)
from hqnn_forge.models._trunk import ANALOG_PULSE_DEFAULTS
from hqnn_forge.rydberg import DEFAULT_C6, AtomRegister
from hqnn_forge.utils import checkpoint as ckpt
from hqnn_forge.utils import load_checkpoint, save_checkpoint

N_ATOMS = 3
N_SEGMENTS = 2

CLASSIFIERS = [
    pytest.param(HybridBinaryClassifier, {}, id="serial"),
    pytest.param(ParallelHybridClassifier, {}, id="parallel"),
    pytest.param(MulticlassHybridClassifier, {"n_classes": 3}, id="multiclass"),
]

#: A triangle in µm: atom 2 within 4.7 µm of both others, where the default
#: chain (0, 6 and 12 µm) has it 12 µm from atom 0.
TRIANGLE = [[0.0, 0.0], [5.0, 0.0], [2.5, 4.0]]

#: The new options and, for each, a value away from the layer's default whose
#: effect on the outputs the tests below check is not small.  ``atom_register``
#: reaches the layer as ``register``.
OPTIONS: dict[str, Any] = {
    "atom_register": TRIANGLE,
    "c6": DEFAULT_C6 / 1000,  # V/Ω_max at 6 µm: 9.25 → 0.00925
    "interactions": False,
    "omega_max": 6 * math.pi,
    "detuning_max": 30.0,
    "local_detuning_max": 5.0,
    "segment_duration": 0.4,
}

#: Raw pulse ``(u_k, v_k, w_k)`` per segment, away from 0 so that the global
#: detuning bound and the drive phases enter the outputs.
RAW = torch.tensor([[0.3, -0.4, 0.2], [-0.5, 0.6, -0.7]], dtype=torch.float64)

# Pauli matrices and n = |r⟩⟨r|, |g⟩ = |0⟩, |r⟩ = |1⟩.
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]])
N_OP = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
EYE = np.eye(2, dtype=complex)


def _inputs() -> torch.Tensor:
    """Four samples in ``(−π, π)``, ``float64``."""
    generator = torch.Generator().manual_seed(7)
    return (torch.rand(4, N_ATOMS, generator=generator, dtype=torch.float64) * 2 - 1) * math.pi


def _layer_kwargs(options: dict[str, Any]) -> dict[str, Any]:
    """The classifier options as ``AnalogRydbergLayer`` arguments."""
    kwargs = dict(options)
    if "atom_register" in kwargs:
        kwargs["register"] = AtomRegister(kwargs.pop("atom_register"))
    return kwargs


def _model(cls: type, extra: dict[str, Any], **options: Any) -> Any:
    """An analog classifier on the inputs as given, in ``float64``, holding the pulse ``RAW``."""
    model = cls(
        N_ATOMS,
        N_ATOMS,
        N_SEGMENTS,
        use_classical_encoder=False,
        encoding_type="analog",
        init_seed=0,
        **extra,
        **options,
    ).double()
    with torch.no_grad():
        model.quantum_layer.qlayer.weights.copy_(RAW)
    return model.eval()


def _layer(**kwargs: Any) -> AnalogRydbergLayer:
    layer = AnalogRydbergLayer(N_ATOMS, N_SEGMENTS, **kwargs).double()
    with torch.no_grad():
        layer.qlayer.weights.copy_(RAW)
    return layer


def _on(op: np.ndarray, i: int) -> np.ndarray:
    """``op`` on tensor factor ``i`` (atom 0 leftmost, the most significant bit)."""
    return reduce(np.kron, [op if j == i else EYE for j in range(N_ATOMS)])


def _reference_z(
    x: np.ndarray,
    *,
    positions: np.ndarray,
    c6: float,
    interactions: bool,
    omega_max: float,
    detuning_max: float,
    local_detuning_max: float,
    segment_duration: float,
) -> np.ndarray:
    """
    ``⟨Z_i⟩`` after the pulse ``RAW``, from ``scipy.linalg.expm``: shape ``(batch, N)``.

    Segment ``k``, from the layer's module docstring (ħ = 1, rad/µs, µm, µs)::

        H_k = Ω_k/2 Σ_i (cos φ_k X_i − sin φ_k Y_i) − Σ_i (Δ_k + δ_i) n_i + Σ_{i<j} V_ij n_i n_j
        Ω_k = Ω_max σ(u_k),  Δ_k = Δ_max tanh(v_k),  φ_k = w_k,  δ_i = δ_loc σ(x_i),
        V_ij = C6 / |r_i − r_j|⁶

    and ``ψ = e^(−i H_1 τ) e^(−i H_0 τ) |g…g⟩``, ``⟨Z_i⟩ = Σ_b |ψ_b|² (1 − 2 b_i)``.
    """
    raw = RAW.numpy()
    result = []
    for sample in x:
        local = local_detuning_max / (1 + np.exp(-sample))
        psi = np.zeros(2**N_ATOMS, dtype=complex)
        psi[0] = 1.0
        for u, v, w in raw:
            omega = omega_max / (1 + math.exp(-u))
            detuning = detuning_max * math.tanh(v)
            drive = math.cos(w) * PAULI_X - math.sin(w) * PAULI_Y
            h = np.zeros((2**N_ATOMS, 2**N_ATOMS), dtype=complex)
            for i in range(N_ATOMS):
                h += omega / 2 * _on(drive, i) - (detuning + local[i]) * _on(N_OP, i)
            if interactions:
                for i in range(N_ATOMS):
                    for j in range(i + 1, N_ATOMS):
                        distance = float(np.linalg.norm(positions[i] - positions[j]))
                        h += c6 / distance**6 * _on(N_OP, i) @ _on(N_OP, j)
            psi = scipy.linalg.expm(-1j * h * segment_duration) @ psi
        probabilities = np.abs(psi) ** 2
        bits = (np.arange(2**N_ATOMS)[:, None] >> (N_ATOMS - 1 - np.arange(N_ATOMS))) & 1
        result.append(probabilities @ (1 - 2 * bits))
    return np.array(result)


def _reference_options(**options: Any) -> dict[str, Any]:
    """The values every option takes, written out: the layer's defaults where not given."""
    omega_max = options.get("omega_max", 4 * math.pi)
    return {
        "positions": np.array(options.get("atom_register", [[0.0, 0.0], [6.0, 0.0], [12.0, 0.0]])),
        "c6": options.get("c6", 2 * math.pi * 862690.0),
        "interactions": options.get("interactions", True),
        "omega_max": omega_max,
        "detuning_max": options.get("detuning_max", math.sqrt(3) * omega_max),
        "local_detuning_max": options.get("local_detuning_max", math.sqrt(3) * omega_max),
        "segment_duration": options.get("segment_duration", math.pi / omega_max),
    }


def test_the_reference_defaults_are_the_layer_defaults() -> None:
    """The written-out defaults of ``_reference_options`` are the layer's own."""
    assert rydberg_chain(N_ATOMS).positions.tolist() == [[0.0, 0.0], [6.0, 0.0], [12.0, 0.0]]
    assert DEFAULT_C6 == 2 * math.pi * 862690.0
    layer = AnalogRydbergLayer(N_ATOMS, N_SEGMENTS)
    assert layer.omega_max == 4 * math.pi
    assert layer.detuning_max == layer.local_detuning_max == math.sqrt(3) * 4 * math.pi
    assert layer.segment_duration == math.pi / (4 * math.pi)


# ---------------------------------------------------------------------------
# Each option reaches the layer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
@pytest.mark.parametrize("name", list(OPTIONS))
class TestEachOption:
    def test_the_model_is_the_layer_built_with_it(
        self, cls: type, extra: dict[str, Any], name: str
    ) -> None:
        """
        The model's quantum features are those of ``AnalogRydbergLayer`` built with the
        option (outputs to rounding), and differ from the layer at its defaults.
        """
        options = {name: OPTIONS[name]}
        model = _model(cls, extra, **options)
        layer = _layer(**_layer_kwargs(options))
        x = _inputs()
        with torch.no_grad():
            features = model._quantum_features(x)
            expected = layer(x)
            default = _layer()(x)
        torch.testing.assert_close(features, expected, rtol=0, atol=1e-12)
        assert (expected - default).abs().max() > 1e-2
        if cls is not ParallelHybridClassifier:
            with torch.no_grad():
                torch.testing.assert_close(model(x), model.head(expected), rtol=0, atol=1e-12)

    def test_the_option_is_the_layer_attribute(
        self, cls: type, extra: dict[str, Any], name: str
    ) -> None:
        model = _model(cls, extra, **{name: OPTIONS[name]})
        layer = model.quantum_layer
        if name == "atom_register":
            assert layer.register.positions.tolist() == TRIANGLE
        else:
            assert getattr(layer, name) == OPTIONS[name]


@pytest.mark.parametrize("interactions", [True, False])
def test_every_option_at_once_against_expm(interactions: bool) -> None:
    """The binary model's logits ``w · ⟨Z⟩ + b`` against ``scipy.linalg.expm``."""
    options = {**OPTIONS, "interactions": interactions}
    model = _model(HybridBinaryClassifier, {}, **options)
    x = _inputs()
    with torch.no_grad():
        logits = model(x)[:, 0].numpy()
    z = _reference_z(x.numpy(), **_reference_options(**options))
    weight = model.head.weight.detach().numpy()[0]
    bias = float(model.head.bias.detach()[0])
    np.testing.assert_allclose(logits, z @ weight + bias, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model._quantum_features(x).detach().numpy(), z, rtol=0, atol=1e-10)


def test_the_defaults_against_expm() -> None:
    """Without the options the model evolves the default chain at the layer's defaults."""
    model = _model(HybridBinaryClassifier, {})
    x = _inputs()
    with torch.no_grad():
        z = model._quantum_features(x).numpy()
    np.testing.assert_allclose(
        z, _reference_z(x.numpy(), **_reference_options()), rtol=0, atol=1e-10
    )


def test_without_interactions_the_register_and_c6_do_not_enter() -> None:
    """
    ``interactions=False`` drops ``V_ij n_i n_j``: the atoms evolve independently, so the
    readout is the same on any register and at any ``C6``, bit for bit.
    """
    x = _inputs()
    with torch.no_grad():
        reference = _model(HybridBinaryClassifier, {}, interactions=False)(x)
        other = _model(
            HybridBinaryClassifier, {}, interactions=False, atom_register=TRIANGLE, c6=1.0
        )(x)
    assert torch.equal(reference, other)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
@pytest.mark.parametrize("encoding_type", ["angle", "iqp", "amplitude", "reuploading"])
@pytest.mark.parametrize("name", [name for name in OPTIONS if name != "atom_register"])
def test_the_pulse_options_apply_to_the_analog_encoding_only(
    cls: type, extra: dict[str, Any], encoding_type: str, name: str
) -> None:
    with pytest.raises(ValueError) as error:
        cls(2, 2, encoding_type=encoding_type, **extra, **{name: OPTIONS[name]})
    message = str(error.value)
    assert message.startswith(f"{name}={OPTIONS[name]!r} applies to encoding_type='analog' only")
    assert f"the {encoding_type} encoding has no pulse" in message


def test_every_pulse_option_given_is_named() -> None:
    with pytest.raises(ValueError) as error:
        HybridBinaryClassifier(2, 2, c6=1.0, interactions=False, segment_duration=0.5)
    assert str(error.value).startswith(
        "c6=1.0, interactions=False, segment_duration=0.5 apply to encoding_type='analog' only"
    )


@pytest.mark.parametrize("encoding_type", ["angle", "iqp", "amplitude", "reuploading"])
def test_the_defaults_given_explicitly_are_accepted(encoding_type: str) -> None:
    """As ``gamma=0.0``: the values of a model without the options are not a request."""
    model = HybridBinaryClassifier(
        2,
        2,
        encoding_type=encoding_type,
        c6=DEFAULT_C6,
        interactions=True,
        omega_max=4 * math.pi,
        detuning_max=None,
        local_detuning_max=None,
        segment_duration=None,
    )
    assert model.get_config()["c6"] == DEFAULT_C6


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
@pytest.mark.parametrize(
    "options",
    [{"blockade_radius": 8.0}, {"ccz": True}],
    ids=["blockade_radius", "ccz"],
)
def test_the_blockade_gate_options_are_still_refused(
    cls: type, extra: dict[str, Any], options: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="blockade_radius and ccz configure entangler='rydberg'"):
        cls(N_ATOMS, N_ATOMS, encoding_type="analog", **extra, **options)


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
def test_a_register_of_another_size_is_refused_naming_atom_register(
    cls: type, extra: dict[str, Any]
) -> None:
    with pytest.raises(
        ValueError,
        match=r"atom_register has 3 atoms; encoding_type='analog' with n_qubits=2 needs one",
    ):
        cls(2, 2, encoding_type="analog", atom_register=TRIANGLE, **extra)


@pytest.mark.parametrize(
    "options, error, match",
    [
        ({"interactions": 1}, TypeError, "interactions must be True or False; got 1"),
        ({"c6": math.nan}, ValueError, "c6 must be a finite number"),
        ({"omega_max": 0.0}, ValueError, "omega_max must be a finite number > 0"),
        ({"detuning_max": -1.0}, ValueError, "detuning_max must be a finite number > 0"),
        ({"local_detuning_max": math.inf}, ValueError, "local_detuning_max must be a finite"),
        ({"segment_duration": "0.1"}, ValueError, "segment_duration must be a finite number"),
    ],
)
def test_values_the_layer_refuses_are_refused_by_name(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        HybridBinaryClassifier(N_ATOMS, N_ATOMS, encoding_type="analog", **options)


# ---------------------------------------------------------------------------
# Config and checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
def test_get_config_stores_primitives(cls: type, extra: dict[str, Any]) -> None:
    """NumPy numbers and an ``AtomRegister`` are stored as ``float``, ``bool`` and lists."""
    model = cls(
        N_ATOMS,
        N_ATOMS,
        N_SEGMENTS,
        encoding_type="analog",
        atom_register=AtomRegister(TRIANGLE),
        c6=np.float64(OPTIONS["c6"]),
        interactions=False,
        omega_max=np.float32(18.5),
        detuning_max=np.int64(30),
        local_detuning_max=np.float64(5.0),
        segment_duration=np.float64(0.4),
        **extra,
    )
    config = model.get_config()
    stored = {name: config[name] for name in OPTIONS}
    assert stored == {
        "atom_register": TRIANGLE,
        "c6": OPTIONS["c6"],
        "interactions": False,
        "omega_max": 18.5,
        "detuning_max": 30.0,
        "local_detuning_max": 5.0,
        "segment_duration": 0.4,
    }
    for name in ("c6", "omega_max", "detuning_max", "local_detuning_max", "segment_duration"):
        assert type(stored[name]) is float, name
    assert type(stored["interactions"]) is bool
    assert all(type(value) is float for row in stored["atom_register"] for value in row)


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
def test_the_checkpoint_round_trips_the_options(
    cls: type, extra: dict[str, Any], tmp_path: Path
) -> None:
    model = _model(cls, extra, **OPTIONS, gamma=1.5, n_steps=3).float()
    path = tmp_path / "analog.pt"
    save_checkpoint(model, path)
    payload = torch.load(path, weights_only=True)
    assert {name: payload["config"][name] for name in OPTIONS} == OPTIONS
    loaded = load_checkpoint(path)
    assert loaded.get_config() == model.get_config()
    layer = loaded.quantum_layer
    assert isinstance(layer, AnalogRydbergLayer)
    assert layer.register.positions.tolist() == TRIANGLE
    assert (layer.c6, layer.interactions, layer.omega_max) == (OPTIONS["c6"], False, 6 * math.pi)
    assert (layer.detuning_max, layer.local_detuning_max, layer.segment_duration) == (
        30.0,
        5.0,
        0.4,
    )
    x = _inputs().float()
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))
    rebuilt = cls(**model.get_config())
    rebuilt.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.equal(rebuilt.eval()(x), model(x))


#: The arguments this change adds; a checkpoint written before it has none of them.
NEW_ARGS = (
    "c6",
    "interactions",
    "omega_max",
    "detuning_max",
    "local_detuning_max",
    "segment_duration",
)


def _predating(model: Any, tmp_path: Path) -> Path:
    """``model``'s checkpoint as the tree before #899 wrote it: without the new arguments."""
    path = tmp_path / "new.pt"
    save_checkpoint(model, path)
    payload = torch.load(path, weights_only=True)
    for name in NEW_ARGS:
        del payload["config"][name]
        payload["known_args"].remove(name)
    torch.save(payload, tmp_path / "old.pt")
    return tmp_path / "old.pt"


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
def test_an_analog_checkpoint_from_before_loads_as_the_layer_defaults(
    cls: type, extra: dict[str, Any], tmp_path: Path
) -> None:
    """
    Before #899 the analog encoding ran ``AnalogRydbergLayer`` on the default chain at the
    layer's defaults: the six arguments are filled with those, and the model is that layer.
    """
    model = _model(cls, extra, gamma=1.5, n_steps=3).float()
    with pytest.warns(RuntimeWarning, match="predates") as record:
        loaded = load_checkpoint(_predating(model, tmp_path))
    message = str(record[0].message)
    assert all(name in message for name in NEW_ARGS)
    assert loaded.get_config() == model.get_config()
    layer = AnalogRydbergLayer(N_ATOMS, N_SEGMENTS, gamma=1.5, n_steps=3)
    with torch.no_grad():
        layer.qlayer.weights.copy_(RAW)
    x = _inputs().float()
    with torch.no_grad():
        assert isinstance(
            loaded, HybridBinaryClassifier | ParallelHybridClassifier | MulticlassHybridClassifier
        )
        torch.testing.assert_close(loaded._quantum_features(x), layer(x), rtol=0, atol=0)
        assert torch.equal(loaded(x), model(x))


@pytest.mark.parametrize("encoding_type", ["angle", "iqp", "amplitude", "reuploading"])
def test_a_gate_checkpoint_from_before_still_loads(encoding_type: str, tmp_path: Path) -> None:
    """The legacy values are not a request for the pulse options, so no encoding refuses them."""
    torch.manual_seed(0)
    model = HybridBinaryClassifier(4, 2, encoding_type=encoding_type).eval()
    with pytest.warns(RuntimeWarning, match="predates"):
        loaded = load_checkpoint(_predating(model, tmp_path))
    x = torch.randn(3, 4)
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))


def test_the_legacy_defaults_are_the_layer_defaults_before_the_change() -> None:
    """
    The entries reproduce the analog layer of before #899, the layer's own defaults; a
    change of those defaults fails here and needs a decision (checkpoint.py).
    """
    legacy = {name: ckpt._LEGACY_DEFAULTS[name] for name in NEW_ARGS}
    assert legacy == {
        "c6": 2 * math.pi * 862690.0,
        "interactions": True,
        "omega_max": 4 * math.pi,
        "detuning_max": None,
        "local_detuning_max": None,
        "segment_duration": None,
    }
    signature = inspect.signature(AnalogRydbergLayer)
    assert legacy == {name: signature.parameters[name].default for name in NEW_ARGS}
    for name in NEW_ARGS:
        assert name not in ckpt.WEIGHT_SAFE_ARGS


@pytest.mark.parametrize("cls, extra", CLASSIFIERS)
def test_the_classifier_defaults_are_the_layer_defaults(cls: type, extra: dict[str, Any]) -> None:
    """Without the options the layer is built at its own defaults, which the refusals read."""
    layer = inspect.signature(AnalogRydbergLayer).parameters
    model = inspect.signature(cls).parameters
    assert ANALOG_PULSE_DEFAULTS == {name: layer[name].default for name in NEW_ARGS}
    assert {name: model[name].default for name in NEW_ARGS} == ANALOG_PULSE_DEFAULTS
    assert model["atom_register"].default is None and layer["register"].default is None
