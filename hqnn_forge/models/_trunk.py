"""
hqnn_forge.models._trunk
========================
The classical-encoder → quantum-layer → dropout trunk every hybrid classifier shares.

:class:`HybridBinaryClassifier`, :class:`ParallelHybridClassifier`'s quantum
branch and :class:`MulticlassHybridClassifier` all build the same trunk and
differ only in what surrounds it (the head's width, the parallel model's
classical branch).  :class:`QuantumTrunk` builds it once, so a circuit option
or a fix reaches every model at the same time, instead of the multiclass model
falling behind the binary one as it had (#226).

The trunk's modules are assigned to the model itself (``classical_encoder``,
``quantum_layer``, ``dropout``), not to a sub-module, so state-dict keys and
therefore checkpoints are unchanged.  So is the order in which they are
built, which fixes how many draws each takes from the global RNG: a seeded
model has the same weights as before the refactor.
"""

from __future__ import annotations

from typing import Any, TypedDict

import torch
import torch.nn as nn

from hqnn_forge._validation import check_int
from hqnn_forge.encoding._common import AtomRegisterLike, resolve_backend
from hqnn_forge.encoding.amplitude_embedding import AmplitudeEncodingLayer
from hqnn_forge.encoding.analog_rydberg import _DEFAULT_OMEGA_MAX, AnalogRydbergLayer
from hqnn_forge.encoding.angle_embedding import (
    DeviceName,
    DiffMethod,
    Entangler,
    QuantumEncodingLayer,
    Readout,
    RotationAxis,
)
from hqnn_forge.encoding.data_reuploading import DataReuploadingLayer
from hqnn_forge.encoding.iqp_embedding import IQPEncodingLayer
from hqnn_forge.initializers.restricted_variance import (
    block_local_init_,
    restricted_normal_init_,
)
from hqnn_forge.models.base import custom_encoder
from hqnn_forge.noise import Channel, NoiseMethod, Position
from hqnn_forge.rydberg.hamiltonian import DEFAULT_C6
from hqnn_forge.rydberg.register import AtomRegister, _finite_number

#: Constructor defaults that mark an option as "not asked for".  Both options
#: are inert outside the configuration that uses them, so a non-default value
#: there is a mistake worth naming rather than a setting to record and ignore.
DEFAULT_ENCODER_ACTIVATION = "tanh"
DEFAULT_INIT_STD = 0.1

INIT_STRATEGIES = ("restricted", "block_local", "normal")


def validate_dropout_p(dropout_p: float) -> None:
    """Raise ``ValueError`` unless ``0 <= dropout_p < 1`` (NaN refused).

    1.0 zeroes the head's input in train mode, so only the head's bias trains;
    a negative value trains with no dropout while the config records it (#404).
    """
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in [0, 1); got {dropout_p}.")


def validate_init(init_strategy: str, init_std: float) -> None:
    """Raise ``ValueError`` for an unknown ``init_strategy`` or an ``init_std`` it would ignore."""
    if init_strategy not in INIT_STRATEGIES:
        raise ValueError(
            f"init_strategy must be 'restricted', 'block_local' or 'normal'; got {init_strategy!r}."
        )
    if init_std <= 0.0:
        raise ValueError(f"init_std must be > 0; got {init_std}.")
    if init_strategy != "normal" and init_std != DEFAULT_INIT_STD:
        raise ValueError(
            f"init_std applies to init_strategy='normal' only; "
            f"'{init_strategy}' derives its own sigma from the circuit size, so "
            f"init_std={init_std} would be recorded in the config and ignored."
        )


def validate_encoder_activation(encoder_activation: str) -> None:
    """Raise ``ValueError`` unless ``encoder_activation`` is ``"tanh"`` or ``"sigmoid"``."""
    if encoder_activation not in ("tanh", "sigmoid"):
        raise ValueError(
            f"encoder_activation must be 'tanh' or 'sigmoid'; got {encoder_activation!r}."
        )


def neutral_atom_config(
    atom_register: AtomRegisterLike | None,
    blockade_radius: float | None,
    ccz: bool,
) -> tuple[list[list[float]] | None, float | None, bool]:
    """
    The ``entangler="rydberg"`` register options as primitives, for ``_config``.

    ``atom_register`` is also the register of ``encoding_type="analog"``
    (#899), stored the same way.

    The checkpoint stores the config and must load with
    ``torch.load(weights_only=True)``, so an
    :class:`~hqnn_forge.rydberg.AtomRegister` is stored as its positions in
    µm, one ``[x, y]`` list per atom in atom (wire) order, as
    :meth:`hqnn_forge.rydberg.RydbergFeatureMap.get_config` stores its
    register, and ``blockade_radius`` as a ``float``.  Both read back exactly:
    the positions are the register's ``float64`` values, and the constructor
    accepts them in place of the register.  ``None`` stays ``None`` (the
    default chain and radius).  Whether the options fit ``entangler`` and
    ``n_qubits`` is checked by the encoding layer, and for the analog
    encoding by ``QuantumTrunk._build_trunk``.

    Raises
    ------
    TypeError
        For complex or boolean positions, positions that are not real
        numbers, or a ``ccz`` that is not a ``bool``.
    ValueError
        For other positions :class:`~hqnn_forge.rydberg.AtomRegister` refuses,
        or a ``blockade_radius`` that is not a finite number ``> 0``.
    """
    positions = (
        None
        if atom_register is None
        else (
            atom_register
            if isinstance(atom_register, AtomRegister)
            else AtomRegister(atom_register)
        ).positions.tolist()
    )
    radius = (
        None
        if blockade_radius is None
        else _finite_number(blockade_radius, "blockade_radius", positive=True)
    )
    if not isinstance(ccz, bool):
        raise TypeError(f"ccz must be True or False; got {ccz!r}.")
    return positions, radius, ccz


#: The pulse options of ``encoding_type="analog"`` (#899) at the values that
#: mean "not asked for": :class:`AnalogRydbergLayer`'s own defaults, in the
#: order of its signature.  ``None`` is the layer's rule for an unset bound
#: (``√3 · omega_max``, ``π/omega_max``).
ANALOG_PULSE_DEFAULTS: dict[str, object] = {
    "c6": DEFAULT_C6,
    "interactions": True,
    "omega_max": _DEFAULT_OMEGA_MAX,
    "detuning_max": None,
    "local_detuning_max": None,
    "segment_duration": None,
}


class AnalogPulseOptions(TypedDict):
    """The pulse options of ``encoding_type="analog"`` as :func:`analog_pulse_config` stores them."""

    c6: float
    interactions: bool
    omega_max: float
    detuning_max: float | None
    local_detuning_max: float | None
    segment_duration: float | None


def analog_pulse_config(
    c6: float,
    interactions: bool,
    omega_max: float,
    detuning_max: float | None,
    local_detuning_max: float | None,
    segment_duration: float | None,
) -> AnalogPulseOptions:
    """
    The ``encoding_type="analog"`` pulse options as primitives, for ``_config``.

    The checkpoint stores the config and must load with
    ``torch.load(weights_only=True)``, so every number is stored as the
    ``float`` the layer computes with (its ``_finite_number``, which also
    takes a NumPy number) and ``interactions`` as a ``bool``; ``None`` stays
    ``None``.  The rules are :class:`AnalogRydbergLayer`'s: ``c6`` a finite
    number, the bounds and ``segment_duration`` finite numbers ``> 0`` (in
    rad/µs · µm⁶, rad/µs and µs).  Whether they fit ``encoding_type`` is
    checked by ``QuantumTrunk._build_trunk``.

    Raises
    ------
    TypeError
        For an ``interactions`` that is not a ``bool``.
    ValueError
        For a number the layer refuses, named as the argument.
    """
    if not isinstance(interactions, bool):
        raise TypeError(f"interactions must be True or False; got {interactions!r}.")

    def positive(value: float | None, name: str) -> float | None:
        return None if value is None else _finite_number(value, name, positive=True)

    return {
        "c6": _finite_number(c6, "c6"),
        "interactions": interactions,
        "omega_max": _finite_number(omega_max, "omega_max", positive=True),
        "detuning_max": positive(detuning_max, "detuning_max"),
        "local_detuning_max": positive(local_detuning_max, "local_detuning_max"),
        "segment_duration": positive(segment_duration, "segment_duration"),
    }


ENCODING_TYPES = ("angle", "iqp", "amplitude", "reuploading", "analog")


def _check_encoding_options(
    encoding_type: str,
    *,
    n_input_features: int,
    n_qubits: int,
    use_classical_encoder: bool,
    diff_method: str,
    embedding_rotation: str,
    trainable_input_scaling: bool,
    shots: int | None = None,
    device_name: str | None = None,
    requested_diff_method: str | None = None,
) -> int:
    """
    Raise ``ValueError`` for an option ``encoding_type`` cannot use; return the
    width of what enters the circuit (the classical encoder's output).

    The angle, IQP and re-uploading layers take one feature per qubit.  The
    amplitude layer takes up to ``2**n_qubits``: the classical encoder maps to
    all of them, and without it the raw features are zero-padded.

    ``diff_method`` is the resolved method; ``requested_diff_method`` and
    ``device_name``, when given, only word the error for an ``"auto"`` that
    resolved to something else.
    """
    if encoding_type not in ENCODING_TYPES:
        raise ValueError(
            f"Unsupported encoding_type: {encoding_type!r}; choose 'angle', 'iqp', "
            f"'amplitude', 'reuploading' or 'analog'."
        )
    if embedding_rotation != "X" and encoding_type in ("iqp", "amplitude", "analog"):
        name = {"iqp": "IQP", "amplitude": "amplitude", "analog": "analog"}[encoding_type]
        raise ValueError(
            f"embedding_rotation applies to encoding_type='angle' or 'reuploading' only; "
            f"{name} embedding has no rotation axis."
        )
    if trainable_input_scaling and encoding_type != "reuploading":
        raise ValueError(
            f"trainable_input_scaling applies to encoding_type='reuploading' only; the "
            f"{encoding_type} embedding uploads its inputs once."
        )
    if encoding_type == "amplitude":
        width = 2**n_qubits
        if use_classical_encoder and diff_method != "backprop":
            # The encoder is trained through the amplitudes, and PennyLane's
            # input gradient of the state preparation is NaN or silently wrong
            # under every other method (see hqnn_forge.encoding.amplitude_embedding).
            raise ValueError(
                "encoding_type='amplitude' with a classical encoder trains the encoder "
                "through the amplitude embedding, whose input gradient is only correct "
                "under diff_method='backprop' (on default.qubit); got "
                + (
                    f"diff_method='auto', which resolved to {diff_method!r}"
                    if requested_diff_method == "auto"
                    else f"diff_method={diff_method!r}"
                )
                + (
                    ", which shots require: backprop cannot run on samples.  Use "
                    "shots=None, or use_classical_encoder=False."
                    if shots is not None
                    else f" on device_name={device_name!r}.  Leave device_name='auto' "
                    "or pass device_name='default.qubit'."
                    if requested_diff_method == "auto"
                    else "."
                )
            )
        if not use_classical_encoder and not 1 <= n_input_features <= width:
            raise ValueError(
                f"Without a classical encoder (use_classical_encoder=False, and always in "
                f"FullyQuantumClassifier), encoding_type='amplitude' takes 1 to "
                f"2**n_qubits = {width} features; got n_input_features={n_input_features}."
            )
        return width
    if not use_classical_encoder and n_input_features != n_qubits:
        raise ValueError(
            f"Without a classical encoder (use_classical_encoder=False, and always in "
            f"FullyQuantumClassifier), n_input_features ({n_input_features}) must equal "
            f"n_qubits ({n_qubits}): the inputs enter the circuit as given."
        )
    return n_qubits


class QuantumTrunk(nn.Module):
    """
    Mixin for a classifier built around the shared trunk.

    A subclass validates its own options, calls :meth:`_build_trunk` where the
    trunk belongs in its construction order, adds its head, and in ``forward``
    calls :meth:`_quantum_features`.
    """

    classical_encoder: nn.Module
    quantum_layer: (
        QuantumEncodingLayer
        | IQPEncodingLayer
        | AmplitudeEncodingLayer
        | DataReuploadingLayer
        | AnalogRydbergLayer
    )
    dropout: nn.Module
    n_input_features: int
    n_qubits: int
    n_layers: int
    init_strategy: str
    init_std: float
    use_classical_encoder: bool
    encoder_activation: str
    _custom_encoder_ids: frozenset[int]
    _config: dict[str, Any] | None

    def _build_trunk(
        self,
        *,
        n_input_features: int,
        n_qubits: int,
        n_layers: int,
        use_classical_encoder: bool,
        dropout_p: float,
        device_name: DeviceName,
        diff_method: DiffMethod,
        init_strategy: str,
        encoding_type: str,
        embedding_rotation: RotationAxis,
        entangler: Entangler,
        readout: Readout,
        encoder_activation: str,
        init_std: float,
        noise_level: float,
        noise_position: Position,
        noise_method: NoiseMethod,
        noise_trajectories: int,
        classical_encoder: nn.Module | None,
        trainable_input_scaling: bool = False,
        shots: int | None = None,
        noise_channel: Channel = "depolarizing",
        seed: int | None = None,
        readout_error: tuple[float, float] | None = None,
        atom_register: AtomRegisterLike | None = None,
        blockade_radius: float | None = None,
        ccz: bool = False,
        gamma: float = 0.0,
        n_steps: int | None = None,
        c6: float = DEFAULT_C6,
        interactions: bool = True,
        omega_max: float = _DEFAULT_OMEGA_MAX,
        detuning_max: float | None = None,
        local_detuning_max: float | None = None,
        segment_duration: float | None = None,
    ) -> int:
        """
        Build ``classical_encoder``, ``quantum_layer`` and ``dropout`` on ``self``.

        A custom ``classical_encoder`` module is wrapped with the activation
        and recorded in ``_custom_encoder_ids``, so the model's classical init
        leaves it as given (it may be pretrained).

        Returns the quantum layer's readout width, which the head reads.
        Raises ``ValueError`` for an inconsistent option.
        """
        validate_dropout_p(dropout_p)
        validate_encoder_activation(encoder_activation)
        validate_init(init_strategy, init_std)
        if encoding_type != "analog" and (gamma != 0 or n_steps is not None):
            raise ValueError(
                f"gamma and n_steps apply to encoding_type='analog' only, the dephasing of its "
                f"atoms during the pulse; the {encoding_type} encoding has no pulse, so "
                f"gamma={gamma!r}, n_steps={n_steps!r} would be recorded and ignored."
            )
        pulse_options = {
            "c6": c6,
            "interactions": interactions,
            "omega_max": omega_max,
            "detuning_max": detuning_max,
            "local_detuning_max": local_detuning_max,
            "segment_duration": segment_duration,
        }
        asked = [
            f"{name}={value!r}"
            for name, value in pulse_options.items()
            if value != ANALOG_PULSE_DEFAULTS[name]
        ]
        if encoding_type != "analog" and asked:
            raise ValueError(
                f"{', '.join(asked)} appl{'ies' if len(asked) == 1 else 'y'} to "
                f"encoding_type='analog' only, the Hamiltonian and pulse bounds of its "
                f"AnalogRydbergLayer; the {encoding_type} encoding has no pulse, so "
                f"{'it' if len(asked) == 1 else 'they'} would be recorded and ignored."
            )
        # Checked here, before anything computes with it, with the layer's own
        # rule (an int >= 2 for the gate-based layers, >= 1 for the analog
        # one): NumPy arithmetic on a NumPy count stays in its type, so
        # 2**np.uint8(8) is 0 and n_qubits * n_layers wraps in the initialiser
        # (#952).  The int is what the trunk computes with, stores and records.
        n_qubits = check_int(n_qubits, "n_qubits", minimum=1 if encoding_type == "analog" else 2)
        # The same for n_layers, with the rule every layer has for it (1 or
        # more, validate_n_layers, and the analog layer's n_segments): a NumPy
        # n_layers reached restricted_normal_init_, whose n_qubits * n_layers
        # wrapped in the NumPy type, 2 * np.uint8(129) = 2 (#953).
        n_layers = check_int(n_layers, "n_layers", minimum=1)
        # And for the input width: the config kept a NumPy width, which
        # load_checkpoint (weights_only=True) refuses (#943).  A bool, which
        # was taken as one feature, and a float or negative width, which
        # failed in nn.Linear naming no argument, are refused by name.  The
        # minimum is 0, as before: 0 still builds an encoder from no features.
        n_input_features = check_int(n_input_features, "n_input_features", minimum=0)
        register: AtomRegister | None = None
        if encoding_type == "analog":
            # The analog layer has no gates: no entangler to choose, and its
            # weights are a pulse that starts from the layer's stated one.
            if entangler != "ring":
                raise ValueError(
                    f"entangler applies to the gate-based encodings only; "
                    f"encoding_type='analog' entangles through the Rydberg interaction of its "
                    f"register, so entangler={entangler!r} would be recorded and ignored."
                )
            if init_strategy != "restricted":
                raise ValueError(
                    f"init_strategy applies to the gate-based encodings only; "
                    f"encoding_type='analog' starts from the pulse Ω = Ω_max/2, Δ = 0, φ = 0 "
                    f"(AnalogRydbergLayer), so init_strategy={init_strategy!r} would be "
                    f"recorded and ignored."
                )
            if blockade_radius is not None or ccz:
                raise ValueError(
                    "blockade_radius and ccz configure entangler='rydberg' on the "
                    "gate-based encodings; encoding_type='analog' has no blockade gates "
                    "(its atoms interact through C6/r⁶ during the pulse), so they would be "
                    "recorded and ignored."
                )
            if atom_register is not None:
                # The config holds the positions (neutral_atom_config); the layer
                # takes the register, None for its default chain.
                register = (
                    atom_register
                    if isinstance(atom_register, AtomRegister)
                    else AtomRegister(atom_register)
                )
                if register.n_atoms != n_qubits:
                    raise ValueError(
                        f"atom_register has {register.n_atoms} atoms; "
                        f"encoding_type='analog' with n_qubits={n_qubits} needs one atom per "
                        f"qubit (atom i is input column i and wire i)."
                    )
        if classical_encoder is not None and not use_classical_encoder:
            raise ValueError(
                "classical_encoder replaces the built-in encoder and needs "
                "use_classical_encoder=True; use_classical_encoder=False feeds the "
                "input to the circuit directly, with no encoder at all."
            )
        # "auto" is resolved here rather than in the layer: amplitude encoding
        # behind the classical encoder needs backprop at any size, and the
        # layer alone cannot know what feeds it.
        requested_diff_method = diff_method
        device_name, diff_method = resolve_backend(
            device_name,
            diff_method,
            n_qubits,
            shots=shots,
            require_backprop=encoding_type == "amplitude" and use_classical_encoder,
        )
        width = _check_encoding_options(
            encoding_type,
            n_input_features=n_input_features,
            n_qubits=n_qubits,
            use_classical_encoder=use_classical_encoder,
            diff_method=diff_method,
            embedding_rotation=embedding_rotation,
            trainable_input_scaling=trainable_input_scaling,
            shots=shots,
            device_name=device_name,
            requested_diff_method=requested_diff_method,
        )

        self.n_input_features = n_input_features
        self._analog = encoding_type == "analog"
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.init_strategy = init_strategy
        self.use_classical_encoder = use_classical_encoder
        self.encoder_activation = encoder_activation
        self.init_std = init_std

        # ── Classical encoder ─────────────────────────────────────────────
        if classical_encoder is not None:
            self.classical_encoder = custom_encoder(
                classical_encoder, n_input_features, n_qubits, encoder_activation, width
            )
        elif use_classical_encoder:
            self.classical_encoder = nn.Sequential(
                nn.Linear(n_input_features, width),
                nn.Tanh() if encoder_activation == "tanh" else nn.Sigmoid(),
            )
        else:
            if encoder_activation != DEFAULT_ENCODER_ACTIVATION:
                raise ValueError(
                    f"encoder_activation applies with use_classical_encoder=True only; "
                    f"without the encoder the features enter the circuit as given, so "
                    f"{encoder_activation!r} would be recorded in the config and ignored."
                )
            self.classical_encoder = nn.Identity()

        # ── Quantum encoding layer ────────────────────────────────────────
        if encoding_type == "angle":
            self.quantum_layer = QuantumEncodingLayer(
                n_qubits=n_qubits,
                n_layers=n_layers,
                rotation=embedding_rotation,
                device_name=device_name,
                diff_method=diff_method,
                entangler=entangler,
                readout=readout,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
            )
        elif encoding_type == "iqp":
            self.quantum_layer = IQPEncodingLayer(
                n_qubits=n_qubits,
                n_layers=n_layers,
                n_repeats=1,
                device_name=device_name,
                diff_method=diff_method,
                entangler=entangler,
                readout=readout,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
            )
        elif encoding_type == "amplitude":
            self.quantum_layer = AmplitudeEncodingLayer(
                n_qubits=n_qubits,
                n_layers=n_layers,
                n_features=width if use_classical_encoder else n_input_features,
                device_name=device_name,
                diff_method=diff_method,
                entangler=entangler,
                readout=readout,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
            )
        elif encoding_type == "analog":
            self.quantum_layer = AnalogRydbergLayer(
                n_qubits=n_qubits,
                n_segments=n_layers,
                device_name=device_name,
                diff_method=diff_method,
                readout=readout,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                gamma=gamma,
                n_steps=n_steps,
                register=register,
                c6=c6,
                interactions=interactions,
                omega_max=omega_max,
                detuning_max=detuning_max,
                local_detuning_max=local_detuning_max,
                segment_duration=segment_duration,
            )
        else:
            self.quantum_layer = DataReuploadingLayer(
                n_qubits=n_qubits,
                n_layers=n_layers,
                rotation=embedding_rotation,
                device_name=device_name,
                diff_method=diff_method,
                trainable_input_scaling=trainable_input_scaling,
                entangler=entangler,
                readout=readout,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
            )

        # ── Dropout ───────────────────────────────────────────────────────
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self._custom_encoder_ids = frozenset(
            map(id, classical_encoder.modules()) if classical_encoder is not None else ()
        )
        # The layer checked shots and noise_trajectories (check_int, #662), and
        # the analog layer n_steps, and runs with the int a NumPy integer
        # equals, as the trunk does with n_input_features, n_qubits and
        # n_layers; the config records those ints, since load_checkpoint reads
        # it with weights_only=True, which refuses a NumPy scalar (#943).  The
        # other encodings refuse an n_steps other than None above.
        if self._config is not None:
            self._config["n_input_features"] = n_input_features
            self._config["n_qubits"] = n_qubits
            self._config["n_layers"] = n_layers
            self._config["shots"] = self.quantum_layer.shots
            self._config["noise_trajectories"] = self.quantum_layer.noise_trajectories
            if isinstance(self.quantum_layer, AnalogRydbergLayer):
                self._config["n_steps"] = self.quantum_layer.n_steps
        return self.quantum_layer.n_outputs

    # ------------------------------------------------------------------
    def _initialise_quantum_weights(self) -> None:
        """Draw the circuit weights with ``init_strategy`` (the models' classical init is their own)."""
        weights = self.quantum_layer.qlayer.weights  # dim 0: layer (variational_weight_shape)
        if getattr(self, "_analog", False):
            # Raw pulse values, not rotation angles: zero is the layer's stated
            # pulse (AnalogRydbergLayer.set_pulse is its inverse).
            with torch.no_grad():
                weights.zero_()
            return
        if self.init_strategy == "block_local":
            block_local_init_(weights.data, n_qubits=self.n_qubits)
        elif self.init_strategy == "normal":
            # The published SHNN's init: N(0, init_std²), independent of size.
            with torch.no_grad():
                weights.normal_(mean=0.0, std=self.init_std)
        else:
            restricted_normal_init_(weights.data, n_qubits=self.n_qubits, n_layers=self.n_layers)

    # ------------------------------------------------------------------
    def _quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder, angle scaling and circuit: ``x`` → ``(batch, n_outputs)`` ⟨Z⟩ values."""
        x = self.classical_encoder(x)  # (B, n_qubits)
        # Tanh output (-1, 1) → (-π, π), or sigmoid output (0, 1) → (0, π).
        # Bypassed input is already in (-π, π); scaling it again would alias
        # angles mod 2π.
        if self.use_classical_encoder:
            x = x * torch.pi
        return self.quantum_layer(x)
