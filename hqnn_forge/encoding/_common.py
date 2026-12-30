"""
hqnn_forge.encoding._common
===========================
QNode plumbing every encoding layer shares.

The type aliases of the circuit options, the variational block and its weight
shape, input checks and readout, the device factory with its fallback chain,
and the batch expansion that makes a QNode accept ``(batch, n_features)``
inputs under every differentiation method.  They lived in
``angle_embedding.py`` until #306, which is why that module still re-exports
them; import them from here in new code.
"""

from __future__ import annotations

import inspect
import logging
import math
import numbers
import os
import warnings
from collections.abc import Sequence
from typing import Literal, NoReturn, assert_never, get_args

import pennylane as qml
import torch
from pennylane.exceptions import AllocationError, DeviceError

from hqnn_forge._validation import check_int
from hqnn_forge.circuits import (
    RYDBERG_BLOCKADE_RADIUS,
    blockade_schedule,
    hardware_efficient_layer,
    neutral_atom_layer,
    rydberg_chain,
    strongly_entangling_layer,
)
from hqnn_forge.rydberg.register import AtomRegister, _finite_number, _held_count
from hqnn_forge.utils.rng import as_seed

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
RotationAxis = Literal["X", "Y", "Z"]
DiffMethod = Literal["auto", "adjoint", "parameter-shift", "backprop", "finite-diff"]
#: The simulators the fallback chain knows.  Any other PennyLane device name
#: (a plugin such as ``"qiskit.aer"``, or hardware) is accepted too, and
#: constructed exactly as given: see :func:`resolve_device`.
KnownDevice = Literal["lightning.gpu", "lightning.kokkos", "lightning.qubit", "default.qubit"]
#: The simulators :func:`resolve_device` puts on the fallback chain when their
#: backend is unavailable (``default.qubit``, the chain's end, has nowhere to
#: fall back to).  Every other name is constructed as given.
KNOWN_DEVICES: tuple[str, ...] = get_args(KnownDevice)
#: A PennyLane device name: one of :data:`KNOWN_DEVICES`, or any other.
DeviceName = str
Entangler = Literal["ring", "strongly_entangling", "brickwork", "hardware_efficient", "rydberg"]
Readout = Literal["all", "first"]
#: What ``atom_register`` accepts: an :class:`~hqnn_forge.rydberg.AtomRegister`,
#: or its positions in µm, one ``[x, y]`` row per atom (a nested sequence or a
#: tensor), as :class:`~hqnn_forge.rydberg.AtomRegister` itself takes them.
AtomRegisterLike = AtomRegister | Sequence[Sequence[float]] | torch.Tensor

#: Devices tried, in order, after the requested one fails.  Each is a strict
#: subset of the previous one's requirements: ``lightning.qubit`` needs only
#: the ``pennylane-lightning`` wheel, ``default.qubit`` ships with PennyLane.
FALLBACK_CHAIN: tuple[str, ...] = ("lightning.qubit", "default.qubit")

#: Largest circuit ``device_name="auto"`` simulates on ``default.qubit`` with
#: backprop; larger ones go to ``lightning.qubit`` with adjoint.  Measured for
#: one training step at batch 64 (``examples/benchmark_batching.py
#: --crossover``, README): backprop is 12x faster at 8 qubits and still 2.6x
#: at 12, while at 14 the two are about as fast and backprop's memory, which
#: grows fourfold per two qubits, has passed 1 GB against lightning's 21 MB.  At 13
#: backprop was still faster (0.5 s against 0.9 s) but took +526 MB against
#: +18 MB, so the switch comes one qubit early, to bound memory rather than to
#: win the last bit of speed.  Only batch 64 was measured: backprop's memory
#: also grows with the batch (scaled linearly, the +283 MB at 12 qubits would
#: be about 4.5 GB at batch 1024; not measured), so for large batches near the
#: threshold pass ``device_name="lightning.qubit"`` explicitly.  The same holds
#: for inference: ``predict_proba`` and the trainer's validation pass their
#: whole input as one batch, so at 12 qubits a 57k-row split holds a
#: (57k, 4096) complex state, about 3.7 GB per copy, until they evaluate in
#: chunks (#469).
AUTO_BACKPROP_MAX_QUBITS = 12


def resolve_backend(
    device_name: DeviceName,
    diff_method: DiffMethod,
    n_qubits: int,
    *,
    shots: int | None = None,
    require_backprop: bool = False,
) -> tuple[DeviceName, DiffMethod]:
    """
    Resolve ``"auto"`` in ``device_name`` and ``diff_method`` to concrete names.

    Anything other than ``"auto"`` is returned unchanged.  The rules:

    * **Device.**  With ``require_backprop``, or an explicit
      ``diff_method="backprop"``, ``"default.qubit"``: backprop needs it.  With
      an explicit ``"adjoint"``, ``"lightning.qubit"``, whose adjoint is the
      fast one.  Otherwise by size: ``"default.qubit"`` up to
      :data:`AUTO_BACKPROP_MAX_QUBITS` qubits, ``"lightning.qubit"`` above.
    * **Method.**  With ``shots``, ``"parameter-shift"``: the state-vector
      methods cannot run on samples (see ``validate_shots``).  Otherwise by
      the device: ``"backprop"`` on ``default.qubit`` and ``default.mixed``,
      which vectorise a batch; ``"adjoint"`` on the three lightning
      simulators in :data:`KNOWN_DEVICES`; ``"parameter-shift"`` on any other
      device (``lightning.tensor`` included, which has no adjoint), the method
      every device and hardware supports.

    The rules look at names only.  If ``"lightning.qubit"`` is chosen but not
    installed, :func:`resolve_device` still falls back to ``default.qubit``
    with its warning, and the method stays ``"adjoint"``, which
    ``default.qubit`` also supports.

    ``require_backprop`` is for amplitude encoding behind a classical encoder,
    which trains through the circuit's input gradient: only backprop gives it
    correctly (see ``hqnn_forge.encoding.amplitude_embedding``).  It only steers
    ``"auto"``; an explicit conflicting choice is the caller's to refuse.
    """
    if device_name == "auto":
        if require_backprop or diff_method == "backprop":
            device_name = "default.qubit"
        elif diff_method == "adjoint":
            device_name = "lightning.qubit"
        else:
            device_name = (
                "default.qubit" if n_qubits <= AUTO_BACKPROP_MAX_QUBITS else "lightning.qubit"
            )
    if diff_method == "auto":
        if shots is not None:
            diff_method = "parameter-shift"
        elif device_name in ("default.qubit", "default.mixed"):
            diff_method = "backprop"
        elif device_name in KNOWN_DEVICES:
            diff_method = "adjoint"
        else:
            diff_method = "parameter-shift"
    return device_name, diff_method


#: What creating a device raises when its plugin or hardware is missing:
#: ``DeviceError`` for a device name no installed plugin registers,
#: ``ImportError`` / ``OSError`` when a plugin's compiled extension or a CUDA
#: library cannot be loaded, ``RuntimeError`` when the plugin loads but finds
#: no usable GPU.  A ``RuntimeError`` about memory is not one of these: see
#: :func:`is_out_of_memory`.
DEVICE_FAILURES: tuple[type[BaseException], ...] = (
    DeviceError,
    ImportError,
    OSError,
    RuntimeError,
)


# ---------------------------------------------------------------------------
# Variational block and readout, shared by every encoding circuit
# ---------------------------------------------------------------------------


def apply_variational_layers(
    weights: torch.Tensor,
    n_qubits: int,
    n_layers: int,
    entangler: Entangler = "ring",
    layer_offset: int = 0,
    *,
    atom_register: AtomRegisterLike | None = None,
    blockade_radius: float | None = None,
    ccz: bool = False,
) -> None:
    """
    Apply the ``n_layers`` variational blocks to the current circuit.

    ``entangler`` selects the block:

    * ``"ring"`` (the library's default): CNOT ring ``CNOT(i → i+1 mod n)``,
      then ``Rot(φ, θ, ω)`` on every qubit.
    * ``"strongly_entangling"``: ``qml.StronglyEntanglingLayers``, i.e.
      ``Rot`` on every qubit **then** a CNOT ring whose range grows with the
      layer index, ``r = ℓ mod (n-1) + 1``.  This is the block the published
      SHNN uses (Schuld et al. 2020, PennyLane template).
    * ``"brickwork"``: nearest-neighbour CNOTs on the even pairs
      ``(0,1), (2,3), …``, then on the odd pairs ``(1,2), (3,4), …``, with
      no wrap-around, then ``Rot`` on every qubit.  Unlike the two cascades
      above, which carry a readout across the whole register at shallow
      depth (⟨Z_0⟩ ↦ Z_1⋯Z_{n-1} through one ring), each layer widens the
      backward light cone of a single-qubit readout by at most two qubits
      on each side, so the ⟨Z_i⟩ readouts stay local costs in the sense of
      Cerezo et al. (2021) while ``n_layers`` is small against ``n_qubits``;
      see :mod:`hqnn_forge.initializers.restricted_variance` for the
      measured gradient variance.
    * ``"hardware_efficient"``: a nearest-neighbour ``CZ(i, i+1)`` ladder,
      then ``RY(θ)`` on every qubit (Kandala et al. 2017):
      :func:`hqnn_forge.circuits.hardware_efficient_layer`.  One angle per
      qubit per layer and ``n − 1`` two-qubit gates per layer: a third of the
      parameters of the ``Rot`` blocks, with CZ native on many devices.
    * ``"rydberg"``: the blockade CZs of a neutral-atom register in their
      parallel layers, then ``Rot(φ, θ, ω)`` on every qubit:
      :func:`hqnn_forge.circuits.neutral_atom_layer` on ``atom_register`` at
      ``blockade_radius``, the same register in every layer.  By default
      (both ``None``) the register is :func:`hqnn_forge.circuits.rydberg_chain`
      ``(n_qubits)`` at :data:`~hqnn_forge.circuits.RYDBERG_BLOCKADE_RADIUS`.
      Its graph is the nearest-neighbour path, so the block is ``CZ(i, i+1)``
      for every ``i`` (no wrap-around, no CCZ) and then ``Rot``, run in
      ``min(3, n − 1)`` blockade layers (``CircuitSummary.n_blockade_layers``).
      Any other register gives CZ on the edges of its interaction graph, and
      with ``ccz=True`` a CCZ on each of its blockade triangles.  The
      register needs ``n_qubits`` atoms (atom ``i`` is wire ``i``) and a
      connected interaction graph.

    ``atom_register``, ``blockade_radius`` and ``ccz`` apply to ``"rydberg"``
    only; a value other than the default with any other ``entangler`` raises
    ``ValueError``.

    ``"ring"``, ``"strongly_entangling"``, ``"brickwork"`` and ``"rydberg"`` take ``weights``
    of shape ``(n_layers, n_qubits, 3)`` and use ``n_layers · n_qubits``
    ``Rot`` gates.  The ring and ``"strongly_entangling"`` use ``n_qubits``
    CNOTs per layer and differ in gate order and, from the second layer on, in
    which qubits the CNOTs connect; ``"brickwork"`` uses ``n_qubits - 1``.
    ``"hardware_efficient"`` takes ``(n_layers, n_qubits)``.  ``"rydberg"``
    uses ``n_qubits - 1`` CZs per layer.
    :func:`variational_weight_shape` gives the shape for each.  The ``"ring"``
    block is :func:`hqnn_forge.circuits.strongly_entangling_layer` applied per
    layer.

    ``layer_offset`` is the index of the first block within the whole ansatz,
    for circuits that interleave other gates between blocks and so apply them
    a few at a time: the ``"strongly_entangling"`` range of block ``ℓ`` is
    ``(layer_offset + ℓ) mod (n-1) + 1``, so applying the blocks one by one
    with offsets ``0 … L-1`` gives the same ranges as applying all ``L`` at
    once.  The ``"ring"``, ``"brickwork"``, ``"hardware_efficient"`` and
    ``"rydberg"`` blocks do not depend on the layer index.
    """
    register, radius, ccz = resolve_neutral_atom_options(
        n_qubits, entangler, atom_register, blockade_radius, ccz
    )
    if entangler == "strongly_entangling":
        # A single wire has no CNOT partner: leave the ranges to the template,
        # which uses 0 there instead of dividing by n - 1 = 0.
        ranges = (
            [(layer_offset + layer) % (n_qubits - 1) + 1 for layer in range(n_layers)]
            if n_qubits > 1
            else None
        )
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits), ranges=ranges)
        return
    _check_entangler(entangler)
    for layer in range(n_layers):
        if entangler == "ring":
            # CNOT ring (last qubit → first), then Rot(φ, θ, ω) on every qubit
            strongly_entangling_layer(weights[layer], n_qubits)
        elif entangler == "hardware_efficient":
            # CZ ladder, then RY(θ) on every qubit
            hardware_efficient_layer(weights[layer], n_qubits)
        elif entangler == "rydberg":
            # Blockade CZs (and CCZs) in parallel layers, then Rot(φ, θ, ω) on
            # every atom; the same register in every layer (#418, #644)
            neutral_atom_layer(
                weights[layer],
                neutral_atom_register(n_qubits, register),
                neutral_atom_radius(radius),
                ccz=ccz,
            )
        elif entangler == "brickwork":
            # Brickwork: even nearest-neighbour pairs, then odd ones
            for start in (0, 1):
                for qubit in range(start, n_qubits - 1, 2):
                    qml.CNOT(wires=[qubit, qubit + 1])
            # Per-qubit SU(2) rotation block
            for qubit in range(n_qubits):
                qml.Rot(
                    weights[layer, qubit, 0],  # φ
                    weights[layer, qubit, 1],  # θ
                    weights[layer, qubit, 2],  # ω
                    wires=qubit,
                )
        else:
            assert_never(entangler)


def variational_weight_shape(
    entangler: Entangler, n_qubits: int, n_layers: int
) -> tuple[int, ...]:
    """
    Shape of the ``weights`` tensor :func:`apply_variational_layers` reads for ``entangler``.

    The one place an encoder's variational weight shape is defined: every
    encoding layer registers its ``weights`` with this shape.  Dim 0 is always
    the layer index, which :func:`~hqnn_forge.initializers.block_local_init_`
    and the diagnostics' ``n_layers`` fallback rely on: ``(n_layers, n_qubits,
    3)`` for the ``Rot`` blocks (``"ring"``, ``"strongly_entangling"``,
    ``"brickwork"``, ``"rydberg"``), ``(n_layers, n_qubits)`` for the ``RY`` of
    ``"hardware_efficient"``.

    **The most layers** (#895).  ``TorchLayer`` creates the weights with
    ``torch.Tensor(*shape)``, in torch's default dtype, which is a
    floating-point type of at most 8 bytes (``float64``; torch refuses a
    complex or integer default).  Each layer holds ``a = 3 n_qubits`` angles
    (``a = n_qubits`` for ``"hardware_efficient"``), so ``8 a`` bytes, and
    torch holds at most ``(2^63 − 1) // (8 a)`` layers: it counts a tensor's
    bytes in ``int64`` and refuses a size whose count overflows (``Storage size
    calculation overflowed``), or one beyond ``int64`` (``Overflow when
    unpacking long long``), naming no argument.  An integer ``n_layers``
    above that is refused here, where every encoding layer takes the shape
    of its weights, naming ``n_layers``.  The input scaling of
    :class:`~hqnn_forge.encoding.DataReuploadingLayer`, ``(n_layers,
    n_qubits)`` at most, never holds more.  At the bound itself torch is
    reached and refuses to allocate, stating the bytes; with a ``float32``
    default the weights take half as many bytes, but no count near the bound
    can be allocated either way.  A count that is not an integer, or one
    below 1, is refused before this, by ``validate_n_layers``
    in ``hqnn_forge.encoding._common``, which every builder calls (#920).

    Raises
    ------
    ValueError
        For an unknown ``entangler``, or an ``n_layers`` above
        ``(2^63 − 1) // (8 a)``.
    """
    _check_entangler(entangler)
    shape: tuple[int, ...]
    if (
        entangler == "ring"
        or entangler == "strongly_entangling"
        or entangler == "brickwork"
        or entangler == "rydberg"
    ):
        shape = (n_layers, n_qubits, 3)
    elif entangler == "hardware_efficient":
        shape = (n_layers, n_qubits)
    else:
        assert_never(entangler)
    if isinstance(n_layers, numbers.Integral) and not isinstance(n_layers, bool):
        per_layer = shape[1:]
        _held_count(
            int(n_layers),
            n_layers,
            "n_layers",
            8 * math.prod(per_layer),
            f"layers whose (n_layers, {', '.join(map(str, per_layer))}) float64 weights",
        )
    return shape


def validate_circuit_options(
    n_qubits: int,
    entangler: Entangler,
    readout: Readout,
    rotation: RotationAxis | None = None,
    *,
    atom_register: AtomRegisterLike | None = None,
    blockade_radius: float | None = None,
    ccz: bool = False,
) -> None:
    """
    Raise ``ValueError`` for an ``entangler``, ``readout`` or (if given)
    ``rotation`` outside the allowed values, or for an ``atom_register``,
    ``blockade_radius`` or ``ccz`` that does not fit: a register without
    ``n_qubits`` atoms or whose interaction graph is not connected, a radius
    that is not a finite number ``> 0``, or any of the three with an
    ``entangler`` other than ``"rydberg"`` (``TypeError`` for a ``ccz`` that
    is not a ``bool``).

    The encoding builders call this eagerly: ``qml.AngleEmbedding`` only
    rejects the axis when the circuit first runs, which is a forward pass away
    from the constructor that was given it -- and past get_config and a
    checkpoint.  The same holds for a register whose graph is disconnected,
    which :func:`~hqnn_forge.circuits.blockade_schedule` would only refuse
    when the circuit is first recorded.
    """
    readout_wires(n_qubits, readout)
    _check_entangler(entangler)
    if rotation is not None and rotation not in ("X", "Y", "Z"):
        raise ValueError(f"rotation must be 'X', 'Y' or 'Z'; got {rotation!r}.")
    resolve_neutral_atom_options(n_qubits, entangler, atom_register, blockade_radius, ccz)


def resolve_neutral_atom_options(
    n_qubits: int,
    entangler: str,
    atom_register: AtomRegisterLike | None = None,
    blockade_radius: float | None = None,
    ccz: bool = False,
) -> tuple[AtomRegister | None, float | None, bool]:
    """
    Check the ``atom_register``, ``blockade_radius`` and ``ccz`` options and return them normalised.

    They describe the register ``entangler="rydberg"`` runs on (#644), and
    ``None`` means the default of #418: ``atom_register=None`` is
    :func:`~hqnn_forge.circuits.rydberg_chain` ``(n_qubits)``,
    ``blockade_radius=None`` is
    :data:`~hqnn_forge.circuits.RYDBERG_BLOCKADE_RADIUS`, and the two default
    independently of each other.  Positions and radius are in µm.

    Checks, in order:

    * With any ``entangler`` but ``"rydberg"``, all three must be at their
      defaults (``None``, ``None``, ``False``): the other blocks have no
      register, so a value would be recorded in a config and ignored.
    * ``atom_register`` is anything :class:`~hqnn_forge.rydberg.AtomRegister`
      accepts, and has exactly ``n_qubits`` atoms: atom ``i`` is wire ``i``,
      and every wire of the circuit needs an atom.
    * ``blockade_radius`` is a finite number ``> 0``.
    * ``ccz`` is a ``bool`` (``TypeError`` otherwise).
    * The interaction graph of the effective register at the effective radius
      connects every atom (:func:`~hqnn_forge.circuits.blockade_schedule`
      raises otherwise, naming the atoms cut off).

    Returns
    -------
    tuple
        ``(atom_register, blockade_radius, ccz)``: an
        :class:`~hqnn_forge.rydberg.AtomRegister` or ``None``, a ``float`` or
        ``None``, and a ``bool``.  ``None`` stays ``None``, so a layer or a
        config records only what was asked for.

    Raises
    ------
    TypeError
        If ``atom_register`` holds complex or boolean values or something
        other than real numbers, or ``ccz`` is not a ``bool``.
    ValueError
        For any other check above that fails, and for positions
        :class:`~hqnn_forge.rydberg.AtomRegister` refuses.
    """
    if entangler != "rydberg":
        given = [
            name
            for name, value, default in (
                ("atom_register", atom_register, None),
                ("blockade_radius", blockade_radius, None),
                ("ccz", ccz, False),
            )
            if value is not default
        ]
        if given:
            raise ValueError(
                f"{', '.join(given)} {'apply' if len(given) > 1 else 'applies'} to "
                f"entangler='rydberg' only; got entangler={entangler!r}, which has no atom "
                f"register, so {'they' if len(given) > 1 else 'it'} would be recorded and ignored."
            )
        return None, None, False
    register = (
        None
        if atom_register is None
        else atom_register
        if isinstance(atom_register, AtomRegister)
        else AtomRegister(atom_register)
    )
    if register is not None and register.n_atoms != n_qubits:
        raise ValueError(
            f"atom_register has {register.n_atoms} atoms, but entangler='rydberg' puts atom i "
            f"on wire i and needs one atom per qubit: n_qubits={n_qubits}."
        )
    radius = (
        None
        if blockade_radius is None
        else _finite_number(blockade_radius, "blockade_radius", positive=True)
    )
    if not isinstance(ccz, bool):
        raise TypeError(f"ccz must be True or False; got {ccz!r}.")
    # Raises for a disconnected graph, naming the atoms cut off from atom 0
    blockade_schedule(neutral_atom_register(n_qubits, register), neutral_atom_radius(radius))
    return register, radius, ccz


def neutral_atom_register(n_qubits: int, atom_register: AtomRegister | None) -> AtomRegister:
    """The register ``entangler="rydberg"`` runs on: ``atom_register``, or ``rydberg_chain(n_qubits)``."""
    return rydberg_chain(n_qubits) if atom_register is None else atom_register


def neutral_atom_repr(layer: object) -> str:
    """The ``extra_repr`` fragment of the neutral-atom options a layer was given, if any."""
    options = ""
    register = getattr(layer, "atom_register", None)
    if register is not None:
        options += f", atom_register={register.positions.tolist()}"
    radius = getattr(layer, "blockade_radius", None)
    if radius is not None:
        options += f", blockade_radius={radius!r}"
    if getattr(layer, "ccz", False):
        options += ", ccz=True"
    return options


def neutral_atom_radius(blockade_radius: float | None) -> float:
    """The blockade radius in µm: ``blockade_radius``, or :data:`~hqnn_forge.circuits.RYDBERG_BLOCKADE_RADIUS`."""
    return RYDBERG_BLOCKADE_RADIUS if blockade_radius is None else blockade_radius


def _check_entangler(entangler: str) -> None:
    if entangler not in get_args(Entangler):
        raise ValueError(
            f"entangler must be one of {', '.join(map(repr, get_args(Entangler)))}; "
            f"got {entangler!r}."
        )


def check_inputs(x: torch.Tensor, expected: int, name: str = "n_qubits", hint: str = "") -> None:
    """
    Raise ``ValueError`` unless ``x`` has ``expected`` features and is finite.

    The shared check of every encoding layer's ``prepare_inputs``.  A NaN or
    ±inf angle is simulated without error and gives NaN outputs, so it is
    refused here, where ``forward`` and :mod:`hqnn_forge.kernels` both see it.
    ``hint`` is appended to the width message.
    """
    if x.shape[-1] != expected:
        raise ValueError(
            f"Input feature dimension {x.shape[-1]} does not match {name}={expected}.{hint}"
        )
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Encoding layer inputs contain NaN or ±inf.")


def readout_wires(n_qubits: int, readout: Readout = "all") -> list[int]:
    """Wires measured in ⟨Z⟩: every qubit (``"all"``) or qubit 0 only (``"first"``)."""
    if readout == "all":
        return list(range(n_qubits))
    if readout == "first":
        return [0]
    raise ValueError(f"readout must be 'all' or 'first'; got {readout!r}.")


def measure_z(n_qubits: int, readout: Readout = "all") -> list[qml.measurements.ExpectationMP]:
    """``[⟨Z_i⟩ for i in readout_wires(...)]``: the circuit's return value."""
    return [qml.expval(qml.PauliZ(i)) for i in readout_wires(n_qubits, readout)]


# ---------------------------------------------------------------------------
# Device factory — graceful fallback down to default.qubit
# ---------------------------------------------------------------------------


def is_out_of_memory(exc: BaseException) -> bool:
    """
    Whether a device-creation failure is the state vector not fitting.

    Every backend in the chain allocates the same ``2**n_qubits`` amplitudes,
    so falling back cannot help and would only move the allocation from GPU
    memory to host memory, where it can get the process killed instead of
    raising.  The lightning plugins raise a bare ``RuntimeError`` naming
    memory.  :class:`~pennylane.exceptions.AllocationError` is accepted too,
    as a precaution: PennyLane raises it for dynamically allocated wires, not
    for device creation.
    """
    return isinstance(exc, AllocationError) or (
        isinstance(exc, RuntimeError) and "memory" in str(exc).lower()
    )


#: Backends that failed to initialise in this process, with the failure.  A
#: failed plugin import is not cached by Python, and a CUDA library load or a
#: GPU probe is slow, so every layer built with the same device_name would
#: otherwise repeat them -- and warn again.  Out-of-memory failures are never
#: recorded: they depend on n_qubits and are raised, not fallen back from.
_FAILED_BACKENDS: dict[str, BaseException] = {}

#: The hqnn_forge package directory, for attributing warnings to user code.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reset_device_fallback() -> None:
    """
    Forget the backends that failed to initialise, so the next layer tries
    them again -- e.g. after installing a plugin in a running session.
    """
    _FAILED_BACKENDS.clear()


def _stacklevel_outside_package() -> int:
    """
    ``stacklevel`` that attributes a warning issued by the caller of this
    function to the first frame outside ``hqnn_forge``: the user's own call,
    however deep the layer or classifier constructors that led here.
    (``warnings.warn(skip_file_prefixes=...)`` does this from Python 3.12 on;
    the floor is 3.11.)
    """
    frame = inspect.currentframe()
    frame = frame.f_back if frame is not None else None  # the function that warns
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PACKAGE_DIR + os.sep
    ):
        frame = frame.f_back
        level += 1
    return level


SHOT_FREE_METHODS = ("adjoint", "backprop", "finite-diff")


def validate_positive_int(value: object, name: str) -> None:
    """
    Raise ``ValueError`` naming ``name`` unless ``value`` is an integer of at least 1.

    The lower end of a count of a gate-model encoding layer: ``n_layers``
    (:func:`validate_n_layers`) and the IQP layer's ``n_repeats`` (#933); and
    of the width of :class:`~hqnn_forge.models.ParallelHybridClassifier`'s
    classical branch, ``classical_hidden_dim`` (#942).  A
    Python or NumPy integer (``numbers.Integral``) is a count; a ``bool`` is a
    flag, not a count, and is refused, as for ``shots`` and
    ``noise_trajectories``: ``n_repeats must be a positive int; got 0.``  The
    rule and the message are :func:`~hqnn_forge._validation.check_int`'s,
    the one rule for every count of the package (#662).
    """
    check_int(value, name, minimum=1)


def validate_n_layers(n_layers: int) -> None:
    """
    Raise ``ValueError`` unless ``n_layers`` is an integer of at least 1.

    The lower end of the ``n_layers`` range of every gate-model encoding layer
    (#920), checked by its builder before the circuit or its weights are made.
    :class:`~hqnn_forge.encoding.DataReuploadingLayer` uploads once per layer.
    The single-upload layers refuse 0 as well, where torch built them with
    ``(0, n_qubits, 3)`` weights and only the embedding ran: the default
    :class:`~hqnn_forge.encoding.IQPEncodingLayer` (``n_repeats=1``) then
    measures ``⟨Z_i⟩`` on ``D(x) H^{⊗n} |0…0⟩`` with ``D(x)`` diagonal, which
    is 0 for every input, the constant layer ``rotation="Z"`` is refused for;
    ``circuit_summary`` and ``gradient_variance`` find no weights to read; and
    noiselessly the fidelity kernel is the same as at 1, since the ansatz
    cancels in it (:mod:`hqnn_forge.kernels`).  A Python or NumPy integer
    (``numbers.Integral``) is a count, as it was before; a ``bool`` is a flag,
    not a count, and is refused, as for ``shots`` and ``noise_trajectories``.
    Before this check torch refused a float, a ``bool`` or ``None`` in
    ``TorchLayer`` with a ``TypeError`` naming no argument, and a negative count
    with ``Trying to create tensor with negative dimension``.  The upper end is
    :func:`variational_weight_shape`'s.  The check is
    :func:`validate_positive_int`'s.
    """
    validate_positive_int(n_layers, "n_layers")


def validate_shots(
    shots: int | None, diff_method: str, *, n_qubits: int | None = None
) -> int | None:
    """
    ``shots`` as a plain ``int`` or ``None``; ``ValueError`` unless it is
    ``None`` or a positive integer usable with ``diff_method`` (and, given
    ``n_qubits``, at most the bound below).

    A Python or NumPy integer is a shot count and is returned as the ``int``
    it equals, which the caller passes on to PennyLane (which refuses a
    NumPy integer); a ``bool``, a float or anything else is refused with
    ``shots must be None or a positive int; got 0.``, by
    :func:`~hqnn_forge._validation.check_int` (#662).  Before #662 a NumPy
    integer was refused here, where every other count took it.

    ``shots=None`` gives exact expectation values.  A finite shot count samples
    them, as hardware does, and rules out ``adjoint`` and ``backprop``: both
    differentiate the simulator's state vector, which sampling does not give
    (PennyLane refuses even the forward pass).  It rules out ``finite-diff``
    too: a difference quotient with a step ``h`` near 1e-7 divides the shot
    noise of each expectation value by ``h``, so its gradients are noise of
    order ``1 / (h·sqrt(shots))`` -- about 1e6 at 1000 shots against an exact
    value of order 1 -- and training silently diverges.  ``parameter-shift``
    shifts by π/2 and stays unbiased; it is also the method that runs on
    hardware.

    **The most shots** (#895).  A sampled run on ``n`` wires keeps its
    samples in one array of 8-byte integers, ``shots`` times the wires
    sampled: ``default.qubit`` returns a ``(shots, n)`` ``int64`` NumPy array
    of every wire, whichever are read out, and ``lightning.qubit`` fills one
    ``std::vector`` of ``size_t`` with ``shots`` times the wires read out,
    ``n`` at most.  NumPy and ``std::vector`` both refuse more than
    ``2^63 − 1`` bytes, so they hold at most ``(2^63 − 1) // (8 n)`` shots.
    Every builder passes ``n_qubits``, and a count above that is refused
    here, naming ``shots``.  Above it the run failed naming no argument:
    ``lightning.qubit`` refused a vector "larger than max_size()", crashed
    the process, with every wire read out, at counts from ``⌈2^64 / n⌉`` on
    (``n ≥ 2``) whose product with ``n`` wraps around to a size it can
    allocate (``2^63`` on two wires wraps to 0; ``3 · 2^62`` wraps to
    ``2^63`` and is refused again, ``2^63 + 2^58`` to ``2^59``, which fails
    to allocate), and refused ``2^64`` and more with a ``TypeError``;
    ``default.qubit`` draws a ``(shots,)`` ``float64`` array first, which
    NumPy refuses as "too big" from ``2^60`` and cannot convert beyond
    ``int64``.  At the bound both are reached and fail to allocate, NumPy
    stating the shape of its draw.  The bound applies on every device; none
    but these two was measured.
    """
    count = check_int(shots, "shots", minimum=1, allow_none=True)
    if count is None:
        return None
    if n_qubits is not None:
        _held_count(
            count,
            shots,
            "shots",
            8 * n_qubits,
            f"shots whose (shots, {n_qubits}) int64 samples",
            holder="PennyLane's simulators hold",
        )
    if diff_method in SHOT_FREE_METHODS:
        raise ValueError(
            f"shots={count} samples the expectation values, and diff_method="
            f"{diff_method!r} needs exact ones ("
            + (
                "its tiny step divides the shot noise into the gradient"
                if diff_method == "finite-diff"
                else "it differentiates the exact state vector"
            )
            + "); use diff_method='parameter-shift', the method that also runs on hardware."
        )
    return count


def _raise_device_samples(device_name: str, *, finite_shots: int | None = None) -> NoReturn:
    reason = (
        f"has finite shots ({finite_shots})"
        if finite_shots is not None
        else "does not support analytic execution"
    )
    raise ValueError(
        f"Device {device_name!r} {reason}, but "
        "shots=None was requested. This device samples, so pass shots= and "
        "diff_method='parameter-shift'."
    )


def validate_device_shots(device: qml.devices.Device, shots: int | None) -> None:
    """
    Raise ``ValueError`` if *device* only samples or has finite shots but *shots* is ``None``.

    A real sampling device (hardware, ``"qiskit.remote"``, sampling plugins, ...)
    cannot return exact expectation values and fails at the first forward pass when
    given ``shots=None``, whichever exact method it runs under.  Raising at
    construction with an informative message guides users to pass explicit
    ``shots`` and ``diff_method='parameter-shift'``.

    The device's own preprocessing decides: a small ``expval(Z)`` tape on its
    first wire is compiled once with ``shots=None`` and once with finite shots.
    If only the analytic compile fails, the device is sampling-only, whatever
    the exception type.  If both fail, or the pipeline cannot be built, the
    probe has nothing to say about shots and the layer is built as before.
    """
    if shots is not None:
        return

    # Device-level shots, while PennyLane still supports them
    dev_shots = getattr(device, "shots", None)
    total_shots = getattr(dev_shots, "total_shots", dev_shots)
    if total_shots is not None:
        _raise_device_samples(device.name, finite_shots=total_shots)

    try:
        pipeline, _ = device.preprocess()
    except Exception:  # noqa: BLE001 - unexpected device errors must not block layer construction
        return

    def compiles(probe_shots: int | None) -> bool:
        wire = device.wires[0] if device.wires else 0
        tape = qml.tape.QuantumScript([], [qml.expval(qml.Z(wire))], shots=probe_shots)
        try:
            pipeline([tape])
        except Exception:  # noqa: BLE001 - comparing the two probes tells why one failed
            return False
        return True

    if compiles(None) or not compiles(100):
        # Analytic execution works, or the device rejects the probe for another reason
        return

    # The same tape compiles with shots but not without: the device is sampling-only
    _raise_device_samples(device.name)


def shots_repr(shots: int | None, seed: int | None = None) -> str:
    """The ``extra_repr`` fragment for a shot count and device seed; empty for neither."""
    return ("" if shots is None else f", shots={shots}") + (
        "" if seed is None else f", seed={seed}"
    )


def validate_seed(seed: int | None) -> int | None:
    """
    ``seed`` as a plain ``int`` (or ``None``), for a device's ``seed`` argument.

    NumPy integers are accepted and converted, as for ``init_seed`` (see
    :func:`~hqnn_forge.utils.rng.as_seed`, which raises ``TypeError`` for
    any other type, ``bool`` included).  NumPy's generators, which
    PennyLane's simulators use, take no negative seed, so a negative one
    raises ``ValueError``.
    """
    seed = as_seed(seed, "seed")
    if seed is not None and seed < 0:
        raise ValueError(f"seed must be None or a non-negative int; got {seed!r}.")
    return seed


def _device_takes_seed(device_name: DeviceName) -> bool:
    """Whether the registered device constructor explicitly declares ``seed``."""
    entry = qml.plugin_devices.get(device_name)
    if entry is None:
        return False
    try:
        device_class = entry.load()
    except DEVICE_FAILURES:
        return False
    return "seed" in inspect.signature(device_class.__init__).parameters


def backend_repr(qlayer: qml.qnn.TorchLayer) -> str:
    """
    The ``extra_repr`` fragment naming the device and method the QNode runs on.

    These are the names after ``"auto"`` and the fallback chain are resolved,
    which ``get_config`` does not record (it keeps ``"auto"``).
    """
    qnode = qlayer.qnode
    return f", device={qnode.device.name!r}, diff_method={qnode.diff_method!r}"


def resolve_device(
    device_name: DeviceName, n_qubits: int, *, seed: int | None = None
) -> qml.devices.Device:
    """
    Create *device_name*, falling back along :data:`FALLBACK_CHAIN` when a
    backend is not installed or has no usable hardware.

    A backend that fails is remembered for the rest of the process: later
    layers skip it without trying again, and its ``RuntimeWarning`` is issued
    once, not once per layer (:func:`reset_device_fallback` forgets them).
    The warning is attributed to the first frame outside ``hqnn_forge`` --
    the user's call -- whichever layer or classifier constructor led here.

    The chain is ``requested → lightning.qubit → default.qubit``; entries at
    or before the requested device are skipped, so ``lightning.qubit`` falls
    straight to ``default.qubit`` and ``default.qubit`` has no fallback.

    Only the four simulators in :data:`KNOWN_DEVICES` enter the chain.  Any
    other name -- a PennyLane plugin device or hardware -- is constructed exactly as
    given, and PennyLane's error surfaces if it cannot be: a typo such as
    ``"default.qbit"`` raises rather than quietly running on another
    simulator.

    Parameters
    ----------
    device_name:
        Preferred PennyLane device string.  ``"lightning.gpu"`` (cuQuantum,
        NVIDIA) and ``"lightning.kokkos"`` (Kokkos: OpenMP on the PyPI wheel,
        CUDA/HIP when built from source) are the accelerated backends; see
        the README for their prerequisites.
    n_qubits:
        Number of qubits to allocate.
    seed:
        Seed of the device's own random generator, which draws the shot
        samples.  The seed, including ``None``, is passed only when the
        registered device constructor explicitly declares a ``seed``
        parameter.  ``None`` lets supported devices create an unseeded private
        generator, without drawing from NumPy's global RNG.  Neither
        ``torch.manual_seed`` nor ``numpy.random.seed`` controls it: pass
        ``seed`` for repeatable shot-based results.  Devices without an
        explicit ``seed`` parameter do not receive it; use their own seeding
        option instead.  See ``validate_seed``.

    Returns
    -------
    qml.devices.Device
        An initialised PennyLane device ready for QNode attachment.

    Raises
    ------
    DeviceError
        If ``device_name`` is outside :data:`KNOWN_DEVICES` and no installed
        plugin registers it, e.g. a typo.  A plugin that registers the name
        but cannot construct the device raises its own exception.
    RuntimeError
        If the state vector does not fit in memory: the lightning plugins
        raise one naming memory (see :func:`is_out_of_memory`), which is
        raised rather than fallen back from.
    RuntimeWarning
        If a warnings-as-errors filter is active: the warning a fallback
        issues is raised instead of falling back.
    Exception
        Any other error constructing a device in the chain, which is raised
        at that step, and the last backend's own error if every step fails;
        ``default.qubit`` has no dependencies, so the latter means PennyLane
        itself is broken.

    Warns
    -----
    UserWarning
        After successful construction, if a non-``None`` seed is not forwarded
        because the device constructor does not explicitly declare a ``seed``
        parameter.
    """
    seed = validate_seed(seed)
    if device_name not in KNOWN_DEVICES:
        takes_seed = _device_takes_seed(device_name)
        kwargs: dict[str, object] = {"seed": seed} if takes_seed else {}
        dev = qml.device(device_name, wires=n_qubits, **kwargs)
        if seed is not None and not takes_seed:
            warnings.warn(
                f"The seed was not forwarded to device '{device_name}'; "
                "use its own seeding option instead.",
                UserWarning,
                stacklevel=_stacklevel_outside_package(),
            )
        logger.debug("Quantum device initialised: %s (%d qubits)", device_name, n_qubits)
        return dev
    start = FALLBACK_CHAIN.index(device_name) + 1 if device_name in FALLBACK_CHAIN else 0
    candidates = [device_name, *FALLBACK_CHAIN[start:]]
    last = len(candidates) - 1
    for attempt, name in enumerate(candidates):
        if attempt < last and name in _FAILED_BACKENDS:
            # Already failed and warned about in this process: go straight on.
            logger.debug("Skipping %s, which failed before: %r", name, _FAILED_BACKENDS[name])
            continue
        takes_seed = _device_takes_seed(name)
        kwargs = {"seed": seed} if takes_seed else {}
        try:
            dev = qml.device(name, wires=n_qubits, **kwargs)
        except DEVICE_FAILURES as exc:
            if attempt == last or is_out_of_memory(exc):
                raise
            fallback = candidates[attempt + 1]
            hint = (
                "  Install pennylane-lightning for adjoint differentiation support and "
                "significantly faster simulation."
                if fallback == "default.qubit"
                else ""
            )
            warnings.warn(
                f"Could not initialise '{name}' ({type(exc).__name__}: {exc}).  "
                f"Falling back to '{fallback}'.{hint}",
                RuntimeWarning,
                stacklevel=_stacklevel_outside_package(),
            )
            # Recorded only once warned: if a warnings-as-errors filter turns
            # the warning into an exception, the next build must try (and
            # raise) again rather than fall back silently.
            _FAILED_BACKENDS[name] = exc
            continue
        if attempt:
            logger.info("Quantum device fell back from %s to %s", device_name, name)
        if seed is not None and not takes_seed:
            warnings.warn(
                f"The seed was not forwarded to device '{name}'; "
                "use its own seeding option instead.",
                UserWarning,
                stacklevel=_stacklevel_outside_package(),
            )
        logger.debug("Quantum device initialised: %s (%d qubits)", name, n_qubits)
        return dev
    raise AssertionError("unreachable: the fallback chain always ends in a raise or a return")


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def expand_batch_dimension(qnode: qml.QNode, diff_method: str) -> qml.QNode:
    """
    Make *qnode* accept a batched ``inputs`` tensor of shape ``(batch, n_qubits)``
    under every supported differentiation method.

    A 2-D ``inputs`` reaches the circuit as a *broadcasted* tape: one tape whose
    embedding gates carry a batch of angles.  How that is executed depends on
    ``diff_method``:

    * ``"backprop"`` differentiates through the simulator, which handles the
      batch natively as one vectorised state-vector evolution.  This is the fast
      path and the tape is left broadcasted.
    * Every other method (``"adjoint"``, ``"parameter-shift"``,
      ``"finite-diff"``) is a gradient *transform* on the tape, and the
      parameter-shift and finite-difference transforms refuse a broadcasted
      tape when the gradient with respect to the broadcasted parameters is
      requested -- which is exactly the case when a classical encoder upstream
      needs input gradients.  For these the tape is split into one tape per
      sample *before* the gradient transform sees it, so each tape is
      unbroadcasted and the whole batch is still handed to the device as a
      single list of tapes.  ``lightning.qubit``'s adjoint path once
      mis-shaped results for broadcast two-qubit rotations; with PennyLane
      0.45 it returns them correctly, but it has no vectorised path to gain:
      its own preprocessing applies ``broadcast_expand`` too, so a broadcast
      tape is split into one tape per sample on the device either way, and
      measured no faster than splitting here -- 1.1-1.3x the split's
      training step at batch 1024 (#312, ``examples/benchmark_batching.py``).
      So the split stays for every method.

    Either way the QNode's signature and results are unchanged: it returns
    ``n_qubits`` expectation values, each of shape ``(batch,)``.
    """
    if diff_method == "backprop":
        return qnode
    return qml.transforms.broadcast_expand(qnode)
