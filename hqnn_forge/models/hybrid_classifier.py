"""
hqnn_forge.models.hybrid_classifier
======================================
Full Hybrid Quantum-Classical Binary Classifier.

Architecture
------------
::

    Input (batch, n_input_features)
         │
         ▼
    [Classical encoder]  nn.Linear(n_input_features → n_qubits) + Tanh
         │
         ▼
    [Quantum encoding]   QuantumEncodingLayer(n_qubits, n_layers)
         │                  ├─ AngleEmbedding (RX)
         │                  └─ Strongly-entangling VQC (CNOT ring + Rot)
         │                  → ⟨Z_i⟩, shape (batch, n_qubits)
         ▼
    [Classical head]     nn.Linear(n_qubits → 1)
         │
         ▼
    Raw logit (batch, 1)   ← apply sigmoid for probability

Design Notes
------------
* The classical encoder projects arbitrary-width input to ``n_qubits`` dims
  and applies ``tanh`` to soft-clip values into (-1, 1), which ``forward`` then
  scales by π into (-π, π).  If ``PCANormalizer`` with ``scale_to_pi=True`` is
  used upstream, set ``use_classical_encoder=False`` to skip both steps: bypassed
  input reaches the circuit unscaled, so it must already lie in (-π, π).

* The quantum layer is initialised with ``restricted_normal_init_`` immediately
  after construction.  With the ``tanh(·)·π`` inputs this model feeds the
  circuit, that gives no measurable gain in initial gradient variance over
  uniform init, and it is not barren-plateau immunity: see
  :mod:`hqnn_forge.initializers` for the measured behaviour.

* The model exposes ``predict_proba(x)`` for inference (applies sigmoid).

Parameters
----------
n_input_features:
    Dimensionality of the raw / PCA-reduced input.
n_qubits:
    Number of qubits.  Must equal the output size of the classical encoder.
n_layers:
    Number of variational layers in the quantum circuit.
use_classical_encoder:
    If ``True`` (default), prepend a ``Linear + Tanh`` to project input to
    ``n_qubits`` dims.  Set ``False`` if input is already n_qubits-dim and
    already in (-π, π); it is then passed to the circuit unscaled.
device_name:
    PennyLane device name.  Default ``"auto"``: ``default.qubit`` up to
    12 qubits, ``lightning.qubit`` above (see
    :func:`~hqnn_forge.encoding.resolve_backend`).  The four simulators
    fall back along ``lightning.qubit → default.qubit`` with a warning
    when a backend cannot be initialised; any other name (a plugin or
    hardware) is used as given.
diff_method:
    ``"auto"`` (default) picks by device: ``"backprop"`` on
    ``default.qubit``, ``"adjoint"`` on lightning, ``"parameter-shift"``
    with ``shots`` or on any other device.  Or one of ``"adjoint"``,
    ``"parameter-shift"``, ``"backprop"``, ``"finite-diff"``.
init_strategy:
    ``"restricted"`` (default) — global restricted-normal init.
    ``"block_local"``           — per-layer decreasing variance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from hqnn_forge.encoding._common import AtomRegisterLike
from hqnn_forge.encoding.analog_rydberg import _DEFAULT_OMEGA_MAX
from hqnn_forge.encoding.angle_embedding import (
    DeviceName,
    DiffMethod,
    Entangler,
    Readout,
    RotationAxis,
)
from hqnn_forge.models._trunk import (
    DEFAULT_ENCODER_ACTIVATION,
    DEFAULT_INIT_STD,
    QuantumTrunk,
    analog_pulse_config,
    neutral_atom_config,
)
from hqnn_forge.models.base import BinaryClassifierBase
from hqnn_forge.noise import Channel, NoiseMethod, Position, validate_readout_error
from hqnn_forge.rydberg.hamiltonian import DEFAULT_C6
from hqnn_forge.utils.rng import as_seed, seeded_rng

#: Constructor arguments of the SHNN published in the thesis (see
#: ``HybridBinaryClassifier.published_shnn``).
_PUBLISHED_SHNN: dict[str, object] = {
    "n_input_features": 8,
    "n_qubits": 8,
    "n_layers": 2,
    "embedding_rotation": "Y",
    "entangler": "strongly_entangling",
    "readout": "first",
    "encoder_activation": "sigmoid",
    "init_strategy": "normal",
    "init_std": 0.1,
}


class HybridBinaryClassifier(QuantumTrunk, BinaryClassifierBase):
    """
    Hybrid quantum-classical binary classifier.

    See module docstring for architecture overview.

    The published SHNN (thesis / ``hqnn-fraud-detection-benchmark``) is
    ``embedding_rotation="Y"``, ``entangler="strongly_entangling"``,
    ``readout="first"``, ``encoder_activation="sigmoid"``,
    ``init_strategy="normal"``; see :meth:`published_shnn`.

    Parameters
    ----------
    n_input_features:
        Number of raw (or PCA-reduced) input features.  Default: 8.  A positive
        int; a NumPy integer is taken as the ``int`` it equals, also in
        ``get_config``.
    n_qubits:
        Number of qubits in the quantum encoding layer.  Default: 8.  An int >= 2
        (>= 1 with ``encoding_type="analog"``); a NumPy integer is taken as
        the ``int`` it equals, also in ``get_config``.
    n_layers:
        VQC ansatz layers.  Default: 2.  At 1, with angle encoding and
        ``readout="first"``, ⟨Z_0⟩ misses the first encoded angle under the
        default ring and RX embedding, and most of them under
        ``entangler="brickwork"``; under ``"hardware_efficient"`` and ``"rydberg"``
        on its default chain it sees at most ``n_layers + 1`` of them at any
        depth, and under ``"rydberg"`` on another ``atom_register`` those of
        the atoms within graph distance ``n_layers`` of atom 0.  Use 2 or more
        with a ring.  See step 2 of
        :func:`hqnn_forge.encoding.angle_embedding._make_angle_embedding_circuit`.
        A positive int; a NumPy integer is taken as the ``int`` it equals, also in
        ``get_config``.
    use_classical_encoder:
        Prepend ``Linear(n_input_features → n_qubits) + Tanh``.  Default: True.
        If ``False``, input must already lie in (-π, π); it is not rescaled.
    dropout_p:
        Dropout probability applied after the quantum layer, in ``[0, 1)``;
        raises ``ValueError`` otherwise.  Default: 0.0.
    device_name:
        PennyLane device name.  Default ``"auto"``: ``default.qubit`` up to
        12 qubits, ``lightning.qubit`` above (see
        :func:`~hqnn_forge.encoding.resolve_backend`).  The four simulators
        fall back along ``lightning.qubit → default.qubit`` with a warning
        when a backend cannot be initialised; any other name (a plugin or
        hardware) is used as given.
    diff_method:
        ``"auto"`` (default) picks by device: ``"backprop"`` on
        ``default.qubit``, ``"adjoint"`` on lightning, ``"parameter-shift"``
        with ``shots`` or on any other device.  Or one of ``"adjoint"``,
        ``"parameter-shift"``, ``"backprop"``, ``"finite-diff"``.
    init_strategy:
        ``"restricted"`` (default), ``"block_local"``, or ``"normal"``
        (``N(0, init_std²)``, the published SHNN's init).
    encoding_type:
        The quantum embedding.  Default: ``"angle"``.

        * ``"angle"``: one rotation per feature
          (:class:`~hqnn_forge.encoding.QuantumEncodingLayer`).
        * ``"iqp"``: Hadamards, ``RZ(x_i)`` and pairwise ``x_i x_j`` phases
          (:class:`~hqnn_forge.encoding.iqp_embedding.IQPEncodingLayer`).
        * ``"reuploading"``: the angle embedding repeated before every
          variational layer (:class:`~hqnn_forge.encoding.DataReuploadingLayer`),
          optionally with ``trainable_input_scaling``.
        * ``"amplitude"``: the features as the ``2**n_qubits`` amplitudes of
          the state (:class:`~hqnn_forge.encoding.AmplitudeEncodingLayer`).  The
          classical encoder then maps to ``2**n_qubits`` features, and the
          ``·π`` scaling is irrelevant because the layer normalises.  Its
          input gradient is only correct under backprop, so with a classical
          encoder ``"auto"`` picks ``default.qubit``/backprop at any size, and
          an explicit choice that resolves to another method raises.  Without
          one, 1 to ``2**n_qubits`` raw features are zero-padded.
        * ``"analog"``: no gates; the atoms of ``atom_register`` (by default
          :func:`hqnn_forge.circuits.rydberg_chain`) evolve under a trainable
          piecewise-constant Rydberg pulse with ``n_layers`` segments, each
          feature setting one atom's local detuning
          (:class:`~hqnn_forge.encoding.AnalogRydbergLayer`, with ``c6``,
          ``interactions``, ``omega_max``, ``detuning_max``,
          ``local_detuning_max``, ``segment_duration``, ``gamma`` and
          ``n_steps`` passed to it).  It starts from its own pulse, so
          ``init_strategy`` must stay ``"restricted"``, and ``entangler`` must
          stay ``"ring"``; it needs ``default.qubit`` with backprop and no
          ``shots``.
    embedding_rotation:
        Pauli axis of the angle embedding, ``"X"`` (default), ``"Y"`` or ``"Z"``.
        Angle and re-uploading encodings only.  ``"Z"`` raises under angle
        encoding, since a single ``RZ`` embedding on ``|0⟩`` ignores the input;
        under re-uploading it needs ``n_layers ≥ 2``.
    entangler:
        ``"ring"`` (default: CNOT ring then ``Rot``), ``"strongly_entangling"``
        (``qml.StronglyEntanglingLayers``: ``Rot`` then a CNOT ring of growing
        range), ``"brickwork"`` (nearest-neighbour CNOT pairs, so each ⟨Z_i⟩
        keeps a local light cone at shallow depth), ``"hardware_efficient"``
        (a CZ ladder then ``RY``: a third of the circuit parameters) or
        ``"rydberg"`` (the blockade CZs of a neutral-atom register, by default
        the chain :func:`hqnn_forge.circuits.rydberg_chain`, then ``Rot``).  See
        :func:`hqnn_forge.encoding.angle_embedding.apply_variational_layers`.
    readout:
        ``"all"`` (default): the head reads every ⟨Z_i⟩.  ``"first"``: ⟨Z_0⟩
        only, so the head is ``Linear(1 → 1)``.
    encoder_activation:
        ``"tanh"`` (default): encoder output ``tanh(·)·π`` in (-π, π).
        ``"sigmoid"``: ``π·sigmoid(·)`` in (0, π).  Requires
        ``use_classical_encoder=True``; there is no activation without an
        encoder, so a non-default value raises rather than being ignored.
    init_std:
        Standard deviation for ``init_strategy="normal"``.  Default: 0.1.
        Raises under the other strategies, which derive their own sigma.

    noise_level:
        Training-time strength of ``noise_channel`` for the quantum layer: the
        depolarizing probability in ``[0, 0.75]``, or the damping or flip
        probability in ``[0, 1]`` for the other channels.  Default: ``0.0``
        (noiseless).  Applied in train mode
        only.  With the default ``noise_method`` it runs on ``default.mixed``
        with backprop, whose memory grows as ``batch × 4^n_qubits`` per
        operation: practical up to about 6 qubits.  See :mod:`hqnn_forge.noise`.
    noise_position:
        ``"all"`` (default), ``"end"`` or ``"cz"`` (after every CZ and CCZ
        only); where the channel is inserted.
    noise_method:
        ``"density"`` (default, exact) or ``"trajectories"`` (Pauli-trajectory
        sampling on the layer's own device, at pure-state memory; equal to
        ``"density"`` on average).  See
        :class:`~hqnn_forge.encoding.QuantumEncodingLayer`.
    noise_trajectories:
        Draws averaged per sample with ``"trajectories"``.  Default: 1.  Use 8
        or more at noise of a few percent per gate: with fewer draws some runs
        on the breast-cancer proxy had not started to train within 30 epochs
        (#347, #480; see :mod:`hqnn_forge.noise`).
    init_seed:
        Seed for weight initialisation.  ``None`` (default) draws the initial
        weights from the global torch RNG; an int draws them from a private RNG
        seeded with it, so the same seed gives the same weights and the global
        RNG is left exactly as it was.
    classical_encoder:
        Your own module in place of the built-in ``Linear(n_input_features →
        n_qubits)``, trained together with the quantum layer: a small MLP,
        or a CNN or sequence model that reshapes the flat
        ``(batch, n_input_features)`` input itself.  It must return
        ``(batch, n_qubits)`` (``(batch, 2**n_qubits)`` with
        ``encoding_type="amplitude"``), which is checked here with one forward pass.
        The model owns the angle range: it applies ``encoder_activation`` and
        the factor π on top of the module, exactly as for the built-in
        encoder, so the module should output unbounded features and not end
        in ``Tanh`` or ``Sigmoid`` (that warns).  The module is used as given
        and never re-initialised, so pretrained weights are kept.  Requires
        ``use_classical_encoder=True``.  ``save_checkpoint`` refuses a model
        with a custom encoder; save its ``state_dict`` instead.  Default:
        ``None``, the built-in encoder.
    trainable_input_scaling:
        With ``encoding_type="reuploading"`` only: a trainable per-upload
        scale on the features, initialised to 1.  Default: ``False``.
    shots:
        ``None`` (default): exact expectation values.  An ``int``: each circuit
        is sampled that many times, as on hardware, so predictions carry shot
        noise.  ``diff_method="auto"`` then picks ``"parameter-shift"``, the
        only method that works: ``adjoint`` and ``backprop`` need the exact
        state, and ``finite-diff``'s tiny step turns the shot noise into
        gradients of order 1e6.  The samples come from the device's own
        generator, which neither ``torch.manual_seed`` nor
        ``numpy.random.seed`` reaches: pass ``seed`` for a model with shots
        that repeats run to run.
        :func:`hqnn_forge.noise.apply_shots` evaluates a model with a finite
        shot count without rebuilding it.
    noise_channel:
        The channel ``noise_level`` is the strength of: ``"depolarizing"``
        (default), ``"amplitude_damping"``, ``"phase_damping"``,
        ``"bit_flip"``, ``"phase_flip"`` or ``"atom_loss"`` (a lost atom read
        out as ``|1⟩``); see :mod:`hqnn_forge.noise`.  With
        ``noise_method="trajectories"``, amplitude damping and atom loss need
        ``diff_method="backprop"``, ``"parameter-shift"`` or ``"finite-diff"``,
        ``default.qubit`` or ``lightning.qubit``, and no ``shots``.
    seed:
        Seed of the device's random generator, which draws the shot samples,
        so a shot-based model gives the same samples on every run.  Default
        ``None``: unseeded, and neither ``torch.manual_seed`` nor
        ``numpy.random.seed`` reaches it.  See
        :func:`hqnn_forge.encoding._common.resolve_device`.
    readout_error:
        ``(p01, p10)``: in train mode, each measured bit reads 1 instead of 0
        with probability ``p01`` and 0 instead of 1 with ``p10``, applied
        exactly to the ⟨Z⟩ readouts (see
        :func:`hqnn_forge.noise.readout_error_map`).  It shifts every readout
        by ``p10 − p01``, which the head learns, and ``predict_proba`` runs
        without it: evaluate inside
        :func:`hqnn_forge.noise.apply_readout_error` with the same pair to
        keep the shift (#488).  Default ``None``.
    atom_register:
        With ``entangler="rydberg"``: the atoms the blockade gates act on;
        with ``encoding_type="analog"``: the atoms that evolve under the
        pulse, the layer's ``register``.  An
        :class:`~hqnn_forge.rydberg.AtomRegister` or its positions in µm, one
        ``[x, y]`` row per atom, ``n_qubits`` atoms (atom ``i`` is wire ``i``,
        and with the analog encoding input column ``i``); one register serves
        every layer.  ``get_config`` and checkpoints store the positions as a
        list of ``[x, y]`` lists, so the file still loads with
        ``weights_only=True``.  Default ``None``: the chain
        :func:`hqnn_forge.circuits.rydberg_chain` ``(n_qubits)``, 6 µm apart.
    blockade_radius:
        With ``entangler="rydberg"`` only: ``R_b`` in µm, a finite number
        ``> 0``; the interaction graph of the register at this radius must
        connect every atom.  Default ``None``:
        :data:`~hqnn_forge.circuits.RYDBERG_BLOCKADE_RADIUS`, 8.69 µm.
    ccz:
        With ``entangler="rydberg"`` only: also a CCZ on every blockade
        triangle of the register (none on the default chain).  Default
        ``False``.
    gamma:
        With ``encoding_type="analog"`` only: the dephasing rate γ in rad/µs,
        ``>= 0``, of the collapse operators ``√γ n_i`` of
        ``docs/rydberg-model.md``, acting on every atom during the pulse (a
        single-atom coherence decays at ``γ/2``).  With ``gamma > 0`` the
        layer evolves the density matrix and runs on ``default.mixed``, at
        ``4^n`` instead of ``2^n`` per sample; see
        :class:`~hqnn_forge.encoding.AnalogRydbergLayer`.  Default ``0.0``.
    n_steps:
        With ``encoding_type="analog"`` only: the splitting steps per pulse
        segment, an integer ``>= 1`` (a NumPy integer is taken as the ``int`` it
        equals, also in ``get_config``), required when ``gamma > 0`` and
        without a default (see :func:`hqnn_forge.rydberg.evolve`);
        ``quantum_layer.step_count(classical_encoder(X) * π, tol=...)``
        gives one for a tolerance at the model's weights, on the layer's
        inputs and not on ``X`` (``X`` itself only with
        ``use_classical_encoder=False``); see
        :meth:`~hqnn_forge.encoding.AnalogRydbergLayer.step_count`.
        Default ``None``.
    c6, interactions, omega_max, detuning_max, local_detuning_max, segment_duration:
        With ``encoding_type="analog"`` only: the layer's
        :class:`~hqnn_forge.encoding.AnalogRydbergLayer` options of the same
        names, at its defaults unless given: ``C6`` in rad/µs · µm⁶
        (:data:`~hqnn_forge.rydberg.DEFAULT_C6`), ``interactions=False`` for
        the non-interacting control, the bound ``Ω_max`` of the Rabi
        frequency in rad/µs (``4π``), the bounds of the global and of the
        data-carrying local detuning in rad/µs (``None``: ``√3 · omega_max``
        each) and the segment duration τ in µs (``None``: ``π/omega_max``).
        Any other value with another encoding raises, as ``gamma`` does.
        ``get_config`` and checkpoints store them as ``float``, ``bool`` or
        ``None``.

    Attributes
    ----------
    classical_encoder : nn.Sequential or nn.Identity
        ``Sequential(Linear, activation)``, ``Sequential(custom module,
        activation)`` with a custom ``classical_encoder``, or ``Identity``.
    quantum_layer     : QuantumEncodingLayer
    dropout           : nn.Dropout
    head              : nn.Linear

    Examples
    --------
    >>> import torch
    >>> from hqnn_forge.models import HybridBinaryClassifier
    >>> model = HybridBinaryClassifier(n_input_features=30, n_qubits=8, n_layers=2)
    >>> x = torch.randn(4, 30)
    >>> logits = model(x)           # shape (4, 1)
    >>> probs  = model.predict_proba(x)  # shape (4,), values in [0, 1]
    """

    def __init__(
        self,
        n_input_features: int = 8,
        n_qubits: int = 8,
        n_layers: int = 2,
        *,
        use_classical_encoder: bool = True,
        dropout_p: float = 0.0,
        device_name: DeviceName = "auto",
        diff_method: DiffMethod = "auto",
        init_strategy: str = "restricted",
        encoding_type: str = "angle",
        embedding_rotation: RotationAxis = "X",
        entangler: Entangler = "ring",
        readout: Readout = "all",
        encoder_activation: str = DEFAULT_ENCODER_ACTIVATION,
        init_std: float = DEFAULT_INIT_STD,
        noise_level: float = 0.0,
        noise_position: Position = "all",
        init_seed: int | None = None,
        classical_encoder: nn.Module | None = None,
        noise_method: NoiseMethod = "density",
        noise_trajectories: int = 1,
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
    ) -> None:
        super().__init__()
        init_seed = as_seed(init_seed)
        seed = as_seed(seed, "seed")
        # Plain floats: _config goes into the checkpoint as it is.
        readout_error = validate_readout_error(readout_error)
        # Primitives: _config goes into the checkpoint as it is.
        atom_register, blockade_radius, ccz = neutral_atom_config(
            atom_register, blockade_radius, ccz
        )
        pulse = analog_pulse_config(
            c6, interactions, omega_max, detuning_max, local_detuning_max, segment_duration
        )
        # Building the layers draws from the global RNG (nn.Linear and
        # TorchLayer defaults), all of it overwritten by _initialise_weights.
        # With init_seed the whole build runs inside seeded_rng, so the
        # caller's stream is exactly where it was afterwards -- also when a
        # check below raises after some layers were built.
        with seeded_rng(init_seed) as reseed:
            self._config = dict(
                n_input_features=n_input_features,
                n_qubits=n_qubits,
                n_layers=n_layers,
                use_classical_encoder=use_classical_encoder,
                dropout_p=dropout_p,
                device_name=device_name,
                diff_method=diff_method,
                init_strategy=init_strategy,
                encoding_type=encoding_type,
                embedding_rotation=embedding_rotation,
                entangler=entangler,
                readout=readout,
                encoder_activation=encoder_activation,
                init_std=init_std,
                noise_level=noise_level,
                noise_position=noise_position,
                init_seed=init_seed,
                classical_encoder=classical_encoder,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                trainable_input_scaling=trainable_input_scaling,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
                gamma=gamma,
                n_steps=n_steps,
                **pulse,
            )

            n_readouts = self._build_trunk(
                n_input_features=n_input_features,
                n_qubits=n_qubits,
                n_layers=n_layers,
                use_classical_encoder=use_classical_encoder,
                dropout_p=dropout_p,
                device_name=device_name,
                diff_method=diff_method,
                init_strategy=init_strategy,
                encoding_type=encoding_type,
                embedding_rotation=embedding_rotation,
                entangler=entangler,
                readout=readout,
                encoder_activation=encoder_activation,
                init_std=init_std,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                classical_encoder=classical_encoder,
                trainable_input_scaling=trainable_input_scaling,
                shots=shots,
                noise_channel=noise_channel,
                seed=seed,
                readout_error=readout_error,
                atom_register=atom_register,
                blockade_radius=blockade_radius,
                ccz=ccz,
                gamma=gamma,
                n_steps=n_steps,
                **pulse,
            )

            # ── Classical head ────────────────────────────────────────────────
            self.head = nn.Linear(n_readouts, 1)

            # ── Small-angle restricted-variance initialisation ─────────────────
            reseed()
            self._initialise_weights()

    # ------------------------------------------------------------------
    @classmethod
    def published_shnn(cls, **overrides: object) -> HybridBinaryClassifier:
        """
        The SHNN configuration published in the thesis and in
        ``hqnn-fraud-detection-benchmark`` (``configs/default.yaml``, ``shnn``):
        8 qubits, 2 layers, ``Linear(8→8)`` + ``π·sigmoid``, RY angle embedding,
        ``StronglyEntanglingLayers``, ⟨Z_0⟩ readout, ``Linear(1→1)`` head,
        ``N(0, 0.1²)`` quantum init.  122 trainable parameters, 48 quantum.

        **Live parameters: 102 of the 122.**  With the ⟨Z_0⟩ readout, 20 of the
        48 quantum weights can never move the output, for any input or weight
        values: the whole last-layer ``Rot`` on wires 0, 1, 3, 5 and 7, the
        last-layer ``ω`` on wires 2, 4 and 6, and the first-layer ``ω`` on
        wires 0 and 1 (measured with autograd and pinned in
        ``tests/test_published_shnn_parity.py``).  ``circuit_summary`` reports
        16 inert, a lower bound: backwards through the last layer's range-2
        CNOTs, ``Z_0`` becomes ``Z_2 Z_4 Z_6``, a cancellation a per-wire
        analysis cannot see.

        The dead weights are **kept** (#234): the ``(2, 8, 3)`` weight shape is
        the published one, so the model and its checkpoints stay
        reproducible, and both counts are reported instead.  Parameter
        efficiency figures use the total, as the published results do (MCC
        0.5758 over 0.122 kParam = 4.72); over the 102 live parameters the same
        MCC is 5.65 per kParam.  :func:`hqnn_forge.evaluation.parameter_efficiency`
        takes an integer count for that.

        Parameters
        ----------
        **overrides:
            Constructor arguments to change, e.g. ``device_name`` or
            ``diff_method``; the structural options above can be overridden
            too, at which point the model is no longer the published one.
        """
        options: dict[str, object] = {**_PUBLISHED_SHNN, **overrides}
        return cls(**options)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    def _initialise_weights(self) -> None:
        """Xavier on the encoder and head; ``init_strategy`` on the quantum weights."""
        # A custom encoder is left as given (it may be pretrained).
        for module in self.modules():
            if isinstance(module, nn.Linear) and id(module) not in self._custom_encoder_ids:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self._initialise_quantum_weights()

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: classical encode → quantum encode → classification head.

        Parameters
        ----------
        x:
            Input tensor, shape ``(batch_size, n_input_features)``.

        Returns
        -------
        torch.Tensor
            Raw logits, shape ``(batch_size, 1)``.  Apply ``torch.sigmoid``
            for probabilities, or pass directly to ``FocalLoss``.
        """
        x = self._quantum_features(x)  # (B, n_outputs), values ∈ [-1, 1]
        x = self.dropout(x)
        return self.head(x)  # (B, 1)

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"n_input_features={self.n_input_features}, "
            f"n_qubits={self.n_qubits}, "
            f"n_layers={self.n_layers}, "
            f"total_params={self.count_parameters()}"
        )
