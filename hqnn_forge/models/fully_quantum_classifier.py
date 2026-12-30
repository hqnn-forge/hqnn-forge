"""
hqnn_forge.models.fully_quantum_classifier
==========================================
A binary classifier that is the circuit alone: no classical encoder, no head.

Every other classifier in :mod:`hqnn_forge.models` has trainable classical
parameters, at the least a ``Linear(1 → 1)`` scale and bias on ⟨Z_0⟩.  This
one reads its logit off the circuit with a fixed map, so the only trainable
parameters are the circuit's weights (and ``input_scaling`` under
``encoding_type="reuploading"`` with ``trainable_input_scaling=True``).  Beside
:class:`~hqnn_forge.models.HybridBinaryClassifier` with the same circuit it
shows how much of the hybrid's score comes from its classical layers, and its
MCC per 1,000 parameters measures the circuit alone.

Architecture
------------
::

    Input (batch, n_input_features), already in the encoding's input range
         │
         ▼
    [Quantum layer]   encoding_type, entangler, n_layers   (no scaling by π)
         │              → z = ⟨Z_0⟩, shape (batch, 1)
         ▼
    [Fixed readout]   logit = −2 atanh((1 − 2ε) z), no parameters
         │
         ▼
    Raw logit (batch, 1)   ← sigmoid gives P(qubit 0 reads 1), up to ε

The readout
-----------
Conventions, as everywhere in the library: a measurement of a qubit in
``|0⟩`` reads 0 and has ``Z = +1``, one in ``|1⟩`` reads 1 and has
``Z = −1``.  **Class 1 is qubit 0 reading 1.**  Qubit 0 is wire 0, which the
first input column enters on under the angle-type encodings, and in a basis
index wire 0 is the most significant bit (PennyLane's ordering), so in
``|10…0⟩`` qubit 0 reads 1.

With ``P(0) + P(1) = 1`` and ``z = ⟨Z_0⟩ = P(0) − P(1)``::

    p₁ = P(qubit 0 reads 1) = (1 − z)/2                     dimensionless, in [0, 1]

and the log-odds of that probability are ``ln(p₁/(1 − p₁)) = ln((1 − z)/(1 + z))
= −2 atanh(z)``.  A model whose ``predict_proba`` is ``p₁`` is the measured
probability itself, the usual readout of a variational quantum classifier:
no free constant, and binary cross-entropy on its logit is the negative
log-likelihood of the measured bit (``−ln p₁`` for label 1, ``−ln(1 − p₁)``
for label 0).

**The edges.**  ``atanh(±1)`` is infinite, and ``z = ±1`` is not rare: qubit 0
ends in a basis state at special angles (zero weights and inputs on many
circuits), and with ``shots = N`` the estimate ``ẑ = (n₀ − n₁)/N`` is exactly
``±1`` whenever all ``N`` shots agree, which happens with probability
``p₁^N + (1 − p₁)^N``.  So the probability is first read through a symmetric
readout error of ``ε``, :func:`~hqnn_forge.noise.readout_error_map` with
``p01 = p10 = ε``::

    p′ = ε + (1 − 2ε) p₁ = (1 − c z)/2,        c = 1 − 2ε
    logit = ln(p′/(1 − p′)) = −2 atanh(c z)                 ← forward
    predict_proba = σ(logit) = p′

with ``ε = 1e-6``
(:attr:`~hqnn_forge.models.FullyQuantumClassifier.epsilon`).  The map is
smooth and strictly increasing in ``p₁`` (``dp′/dp₁ = 1 − 2ε``), so every
sample keeps a gradient and no two probabilities are tied that were not:
ROC-AUC, PR-AUC and the MCC at a threshold tuned on ``predict_proba`` are those of ``p₁``
(threshold ``t`` on ``p′`` is ``(t − ε)/(1 − 2ε)`` on ``p₁``).  A hard clamp
would do neither: ``torch.clamp`` has zero gradient at and beyond its bounds,
and it ties every clamped sample.  What ``ε`` does:

* **Probability:** ``|p′ − p₁| = ε |1 − 2p₁| ≤ ε``; ``p′ ∈ [ε, 1 − ε]``.
* **Logit:** ``|logit| ≤ ln((1 − ε)/ε) = 13.8155``.
* **Loss** (BCE, per sample): at most ``−ln ε = 13.8155``, for a sample on the
  wrong edge, and at least ``−ln(1 − ε) ≈ 1e-6``, for one on the right edge.
* **Gradient** (label 0 is the mirror image of label 1 throughout, ``z → −z``).
  For label 1, ``L = −ln p′`` and ``∂L/∂z = c/(2p′) ≤ c/(2ε) ≈ 5·10⁵``
  (label 0: ``−c/(2(1 − p′))``).  Exact expectation values bound the
  gradient on a circuit weight much more tightly: a weight
  ``θ`` that enters through one Pauli rotation ``e^{−iθP/2}``, as every weight
  of the gate-based ansätze does, makes ``z(θ) = a + r cos(θ − φ)`` with
  ``|a| + r ≤ 1``, so ``(∂z/∂θ)² = r² sin² ≤ 2r²(1 − cos) ≤ 2r(1 − z) ≤ 4p₁``
  (using ``1 − z ≥ r(1 − cos)``), i.e. ``|∂p₁/∂θ| ≤ √p₁``.  Then
  ``|∂L/∂θ| = (1 − 2ε) |∂p₁/∂θ| / p′ ≤ √(1 − 2ε) · √u/(ε + u)`` with
  ``u = (1 − 2ε) p₁``, which is largest at ``u = ε``:
  ``|∂L/∂θ| ≤ √(1 − 2ε)/(2√ε) ≈ 500`` per sample, reached on one qubit at
  ``θ ≈ 2√ε`` (mixed states under training noise obey the same bound; the
  analog pulse and ``input_scaling`` are not single rotations and are not
  covered).  With ``ε = 0`` the bound is ``1/√p₁``: on one qubit
  ``L = −ln sin²(θ/2)`` has ``∂L/∂θ = −cot(θ/2)``, unbounded as ``θ → 0``.
  With shots the circuit gradient is a parameter-shift *estimate*, which the
  sinusoid bound does not cover: an edge sample (all shots agreeing) can pass
  up to ``c/(2ε)`` times that estimate.

Why ``1e-6``: the circuit returns ⟨Z_0⟩ in float32, which near ``z = ±1``
resolves ``p₁`` to ``2⁻²⁵ ≈ 3e-8`` (half of float32's spacing below 1), so
``ε`` is 33 times that, and 1,700 times below the rarest positive rate among
the library's datasets (credit-card fraud, 0.17 %), whose probabilities the
model must still be able to state.  The map is computed in float64 and
returned in the circuit's dtype.

What the readout sees
---------------------
⟨Z_0⟩ depends only on the features inside its backward light cone: at
``n_layers=1`` it misses the first encoded angle under the default ring and
RX embedding and most of them under ``entangler="brickwork"``, and under
``"hardware_efficient"`` and ``"rydberg"`` on its default chain it sees at
most ``n_layers + 1`` of them at any depth (see ``n_layers`` below, step 2 of
:func:`hqnn_forge.encoding.angle_embedding._make_angle_embedding_circuit`,
and #377).  A parity readout ``⟨Z_0 ⊗ … ⊗ Z_{n−1}⟩`` would see every feature
at any depth, but it is a global cost, which concentrates exponentially in
``n_qubits`` already at one layer (Cerezo et al. 2021), and the library's
readout-error and shot machinery assumes single-qubit ⟨Z⟩ outputs
(:func:`~hqnn_forge.noise.readout_error_map`).

No bias, no head
----------------
* There is no bias to absorb the class prior on imbalanced data: an offset of
  the logit has to come from the circuit.  That is part of the model.  The
  decision threshold is chosen by
  :func:`~hqnn_forge.evaluation.find_optimal_threshold` in any case.
* **Training noise** (``noise_level``, ``readout_error``) runs in train mode
  only, as in the other classifiers, and ``predict_proba`` runs the noiseless
  circuit.  Channels that shrink ⟨Z_0⟩ towards 0 (depolarizing, bit flip,
  phase flip, phase damping) pull the trained ``p₁`` towards ½.  Those with an
  offset shift it: ``readout_error=(p01, p10)`` trains the circuit on
  ``p01 + (1 − p01 − p10) p₁``, the probability of the flipped bit, and
  ``"amplitude_damping"`` / ``"atom_loss"`` pull it towards 0 / 1.  The
  hybrid's head bias learns such a shift; here nothing does, so the clean
  ``predict_proba`` differs from what was trained by that map.  For the
  readout error the map is affine, and increasing for ``p01 + p10 < 1``, so
  rankings and a threshold tuned on the clean probabilities are unaffected,
  calibration is not:
  evaluate inside :func:`~hqnn_forge.noise.apply_readout_error` with the same
  pair to score the probabilities the circuit was trained on (#488).
"""

from __future__ import annotations

from typing import Final

import torch

from hqnn_forge.encoding._common import AtomRegisterLike
from hqnn_forge.encoding.analog_rydberg import _DEFAULT_OMEGA_MAX
from hqnn_forge.encoding.angle_embedding import DeviceName, DiffMethod, Entangler, RotationAxis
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


class FullyQuantumClassifier(QuantumTrunk, BinaryClassifierBase):
    """
    Binary classifier with no classical parameters: ``logit = −2 atanh((1 − 2ε) ⟨Z_0⟩)``.

    ``predict_proba`` is ``ε + (1 − 2ε) · P(qubit 0 reads 1)``, with
    ``ε = 1e-6``; the module docstring derives the map, its sign and what
    ``ε`` does to the loss and its gradient.  The circuit is one of the
    encoding layers of :class:`~hqnn_forge.models.HybridBinaryClassifier`,
    read out on qubit 0 only, and the inputs reach it as given, as with that
    model's ``use_classical_encoder=False``.

    Parameters
    ----------
    n_input_features:
        Input width: equal to ``n_qubits``, or 1 to ``2**n_qubits`` with
        ``encoding_type="amplitude"`` (zero-padded).  Default: 8.  A positive
        int; a NumPy integer is taken as the ``int`` it equals, also in
        ``get_config``.
    n_qubits:
        Number of qubits.  Default: 8.  An int >= 2 (>= 1 with
        ``encoding_type="analog"``); a NumPy integer is taken as the ``int`` it
        equals, also in ``get_config``.
    n_layers:
        Variational layers (pulse segments with ``"analog"``).  Default: 2.  At
        1, with angle encoding, ⟨Z_0⟩ misses the first encoded angle under the
        default ring and RX embedding, and most of them under
        ``entangler="brickwork"``; under ``"hardware_efficient"`` and
        ``"rydberg"`` on its default chain it sees at most ``n_layers + 1`` of
        them at any depth, and under ``"rydberg"`` on another
        ``atom_register`` those of the atoms within graph distance
        ``n_layers`` of atom 0.  Use 2 or more with a ring.  See step 2 of
        :func:`hqnn_forge.encoding.angle_embedding._make_angle_embedding_circuit`.
        A positive int; a NumPy integer is taken as the ``int`` it equals, also in
        ``get_config``.
    device_name, diff_method:
        As in :class:`~hqnn_forge.models.HybridBinaryClassifier`: ``"auto"``
        (default) picks ``default.qubit`` with backprop up to 12 qubits,
        ``lightning.qubit`` with adjoint above, and ``"parameter-shift"``
        with ``shots``; see :func:`~hqnn_forge.encoding.resolve_backend`.
    init_strategy, init_std:
        ``"restricted"`` (default), ``"block_local"`` or ``"normal"``
        (``N(0, init_std²)``, ``init_std=0.1`` by default; any other
        ``init_std`` raises under the other two).  ``"analog"`` keeps
        ``"restricted"`` and starts from its own pulse.
    encoding_type:
        ``"angle"`` (default), ``"iqp"``, ``"reuploading"``, ``"amplitude"``
        or ``"analog"``, the layers of
        :class:`~hqnn_forge.models.HybridBinaryClassifier`'s option of the same
        name.  The inputs must already be in the range the encoding expects:
        rotation angles in (−π, π) for the angle, IQP and re-uploading
        encodings (e.g. from
        :class:`~hqnn_forge.preprocessing.PCANormalizer` with
        ``scale_to_pi=True``; nothing rescales them, and an angle outside
        aliases modulo 2π); any finite amplitudes, which the layer
        normalises; any finite real for ``"analog"``, whose layer maps it
        through a sigmoid into the local detuning.
    embedding_rotation:
        ``"X"`` (default), ``"Y"`` or ``"Z"``; angle and re-uploading only.
        ``"Z"`` raises under angle encoding, which would ignore the input.
    entangler:
        ``"ring"`` (default), ``"strongly_entangling"``, ``"brickwork"``,
        ``"hardware_efficient"`` or ``"rydberg"``; see
        :func:`hqnn_forge.encoding.angle_embedding.apply_variational_layers`.
    noise_level, noise_position, noise_method, noise_trajectories, noise_channel:
        Training-time noise, in train mode only; as in
        :class:`~hqnn_forge.models.HybridBinaryClassifier`.  See *No bias, no
        head* in the module docstring for what an offset-adding channel does
        here.
    readout_error:
        ``(p01, p10)``, applied in train mode to ⟨Z_0⟩ (see
        :func:`hqnn_forge.noise.readout_error_map`): the circuit is trained on
        ``P(read 1) = p01 + (1 − p01 − p10) p₁``, and no head learns the
        shift.  ``predict_proba`` runs without it; evaluate inside
        :func:`hqnn_forge.noise.apply_readout_error` with the same pair to
        keep it (#488).  Default ``None``.
    init_seed:
        Seed for the circuit's initial weights; ``None`` (default) draws them
        from the global torch RNG, an int from a private RNG, leaving the
        global one where it was.
    trainable_input_scaling:
        With ``encoding_type="reuploading"`` only: a trainable per-upload
        scale on the features, initialised to 1, counted by
        ``count_parameters``.  Default ``False``.
    shots, seed:
        ``shots=None`` (default) gives exact expectation values; an ``int``
        samples each circuit that many times, so ``ẑ`` is ``±1`` when every
        shot agrees, which ``ε`` keeps finite.  ``seed`` seeds the device's
        sampling.
    atom_register, blockade_radius, ccz:
        With ``entangler="rydberg"`` (``atom_register`` also with
        ``"analog"``): the neutral-atom register options of
        :class:`~hqnn_forge.models.HybridBinaryClassifier`.
    gamma, n_steps, c6, interactions, omega_max, detuning_max, local_detuning_max, segment_duration:
        With ``encoding_type="analog"`` only: the
        :class:`~hqnn_forge.encoding.AnalogRydbergLayer` options of the same
        names, as in :class:`~hqnn_forge.models.HybridBinaryClassifier`; any
        other value with another encoding raises.

    Attributes
    ----------
    epsilon : float
        ``1e-6``, the margin of the readout map, a class constant.
    quantum_layer : QuantumEncodingLayer, IQPEncodingLayer, AmplitudeEncodingLayer, DataReuploadingLayer or AnalogRydbergLayer
        The circuit, built with ``readout="first"``: one output, ⟨Z_0⟩.
    classical_encoder, dropout : nn.Identity
        The shared trunk's slots, empty: no encoder, no dropout, no
        parameters.  There is no ``head``.

    Raises
    ------
    ValueError
        For an option the encoding layer or the shared trunk refuses, as in
        :class:`~hqnn_forge.models.HybridBinaryClassifier`, or an
        ``n_input_features`` that is not the circuit's input width.

    Examples
    --------
    >>> import torch
    >>> from hqnn_forge.models import FullyQuantumClassifier
    >>> model = FullyQuantumClassifier(n_input_features=4, n_qubits=4, n_layers=2)
    >>> model.count_parameters()  # 2 layers × 4 qubits × Rot(φ, θ, ω), nothing else
    24
    >>> x = torch.rand(3, 4) * 2 - 1  # already in (−π, π)
    >>> model(x).shape
    torch.Size([3, 1])
    """

    #: The margin ``ε`` of the readout map: ``predict_proba`` stays in
    #: ``[ε, 1 − ε]`` and the logit within ``±ln((1 − ε)/ε) = ±13.8155``.
    epsilon: Final[float] = 1e-6

    def __init__(
        self,
        n_input_features: int = 8,
        n_qubits: int = 8,
        n_layers: int = 2,
        *,
        device_name: DeviceName = "auto",
        diff_method: DiffMethod = "auto",
        init_strategy: str = "restricted",
        encoding_type: str = "angle",
        embedding_rotation: RotationAxis = "X",
        entangler: Entangler = "ring",
        init_std: float = DEFAULT_INIT_STD,
        noise_level: float = 0.0,
        noise_position: Position = "all",
        init_seed: int | None = None,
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
        # Primitives: _config goes into the checkpoint as it is.
        readout_error = validate_readout_error(readout_error)
        atom_register, blockade_radius, ccz = neutral_atom_config(
            atom_register, blockade_radius, ccz
        )
        pulse = analog_pulse_config(
            c6, interactions, omega_max, detuning_max, local_detuning_max, segment_duration
        )
        # As in HybridBinaryClassifier: the whole build runs inside seeded_rng,
        # so a seeded model leaves the caller's stream where it was, also when
        # a check raises after the layer was built.
        with seeded_rng(init_seed) as reseed:
            self._config = dict(
                n_input_features=n_input_features,
                n_qubits=n_qubits,
                n_layers=n_layers,
                device_name=device_name,
                diff_method=diff_method,
                init_strategy=init_strategy,
                encoding_type=encoding_type,
                embedding_rotation=embedding_rotation,
                entangler=entangler,
                init_std=init_std,
                noise_level=noise_level,
                noise_position=noise_position,
                init_seed=init_seed,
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

            # The hybrid's trunk with its classical parts switched off: no
            # encoder (inputs unscaled), no dropout, ⟨Z_0⟩ only.
            self._build_trunk(
                n_input_features=n_input_features,
                n_qubits=n_qubits,
                n_layers=n_layers,
                use_classical_encoder=False,
                dropout_p=0.0,
                device_name=device_name,
                diff_method=diff_method,
                init_strategy=init_strategy,
                encoding_type=encoding_type,
                embedding_rotation=embedding_rotation,
                entangler=entangler,
                readout="first",
                encoder_activation=DEFAULT_ENCODER_ACTIVATION,
                init_std=init_std,
                noise_level=noise_level,
                noise_position=noise_position,
                noise_method=noise_method,
                noise_trajectories=noise_trajectories,
                classical_encoder=None,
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

            reseed()
            self._initialise_quantum_weights()

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Logits ``−2 atanh((1 − 2ε) ⟨Z_0⟩)``, shape ``(batch_size, 1)``.

        ``x`` has shape ``(batch_size, n_input_features)`` and enters the
        circuit as given.  ``σ(logit) = (1 − (1 − 2ε) ⟨Z_0⟩)/2 = ε + (1 − 2ε)
        P(qubit 0 reads 1)``; computed in float64, returned in the circuit's
        dtype.  ``|⟨Z_0⟩| ≤ 1`` up to float32 rounding (``1.2e-7``), well
        inside the margin ``2ε``, so ``atanh`` stays finite without a clamp.
        """
        z = self._quantum_features(x)  # (B, 1), ⟨Z_0⟩ ∈ [−1, 1]
        c = 1.0 - 2.0 * self.epsilon
        logits = -2.0 * torch.atanh(c * z.to(torch.float64))
        return logits.to(z.dtype)

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"n_input_features={self.n_input_features}, "
            f"n_qubits={self.n_qubits}, "
            f"n_layers={self.n_layers}, "
            f"total_params={self.count_parameters()}"
        )
