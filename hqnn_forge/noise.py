"""
hqnn_forge.noise
================
Noise channels, readout error and finite-shot evaluation for HQNN-Forge quantum layers.

The layers and hybrid classifiers can train under depolarizing, amplitude-damping,
phase-damping, bit-flip, phase-flip or atom-loss noise, and with
``readout_error=(p01, p10)`` (see
*Training-time noise*). Post hoc, :func:`apply_depolarizing_noise` re-runs a
trained model's quantum layer with any of the six channels for the duration of
a ``with`` block, always as an exact density matrix on ``default.mixed`` whatever
the layer's ``noise_method``, swapping only the QNode and restoring it when the
block exits. Gradients still flow, so optimizer steps inside the block can update
model weights. :func:`apply_readout_error` applies readout error, and
:func:`noise_sweep` repeats either over a range of strengths (``channel="readout"``
for readout error). :func:`apply_shots` and :func:`shot_sweep` evaluate with
finite shots (see *Shot noise*).  :func:`erasure_kept_fraction` gives the
fraction of samples a detected atom loss keeps (see *Atom loss*).

Channel
-------
``qml.DepolarizingChannel(p)`` maps ρ → (1−p)ρ + p/3 (XρX + YρY + ZρZ), so on
its own it scales every Pauli expectation by ``1 − 4p/3``; ``p = 3/4`` is fully
depolarizing, and ``p`` is restricted to [0, 3/4].

``position`` chooses where channels go, as in ``qml.noise.insert``:

* ``"all"`` (default) -- after every gate, on every wire the gate acts on: a
  simple gate-noise model whose effect grows with circuit size.
* ``"end"`` -- once on every wire before measurement: readout-style noise that
  damps each ⟨Z_i⟩ by exactly ``1 − 4p/3``.
* ``"cz"`` -- after every CZ and CCZ, on every wire the gate acts on, and
  nowhere else (#700): gate-dependent noise for the blockade gates of
  ``entangler="rydberg"``, such as atom loss (see *Atom loss*).

``"cz"`` matches every ``qml.CZ`` and ``qml.CCZ`` on the tape, whichever
part of the circuit recorded it: a tape holds a CZ as a ``qml.CZ`` and
nothing else, so the channel cannot be confined to one entangler's gates.
In this library the two entanglers that emit them are ``"rydberg"`` (CZ on
the blockade edges, CCZ on the blockade triangles with ``ccz=True``) and
``"hardware_efficient"`` (its CZ ladder); the other entanglers and the IQP
embedding entangle with CNOT, which ``"cz"`` does not match.  The tape is
first decomposed exactly as ``qml.noise.insert`` decomposes it for
``"all"`` (templates and adjoints are expanded), so a CZ inside a template
is a site as well, and the sites are a subset of the ``"all"`` sites.  A
circuit with no CZ or CCZ on its tape raises ``ValueError`` when the noisy
circuit is first run, rather than running noiseless under a noise setting.
``qml.noise.insert`` cannot place these sites itself: it takes operation
classes as ``position`` only when ``Operation`` is a direct base, which
``qml.CZ`` and ``qml.CCZ``, controlled operations, are not.

Other channels
--------------
``channel`` (``noise_channel`` on the layers) selects the channel ``p`` is the
strength of.  What each does to a ⟨Z⟩ readout with ``position="end"``:

========================  =============================  ===================
channel                   effect on ⟨Z⟩ at ``"end"``      ``p`` range
========================  =============================  ===================
``"depolarizing"``        ``(1 − 4p/3) ⟨Z⟩``             [0, 3/4]
``"amplitude_damping"``   ``(1 − p) ⟨Z⟩ + p`` (T1)       [0, 1]
``"phase_damping"``       unchanged (T2 dephasing)       [0, 1]
``"bit_flip"``            ``(1 − 2p) ⟨Z⟩``               [0, 1]
``"phase_flip"``          unchanged                      [0, 1]
``"atom_loss"``           ``(1 − p) ⟨Z⟩ − p``            [0, 1]
readout error             ``(1 − p01 − p10) ⟨Z⟩``        each in [0, 1]
(``p01``, ``p10``)        ``+ (p10 − p01)``
========================  =============================  ===================

Dephasing and phase flips commute with a Z measurement, so they act only
through gates that follow them (``position="all"``).  A readout error flips
each measured bit, 0 → 1 with probability ``p01`` and 1 → 0 with ``p10``; on
hardware ``p10`` is usually the larger, as the qubit relaxes during
measurement.  It is classical, so it acts on the expectation values directly
(:func:`readout_error_map`), with no mixed-state simulation:
:func:`apply_readout_error` applies it post hoc, ``noise_sweep(...,
channel="readout")`` sweeps it, and the layers' and classifiers'
``readout_error=(p01, p10)`` trains with it (#358).  The symmetric case
``p01 = p10 = p`` is exactly ``"bit_flip"`` at ``"end"``.  On a sampled
layer each shot is flipped instead, from the device's generator (#486; see
:func:`apply_readout_error`).  Because the map is
applied to the layer's output rather than in its QNode, it exists only where
the layer runs its circuit through :meth:`TrainingNoiseMixin._run_circuit`:
a direct ``layer.qlayer(...)`` call is unaffected, as are the kernels, which
rebuild the circuit from ``qlayer.qnode``, and
:func:`apply_readout_error` refuses a layer without the mixin.  Training noise by trajectories covers every channel; see
*Damping channels as trajectories* below for how the two damping channels are
sampled and what that rules out.

Atom loss
---------
On neutral-atom hardware an atom can leave the trap or the qubit subspace,
for example after decaying from the Rydberg state during a blockade gate
(#419).  ``"atom_loss"`` models a lost atom that reads out as ``|1⟩`` --
dark, no fluorescence -- and is not detected: the readout cannot tell it from
a qubit in ``|1⟩``.  With probability ``p`` at each site, whatever the state,
the qubit is replaced by ``|1⟩``.  That is exactly
``qml.ResetError(p0=0, p1=p)``, whose Kraus operators are
``sqrt(1 − p) I``, ``sqrt(p) |1⟩⟨0|`` and ``sqrt(p) |1⟩⟨1|``:

    ρ → (1 − p) ρ + p |1⟩⟨1|_w ⊗ Tr_w ρ.

As everywhere in the library ``|0⟩`` has ``Z = +1``, so the dark ``|1⟩`` has
``Z = −1``.  In the Heisenberg picture the channel on wire ``w`` maps
``Z_w → (1 − p) Z_w − p I`` (from ``K_i† Z K_i``: ``(1 − p) Z`` from the first
operator, ``−p |0⟩⟨0|`` and ``−p |1⟩⟨1|`` from the jumps) and leaves operators
on the other wires alone.  Hence, with loss on the measured wires:

* a single readout: ``⟨Z⟩ → (1 − p) ⟨Z⟩ − p``, so every readout is ``−1``
  at ``p = 1``;
* a correlator of two wires: ``⟨Z_i Z_j⟩ → (1 − p)² ⟨Z_i Z_j⟩ −
  p (1 − p) (⟨Z_i⟩ + ⟨Z_j⟩) + p²``, the product of the two maps;
* a gradient: at ``"end"`` ``∂⟨Z⟩/∂θ`` is scaled by ``1 − p``; the offset
  ``−p`` carries none.

Like a readout error's ``p10 − p01``, the offset ``−p`` shifts every output,
and a head trained under loss learns it: evaluate such a model under the same
loss.  The sites are those of ``position``, as for every channel: after
every gate on each wire it acts on (``"all"``), once per wire before
measurement (``"end"``), or after every CZ and CCZ only (``"cz"``, #700),
which with ``entangler="rydberg"`` puts the loss where neutral-atom
hardware mostly has it, during the blockade gates.  As
trajectories the channel is sampled by weighted Kraus branches, like
amplitude damping (see *Damping channels as trajectories* below), with the
same restrictions: branch 0 is the identity, drawn with ``1 − p``, so a draw
without loss is the noiseless circuit exactly, and the two jumps, drawn with
``p/2`` each, apply ``sqrt(2) |1⟩⟨0|`` and ``sqrt(2) |1⟩⟨1|``.

A loss that imaging detects, so that the lost samples can be discarded (an
*erasure*), is not a channel here (#702), because what it does to the model
follows from the operators above.  The no-loss operator ``sqrt(1 − p) I``
does not depend on the state.  Post-selecting on no loss at any of the
``k`` sites therefore leaves ``(1 − p)^k U ρ U†``, where ``U`` is the
noiseless circuit and ``k`` is the number of sites (``n_qubits`` at
``"end"``, the sum of the gate widths at ``"all"``, ``2·#CZ + 3·#CCZ`` at
``"cz"``).  Renormalising by the
no-loss probability ``(1 − p)^k``, which does not depend on θ, gives the
noiseless state exactly.  A kept sample's ⟨O⟩ and its gradient are the
noiseless ones, and the kept fraction is ``(1 − p)^k``.  Without the
renormalisation, the flag would scale outputs and gradients by the constant
``(1 − p)^k``.  An erasure is therefore measured post hoc (#702): the
predictions on the kept samples are the clean model's own
(``predict_proba`` with no noise block), and :func:`erasure_kept_fraction`
reports the fraction ``(1 − p)^k`` that is kept, with ``k`` counted on the
model's circuit.

``p = 0`` replaces nothing: the original QNode stays in place, so the output
is bit-identical to the noiseless model rather than merely close to it.  It
still counts as an active wrapper, so a layer's training-time noise (below),
its ``readout_error`` included, is
suppressed inside it just as for ``p > 0``, but it does not count as a
replaced QNode: a ``p > 0`` block may be opened inside it.

Kraus operators
---------------
Each channel of :data:`CHANNELS` also carries its Kraus operators
(``operators``), for a circuit that applies the channel to ρ in torch rather
than as a gate (below).  At strength ``p``, with ``|0⟩`` first and
``I, X, Y, Z`` the Pauli matrices::

    depolarizing        sqrt(1 − p) I,  sqrt(p/3) X,  sqrt(p/3) Y,  sqrt(p/3) Z
    amplitude_damping   [[1, 0], [0, sqrt(1 − p)]],  [[0, sqrt(p)], [0, 0]]
    phase_damping       [[1, 0], [0, sqrt(1 − p)]],  [[0, 0], [0, sqrt(p)]]
    bit_flip            sqrt(1 − p) I,  sqrt(p) X
    phase_flip          sqrt(1 − p) I,  sqrt(p) Z
    atom_loss           sqrt(1 − p) I,  sqrt(p) |1⟩⟨0|,  sqrt(p) |1⟩⟨1|

These are the Kraus operators of ``qml.DepolarizingChannel``,
``qml.AmplitudeDamping``, ``qml.PhaseDamping``, ``qml.BitFlip``,
``qml.PhaseFlip`` and ``qml.ResetError(0, p)`` (whose two ``p0`` operators
are zero and left out), the operations the density path inserts, and each
set satisfies ``Σ_k K_k† K_k = I``.  The channel is
``ρ → Σ_k K_k ρ K_k†`` on one wire; on ``N`` wires each operator acts on
one tensor factor, wire 0 the most significant bit of a basis index, which
is PennyLane's order (``_kraus_map_on_every_wire``).

Circuits without gates between segments
---------------------------------------
:class:`~hqnn_forge.encoding.AnalogRydbergLayer` with ``gamma > 0`` evolves
its pulse segments in torch and its circuit only prepares the final ``ρ(T)``
(#699), so there is no gate between segments for ``qml.noise.insert`` to put
a channel after; inserted there, ``"all"`` would act once, as ``"end"``
does.  For ``position="all"`` the noisy circuit is therefore the layer's
own: its circuit function builds a version that applies the channel's Kraus
map to ρ on every atom after every segment, ``K`` times per atom, as ``"all"``
does on the circuit with ``gamma = 0`` (#717).  Every density path builds
the noisy QNode through the same function, so training noise,
:func:`apply_depolarizing_noise` and :func:`noise_sweep` all get it.
``"end"`` and ``"cz"`` are inserted into the circuit as before: ``"end"``
acts once on ``ρ(T)``, and ``"cz"`` raises, as the pulse has no CZ.  The
kernels (:func:`hqnn_forge.kernels.quantum_kernel_matrix`) run no circuit
for this layer at ``"all"`` and ``"end"`` while it holds its own QNode:
they compute ρ of the whole batch in torch with the function that circuit
calls, the same Kraus map after every segment at ``"all"`` and once on
every atom of ``ρ(T)`` at ``"end"``.  ``"cz"`` and the exact QNode
``apply_shots(layer, None)`` swaps in are replayed, and ``"cz"`` raises
there (#928).  Inside :func:`apply_shots` with a finite count they raise
at every ``noise_level`` (#956), and inside
:func:`apply_depolarizing_noise` with ``p > 0`` they raise on every layer
and at every position, this layer at ``"all"`` included, whose noisy QNode
carries no transform: pass their ``noise_level`` outside the block instead
(#937).

``noise_method="trajectories"`` at ``"all"`` is refused on that circuit, by
:func:`trajectory_noise_qnode` and so when the layer is built (#717).
Inserted into the circuit, the draws would act once, after the preparation,
as at ``"end"``.  Drawing them between the segments instead would be
correct, since each draw's average is the channel, but pointless: the
method exists to give the density result at pure-state cost, and this
circuit already holds ``ρ``, ``4^N`` entries per sample, through every
segment, while the exact channel between segments adds only a Kraus map per
atom and segment to the ``evolve`` calls.  A draw would only add variance.
``"trajectories"`` at ``"end"`` is accepted as before for the Pauli
channels: its sites, after the preparation, are the ones ``"end"`` means
(the weighted-Kraus channels are refused on ``default.mixed`` at any
position, by :func:`check_kraus_trajectories`).

Training-time noise
-------------------
The encoding layers and hybrid classifiers also take ``noise_level``,
``noise_position`` and ``noise_channel`` at construction.  With ``noise_level > 0`` the layer runs
the same noisy QNode (built by :func:`training_noise_qnode`) whenever it is
in **train mode**, so gradients are computed through the noisy circuit, and
the noiseless QNode in eval mode, like dropout.  ``readout_error`` is the
same kind of option, train mode only, with or without a ``noise_level``.  Unlike
a channel that only shrinks ⟨Z⟩, it also shifts every output by
``p10 − p01``, which the head learns: evaluate such a model inside
:func:`apply_readout_error` with the same pair, or it is evaluated on outputs
without the shift it was trained on (#488).  Evaluation under noise is
then done with :func:`apply_depolarizing_noise` / :func:`noise_sweep`, which
take precedence over the training-time channel if both are active at once.
``noise_level=0`` (the default) leaves the layer exactly as before.

Two methods, chosen with ``noise_method``:

``"density"`` (default)
    The exact channel: mixed-state simulation on ``default.mixed``,
    differentiated with backprop.  It costs ``O(4^n)`` memory, and training
    keeps a ``batch × 4^n`` complex density matrix for every gate and every
    inserted channel for the backward pass.  At 8 qubits, batch 64 and
    ``position="all"``, one step measured +2.7 GB peak and 50 s, so this is
    practical up to about 6 qubits.
``"trajectories"``
    Pauli-trajectory (Monte Carlo) sampling on the layer's own device and
    differentiation method.  At every channel site each sample independently
    gets one Pauli, drawn with the channel's weights (the two weighted-Kraus
    channels, amplitude damping and atom loss, are described below): for depolarizing ``I``
    with probability ``1 − p`` and ``X``, ``Y`` or ``Z`` with ``p/3`` each;
    for bit flip ``I`` with ``1 − p`` and ``X`` with ``p``; for phase flip
    ``I`` with ``1 − p`` and ``Z`` with ``p`` (the ``paulis`` weights in
    :data:`CHANNELS`).  Each mixture *is* its channel, so the output averaged
    over draws equals the ``"density"`` output, and so does the gradient:
    each step's loss gradient is an unbiased estimate of the one
    ``"density"`` computes, at pure-state cost.  The same step measured
    +34 MB and 0.8 s on ``lightning.qubit`` with adjoint (+18 MB and 0.3 s
    noiseless).  The price is gradient variance, as with dropout, which a
    fresh draw every forward pass resembles.  ``noise_trajectories = k``
    averages ``k`` draws per sample, at ``k`` times the cost, to reduce it.

    Measured on one small proxy dataset (#311, breast cancer, 4 and 6
    qubits, 5 seeds; ``docs/results/trajectory-noise-study.md``; the
    benchmark datasets are #414): at
    ``p = 0.01``, and with noise only before measurement, trajectory
    training matched the density channel; at ``p = 0.05`` after every gate
    it was slower to leave the initial loss plateau, so that 3 of 20 runs
    scored a test MCC below 0.5 within 30 epochs and a patience of 10,
    density none.  Re-run for 60 epochs without early stopping, two of the
    three trained (one of them at ``k = 4``) and one, at ``k = 1``, still
    had not (#480).  A follow-up on the same data and budget over 10 seeds
    (#347, ``docs/results/trajectory-collapse-study.md``) counted such runs
    across five training variants: 10 of 100 at ``k = 1``, 6 of 100 at
    ``k = 4`` and none of 100 at ``noise_trajectories = 8``, which also
    matched density.  A lower learning rate, gradient clipping and a noise
    warm-up did not reliably help within that budget; the counts do not
    separate a late start from a run that never trains (#480).  On
    ``default.qubit`` with backprop the draws run as one batch, so ``k = 8``
    cost 1.1 to 1.4 times ``k = 1`` at 4 and 6 qubits; on the adjoint path
    each sample runs separately, so it is expected to cost about 8 times
    (not measured), which is why the default stays 1.  So keep ``"density"``
    where it fits (up to about 6 qubits), and beyond that use
    ``"trajectories"`` with ``noise_trajectories ≥ 8``, or with fewer draws
    a longer training budget than density needs, and check the runs.

    **Damping channels and atom loss as trajectories** (#357, #419).  Phase damping with
    strength ``γ`` keeps the diagonal of ρ and scales its off-diagonal by
    ``sqrt(1 − γ)``, which is exactly what a phase flip with probability
    ``p = (1 − sqrt(1 − γ))/2`` does, so it is sampled as that Pauli channel,
    with no restriction.  Amplitude damping is not a mixture of unitaries:
    its jump ``sqrt(γ)|0⟩⟨1|`` depends on the state, and a true quantum-jump
    unravelling would need a state-dependent choice inside the circuit, which
    a PennyLane tape cannot express.  Instead each site draws a Kraus branch
    with a *fixed* probability -- the jump with ``q = γ/2`` -- and applies
    ``K_i / sqrt(q_i)`` as a non-unitary matrix.  The state is left
    unnormalised, and the expectation value of the weighted state, averaged
    over draws, is the channel's output exactly: enumerating every branch of
    a two-qubit circuit reproduced the density result and its gradient to
    1e-14.  Atom loss is sampled the same way, with three branches (see
    *Atom loss* above).  The price is threefold.  First, a draw's output is no longer
    bounded by ±1 and spreads more than a Pauli draw's: the RMS error of one
    draw on a 4-qubit circuit with noise after every gate was 0.16, 0.32 and
    0.88 at ``γ`` = 0.01, 0.05 and 0.2, against 0.13, 0.22 and 0.26 for
    depolarizing trajectories at the same strength, so use more draws
    (``noise_trajectories``) at larger ``γ``.  Second, it needs
    ``backprop``, ``parameter-shift`` or ``finite-diff``: ``adjoint`` inverts
    every operation by its adjoint, which is wrong for a non-unitary one (its
    gradient was off by 0.17 on the test circuit), and shot sampling draws
    from normalised probabilities.  Third, the device must apply the given
    matrix as it is: one that decomposes ``QubitUnitary`` into rotations
    would run a unitary in its place and drop the weight.  That was checked
    on ``default.qubit`` and ``lightning.qubit`` only (#477).  Any other
    method or device, and shots, are refused when the layer is built.

    The Pauli at a site is applied as ``RZ(π·z)`` then ``RX(π·x)`` with bits
    ``(x, z)``: ``(0, 0)`` is ``I``, ``(1, 0)`` is ``X``, ``(0, 1)`` is ``Z``
    and ``(1, 1)`` is ``Y`` up to a global phase.  Every sample therefore
    runs the same gate sequence with different angles, so parameter
    broadcasting and the per-sample batch split of the adjoint path apply
    unchanged.  The sites are placed by the same insertion as the
    ``"density"`` path's channels (``qml.noise.insert``, or for ``"cz"`` the
    library's own placement after every CZ and CCZ), so they are exactly
    the sites the ``"density"`` path puts channels on.  The
    draws use torch's global RNG, like dropout, so ``torch.manual_seed``
    makes them reproducible -- on an exact layer.  With ``shots`` the
    readouts are also sampled by the device's own generator, which torch does
    not seed, so such a layer repeats only when built with ``seed``.

Shot noise
----------
The other error a device adds is sampling: every expectation value is
estimated from a finite number of measurements.  A layer or classifier built
with ``shots=N`` is sampled that way throughout (training with
``parameter-shift``).  :func:`apply_shots` evaluates a model trained on exact
values with ``N`` shots for the duration of a ``with`` block, and
:func:`shot_sweep` repeats its predictions over a range of shot counts, like
:func:`noise_sweep` over noise levels.  The kernels compute exact states and
raise inside such a block; :func:`hqnn_forge.kernels.overlap_kernel_matrix`
estimates a kernel with its own ``shots=`` (#956).
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager, contextmanager
from typing import Literal, NamedTuple, get_args

import numpy as np
import pennylane as qml
import torch
from scipy.stats import binom
from torch import nn

from hqnn_forge._resolve import resolve_encoding_layer
from hqnn_forge._validation import check_int
from hqnn_forge.rydberg.register import _held_count
from hqnn_forge.utils.rng import device_generator

__all__: list[str] = [
    "CHANNELS",
    "CZ_GATES",
    "KRAUS_DEVICES",
    "KRAUS_DIFF_METHODS",
    "MAX_P",
    "MAX_TRAINING_NOISE_QUBITS",
    "Channel",
    "NoiseMethod",
    "NoiseSweepPoint",
    "Position",
    "ShotSweepPoint",
    "TrainingNoiseMixin",
    "apply_depolarizing_noise",
    "apply_readout_error",
    "apply_shots",
    "check_kraus_trajectories",
    "erasure_kept_fraction",
    "noise_sweep",
    "qnode_shots",
    "readout_error_map",
    "run_with_training_noise",
    "shot_sweep",
    "training_noise_qnode",
    "trajectory_noise_qnode",
    "validate_noise",
    "validate_noise_method",
    "validate_readout_error",
]

Position = Literal["all", "end", "cz"]
NoiseMethod = Literal["density", "trajectories"]
Channel = Literal[
    "depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip", "atom_loss"
]
MAX_P = 0.75


class _ChannelSpec(NamedTuple):
    #: Builds the channel as ``op(p, wires=w)``: a channel class, or for atom
    #: loss a function returning ``qml.ResetError(0, p)``.
    op: Callable[..., qml.operation.Channel]
    #: Largest meaningful strength: 3/4 is fully depolarizing, 1 is a full
    #: decay, dephasing, flip or loss.
    max_p: float
    #: The channel's Kraus operators at strength p, shape ``(k, 2, 2)``,
    #: ``complex128``: the same channel as ``op`` (see *Kraus operators* in
    #: the module docstring), applied to a density matrix in torch by
    #: ``_kraus_map_on_every_wire``.
    operators: Callable[[float], torch.Tensor]
    #: (I, X, Y, Z) probabilities of a Pauli channel at strength p, or None:
    #: the channels the trajectory sampler draws as Pauli errors.
    paulis: Callable[[float], tuple[float, float, float, float]] | None
    #: ``(M, q)`` for a channel sampled by weighted Kraus trajectories instead:
    #: branch ``i ≥ 1`` is drawn with probability ``q[i − 1]``, branch 0 with
    #: the rest, and branch ``i`` applies ``M[i]``, its Kraus operator divided
    #: by the square root of its probability (see :func:`_kraus_trajectories`).
    kraus: Callable[[float], tuple[torch.Tensor, tuple[float, ...]]] | None = None


def _phase_damping_as_phase_flip(gamma: float) -> tuple[float, float, float, float]:
    # Phase damping keeps the diagonal and scales the off-diagonal by
    # sqrt(1 - γ); a phase flip with probability p scales it by 1 - 2p.  The
    # channels are therefore the same map for p = (1 - sqrt(1 - γ)) / 2.
    p = (1 - math.sqrt(1 - gamma)) / 2
    return (1 - p, 0.0, 0.0, p)


def _amplitude_damping_branches(gamma: float) -> tuple[torch.Tensor, tuple[float, ...]]:
    # Kraus operators K0 = diag(1, sqrt(1 - γ)) and K1 = sqrt(γ)|0⟩⟨1|.  The
    # jump branch is drawn with q = γ/2: that makes the weight exactly 1 for a
    # qubit with P(1) = 1/2, and measured best or near-best of γ/4, γ/2, γ and
    # 2γ for γ from 0.01 to 0.2 (#357).
    q = gamma / 2
    k0 = torch.tensor([[1.0, 0.0], [0.0, math.sqrt(1 - gamma)]], dtype=torch.complex128)
    k1 = torch.tensor([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=torch.complex128)
    return torch.stack([k0 / math.sqrt(1 - q), k1 / math.sqrt(q)]), (q,)


def _atom_loss(p: float, wires: object) -> qml.ResetError:
    """
    Atom loss read out as ``|1⟩``: exactly ``qml.ResetError(p0=0, p1=p)``.

    A function rather than a bound ``functools.partial``: ``qml.noise.insert``
    accepts only an operation class or a plain function.
    """
    return qml.ResetError(0.0, p, wires=wires)


def _atom_loss_branches(p: float) -> tuple[torch.Tensor, tuple[float, ...]]:
    """
    Weighted Kraus branches of atom loss read out as ``|1⟩`` (see the module
    docstring, *Atom loss*).

    ``qml.ResetError(0, p)`` has the Kraus operators ``K0 = sqrt(1 − p) I``,
    ``K1 = sqrt(p) |1⟩⟨0|`` and ``K2 = sqrt(p) |1⟩⟨1|`` (its ``p0`` ones are
    zero).  Branches 1 and 2 are drawn with ``p/2`` each, so branch 0 has
    ``1 − p`` and applies ``K0 / sqrt(1 − p) = I`` exactly -- a draw without
    loss is the noiseless circuit, for every ``p`` including 1, where it is
    never drawn -- and the two jumps apply ``sqrt(2) |1⟩⟨0|`` and
    ``sqrt(2) |1⟩⟨1|``.  Summed over branches, ``Σ_i q_i (K_i/sqrt(q_i))† O
    (K_i/sqrt(q_i)) = Σ_i K_i† O K_i``: the channel.  The jump probabilities
    are fixed because the loss itself is state-independent (its total is
    ``p`` whatever the state); which jump a lost atom takes is not, and the
    weights carry that, as for amplitude damping.
    """
    q = p / 2
    root2 = math.sqrt(2.0)
    identity = torch.eye(2, dtype=torch.complex128)
    from_zero = torch.tensor([[0.0, 0.0], [root2, 0.0]], dtype=torch.complex128)
    from_one = torch.tensor([[0.0, 0.0], [0.0, root2]], dtype=torch.complex128)
    return torch.stack([identity, from_zero, from_one]), (q, q)


def _kraus(*matrices: Sequence[Sequence[complex]]) -> torch.Tensor:
    """Kraus operators written out as 2 × 2 nested lists, stacked to ``(k, 2, 2)``."""
    return torch.tensor(matrices, dtype=torch.complex128)


def _depolarizing_operators(p: float) -> torch.Tensor:
    a, b = math.sqrt(1 - p), math.sqrt(p / 3)
    return _kraus(
        [[a, 0], [0, a]], [[0, b], [b, 0]], [[0, -1j * b], [1j * b, 0]], [[b, 0], [0, -b]]
    )


def _amplitude_damping_operators(gamma: float) -> torch.Tensor:
    return _kraus([[1, 0], [0, math.sqrt(1 - gamma)]], [[0, math.sqrt(gamma)], [0, 0]])


def _phase_damping_operators(gamma: float) -> torch.Tensor:
    return _kraus([[1, 0], [0, math.sqrt(1 - gamma)]], [[0, 0], [0, math.sqrt(gamma)]])


def _bit_flip_operators(p: float) -> torch.Tensor:
    a, b = math.sqrt(1 - p), math.sqrt(p)
    return _kraus([[a, 0], [0, a]], [[0, b], [b, 0]])


def _phase_flip_operators(p: float) -> torch.Tensor:
    a, b = math.sqrt(1 - p), math.sqrt(p)
    return _kraus([[a, 0], [0, a]], [[b, 0], [0, -b]])


def _atom_loss_operators(p: float) -> torch.Tensor:
    # qml.ResetError(0, p) without its two p0 operators, which are zero.
    a, b = math.sqrt(1 - p), math.sqrt(p)
    return _kraus([[a, 0], [0, a]], [[0, 0], [b, 0]], [[0, 0], [0, b]])


CHANNELS: dict[str, _ChannelSpec] = {
    "depolarizing": _ChannelSpec(
        op=qml.DepolarizingChannel,
        max_p=MAX_P,
        operators=_depolarizing_operators,
        paulis=lambda p: (1 - p, p / 3, p / 3, p / 3),
    ),
    "amplitude_damping": _ChannelSpec(
        op=qml.AmplitudeDamping,
        max_p=1.0,
        operators=_amplitude_damping_operators,
        paulis=None,
        kraus=_amplitude_damping_branches,
    ),
    "phase_damping": _ChannelSpec(
        op=qml.PhaseDamping,
        max_p=1.0,
        operators=_phase_damping_operators,
        paulis=_phase_damping_as_phase_flip,
    ),
    "bit_flip": _ChannelSpec(
        op=qml.BitFlip,
        max_p=1.0,
        operators=_bit_flip_operators,
        paulis=lambda p: (1 - p, p, 0.0, 0.0),
    ),
    "phase_flip": _ChannelSpec(
        op=qml.PhaseFlip,
        max_p=1.0,
        operators=_phase_flip_operators,
        paulis=lambda p: (1 - p, 0.0, 0.0, p),
    ),
    "atom_loss": _ChannelSpec(
        op=_atom_loss,
        max_p=1.0,
        operators=_atom_loss_operators,
        paulis=None,
        kraus=_atom_loss_branches,
    ),
}


def _kraus_map_on_wire(rho: torch.Tensor, operators: torch.Tensor, wire: int) -> torch.Tensor:
    """
    ``ρ ← Σ_k K_k ρ K_k†`` with every ``K_k`` acting on ``wire`` alone.

    ``rho`` has shape ``(*batch, 2^N, 2^N)`` and ``operators`` ``(k, 2, 2)``
    (from :data:`CHANNELS`).  Wire ``w`` is bit ``N − 1 − w`` of a basis
    index, so wire 0 is the most significant, the order in which
    ``qml.QubitDensityMatrix`` on wires ``0, …, N−1`` reads ρ.  A row index
    reshaped to ``(2^w, 2, 2^(N−1−w))`` therefore has wire ``w``'s bit on its
    middle axis, and so has a column index, and the map is::

        ρ'[x a y, u d v] = Σ_k Σ_(b, c) K_k[a, b] ρ[x b y, u c v] K_k*[d, c]

    that is ``(1 ⊗ K_k ⊗ 1) ρ (1 ⊗ K_k ⊗ 1)†`` summed over ``k``, with
    ``2^w`` and ``2^(N−1−w)`` the dimensions of the two identities.
    """
    dim = rho.shape[-1]
    n_wires = dim.bit_length() - 1
    batch = rho.shape[:-2]
    ops = operators.to(device=rho.device, dtype=rho.dtype)
    left, right = 2**wire, 2 ** (n_wires - 1 - wire)
    tensor = rho.reshape(*batch, left, 2, right, left, 2, right)
    tensor = torch.einsum("kab,...xbyucv,kdc->...xayudv", ops, tensor, ops.conj())
    return tensor.reshape(*batch, dim, dim)


def _kraus_map_on_every_wire(rho: torch.Tensor, operators: torch.Tensor) -> torch.Tensor:
    """
    The channel of ``_kraus_map_on_wire`` on wire 0, then 1, …, N − 1.

    The maps on different wires act on different tensor factors and commute,
    so this is the channel on all wires at once, whatever the order, as
    ``qml.noise.insert`` places it after a gate on all its wires.
    """
    for wire in range(rho.shape[-1].bit_length() - 1):
        rho = _kraus_map_on_wire(rho, operators, wire)
    return rho


#: The attribute by which a circuit function that evolves its segments in
#: torch (``AnalogRydbergLayer`` with ``gamma > 0``) builds its own noisy
#: version for ``position="all"``: ``func.<name>(channel, p)`` returns the
#: circuit function with the channel applied to ρ after every segment (see
#: *Circuits without gates between segments* in the module docstring).
_CHANNEL_AFTER_SEGMENTS = "_hqnn_channel_after_segments"


def qnode_shots(qnode: object) -> int | None:
    """The shot count ``qnode`` samples with, or ``None`` for exact values."""
    shots = getattr(getattr(qnode, "shots", None), "total_shots", None)
    return shots if isinstance(shots, int) else None


def validate_noise(
    p: float,
    position: str,
    *,
    p_name: str = "p",
    position_name: str = "position",
    channel: str = "depolarizing",
    channel_name: str = "channel",
) -> None:
    """
    Raise ``ValueError`` unless ``channel`` is known, ``0 <= p`` is at most the
    channel's maximum, and ``position`` is known.

    The ``*_name`` arguments are the names the messages use, so a caller that
    exposes these under other names (``noise_level``) is quoted.
    """
    if channel not in CHANNELS:
        raise ValueError(
            f"{channel_name} must be one of {', '.join(map(repr, CHANNELS))}; got {channel!r}."
        )
    max_p = CHANNELS[channel].max_p
    if not 0.0 <= p <= max_p:
        raise ValueError(f"{p_name} must lie in [0, {max_p}] for {channel!r}; got {p}.")
    positions = get_args(Position)
    if position not in positions:
        raise ValueError(
            f"{position_name} must be one of {', '.join(map(repr, positions))}; got {position!r}."
        )


#: The gates ``position="cz"`` places a channel after: the blockade CZ and CCZ
#: of ``entangler="rydberg"`` (and the CZ ladder of ``"hardware_efficient"``).
CZ_GATES: tuple[type[qml.operation.Operation], ...] = (qml.CZ, qml.CCZ)


def _record_nothing(wires: object) -> None:
    """A noise "operation" that records no gate (see ``_insert_noise``)."""


@qml.transform
def _insert_noise(
    tape: qml.tape.QuantumScript, op: Callable[..., object], op_args: object, position: Position
) -> tuple[qml.tape.QuantumScriptBatch, Callable[..., object]]:
    """
    ``qml.noise.insert(tape, op, op_args, position=position)``, plus ``"cz"``.

    ``"all"`` and ``"end"`` go to ``qml.noise.insert`` unchanged.  ``"cz"``
    places ``op(*op_args, wires=w)`` right after every operation in
    :data:`CZ_GATES`, once for each of its wires ``w`` in the gate's own wire
    order, as ``"all"`` does after every gate.  The tape is first decomposed
    by ``qml.noise.insert`` itself, run with ``_record_nothing`` at
    ``"start"``, so ``"cz"`` sees the operations ``"all"`` sees and its sites
    are those of ``"all"`` that follow a CZ or CCZ.

    Raises
    ------
    ValueError
        At ``"cz"``, if the decomposed tape has no CZ or CCZ.
    """
    if position != "cz":
        return qml.noise.insert(tape, op, op_args, position=position)
    [decomposed], _ = qml.noise.insert(tape, _record_nothing, (), position="start")
    args = op_args if isinstance(op_args, Sequence) else (op_args,)
    operations: list[qml.operation.Operator] = []
    n_gates = 0
    for gate in decomposed.operations:
        operations.append(gate)
        if isinstance(gate, CZ_GATES):
            n_gates += 1
            for wire in gate.wires:
                operations.extend(qml.tape.make_qscript(op)(*args, wires=wire).operations)
    if n_gates == 0:
        raise ValueError(
            "position='cz' places the channel after every CZ and CCZ, and this circuit has "
            "no CZ or CCZ, so it would run without noise.  entangler='rydberg' and "
            "'hardware_efficient' emit them; for gate noise on another circuit use "
            "position='all'."
        )
    new_tape = decomposed.copy(operations=operations)

    def null_postprocessing(results: Sequence[object]) -> object:
        return results[0]

    return [new_tape], null_postprocessing


def _mark_site(wires: object) -> None:
    """A noise "operation" that records one ``Identity`` per site (``_noise_site_count``)."""
    qml.Identity(wires=wires)


def _noise_site_count(
    qnode: qml.QNode, position: Position, *args: object, **kwargs: object
) -> int:
    """
    The number ``k`` of channel sites the density path places on ``qnode``'s
    circuit at ``position``, for the inputs ``*args, **kwargs``.

    A site is one wire of one channel insertion, so ``k`` is the exponent of
    the erasure kept fraction ``(1 − p)^k`` (*Atom loss* in the module
    docstring; :func:`_erasure_kept_fraction`).  It is counted by running the
    same insertion as the density path, :func:`_insert_noise`, twice on the
    circuit's tape: once with :func:`_mark_site`, which records one
    ``Identity`` wherever a channel would go, and once with
    :func:`_record_nothing`, which records none but decomposes the tape the
    same way.  ``k`` is the difference in operation count.  What that
    insertion does therefore defines ``k``:

    * ``"all"``: the sum of the gate widths, after ``qml.noise.insert`` has
      expanded templates and adjoints, so ``BasicEntanglerLayers`` on three
      wires counts as three ``RX`` and three ``CNOT``, 9 sites.  An operation
      that is not a gate but has wires, such as ``Barrier``, is a site as
      well, because the channel is inserted after it.  A state preparation
      at the start of the tape, such as ``AmplitudeEmbedding``, is not:
      ``qml.noise.insert`` places no channel after the tape's leading
      preparations, and a device that decomposes them into gates does so
      only after the insertion (``default.qubit`` and ``default.mixed``
      apply them whole).
    * ``"end"``: one site per wire of the tape, ``n_qubits`` for a circuit
      that acts on or measures every wire.
    * ``"cz"``: ``2·#CZ + 3·#CCZ`` on the same expanded tape; a circuit
      without either raises, as :func:`_insert_noise` does.

    Raises
    ------
    ValueError
        If ``position`` is unknown; at ``"cz"`` if the circuit has no CZ or
        CCZ; and at ``"all"`` on a circuit that applies the channel after its
        own segments (:class:`~hqnn_forge.encoding.AnalogRydbergLayer` with
        ``gamma > 0``, *Circuits without gates between segments* in the module
        docstring), whose sites are not on its tape.
    """
    positions = get_args(Position)
    if position not in positions:
        raise ValueError(
            f"position must be one of {', '.join(map(repr, positions))}; got {position!r}."
        )
    if position == "all" and hasattr(qnode.func, _CHANNEL_AFTER_SEGMENTS):
        raise ValueError(
            "The sites at position 'all' of a circuit that applies the channel after its own "
            "segments (AnalogRydbergLayer with gamma > 0) are not on its tape, so they cannot "
            "be counted from it."
        )
    # level=0, the circuit as written: _noisy_qnode builds a new QNode from
    # qnode.func, without the QNode's own transforms (a layer's batch
    # expansion, or the noise a post-hoc block inserted), and inserts into that.
    tape = qml.workflow.construct_tape(qnode, level=0)(*args, **kwargs)
    [marked], _ = _insert_noise(tape, _mark_site, (), position=position)
    [bare], _ = _insert_noise(tape, _record_nothing, (), position=position)
    return len(marked.operations) - len(bare.operations)


def _erasure_kept_fraction(p: float, n_sites: int) -> float:
    """
    The probability ``(1 − p)^k`` that no atom is lost at any of ``k = n_sites``
    sites: the fraction of samples an erasure keeps (*Atom loss* in the module
    docstring).

    Derivation.  At one site, atom loss has the Kraus operators
    ``K0 = sqrt(1 − p) I`` (no loss), ``K1 = sqrt(p) |1⟩⟨0|`` and
    ``K2 = sqrt(p) |1⟩⟨1|``.  An erasure flags a sample in which any site
    took ``K1`` or ``K2``, so a kept sample took ``K0`` at every site.  With
    ``U_j`` the gates between sites, its unnormalised state is
    ``K0 U_k ⋯ K0 U_1 ρ U_1† K0† ⋯ U_k† K0†``.  ``K0`` is a multiple of the
    identity, so it commutes with every ``U_j``; the ``k`` factors
    ``sqrt(1 − p)`` on each side give ``(1 − p)^(k/2)`` there, so
    ``(1 − p)^k`` for both sides together: the state is
    ``(1 − p)^k U ρ U†``, with ``U = U_k ⋯ U_1`` the noiseless circuit.  Its
    trace, the probability of the sample being kept, is ``(1 − p)^k``
    because ``Tr(U ρ U†) = 1``; it is dimensionless and does not depend on
    the state or the weights.  ``k = 0`` keeps every sample (``(1 − p)^0 =
    1``, also at ``p = 1``), ``p = 0`` keeps every sample and ``p = 1``
    with ``k ≥ 1`` none.

    Raises
    ------
    ValueError
        If ``p`` is outside [0, 1] or ``n_sites`` is not a non-negative int.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1.0] for 'atom_loss'; got {p}.")
    if isinstance(n_sites, bool) or not isinstance(n_sites, int) or n_sites < 0:
        raise ValueError(f"n_sites must be a non-negative int; got {n_sites!r}.")
    return (1.0 - p) ** n_sites


def _noisy_qnode(
    qnode: qml.QNode, n_qubits: int, p: float, position: Position, channel: Channel
) -> qml.QNode:
    # Explicit seed=None: PennyLane's default ("global") draws a seed from
    # np.random, which would advance the caller's NumPy RNG on every build
    # (#417).  The channel is simulated exactly, so the seed draws nothing:
    # density noise with shots is refused when the layer is built
    # (TrainingNoiseMixin._init_training_noise); revisit this if that ever changes.
    device = qml.device("default.mixed", wires=n_qubits, seed=None)
    after_segments = getattr(qnode.func, _CHANNEL_AFTER_SEGMENTS, None)
    if position == "all" and after_segments is not None:
        # The circuit applies the channel to ρ itself, after every segment
        # (module docstring, *Circuits without gates between segments*).
        return qml.QNode(
            after_segments(channel, p), device, diff_method="backprop", interface="torch"
        )
    base = qml.QNode(qnode.func, device, diff_method="backprop", interface="torch")
    return _insert_noise(base, CHANNELS[channel].op, p, position=position)


def training_noise_qnode(
    qnode: qml.QNode,
    n_qubits: int,
    p: float,
    position: Position = "all",
    *,
    channel: Channel,
) -> qml.QNode:
    """
    The noisy counterpart of ``qnode`` an encoding layer runs in train mode.

    Same construction as :func:`apply_depolarizing_noise` uses: the layer's
    circuit function on ``default.mixed`` with ``channel`` of strength ``p``
    inserted at ``position``, differentiated with backprop.  The layer's own
    ``device_name`` and ``diff_method`` apply to its noiseless path only;
    mixed-state simulation costs ``O(4^n)`` memory per sample, and training
    through it keeps one such state per operation for backprop (see the module
    docstring).

    Raises
    ------
    ValueError
        If ``channel`` is unknown, ``p`` is 0 or above the channel's maximum,
        or ``position`` is unknown.
    """
    validate_noise(p, position, channel=channel)
    if p == 0.0:
        raise ValueError("training_noise_qnode needs p > 0; p = 0 is the noiseless QNode itself.")
    return _noisy_qnode(qnode, n_qubits, p, position, channel)


@qml.transform
def _pauli_trajectories(
    tape: qml.tape.QuantumScript, p: float, position: Position, channel: Channel
) -> tuple[qml.tape.QuantumScriptBatch, Callable[..., object]]:
    """
    ``tape`` with one randomly drawn Pauli per sample at every channel site.

    The draw happens here, when the tape is built, so every forward pass
    draws afresh; the backward pass differentiates the tape that ran.
    """
    shape = () if tape.batch_size is None else (tape.batch_size,)
    n_draws = 1 if tape.batch_size is None else tape.batch_size
    paulis = CHANNELS[channel].paulis
    assert paulis is not None  # trajectory_noise_qnode refuses the others
    weights = torch.tensor(paulis(p), dtype=torch.float64)

    def pauli_error(wires: object) -> None:
        # 0 = I, 1 = X, 2 = Y, 3 = Z; Y = i·X·Z, so Y sets both bits.
        u = torch.multinomial(weights, n_draws, replacement=True).reshape(shape)
        qml.RZ(torch.pi * ((u == 2) | (u == 3)).to(torch.float64), wires=wires)
        qml.RX(torch.pi * ((u == 1) | (u == 2)).to(torch.float64), wires=wires)

    return _insert_noise(tape, pauli_error, (), position=position)


@qml.transform
def _kraus_trajectories(
    tape: qml.tape.QuantumScript, p: float, position: Position, channel: str
) -> tuple[qml.tape.QuantumScriptBatch, Callable[..., object]]:
    """
    ``tape`` with one weighted Kraus branch per sample at every channel site.

    At each site branch ``i ≥ 1`` is drawn with the fixed probability ``q_i``
    (branch 0 with the rest) and branch ``i`` applies ``K_i / sqrt(q_i)``.  The state is left unnormalised, so an
    expectation value is ``⟨ψ|O|ψ⟩`` of the weighted state, and its average
    over draws is ``Σ_i ⟨ψ|K_i† O K_i|ψ⟩``: the channel's output, exactly,
    site by site.  See the module docstring for what this rules out.
    """
    shape = () if tape.batch_size is None else (tape.batch_size,)
    kraus = CHANNELS[channel].kraus
    assert kraus is not None  # check_kraus_trajectories refuses a channel without
    matrices, q = kraus(p)
    # One uniform r per sample and site: branch 1 for r < q_1, branch 2 for
    # q_1 ≤ r < q_1 + q_2, ..., branch 0 for r ≥ Σ q_i.  bucketize counts the
    # edges at or below r, so branch = (count + 1) mod (number of branches);
    # with one jump branch this is ``r < q``, as before #419.  The edges are
    # cast to r's dtype, as the scalar ``q`` was in that comparison, so the
    # same uniforms give the same branches bit for bit (in float64 a uniform
    # between q and its float32 rounding would switch branch).
    edges = torch.tensor(np.cumsum(q), dtype=torch.float64)
    n_branches = len(q) + 1

    def kraus_branch(wires: object) -> None:
        r = torch.rand(shape)
        u = (torch.bucketize(r, edges.to(r.dtype), right=True) + 1) % n_branches
        qml.QubitUnitary(matrices[u], wires=wires, unitary_check=False)

    return _insert_noise(tape, kraus_branch, (), position=position)


#: Differentiation methods whose gradient through the weighted Kraus branches
#: equals the density channel's (enumerated in the tests).  A list of the
#: methods allowed, not of those refused: ``adjoint`` reverses the circuit
#: with each operation's adjoint as its inverse and is wrong, and a name such
#: as ``"best"`` resolves to it on lightning without saying so.
KRAUS_DIFF_METHODS = ("backprop", "parameter-shift", "finite-diff")

#: Devices checked to apply a non-unitary ``QubitUnitary`` matrix as given.
#: One that decomposes the operation runs a unitary in its place (#477).
KRAUS_DEVICES = ("default.qubit", "lightning.qubit")


def _kraus_sampled(channel: str) -> bool:
    """Whether ``channel``'s trajectories are weighted Kraus branches, not Pauli errors."""
    return CHANNELS[channel].paulis is None


def check_kraus_trajectories(channel: str, qnode: qml.QNode) -> None:
    """
    Raise ``ValueError`` if ``channel``'s trajectories cannot run on ``qnode``.

    Only channels that are not drawn as Pauli errors are affected: amplitude
    damping and atom loss, sampled by weighted Kraus branches.  Their states are
    unnormalised, so the gradient is right only for the methods in
    :data:`KRAUS_DIFF_METHODS` (``adjoint`` was off by 0.17 on a two-qubit
    test circuit, #357; ``diff_method=None`` computes none and is allowed),
    the matrices reach the simulator unchanged only on the devices in
    :data:`KRAUS_DEVICES`, and shot sampling, drawing from normalised
    probabilities, cannot represent them.  A channel with neither sampler is
    refused as well.
    """
    if not _kraus_sampled(channel):
        return
    if CHANNELS[channel].kraus is None:
        raise ValueError(f"{channel!r} has no trajectory sampler; use noise_method='density'.")
    diff_method = getattr(qnode, "diff_method", None)
    if diff_method is not None and diff_method not in KRAUS_DIFF_METHODS:
        raise ValueError(
            f"{channel!r} trajectories apply non-unitary Kraus branches, which "
            f"diff_method={diff_method!r} is not known to differentiate correctly "
            f"('adjoint' inverts every operation by its adjoint, and 'best' can "
            f"resolve to it).  Use diff_method='backprop', 'parameter-shift' or "
            f"'finite-diff', or noise_method='density'."
        )
    device = _qnode_device_name(qnode)
    if device not in KRAUS_DEVICES:
        raise ValueError(
            f"{channel!r} trajectories apply non-unitary matrices, which a device "
            f"that decomposes QubitUnitary would replace by unitaries without an "
            f"error; only {' and '.join(KRAUS_DEVICES)} are checked to apply them "
            f"as given, not {device!r}.  Use one of those, or noise_method='density'."
        )
    shots = qnode_shots(qnode)
    if shots is not None:
        raise ValueError(
            f"{channel!r} trajectories leave the state unnormalised, which sampling "
            f"shots={shots} cannot represent; use exact expectation values or "
            f"noise_method='density'."
        )


def trajectory_noise_qnode(
    qnode: qml.QNode, p: float, position: Position = "all", *, channel: Channel
) -> qml.QNode:
    """
    ``qnode`` with ``channel`` sampled as trajectories.

    Runs on ``qnode``'s own device and differentiation method; each call draws
    a fresh error pattern per sample (see the module docstring).  The average
    over draws equals :func:`training_noise_qnode`'s output.  The Pauli
    channels -- depolarizing, bit flip, phase flip, and phase damping, which
    is a phase flip -- are drawn as Pauli errors; amplitude damping and atom
    loss as weighted Kraus branches, which rules out ``adjoint``, shots and devices
    other than ``default.qubit`` and ``lightning.qubit`` (see
    :func:`check_kraus_trajectories`).

    Raises
    ------
    ValueError
        If ``p`` is 0 or out of range, ``position`` is unknown, or amplitude
        damping or atom loss is asked for on a ``qnode`` whose differentiation method,
        device or shots :func:`check_kraus_trajectories` refuses; and at
        ``"all"`` on the circuit of
        :class:`~hqnn_forge.encoding.AnalogRydbergLayer` with ``gamma > 0``,
        which has no gate between its segments and holds ρ anyway, so
        sampling there would save no memory over the exact channel
        (*Circuits without gates between segments* in the module docstring;
        #717).
    """
    validate_noise(p, position, channel=channel)
    if p == 0.0:
        raise ValueError(
            "trajectory_noise_qnode needs p > 0; p = 0 is the noiseless QNode itself."
        )
    if position == "all" and hasattr(qnode.func, _CHANNEL_AFTER_SEGMENTS):
        raise ValueError(
            "noise_method='trajectories' at position 'all' is not available on a circuit that "
            "evolves its segments outside the circuit (AnalogRydbergLayer with gamma > 0): "
            "drawn after its one density-matrix preparation, the errors would act once, as "
            "at 'end', not after every segment, and the circuit holds the 4^N density matrix "
            "anyway, so sampling would save no memory.  Use noise_method='density', which "
            "applies the channel exactly after every segment at that same cost, or position "
            "'end'."
        )
    if not _kraus_sampled(channel):
        return _pauli_trajectories(qnode, p=p, position=position, channel=channel)
    check_kraus_trajectories(channel, qnode)
    return _kraus_trajectories(qnode, p=p, position=position, channel=channel)


def _qnode_device_name(qnode: qml.QNode) -> str:
    """The name the QNode's device was created by, such as ``"default.qubit"``."""
    device = qnode.device
    # A legacy device keeps that name in short_name, and a description in name.
    return str(getattr(device, "short_name", None) or device.name)


@contextmanager
def _swapped_qnode(qlayer: qml.qnn.TorchLayer, target: qml.QNode) -> Iterator[None]:
    """Temporarily replace ``qlayer.qnode`` with ``target`` for execution."""
    original = qlayer.qnode
    qlayer.qnode = target
    try:
        yield
    finally:
        qlayer.qnode = original


def run_with_training_noise(
    qlayer: qml.qnn.TorchLayer,
    noisy_qnode: qml.QNode,
    x: torch.Tensor,
    n_trajectories: int = 1,
    *,
    name: str = "n_trajectories",
) -> torch.Tensor:
    """
    Evaluate ``qlayer`` on ``x`` with ``noisy_qnode`` in place of its QNode.

    ``n_trajectories > 1`` (the ``"trajectories"`` method only) runs each
    sample that many times and returns the mean, each run with its own draw.
    The ``k = n_trajectories`` runs are one batch: ``x`` repeated ``k`` times
    sample by sample, ``x.repeat_interleave(k, dim=0)``, with a single sample
    (``x.ndim == 1``) taken as a batch of one.  That copy holds ``k · b``
    bytes, ``b`` those of ``x``, and torch holds at most ``(2^63 − 1) // b``
    draws (it counts a tensor's bytes in ``int64``), so a ``k`` above that is
    refused with a ``ValueError`` naming it (``name``: the layers pass
    ``"noise_trajectories"``, #895).  Above it torch fails naming no
    argument, ``Storage size calculation overflowed`` or ``Overflow when
    unpacking long long``; at the bound it is reached and refuses to
    allocate, stating the bytes.  The repeat is the first tensor built from
    the count, so a larger one never gets past it, and one torch can
    allocate goes on to the circuit as a batch of ``k`` times as many
    samples, as any batch of that size would.  With ``k = 1``, or inside a
    noise block (below), nothing is repeated and ``k`` is not used.

    If :func:`apply_depolarizing_noise` is active on the layer, its channel
    (none at ``p = 0``) is kept and the training-time one is not applied: the
    post-hoc wrapper is the evaluation instrument and wins.  The original
    QNode is restored afterwards, including when the forward pass raises.
    """
    if getattr(qlayer, "_hqnn_noise_depth", 0) > 0:
        return qlayer(x)
    if n_trajectories == 1:
        with _swapped_qnode(qlayer, noisy_qnode):
            return qlayer(x)
    batched = x.ndim > 1
    dtype = str(x.dtype).removeprefix("torch.")
    # max(…, 1): an empty batch repeats to nothing, but the count must still be an int64.
    _held_count(
        n_trajectories,
        n_trajectories,
        name,
        max(x.numel() * x.element_size(), 1),
        f"draws whose repeat of the {tuple(x.shape)} {dtype} inputs",
    )
    # Sample-major repeat: rows k·i … k·i + k − 1 are sample i's draws.
    repeated = (x if batched else x.unsqueeze(0)).repeat_interleave(n_trajectories, dim=0)
    with _swapped_qnode(qlayer, noisy_qnode):
        out = qlayer(repeated)
    out = out.reshape(-1, n_trajectories, *out.shape[1:]).mean(dim=1)
    return out if batched else out[0]


def validate_noise_method(method: str, n_trajectories: object) -> int:
    """
    ``n_trajectories`` as a plain ``int``; ``ValueError`` unless ``method`` is
    known and ``n_trajectories`` fits it.

    ``n_trajectories`` must be a Python or NumPy integer ``>= 1`` (not a
    ``bool``), as ``check_int`` in ``hqnn_forge._validation`` checks every
    count (#662; a NumPy integer was refused before), and 1 for
    ``"density"``, which is exact and has nothing to average.  The method
    is checked first.
    """
    if method not in ("density", "trajectories"):
        raise ValueError(f"noise_method must be 'density' or 'trajectories'; got {method!r}.")
    n_trajectories = check_int(n_trajectories, "noise_trajectories", minimum=1)
    if method == "density" and n_trajectories != 1:
        raise ValueError(
            f"noise_trajectories={n_trajectories} needs noise_method='trajectories'; the "
            f"density method is exact and has nothing to average."
        )
    return n_trajectories


MAX_TRAINING_NOISE_QUBITS = 6
"""Above this many qubits, a layer built with ``noise_method="density"`` warns."""


class TrainingNoiseMixin:
    """
    Training-time noise for an encoding layer: construction, dispatch and repr.

    The one implementation behind every layer's ``noise_level``,
    ``noise_position``, ``noise_method``, ``noise_trajectories`` and
    ``readout_error``.  A layer
    calls :meth:`_init_training_noise` once its QNode exists, runs its circuit
    through :meth:`_run_circuit` (train mode with noise: the noisy QNode, else
    ``qlayer`` itself; eval passes under ``torch.no_grad()`` dispatch to an
    undifferentiated QNode when ``diff_method="adjoint"``) and appends
    :meth:`_noise_repr` to ``extra_repr``.
    Everything else -- validation at construction, the memory warning, the
    QNode swap and its restore, the precedence of
    :func:`apply_depolarizing_noise` -- happens here.

    A readout error is classical and is applied to the circuit's output, not
    inside it: the layer's own ``readout_error`` in train mode, or
    :func:`apply_readout_error`'s in either mode.  It therefore exists only on
    the :meth:`_run_circuit` path; ``qlayer(prepare_inputs(x))`` called
    directly never has it.
    """

    qlayer: qml.qnn.TorchLayer
    training: bool
    noise_level: float
    noise_channel: Channel
    noise_position: Position
    noise_method: NoiseMethod
    noise_trajectories: int
    readout_error: tuple[float, float] | None
    _training_noise_qnode: qml.QNode | None
    _eval_qnode_cache: tuple[qml.QNode, qml.QNode] | None

    def _init_training_noise(
        self,
        qnode: qml.QNode,
        n_qubits: int,
        noise_level: float,
        noise_position: Position,
        noise_method: NoiseMethod,
        noise_trajectories: int,
        *,
        shots: int | None = None,
        noise_channel: Channel = "depolarizing",
        readout_error: tuple[float, float] | None = None,
    ) -> None:
        """
        Validate the options and build the train-mode QNode (``None`` without noise).

        ``readout_error``, a pair ``(p01, p10)``, is applied to the layer's
        output in train mode on top of any channel; see
        :func:`readout_error_map`.

        ``noise_channel`` is the channel ``noise_level`` is the strength of.
        The trajectory method samples amplitude damping by weighted Kraus
        branches, which only some differentiation methods and devices run
        correctly, and shots cannot (:func:`check_kraus_trajectories`); the
        rest is refused here too.

        With ``shots``, only ``noise_method="trajectories"`` is accepted: it runs
        the layer's own sampled QNode, while the density method runs the exact
        channel on ``default.mixed``, which would train on exact expectation
        values in a layer meant to see sampled ones.

        Raises ``ValueError`` for an option out of range, whatever
        ``noise_level`` is, so a bad value does not wait for the day the noise
        is switched on.  Warns when the density method is asked for past
        :data:`MAX_TRAINING_NOISE_QUBITS`.
        """
        validate_noise(
            noise_level,
            noise_position,
            p_name="noise_level",
            position_name="noise_position",
            channel=noise_channel,
            channel_name="noise_channel",
        )
        noise_trajectories = validate_noise_method(noise_method, noise_trajectories)
        if noise_method == "trajectories":
            check_kraus_trajectories(noise_channel, qnode)
        self.noise_channel = noise_channel
        self.noise_level = noise_level
        self.noise_position = noise_position
        self.noise_method = noise_method
        self.noise_trajectories = noise_trajectories
        self.readout_error = validate_readout_error(readout_error)
        self._training_noise_qnode = None
        if noise_level == 0.0:
            return
        if shots is not None and noise_method == "density":
            raise ValueError(
                f"noise_method='density' simulates the exact channel and ignores shots={shots}; "
                f"use noise_method='trajectories', which samples the noise on the layer's own "
                f"shot-based QNode."
            )
        if noise_method == "trajectories":
            self._training_noise_qnode = trajectory_noise_qnode(
                qnode, noise_level, noise_position, channel=noise_channel
            )
            return
        if n_qubits > MAX_TRAINING_NOISE_QUBITS:
            warnings.warn(
                f"noise_level > 0 trains on default.mixed, which keeps a batch × 4^n density "
                f"matrix per operation for backprop; at n_qubits={n_qubits} (practical limit "
                f"about {MAX_TRAINING_NOISE_QUBITS}) a training step may run out of memory.  "
                f"noise_method='trajectories' samples the same noise at pure-state cost; "
                f"see hqnn_forge.noise.",
                RuntimeWarning,
                stacklevel=3,
            )
        self._training_noise_qnode = training_noise_qnode(
            qnode, n_qubits, noise_level, noise_position, channel=noise_channel
        )

    @property
    def shots(self) -> int | None:
        """
        The shot count the layer samples with now; ``None`` for exact values.

        Read from the QNode the layer runs, so it follows
        :func:`apply_shots` (and is ``None`` inside a ``p > 0``
        :func:`apply_depolarizing_noise` block, which simulates the exact
        channel) instead of repeating the construction argument.
        """
        return qnode_shots(self.qlayer.qnode)

    def _eval_qnode_for(self, qnode: qml.QNode) -> qml.QNode:
        """
        Return an undifferentiated (``diff_method=None``) clone of *qnode* for
        adjoint passes under ``torch.no_grad()`` (#426, #439).

        Preserves the execution configuration and transforms pipeline (including
        ``broadcast_expand``) while skipping unused adjoint Jacobian evaluations.
        Caches ``(source_qnode, eval_qnode)`` on the layer instance so that QNode
        copies produced by transforms invalidate the cache.
        """
        if getattr(qnode, "diff_method", None) != "adjoint":
            return qnode
        cached = getattr(self, "_eval_qnode_cache", None)
        if cached is not None and cached[0] is qnode:
            return cached[1]
        eval_qnode = qnode.update(diff_method=None)
        self._eval_qnode_cache = (qnode, eval_qnode)
        return eval_qnode

    def _run_circuit(self, x: torch.Tensor) -> torch.Tensor:
        """
        ``qlayer(x)``, through the noisy QNode in train mode when there is one
        (see :meth:`_run_qnode`), then through a readout error:
        :func:`apply_readout_error`'s if a block is open, else the layer's own
        ``readout_error`` in train mode.  Inside an
        :func:`apply_depolarizing_noise` block the layer's own is not applied,
        like the rest of its training noise (see
        :func:`run_with_training_noise`), so a ``p = 0`` block stays the
        noiseless model.  On exact values the error is
        :func:`readout_error_map`; on a sampled layer the shots behind each
        output are flipped (:func:`_flip_shots`), with the map's gradient.
        """
        out = self._run_qnode(x)
        readout = getattr(self.qlayer, "_hqnn_readout_error", None)
        if readout is None and self.training and getattr(self.qlayer, "_hqnn_noise_depth", 0) == 0:
            # getattr: a layer pickled whole before #358 has no such attribute.
            readout = getattr(self, "readout_error", None)
        if readout is None:
            return out
        shots = self.shots
        if shots is None or readout == (0.0, 0.0):
            # Exact values: the map is the whole effect.  (0, 0) flips nothing.
            return readout_error_map(out, *readout)
        p01, p10 = readout
        flipped = _flip_shots(
            out,
            shots * self._draws_per_output(),
            p01,
            p10,
            _flip_generator(self.qlayer.qnode.device),
        )
        if not out.requires_grad:
            return flipped
        # The value of the flipped shots, the gradient of the map (see
        # _flip_shots): mapped - mapped.detach() is exactly zero.
        mapped = readout_error_map(out, *readout)
        return flipped + (mapped - mapped.detach())

    def _draws_per_output(self) -> int:
        """
        How many trajectory draws :meth:`_run_qnode` averages into each output.

        ``noise_trajectories`` when it runs the train-mode noise QNode through
        :func:`run_with_training_noise` (train mode, noise built, no
        :func:`apply_depolarizing_noise` block open), else 1.  On a sampled
        layer each draw has its own ``shots``, so an output is an estimate
        from ``shots`` times this many shots.
        """
        if (
            self.training
            and self._training_noise_qnode is not None
            and getattr(self.qlayer, "_hqnn_noise_depth", 0) == 0
        ):
            return self.noise_trajectories
        return 1

    def _run_qnode(self, x: torch.Tensor) -> torch.Tensor:
        """
        ``qlayer(x)``, through the noisy QNode in train mode when there is one;
        dispatches to an undifferentiated QNode under ``torch.no_grad()`` when
        ``diff_method='adjoint'``.
        """
        if self.training and self._training_noise_qnode is not None:
            in_shot_block = (
                getattr(self.qlayer, "_hqnn_shots_original", None) is not None
                and getattr(self.qlayer, "_hqnn_noise_depth", 0) == 0
            )
            if in_shot_block and self.noise_method == "density":
                # The density QNode simulates the exact channel and would
                # train on exact values inside the shot block.
                raise RuntimeError(
                    "noise_method='density' training noise simulates the exact channel and "
                    "would ignore apply_shots; evaluate in eval mode inside apply_shots, or "
                    "build the layer with noise_method='trajectories', which samples."
                )
            if in_shot_block and _kraus_sampled(self.noise_channel) and self.shots is not None:
                # apply_shots left the exact trajectory QNode in place: the
                # weighted branches cannot be sampled.
                raise RuntimeError(
                    f"{self.noise_channel!r} trajectories leave the state unnormalised, "
                    f"which sampling inside apply_shots cannot represent; evaluate in eval "
                    f"mode inside apply_shots."
                )
            target = self._training_noise_qnode
            if not torch.is_grad_enabled():
                target = self._eval_qnode_for(target)
            return run_with_training_noise(
                self.qlayer, target, x, self.noise_trajectories, name="noise_trajectories"
            )
        target = self.qlayer.qnode
        if not torch.is_grad_enabled():
            target = self._eval_qnode_for(target)
        if target is not self.qlayer.qnode:
            with _swapped_qnode(self.qlayer, target):
                return self.qlayer(x)  # type: ignore[no-any-return]
        return self.qlayer(x)  # type: ignore[no-any-return]

    def _noise_repr(self) -> str:
        """The ``extra_repr`` fragment for the training noise; empty without it."""
        readout_error = getattr(self, "readout_error", None)
        readout = "" if readout_error is None else f", readout_error={readout_error}"
        if not self.noise_level:
            return readout
        text = f", noise_level={self.noise_level}, noise_position={self.noise_position!r}"
        if self.noise_channel != "depolarizing":
            text += f", noise_channel={self.noise_channel!r}"
        if self.noise_method != "density":
            text += (
                f", noise_method={self.noise_method!r}, "
                f"noise_trajectories={self.noise_trajectories}"
            )
        return text + readout


def validate_readout_error(
    readout_error: object, name: str = "readout_error"
) -> tuple[float, float] | None:
    """
    ``readout_error`` as a pair of plain floats ``(p01, p10)``, or ``None``.

    Accepts any ordered pair of real numbers in [0, 1] -- a tuple, a list, an
    array or a tensor of two, NumPy scalars included -- and returns built-in
    floats, which is the form to store: it survives a checkpoint and does not
    alias the caller's object.

    Raises
    ------
    ValueError
        Unless ``readout_error`` is ``None`` or such a pair.  A string, a
        mapping and a set are refused: they have no ``(p01, p10)`` order.  So
        is a boolean of any kind (``bool``, ``np.bool_``, a boolean tensor):
        a comparison result is not a probability.  So is an element that is
        not a scalar, such as the rows of a 2 × 1 array or tensor.
    """
    if readout_error is None:
        return None
    try:
        if isinstance(readout_error, (str, bytes, Mapping, AbstractSet)):
            raise TypeError
        pair: tuple[object, ...] = tuple(readout_error)  # type: ignore[arg-type]
    except TypeError:
        pair = ()
    if len(pair) != 2:
        raise ValueError(f"{name} must be None or a pair (p01, p10); got {readout_error!r}.")
    values = []
    for label, value in zip(("p01", "p10"), pair, strict=True):
        try:
            # ndim: float() would take a one-element array or tensor.
            if isinstance(value, (bool, np.bool_, str, bytes)) or getattr(value, "ndim", 0) != 0:
                raise TypeError
            if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
                raise TypeError
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, RuntimeError):
            number = math.nan
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"{name}: {label} must be a number in [0, 1]; got {value!r}.")
        values.append(number)
    return values[0], values[1]


def readout_error_map(expectations: torch.Tensor, p01: float, p10: float) -> torch.Tensor:
    """
    ⟨Z⟩ of each measured qubit after an asymmetric readout error.

    Each measured bit reads 1 instead of 0 with probability ``p01`` and 0
    instead of 1 with probability ``p10``: a classical confusion matrix on the
    qubit's outcome distribution.  With ``P(0) = (1 + ⟨Z⟩)/2`` that gives

        ⟨Z⟩ → (1 − p01 − p10) ⟨Z⟩ + (p10 − p01),

    exactly, for every single-qubit ⟨Z⟩ readout, which is all the layers
    measure.  ``p01 = p10 = p`` is ``"bit_flip"`` at ``position="end"``.

    This is the effect on exact expectation values.  A sampled layer
    (``shots``, or inside :func:`apply_shots`) flips its shots instead
    (#486), so that the spread is that of a device with this readout error;
    the map is then the mean of that output and gives its gradient (see
    :func:`apply_readout_error`).
    """
    return (1.0 - p01 - p10) * expectations + (p10 - p01)


def _flip_shots(
    estimates: torch.Tensor, shots: int, p01: float, p10: float, rng: np.random.Generator
) -> torch.Tensor:
    """
    Sampled ⟨Z⟩ estimates with each of their ``shots`` shots read through the error.

    Outcome 0 is ``Z = +1``, so an estimate ``ẑ`` from ``N = shots`` shots
    is ``k = N (1 + ẑ) / 2`` zeros and ``N − k`` ones (``ẑ = (2k − N)/N``).
    A 0 reads 1 with probability ``p01`` and a 1 reads 0 with ``p10``, each
    shot independently, so the zeros read out are

        k' = Binomial(k, 1 − p01) + Binomial(N − k, p10),

    exactly in distribution, with no access to the individual shots; the
    result is ``(2k' − N)/N``.  Given ``k``, ``E[k'] = k (1 − p01) + (N − k)
    p10``, so ``E[ẑ' | ẑ] = (1 − p01 − p10) ẑ + (p10 − p01)``, the map of
    :func:`readout_error_map`.  Unconditionally, for ``N`` independent shots,
    each flipped shot reads 0 with probability ``(1 + ⟨Z'⟩)/2``, so ``k'`` is
    ``Binomial(N, (1 + ⟨Z'⟩)/2)``: mean ``⟨Z'⟩`` and variance
    ``(1 − ⟨Z'⟩²)/N``.

    ``k`` is rounded to the nearest integer in ``[0, N]``: a float32 estimate
    places it within about ``3e-8 · N`` of one, so this is exact below about
    10⁷ shots.  Elementwise, any shape; the zeros' draws come first, from
    ``rng``.  Returns a tensor without gradient, in ``estimates``' dtype and
    device.

    Each binomial is drawn by inversion (:func:`_binomial_by_inversion`), from
    one uniform per element, not with ``rng.binomial``: that one's rejection
    sampler takes a number of uniforms that depends on the count, so SPSA's
    two evaluations, whose counts differ, would leave the shared generator
    out of step after the first such element.  By inversion every call takes
    exactly ``2 · estimates.numel()`` uniforms, and the flipped count rises
    with the uniform, so the two sides stay coupled.
    """
    values = estimates.detach().to("cpu", torch.float64).numpy()
    zeros = np.clip(np.rint(shots * (1.0 + values) / 2.0), 0, shots).astype(np.int64)
    flipped = _binomial_by_inversion(zeros, 1.0 - p01, rng) + _binomial_by_inversion(
        shots - zeros, p10, rng
    )
    result = torch.from_numpy((2.0 * flipped - shots) / shots)
    return result.to(dtype=estimates.dtype, device=estimates.device)


def _binomial_by_inversion(counts: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """
    ``Binomial(counts, p)`` elementwise, as the quantile of one uniform each.

    Takes exactly ``counts.size`` uniforms from ``rng`` whatever the counts
    and ``p``.  ``p = 0`` and ``p = 1`` are set exactly, so that a uniform at
    the end of its range cannot give the one count they exclude.
    """
    uniforms = 1.0 - rng.random(counts.shape)  # in (0, 1]: the quantile at 0 is -1
    if p == 0.0:
        return np.zeros_like(counts)
    if p == 1.0:
        return counts.copy()
    return binom.ppf(uniforms, counts, p).astype(np.int64)


def _flip_generator(device: object) -> np.random.Generator:
    """
    The generator a sampled layer's readout flips are drawn from.

    ``device``'s own NumPy generator, the one its shots are sampled with:
    PennyLane's simulators keep it in ``_rng`` (``default.qubit``,
    ``default.mixed`` and the lightning devices do), so a layer built with
    ``seed`` repeats its flips as it repeats its shots, and SPSA's common
    random numbers (``model=``, which restores these generators between its
    two evaluations) cover the flips too.  A device without one, such as
    hardware, gets a generator seeded from torch's global generator, so
    ``torch.manual_seed`` makes the flips repeat there; that takes one draw
    from torch's generator per sampled forward pass, which moves the draws
    after it (dropout masks, trajectory noise) against a run without the
    readout error.
    """
    rng = device_generator(device)
    if rng is not None:
        return rng
    return np.random.default_rng(int(torch.randint(2**63 - 1, ())))


@contextmanager
def apply_readout_error(model: nn.Module, p01: float, p10: float) -> Iterator[nn.Module]:
    """
    Evaluate ``model`` with an asymmetric readout error for the ``with`` block.

    Applies :func:`readout_error_map` to the quantum layer's output, in train
    and eval mode alike, without touching the weights, and on top of an open
    :func:`apply_depolarizing_noise` or :func:`apply_shots` block.  A layer's
    own training-time ``readout_error`` is replaced, not added to, while the
    block is open.

    **Sampled layers** (#486).  With ``shots`` (the layer's own, or an
    :func:`apply_shots` block's) the error flips every shot rather than
    rescaling the estimate: each output has the distribution of the mean of
    ``shots`` flipped shots, mean ``⟨Z'⟩`` and variance
    ``(1 − ⟨Z'⟩²)/shots``, which is what a device with this readout error
    gives.  An estimate ``ẑ`` from ``N`` shots is ``k = N (1 + ẑ)/2``
    zeros (outcome 0 is ``Z = +1``); the zeros read out are
    ``Binomial(k, 1 − p01) + Binomial(N − k, p10)``, exactly in
    distribution, and the output is ``(2k' − N)/N``.  The same applies
    to the layer's own ``readout_error`` in train mode.

    * *Generator.*  The flips are drawn from the device's own NumPy
      generator, the one the shots come from, so a layer built with ``seed``
      repeats them whatever torch's seed, and SPSA's common random numbers
      cover them; a device without one gets a generator seeded from torch's
      (one draw from it per forward pass).
    * *Trajectories.*  With ``noise_method="trajectories"`` in train mode an
      output is the mean of ``noise_trajectories`` draws of ``shots`` shots
      each; the flips are drawn on the pooled count of all of them.  The
      shots are flipped independently, and a sum of independent binomials
      with the same probability is the binomial of the summed count, so this
      is the same in distribution as flipping each draw's shots.
    * *Gradient.*  A flipped count is piecewise constant in the weights, so
      its own derivative is zero almost everywhere.  The output therefore
      carries the gradient of ``readout_error_map`` of the sampled estimate,
      ``(1 − p01 − p10)`` times the sampled gradient, the same estimator as
      before #486 (a seeded layer's values differ, as the flips now draw from
      its generator before the backward pass's shots): the
      conditional mean of the flipped output given the shots is exactly that
      map, so with ``parameter-shift``'s unbiased sampled gradient this is an
      unbiased estimate of ``∂⟨Z'⟩/∂θ``.  SPSA uses the flipped values
      themselves.
    * ``(0, 0)`` draws nothing and returns the sampled estimate unchanged.

    On exact values (``shots=None``) the map is the whole effect, unchanged.

    The map is applied where the layer runs its circuit
    (:meth:`TrainingNoiseMixin._run_circuit`), not inside the QNode, so the
    layer must be a :class:`TrainingNoiseMixin` whose ``forward`` goes through
    it, as every built-in encoding layer's does.  Code that runs the circuit
    itself inside the block -- a direct ``layer.qlayer(...)`` call, or
    :mod:`hqnn_forge.kernels`, which rebuild it from ``qlayer.qnode`` -- gets
    its output without the error.

    Raises
    ------
    ValueError
        If ``p01`` or ``p10`` is not in [0, 1].
    TypeError
        If ``model`` has no quantum layer, or the layer is not a
        :class:`TrainingNoiseMixin`: the block would do nothing on it, and
        the model would read as untouched by readout error.
    RuntimeError
        If a block is already open on the same layer.
    """
    pair = validate_readout_error((p01, p10), "(p01, p10)")
    layer, qlayer, _ = resolve_encoding_layer(model, "apply_readout_error")
    if not isinstance(layer, TrainingNoiseMixin):
        raise TypeError(
            f"apply_readout_error needs an encoding layer that inherits TrainingNoiseMixin "
            f"and runs its circuit through _run_circuit; got {type(layer).__name__}, on "
            f"which the readout error would silently not be applied."
        )
    if getattr(qlayer, "_hqnn_readout_error", None) is not None:
        raise RuntimeError("apply_readout_error cannot be nested on the same layer.")
    qlayer._hqnn_readout_error = pair
    try:
        yield model
    finally:
        qlayer._hqnn_readout_error = None


@contextmanager
def apply_depolarizing_noise(
    model: nn.Module,
    p: float,
    *,
    position: Position = "all",
    channel: Channel = "depolarizing",
) -> Iterator[nn.Module]:
    """
    Run ``model``'s quantum layer with noise inside the block.

    Named for its default channel; ``channel`` selects any of :data:`CHANNELS`.

    Parameters
    ----------
    model:
        A hybrid classifier or an encoding layer.
    p:
        Strength of each channel: the depolarizing probability in [0, 0.75],
        or the damping / flip / loss probability in [0, 1].
    position:
        ``"all"``, ``"end"`` or ``"cz"`` (after every CZ and CCZ only); see
        the module docstring.
    channel:
        ``"depolarizing"`` (default), ``"amplitude_damping"``,
        ``"phase_damping"``, ``"bit_flip"``, ``"phase_flip"`` or
        ``"atom_loss"`` (a lost atom read out as ``|1⟩``, so that
        ``noise_sweep(..., channel="atom_loss")`` sweeps the loss rate); see
        the module docstring.

    Yields
    ------
    nn.Module
        ``model`` itself, for convenience.

    Raises
    ------
    TypeError
        If ``model`` has no quantum layer.
    ValueError
        If ``p`` or ``position`` is out of range.
    RuntimeError
        If the layer is already running a replaced QNode (nested use).

    Notes
    -----
    The original QNode is restored on exit, including when the block raises.
    Gradients flow through the noisy circuit, so the block can also be used to
    fine-tune under noise.  The kernels of :mod:`hqnn_forge.kernels` raise
    inside a block with ``p > 0``, on every layer and at every position: pass
    their ``noise_level`` and ``noise_position`` outside the block instead
    (#937).
    """
    validate_noise(p, position, channel=channel)
    _, qlayer, n_qubits = resolve_encoding_layer(model, "apply_depolarizing_noise")
    # Two separate markers.  _hqnn_noise_depth counts open blocks of any p and
    # is what tells run_with_training_noise to skip a layer's train-mode
    # channel.  _hqnn_noise_original is set only while a p > 0 block has
    # replaced the QNode, and is the nesting guard.  p = 0 touches only the
    # depth, so it neither raises inside a p > 0 block (whose channel stays in
    # charge) nor blocks a p > 0 block opened inside it.
    if p > 0.0 and getattr(qlayer, "_hqnn_noise_original", None) is not None:
        raise RuntimeError("apply_depolarizing_noise cannot be nested on the same layer.")
    original = qlayer.qnode
    # The noisy QNode simulates the exact channel on default.mixed, so a
    # sampled layer (built with shots, or inside apply_shots) would silently
    # return exact values here -- the reason density training noise refuses
    # shots too.
    shots = qnode_shots(original)
    if p > 0.0 and shots is not None:
        raise RuntimeError(
            f"apply_depolarizing_noise simulates the exact channel and would ignore the "
            f"layer's shots={shots}; evaluate the noise without shots, or the shots "
            f"without the noise block."
        )
    # Build the replacement before touching the layer. default.mixed refuses
    # more than 23 wires, and a failure here has to leave the layer as it was:
    # arming the guard first would leave it armed with no block to disarm it,
    # and every later call on that layer would raise "cannot be nested".
    noisy = _noisy_qnode(original, n_qubits, p, position, channel) if p > 0.0 else None
    qlayer._hqnn_noise_depth = getattr(qlayer, "_hqnn_noise_depth", 0) + 1
    if noisy is not None:
        qlayer._hqnn_noise_original = original
        qlayer.qnode = noisy
    try:
        yield model
    finally:
        if noisy is not None:
            qlayer.qnode = original
            qlayer._hqnn_noise_original = None
        qlayer._hqnn_noise_depth -= 1


def _readout_pair(error: object) -> tuple[float, float]:
    """``(p01, p10)`` from a pair, or ``(p, p)`` from one number; validated."""
    try:
        # A 0-d tensor or array defines __iter__ and raises from it.
        iter(error)  # type: ignore[call-overload]
    except TypeError:
        error = (error, error)
    pair = validate_readout_error(error, "each readout error")
    if pair is None:
        raise ValueError("each readout error must be a pair (p01, p10) or a number; got None.")
    return pair


class NoiseSweepPoint(NamedTuple):
    """One noise level of a sweep."""

    #: The channel strength, or ``(p01, p10)`` for ``channel="readout"``.
    p: float | tuple[float, float]
    probabilities: torch.Tensor
    score: float | None


def noise_sweep(
    model: nn.Module,
    X: torch.Tensor,
    ps: Iterable[float] | Iterable[float | tuple[float, float]],
    *,
    position: Position = "all",
    channel: Channel | Literal["readout"] = "depolarizing",
    y: torch.Tensor | None = None,
    score_fn: Callable[[torch.Tensor, torch.Tensor], float] | None = None,
) -> list[NoiseSweepPoint]:
    """
    Predict ``X`` at each noise level in ``ps``, without retraining.

    Parameters
    ----------
    model:
        A classifier with ``predict_proba`` (the hybrid classifiers).
    X:
        Inputs to evaluate.
    ps:
        Channel strengths, each in the channel's range; consumed once.  With
        ``channel="readout"``, readout errors instead: a pair ``(p01, p10)``,
        or one number ``p`` for the symmetric ``(p, p)``.  Numbers may be
        NumPy scalars or 0-d tensors, so a ``torch.linspace`` works for
        either kind of channel.  ``ps`` is always the list of levels: a
        single asymmetric error is ``[(p01, p10)]``.  A bare ``(p01, p10)``
        is two symmetric levels, ``(p01, p01)`` and ``(p10, p10)``, unlike
        the two arguments of :func:`apply_readout_error`.
    position, channel:
        Passed to :func:`apply_depolarizing_noise`.  ``channel="readout"``
        sweeps :func:`apply_readout_error` instead; ``position`` is then
        validated but has no effect.
    y, score_fn:
        If both are given, ``score_fn(y, probabilities)`` is recorded per level,
        e.g. ``lambda y, p: find_optimal_threshold(y, p).score``.

    Returns
    -------
    list[NoiseSweepPoint]
        In the order of ``ps``.

    Raises
    ------
    ValueError
        If only one of ``y`` and ``score_fn`` is given, if ``channel`` is
        neither a noise channel nor ``"readout"``, or if any level is out
        of range -- checked before the first evaluation, not as the sweep
        reaches it.
    TypeError
        If ``model`` has no ``predict_proba``, or with ``channel="readout"``
        if its quantum layer is not a :class:`TrainingNoiseMixin` (see
        :func:`apply_readout_error`).
    """
    if (y is None) != (score_fn is None):
        raise ValueError("pass both y and score_fn, or neither.")
    predict = getattr(model, "predict_proba", None)
    if not callable(predict):
        raise TypeError(
            f"noise_sweep needs a model with predict_proba; got {type(model).__name__}."
        )
    if channel != "readout" and channel not in CHANNELS:
        # validate_noise would list the noise channels only.
        names = ", ".join(map(repr, (*CHANNELS, "readout")))
        raise ValueError(f"channel must be one of {names}; got {channel!r}.")
    # Materialised and range-checked up front: the levels may arrive as a
    # generator, and a bad one at the end would otherwise be found only after
    # every earlier (O(4^n)) evaluation had already been paid for.
    blocks: list[
        tuple[float | tuple[float, float], Callable[[], AbstractContextManager[nn.Module]]]
    ]
    if channel == "readout":
        # position is unused but still checked, as for every other channel.
        validate_noise(0.0, position)
        blocks = [
            (pair, functools.partial(apply_readout_error, model, *pair))
            for pair in [_readout_pair(e) for e in ps]
        ]
    else:
        levels = [float(p) for p in ps]  # type: ignore[arg-type]
        validate_noise(0.0, position, channel=channel)
        max_p = CHANNELS[channel].max_p
        invalid = [p for p in levels if not 0.0 <= p <= max_p]
        if invalid:
            raise ValueError(f"every p must lie in [0, {max_p}] for {channel!r}; got {invalid}.")
        blocks = [
            (
                p,
                functools.partial(
                    apply_depolarizing_noise, model, p, position=position, channel=channel
                ),
            )
            for p in levels
        ]
    points = []
    for level, block in blocks:
        with block():
            probs = predict(X)
        score = float(score_fn(y, probs)) if score_fn is not None and y is not None else None
        points.append(NoiseSweepPoint(level, probs, score))
    return points


def erasure_kept_fraction(
    model: nn.Module, X: torch.Tensor, p: float, *, position: Position = "all"
) -> torch.Tensor:
    """
    The fraction ``(1 − p)^k`` of ``X``'s samples an erasure keeps: atom loss
    at rate ``p`` per site that imaging detects, so that the lost samples are
    discarded (#702).

    The predictions on the kept samples are the clean ones,
    ``model.predict_proba(X)`` outside any noise block, whatever ``p``; this
    is the one number erasure adds to them.  ``k`` is the number of sites
    ``qml.noise.insert`` places on the circuit ``X`` runs through, as for
    ``channel="atom_loss"`` in :func:`apply_depolarizing_noise` at the same
    ``position``: ``n_qubits`` at ``"end"`` (the wires of the tape), the sum
    of the gate widths at ``"all"`` (templates expanded, as the insertion
    expands them), ``2·#CZ + 3·#CCZ`` at ``"cz"``.

    Derivation.  At one site atom loss has the Kraus operators
    ``K0 = sqrt(1 − p) I`` (no loss), ``K1 = sqrt(p) |1⟩⟨0|`` and
    ``K2 = sqrt(p) |1⟩⟨1|`` (*Atom loss* in the module docstring).  An
    erasure flags a circuit execution in which any of the ``k`` sites took
    ``K1`` or ``K2``, so an unflagged one took ``K0`` at every site.  With
    ``U_1, …, U_k`` the gates between the sites, its unnormalised state is
    ``K0 U_k ⋯ K0 U_1 ρ U_1† K0† ⋯ U_k† K0†``.  ``K0`` is a multiple of the
    identity and commutes with every ``U_j``.  The ``k`` factors
    ``sqrt(1 − p)`` on each side give ``(1 − p)^(k/2)`` there, so
    ``(1 − p)^k`` for both sides together, and the
    post-selected state is ``(1 − p)^k U ρ U†``, with ``U = U_k ⋯ U_1`` the
    noiseless circuit.  Its trace is the probability of no flag, the kept
    fraction ``(1 − p)^k`` (``Tr U ρ U† = 1``), the same for every input and
    every weight.  Renormalising by it gives ``U ρ U†``, the clean state, so
    ``E[O | unflagged] = Tr(O U ρ U†) = ⟨O⟩_clean``, and, as ``(1 − p)^k``
    does not depend on θ, its gradient is the clean gradient.

    The flag belongs to one execution, i.e. to one shot, not to one data row.
    With ``N`` shots per row the number of kept shots is
    ``Binomial(N, (1 − p)^k)``, ``N (1 − p)^k`` effective shots on average,
    each an unbiased shot of the clean circuit; with exact expectations no row
    is lost.  This function does not sample that; the shot cost of an erasure
    at the expected count is ``shot_sweep(model, X, [round(N * kept)])`` with
    ``kept = float(erasure_kept_fraction(model, X, p)[0])``, a plain float:
    ``shot_sweep`` takes ``int`` shot counts, not tensors.

    Parameters
    ----------
    model:
        A classifier with ``predict_proba`` and a quantum layer (the hybrid
        classifiers), as for :func:`noise_sweep`.
    X:
        Inputs.  ``predict_proba`` runs once on them to obtain the inputs of
        the circuit, after the classical encoder and the layer's
        ``prepare_inputs``, on which ``k`` is counted.
    p:
        The loss probability per site, in [0, 1].
    position:
        ``"all"``, ``"end"`` or ``"cz"``, as in :func:`apply_depolarizing_noise`.

    Returns
    -------
    torch.Tensor
        Shape ``(n_samples,)``, float64: ``(1 − p)^k`` for each row of ``X``,
        in [0, 1], never NaN.  ``k`` is counted on each row's own circuit.
        For the layers in this library the tape the insertion sees does not
        depend on the input, so every entry is the same: an angle-type
        embedding's gates do not, and the amplitude embedding's state
        preparation is no site (:func:`_noise_site_count`): ``default.qubit``
        and ``default.mixed`` apply it whole, and a device that decomposes it,
        leaving out zero-angle rotations, does so after the insertion.  ``p = 0`` gives ones and ``p = 1`` zeros
        (every layer has ``k ≥ 1``).

    Raises
    ------
    ValueError
        If ``p`` is outside [0, 1] or ``position`` is unknown; at ``"cz"`` if
        the circuit has no CZ or CCZ; at ``"all"`` on
        :class:`~hqnn_forge.encoding.AnalogRydbergLayer` with ``gamma > 0``,
        whose sites at ``"all"`` are not on its tape (*Circuits without gates
        between segments*).
    TypeError
        If ``model`` has no ``predict_proba`` or no quantum layer.
    RuntimeError
        If ``predict_proba`` does not run the quantum layer exactly once.
    """
    validate_noise(p, position, channel="atom_loss")
    predict = getattr(model, "predict_proba", None)
    if not callable(predict):
        raise TypeError(
            f"erasure_kept_fraction needs a model with predict_proba; got {type(model).__name__}."
        )
    _, qlayer, _ = resolve_encoding_layer(model, "erasure_kept_fraction")
    # The inputs the QNode receives, after the classical encoder and the
    # layer's prepare_inputs, recorded on their way into the TorchLayer.
    inputs: list[torch.Tensor] = []
    handle = qlayer.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
    try:
        predict(X)
    finally:
        handle.remove()
    if len(inputs) != 1:
        raise RuntimeError(
            f"erasure_kept_fraction expected predict_proba to run the quantum layer once; "
            f"it ran {len(inputs)} times."
        )
    # Inside apply_depolarizing_noise or apply_shots, the layer's own QNode is
    # the one they replaced.
    qnode = (
        getattr(qlayer, "_hqnn_noise_original", None)
        or getattr(qlayer, "_hqnn_shots_original", None)
        or qlayer.qnode
    )
    weights = dict(qlayer.qnode_weights.items())
    with torch.no_grad():
        counts = [_noise_site_count(qnode, position, row, **weights) for row in inputs[0]]
    return torch.tensor([_erasure_kept_fraction(float(p), k) for k in counts], dtype=torch.float64)


# ---------------------------------------------------------------------------
# Shot noise
# ---------------------------------------------------------------------------


@contextmanager
def apply_shots(model: nn.Module, shots: int | None) -> Iterator[nn.Module]:
    """
    Run ``model``'s quantum layer with ``shots`` samples per circuit inside the block.

    Every expectation value is then estimated from ``shots`` measurements, as
    on hardware: a readout with exact value ``⟨Z⟩`` comes back with standard
    deviation ``sqrt((1 − ⟨Z⟩²) / shots)``.  This evaluates a model trained on
    exact values under sampling, without rebuilding it or touching its
    weights; ``shots=None`` gives exact values again, for a reference point.

    The layer's circuit runs on its own device through a ``parameter-shift``
    QNode, the one differentiation method that samples unbiased gradients, so
    gradients inside the block are sampled too.  A layer with
    ``noise_method="trajectories"`` training noise samples its train-mode
    trajectories with the block's shots as well; one with ``"density"``
    training noise, which simulates the exact channel, raises in train mode,
    and so does one with amplitude-damping or atom-loss trajectories, whose unnormalised
    states cannot be sampled (eval mode, where training noise is off, is
    unaffected in both cases).  The original
    QNodes are restored on exit, including when the block raises.

    Raises
    ------
    TypeError
        If ``model`` has no quantum layer.
    ValueError
        If ``shots`` is invalid, above ``(2^63 − 1) // (8 n)``, the most
        whose ``(shots, n)`` samples the simulators hold on the ``n`` wires
        of the layer's device (as for the layers' own ``shots``, #895), or the
        device cannot execute without shots; raised before the layer is
        changed.
    RuntimeError
        If the layer is already inside ``apply_shots`` or a ``p > 0``
        :func:`apply_depolarizing_noise` block, whose exact channel shots
        would not apply to.

    Notes
    -----
    The kernels of :mod:`hqnn_forge.kernels` compute exact states and have
    no shots to sample with, so with a finite ``shots`` they raise inside
    the block, at every ``noise_level`` and before any circuit runs (#956);
    :func:`~hqnn_forge.kernels.overlap_kernel_matrix` is not refused and
    samples with its own ``shots=``.  ``shots=None`` leaves their results
    as they are outside the block (to rounding on
    :class:`~hqnn_forge.encoding.AnalogRydbergLayer` with ``gamma > 0``).
    """
    # Imported here: hqnn_forge.encoding imports this module.
    from hqnn_forge.encoding._common import (
        expand_batch_dimension,
        validate_device_shots,
        validate_shots,
    )

    shots = validate_shots(shots, "parameter-shift")
    layer, qlayer, _ = resolve_encoding_layer(model, "apply_shots")
    if getattr(qlayer, "_hqnn_shots_original", None) is not None:
        raise RuntimeError("apply_shots cannot be nested on the same layer.")
    if getattr(qlayer, "_hqnn_noise_original", None) is not None:
        raise RuntimeError(
            "apply_shots cannot run inside apply_depolarizing_noise: the noise block "
            "simulates the exact channel on default.mixed."
        )
    original = qlayer.qnode
    _check_sampled_shots(shots, original, layer.n_qubits)
    validate_device_shots(original.device, shots)
    func = original.func
    # A circuit function that checks its own input gradients (amplitude
    # embedding) holds the construction-time diff_method; under backprop its
    # check would let parameter-shift differentiate the inputs here.
    check = getattr(layer, "_input_gradient_check", None)
    if check is not None:
        circuit = func

        @functools.wraps(circuit)
        def func(inputs: torch.Tensor, *args: object, **kwargs: object) -> object:
            check(inputs, "parameter-shift")
            return circuit(inputs, *args, **kwargs)

    sampled = expand_batch_dimension(
        qml.QNode(
            func,
            original.device,
            interface="torch",
            diff_method="parameter-shift",
            shots=shots,
        ),
        "parameter-shift",
    )
    # Train-mode trajectory noise runs its own copy of the QNode; it is
    # rebuilt on the sampled one, so it samples with the block's shots.  The
    # weighted Kraus branches of amplitude damping cannot be sampled: their
    # QNode is left as it is, and the layer raises in train mode.
    noise_original = getattr(layer, "_training_noise_qnode", None)
    rebuild = (
        noise_original is not None
        and getattr(layer, "noise_method", None) == "trajectories"
        and not (shots is not None and _kraus_sampled(layer.noise_channel))  # type: ignore[attr-defined]
    )
    noise_sampled = (
        trajectory_noise_qnode(
            sampled,
            layer.noise_level,  # type: ignore[attr-defined]
            layer.noise_position,  # type: ignore[attr-defined]
            channel=layer.noise_channel,  # type: ignore[attr-defined]
        )
        if rebuild
        else noise_original
    )
    qlayer._hqnn_shots_original = original
    qlayer.qnode = sampled
    if noise_sampled is not noise_original:
        layer._training_noise_qnode = noise_sampled  # type: ignore[attr-defined]
    try:
        yield model
    finally:
        qlayer.qnode = original
        qlayer._hqnn_shots_original = None
        if noise_sampled is not noise_original:
            layer._training_noise_qnode = noise_original  # type: ignore[attr-defined]


def _check_sampled_shots(shots: int | None, qnode: qml.QNode, n_qubits: int) -> None:
    """
    Raise ``ValueError`` if ``qnode``'s device cannot hold ``shots`` samples.

    :func:`~hqnn_forge.encoding._common.validate_shots` with ``n_qubits`` the
    wires of ``qnode``'s device: a sampled run keeps ``(shots, n)`` 8-byte
    samples of the ``n`` wires it simulates, and NumPy and lightning's
    ``std::vector`` hold at most ``2^63 − 1`` bytes, so at most
    ``(2^63 − 1) // (8 n)`` shots (derived there, #895).  It counts the
    device's wires rather than the layer's ``n_qubits``, which an ancilla
    wire would leave one short.  A device built without wires simulates the
    wires its circuit uses, which the encoding contract fixes at the layer's
    ``n_qubits``; that is the count then (a custom circuit reaching past
    them would be held to too high a bound).  The message is the layers'
    own, naming ``shots``; above the bound the run failed naming no
    argument, or crashed the process on ``lightning.qubit`` (#919).
    """
    from hqnn_forge.encoding._common import validate_shots

    wires = qnode.device.wires
    validate_shots(shots, "parameter-shift", n_qubits=n_qubits if wires is None else len(wires))


class ShotSweepPoint(NamedTuple):
    """One shot count of a sweep."""

    shots: int | None
    #: ``(n_repeats, *predict_proba(X).shape)``: ``(n_repeats, n_samples)``
    #: for a binary classifier, ``(n_repeats, n_samples, n_classes)`` for
    #: :class:`~hqnn_forge.models.MulticlassHybridClassifier`.
    probabilities: torch.Tensor
    #: One score per row of ``probabilities``, or None without ``score_fn``.
    scores: list[float] | None


def shot_sweep(
    model: nn.Module,
    X: torch.Tensor,
    shots: Iterable[int | None],
    *,
    n_repeats: int = 5,
    y: torch.Tensor | None = None,
    score_fn: Callable[[torch.Tensor, torch.Tensor], float] | None = None,
) -> list[ShotSweepPoint]:
    """
    Predict ``X`` ``n_repeats`` times at each finite shot count, without retraining.

    The repeats show the spread shot noise alone puts on the predictions and
    on the score; ``None`` in ``shots`` gives the exact reference, evaluated
    and scored once with its probabilities and score repeated ``n_repeats``
    times.  That assumes ``predict_proba`` is deterministic at ``shots=None``,
    as it is for the hqnn_forge models, which predict in eval mode; a custom
    one that leaves dropout on would have its spread hidden.  Arguments as for
    :func:`noise_sweep`.

    Raises
    ------
    ValueError
        If ``n_repeats`` is not an integer ``>= 1`` (or is a ``bool``), only
        one of ``y`` and ``score_fn`` is given, a shot count is invalid or
        above the most :func:`apply_shots` takes, or
        ``shots`` contains ``None`` and the device cannot execute without
        shots -- every count checked before the first evaluation.
    TypeError
        If ``model`` has no ``predict_proba`` or no quantum layer.
    """
    from hqnn_forge.encoding._common import validate_device_shots, validate_shots

    if (y is None) != (score_fn is None):
        raise ValueError("pass both y and score_fn, or neither.")
    n_repeats = check_int(n_repeats, "n_repeats", minimum=1)
    predict = getattr(model, "predict_proba", None)
    if not callable(predict):
        raise TypeError(
            f"shot_sweep needs a model with predict_proba; got {type(model).__name__}."
        )
    counts = [validate_shots(count, "parameter-shift") for count in shots]
    if counts:
        layer, qlayer, _ = resolve_encoding_layer(model, "shot_sweep")
        for count in counts:
            _check_sampled_shots(count, qlayer.qnode, layer.n_qubits)
    if None in counts:
        validate_device_shots(qlayer.qnode.device, None)
    points = []
    for count in counts:
        with apply_shots(model, count):
            runs = torch.stack([predict(X) for _ in range(1 if count is None else n_repeats)])
        scores = (
            [float(score_fn(y, row)) for row in runs]
            if score_fn is not None and y is not None
            else None
        )
        if count is None:
            # Materialise the repeated rows so each remains independently writable.
            runs = runs.expand(n_repeats, *runs.shape[1:]).clone()
            if scores is not None:
                scores *= n_repeats
        points.append(ShotSweepPoint(count, runs, scores))
    return points
