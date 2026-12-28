"""
hqnn_forge.encoding.analog_rydberg
==================================
A trainable analog encoding layer: a neutral-atom register evolving under a
piecewise-constant global laser pulse, with the data in a local detuning
(#420).  No gates: the trainable parameters are the pulse's Rabi frequency,
detuning and phase in each time segment, and the atoms are entangled by the
Rydberg interaction of their geometry alone (Henriet et al. 2020).

Units: ħ = 1, angular frequencies (Ω, Δ, ``C6/r⁶``) in rad/µs, lengths in µm,
times in µs.  The model, its sign conventions and its basis ordering are
those of ``docs/rydberg-model.md`` and :mod:`hqnn_forge.rydberg`; the drive
phase φ is the one the page writes out for this layer.

The Hamiltonian of segment k
----------------------------
The pulse has ``K`` segments of equal duration τ.  In segment ``k``, for a
sample ``x ∈ ℝ^N`` on ``N`` atoms::

    H_k(x) = Ω_k/2 · Σ_i (cos φ_k X_i − sin φ_k Y_i)
             − Σ_i (Δ_k + δ_i(x_i)) n_i
             + Σ_{i<j} V_ij n_i n_j

    n_i = |r⟩⟨r|_i,        V_ij = C6 / |r_i − r_j|⁶,        δ_i(x_i) = δ_max · σ(x_i)

* **Ω_k ≥ 0** is the Rabi frequency (not half of it: a resonant atom has
  ``⟨n⟩(t) = sin²(Ωt/2)``), global and trainable.
* **Δ_k** is the global detuning, trainable; **δ_i(x_i)** the local detuning
  of atom ``i``, which carries input ``x_i`` and nothing else, in every
  segment.  Δ is the laser frequency minus the transition frequency and
  enters as ``−Δ n``: a positive detuning lowers ``|r⟩``.  The local term is
  the encoding of ``docs/rydberg-model.md`` (``Δ_i = Δ_max · σ(x_i)``,
  one-signed, ``δ_max = √3 Ω_max`` by default), here added to a trainable
  global detuning.
* **φ_k** is the drive phase, global and trainable:
  ``cos φ X − sin φ Y = e^{iφ} |g⟩⟨r| + e^{−iφ} |r⟩⟨g|``.
* ``C6 > 0`` is repulsive, :data:`~hqnn_forge.rydberg.DEFAULT_C6` (⁸⁷Rb
  ``70S₁/₂``, ``2π × 862 690 MHz µm⁶ = 5.42 × 10⁶ rad/µs · µm⁶``) unless
  given.  ``interactions=False`` drops the last term and nothing else.

Each ``H_k`` is built by :func:`~hqnn_forge.rydberg.rydberg_hamiltonian`
(with its ``phase`` argument); no second Hamiltonian builder exists here.

Evolution
---------
``H`` is constant within a segment, so the Schrödinger equation
``i dψ/dt = H ψ`` is solved exactly segment by segment::

    U_k = e^(−i H_k τ),        ψ(T) = U_{K−1} ⋯ U_1 U_0 |g…g⟩,        T = K τ

``U_k`` is the propagator of :func:`~hqnn_forge.rydberg.evolve`
(``hqnn_forge.rydberg.lindblad._propagator``): from ``torch.linalg.eigh``,
differentiated in the eigenbasis rather than through ``eigh``, so reverse
and forward mode are both correct at a degenerate spectrum (#505, #674).
Each ``U_k``
is a dense ``2^N × 2^N`` matrix per sample, built in ``complex128``.

Dephasing during the pulse
--------------------------
With ``gamma = γ > 0`` the atoms also dephase while the pulse drives them:
the state is a density matrix and follows, in segment ``k``, the Lindblad
equation of ``docs/rydberg-model.md`` (#699)::

    dρ/dt = −i [H_k(x), ρ] + Σ_i ( L_i ρ L_i† − ½ {L_i† L_i, ρ} ),        L_i = √γ n_i

with γ in rad/µs, the same for every atom and segment.  A single-atom
coherence decays at ``γ/2`` (``T₂ = 2/γ``) and the dissipator alone leaves
the populations alone, so γ reaches ``⟨Z_i⟩`` only through its competition
with the drive: one resonant atom gives the damped Rabi oscillation of the
model page.  Each segment is evolved by
:func:`~hqnn_forge.rydberg.evolve`, starting from the state the previous one
ended in::

    ρ_0 = |g…g⟩⟨g…g|,    ρ_(k+1) = evolve(H_k(x), τ, gamma=γ, n_steps=n, rho0=ρ_k),    ρ(T) = ρ_K

that is, ``n`` steps of ``dt = τ/n`` of its symmetric splitting
``e^(𝓛_D dt/2) e^(𝓛_(H_k) dt) e^(𝓛_D dt/2)`` per segment, with ``U(dt)``
from the eigendecomposition of ``H_k`` and the dissipator applied exactly,
as the elementwise factor ``exp(−γ dt d_H(a, b)/2)``.  The error is of
second order in ``dt``; ``evolve`` derives it and the condition under which
two step counts estimate it (*Choosing* ``n_steps``, per segment with
``t = τ``).  ``n_steps`` is therefore required with ``gamma > 0`` and has no
default, as in ``evolve`` and :class:`~hqnn_forge.rydberg.RydbergFeatureMap`
(#506, #507).  :meth:`AnalogRydbergLayer.step_count` returns a count whose
estimated error meets a tolerance for the whole chain, at the weights the
layer holds (#769).  The readout is the diagonal of ``ρ(T)``::

    ⟨Z_i⟩ = 1 − 2 Tr[ρ(T) n_i] = 1 − 2 Σ_k b_i(k) ρ(T)_kk

with ``b_i(k)`` the bit of atom ``i`` in basis index ``k`` (atom 0 the most
significant).  ``gamma = 0`` is the unitary evolution above, unchanged.

The circuit with ``gamma > 0`` computes ``ρ(T)`` in torch inside the QNode
and prepares it with one ``qml.QubitDensityMatrix`` on ``default.mixed``,
differentiated by backprop, before the same ``⟨Z_i⟩``.  That costs ``4^N``
entries per sample instead of ``2^N``, and training keeps the state of every
splitting step for the backward pass, ``K · n_steps`` matrices of ``4^N``
entries per sample.  ``default.mixed`` does not broadcast a density-matrix
preparation over a batch (PennyLane 0.45), so the circuit takes one sample
at a time.

The readout of a batch with dephasing
-------------------------------------
``ρ(T)`` itself is computed in torch for any batch (``evolve`` takes
``(*batch, 2^N, 2^N)``), and the circuit adds nothing to it but the
measurement.  So while ``qlayer`` runs the QNode the layer was built with,
its ``forward`` does not call that QNode: it computes ``ρ(T)`` of the whole
batch with the function the circuit calls (the chain of ``evolve`` above
with the same arguments, so the same state to rounding: the batch is one
tensor through its linear algebra) and reads every output from its diagonal
in torch (#925)::

    ⟨Z_i⟩ = Tr[ρ(T) Z_i] = Σ_k (1 − 2 b_i(k)) ρ(T)_kk = Tr ρ(T) − 2 ⟨n_i⟩,
    ⟨n_i⟩ = Σ_k b_i(k) ρ(T)_kk

with ``b_i(k)`` as above (:func:`~hqnn_forge.rydberg.readout`) and the real
parts of the diagonal taken, which is real for a Hermitian ρ.  ``Z_i`` is
diagonal in the basis, so only the diagonal of ρ enters, and ``Tr ρ(T) = 1``
to rounding (the splitting keeps the trace: its unitary step is a similarity
transform and its dissipator leaves the diagonal alone).  This is the
expectation value ``qml.expval(qml.PauliZ(i))`` returns for the prepared
``ρ(T)``, for the atoms of ``readout`` in their order, cast to the dtype of
the inputs as ``qml.qnn.TorchLayer`` casts the QNode's result, with the
weights cast to the inputs' dtype first, as it casts them.  Both paths
compute in ``complex128``/``float64``: they agree to rounding (in the
tests ``1e-12`` for the outputs and ``rtol=1e-10`` for the gradients, on 2,
3 and 4 atoms and ``K`` 1 to 3), and the ``float32`` outputs to one unit in
the last place (``2^-23``).  A result of
a run before #925 can therefore differ in its last digits.

Which path each option takes, with ``gamma > 0``:

* **Batched, in torch:** the layer without noise options, ``readout="all"``
  and ``"first"``; a ``noise_level > 0`` layer in eval mode (its training
  noise is off there); ``readout_error`` and
  :func:`~hqnn_forge.noise.apply_readout_error`, which map ``qlayer``'s output
  afterwards (``TrainingNoiseMixin._run_circuit``); and
  :func:`~hqnn_forge.noise.apply_depolarizing_noise` at ``p = 0``, which
  swaps no QNode.
* **The QNode, once per sample:** every QNode swapped into ``qlayer`` --
  training noise (``noise_level > 0``, density or trajectories) in train
  mode, :func:`~hqnn_forge.noise.apply_depolarizing_noise` and so
  :func:`~hqnn_forge.noise.noise_sweep` at ``p > 0``, and
  :func:`~hqnn_forge.noise.apply_shots`, with any ``shots``.  The channels and
  the sampling act on the circuit, so they need it.  ``shots`` at
  construction is refused (the layer's ``shots`` parameter).
  ``qlayer.qnode`` called directly is the circuit, one sample at a time.

The batched path holds ``ρ`` and the propagators of the whole batch at once,
``batch · 4^N`` ``complex128`` entries per matrix, as the unitary layer holds
its ``U_k`` (*Size*); in training the per-sample path kept every sample's
states for the backward pass as well, so the memory of a training step is
of the same order, while an evaluation without gradients now holds the
whole batch where it held one sample.

Gate-model noise with dephasing
-------------------------------
The library's channels (:data:`~hqnn_forge.noise.CHANNELS`) keep the
meaning they have with ``gamma = 0``.  At ``noise_position="end"`` the
channel is inserted after the preparation and acts once on every atom of
``ρ(T)``, and a readout error maps each ``⟨Z_i⟩``.  At ``"all"`` it acts on
every atom after every segment, ``K`` times per atom, as after every
``QubitUnitary(U_k)`` with ``gamma = 0``.  The circuit has no gate between
segments to insert it after (#710), so the channel is applied to ρ in torch,
between the ``evolve`` calls (#717)::

    ρ_(k+1) = D^{⊗N}( evolve(H_k(x), τ, gamma=γ, n_steps=n, rho0=ρ_k) ),
    D(ρ) = Σ_j K_j ρ K_j†

with ``K_j`` the channel's Kraus operators at strength ``p`` (*Kraus
operators* in :mod:`hqnn_forge.noise`), each acting on one atom's tensor
factor, atom ``i`` on wire ``i`` (the ordering below).  ``D`` acts on
different atoms' factors, which commute, so ``D^{⊗N}`` does not depend on
the order the atoms are visited in.  A segment's evolution and the
channel do not commute in general, and this order, the channel after the whole
segment, is the one ``"all"`` gives without dephasing; ``γ → 0`` gives that
circuit's state.  :mod:`hqnn_forge.noise` builds this circuit for training
noise, :func:`~hqnn_forge.noise.apply_depolarizing_noise` and
:func:`~hqnn_forge.noise.noise_sweep` alike, and the kernels
(:mod:`hqnn_forge.kernels`) make the same call to the chain of ``evolve``
with the channel in it, for the whole batch at once (#928).
``noise_method="trajectories"`` at ``"all"`` is refused with ``gamma > 0``:
drawn after the one preparation, its errors would act once, as at
``"end"``, and drawn between the segments they would save nothing, since
this circuit holds ρ anyway and the exact channel costs one Kraus map per
atom and segment (*Circuits without gates between segments* in
:mod:`hqnn_forge.noise`).  ``"cz"`` raises, as without dephasing.

Basis, wires and readout
------------------------
Atom ``i`` is row ``i`` of the register's positions, tensor factor ``i`` from
the left, PennyLane wire ``i`` and input column ``i``; atom 0 is the most
significant bit of a basis index, which is the order ``qml.QubitUnitary``
reads a matrix on wires ``0, …, N−1``.  ``|g⟩ = |0⟩`` and ``|r⟩ = |1⟩``, so
``Z_i = 1 − 2 n_i`` and the outputs are::

    ⟨Z_i⟩ = 1 − 2 ⟨n_i⟩ ∈ [−1, 1],        i = 0, …, N − 1  (readout="all")

or ``⟨Z_0⟩`` alone (``readout="first"``), in the order of the atoms.

Bounds by reparameterisation
----------------------------
The trainable tensor ``weights`` of shape ``(K, 3)`` holds unbounded raw
values ``(u_k, v_k, w_k)``; the pulse is::

    Ω_k = Ω_max · σ(u_k)       ∈ (0, Ω_max)          σ(u) = 1 / (1 + e^(−u))
    Δ_k = Δ_max · tanh(v_k)    ∈ (−Δ_max, Δ_max)
    φ_k = w_k                  (any real; it enters through cos and sin)

and its inverse, which :meth:`AnalogRydbergLayer.set_pulse` uses to start
from a stated pulse::

    u_k = log(Ω_k) − log(Ω_max − Ω_k)        (the logit of Ω_k/Ω_max)
    v_k = atanh(Δ_k / Δ_max)

defined exactly on the open ranges above.  The bounds are not clipped:
``dΩ/du = Ω (Ω_max − Ω)/Ω_max`` and ``dΔ/dv = Δ_max (1 − tanh² v)`` are
positive for every finite raw value, so a gradient never vanishes because a
bound was hit (in double precision σ saturates only beyond ``|u| ≈ 37``, and
tanh beyond ``|v| ≈ 19``).  The input encoding ``δ_max · σ(x_i)`` is
bounded the same way.  Without any training (the constructor's pulse),
every raw value is 0: ``Ω_k = Ω_max/2``, ``Δ_k = 0`` and ``φ_k = 0``.

Only phase differences matter
-----------------------------
Let ``R(α) = Π_i e^{−iα n_i}``.  It commutes with every ``n_i``, so with the
detuning and interaction terms and with each ``Z_i``, and
``R(α)† |g⟩⟨r| R(α) = e^{−iα} |g⟩⟨r|``, so ``R(α)† H_k(φ_k) R(α) =
H_k(φ_k − α)`` for every segment.  Then, writing ``U(φ)`` for the whole
evolution with the phases ``φ = (φ_0, …, φ_{K−1})``,
``U(φ) = R(α) U(φ − α) R(α)†`` and ``R(α)† |g…g⟩ = |g…g⟩``, so ``⟨Z_i⟩`` is
the same for the phases ``φ_k`` and ``φ_k − α``: **shifting every phase by
the same amount changes no output**, only the differences ``φ_k − φ_0``
reach the readout.  Hence the phase gradients sum to zero,
``Σ_k ∂⟨Z_i⟩/∂φ_k = 0``, and with a single segment its phase is inert.  All
``K`` phases are kept so that every segment has the same three parameters,
as the issue's pulse parameterisation asks.

Defaults
--------
``Ω_max = 4π rad/µs`` is the reference Rabi frequency of
``docs/rydberg-model.md``; ``Δ_max = δ_max = √3 Ω_max`` its detuning bound;
``τ = π/Ω_max``, so a segment at full amplitude is a π pulse; and the
register is :func:`hqnn_forge.circuits.rydberg_chain`, the open chain at
6 µm of ``entangler="rydberg"``, where nearest neighbours interact with
``V/Ω_max = 9.25``.  These are inside QuEra Aquila's bounds
(``Ω ≤ 15.8 rad/µs``, ``|Δ| ≤ 125 rad/µs``, at most 4 µs, i.e. 16
segments at the default τ), but the per-atom local detuning is an
idealisation (see the *Hardware realism* section of
``docs/rydberg-model.md``).

Size
----
The state and every ``U_k`` are dense: ``2^N`` amplitudes and ``4^N``
matrix entries per sample and segment.  The layer accepts at most
:data:`~hqnn_forge.rydberg.MAX_ATOMS` (10) atoms, the cap of the package's
Hamiltonian, and refuses more at construction (16 MiB per matrix at 10
atoms, 4 times more per further atom).  Training keeps every ``U_k`` of the
batch for the backward pass.

The circuit
-----------
The QNode applies one ``qml.QubitUnitary(U_k)`` per segment on all wires and
returns ``⟨Z_i⟩``, so the layer satisfies the encoding-layer contract
(:mod:`hqnn_forge._encoding_contract`): ``qlayer`` is a TorchLayer whose
QNode takes ``inputs`` and ``weights``, and ``forward(x)`` is
``qlayer(prepare_inputs(x))``.  The propagators are computed in torch inside
the QNode, so it runs on ``default.qubit`` with backprop only.  Through
that circuit the library's noise options apply: a channel at
``noise_position="all"`` acts after every pulse segment on every atom, at
``"end"`` once before measurement, and ``"cz"`` raises, since the pulse
has no CZ or CCZ; a readout error maps each ``⟨Z_i⟩``.
They are gate-model channels placed between segments, not the continuous
dephasing of ``docs/rydberg-model.md``.

References
----------
* Henriet et al. (2020)
  "Quantum computing with neutral atoms", Quantum 4, 327.
* Wurtz et al. (2023) "Aquila: QuEra's 256-qubit neutral-atom quantum
  computer", arXiv:2306.11727.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple

import pennylane as qml
import torch
import torch.nn as nn

from hqnn_forge.circuits import rydberg_chain
from hqnn_forge.encoding._common import (
    DeviceName,
    DiffMethod,
    Readout,
    backend_repr,
    check_inputs,
    measure_z,
    readout_wires,
    resolve_device,
    shots_repr,
    validate_seed,
)
from hqnn_forge.noise import (
    _CHANNEL_AFTER_SEGMENTS,
    CHANNELS,
    Channel,
    NoiseMethod,
    Position,
    TrainingNoiseMixin,
    _kraus_map_on_every_wire,
)
from hqnn_forge.rydberg.hamiltonian import DEFAULT_C6, MAX_ATOMS, rydberg_hamiltonian
from hqnn_forge.rydberg.lindblad import (
    _ROUNDING_PER_STEP,
    _doubling_count,
    _largest_trace_distance,
    _non_negative_number,
    _propagator,
    _solver_steps,
    _spread,
    _starting_count,
    _target,
    _tolerance,
    evolve,
    readout,
)
from hqnn_forge.rydberg.register import (
    AtomRegister,
    _finite_number,
    _held_count,
    _positive_integer,
)

__all__ = ["AnalogRydbergLayer", "build_analog_rydberg_qnode"]

#: Default upper bound of the Rabi frequency, rad/µs: the reference
#: ``Ω = 4π`` (2π × 2 MHz) of ``docs/rydberg-model.md``.
_DEFAULT_OMEGA_MAX: float = 4 * math.pi


class _AnalogPulse(NamedTuple):
    """The fixed settings the circuit function closes over."""

    register: AtomRegister
    c6: float
    interactions: bool
    omega_max: float
    detuning_max: float
    local_detuning_max: float
    segment_duration: float
    gamma: float
    n_steps: int | None


def _bounded_pulse(
    weights: torch.Tensor, omega_max: float, detuning_max: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(Ω_k, Δ_k, φ_k)``, each of shape ``(K,)`` in ``float64``, from raw ``weights`` ``(K, 3)``."""
    raw = weights.to(torch.float64)
    omega = omega_max * torch.sigmoid(raw[:, 0])
    detuning = detuning_max * torch.tanh(raw[:, 1])
    return omega, detuning, raw[:, 2]


def _segment_unitaries(
    pulse: _AnalogPulse, inputs: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """``U_k = e^(−i H_k(x) τ)`` for every segment: shape ``(K, *batch, 2^N, 2^N)``."""
    return torch.stack(
        [
            _propagator(h, pulse.segment_duration)
            for h in _segment_hamiltonians(pulse, inputs, weights)
        ]
    )


def _segment_hamiltonians(
    pulse: _AnalogPulse, inputs: torch.Tensor, weights: torch.Tensor
) -> list[torch.Tensor]:
    """``H_k(x)`` for every segment, each of shape ``(*batch, 2^N, 2^N)``."""
    omega, detuning, phase = _bounded_pulse(weights, pulse.omega_max, pulse.detuning_max)
    local = pulse.local_detuning_max * torch.sigmoid(inputs.to(torch.float64))
    return [
        rydberg_hamiltonian(
            pulse.register,
            omega[k],
            detuning[k] + local,
            c6=pulse.c6,
            interactions=pulse.interactions,
            phase=phase[k],
        )
        for k in range(weights.shape[0])
    ]


def _final_density_matrix(
    pulse: _AnalogPulse,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    operators: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    ``ρ(T)``: every segment evolved by :func:`~hqnn_forge.rydberg.evolve` from the last one's state.

    Shape ``(*batch, 2^N, 2^N)``, ``complex128``; segment 0 starts from
    ``|g…g⟩⟨g…g|``.  With ``operators``, the Kraus operators ``(k, 2, 2)`` of
    a channel, the channel acts on every atom after every segment, the last
    one included.  See *Dephasing during the pulse* and *Gate-model noise
    with dephasing* in the module docstring.
    """
    rho = None  # evolve starts from |g…g⟩⟨g…g|
    for h in _segment_hamiltonians(pulse, inputs, weights):
        rho = evolve(h, pulse.segment_duration, gamma=pulse.gamma, n_steps=pulse.n_steps, rho0=rho)
        if operators is not None:
            rho = _kraus_map_on_every_wire(rho, operators)
    assert rho is not None  # K >= 1
    return rho


def _make_analog_circuit(
    pulse: _AnalogPulse, readout: Readout, channel: tuple[Channel, float] | None = None
) -> Callable[[torch.Tensor, torch.Tensor], list[qml.measurements.ExpectationMP]]:
    """
    The bare quantum function: one ``QubitUnitary(U_k)`` per segment, then ⟨Z_i⟩.

    ``inputs`` has shape ``(N,)`` or ``(batch, N)``, ``weights`` ``(K, 3)``;
    see the module docstring for what they become.  With ``gamma > 0`` the
    function prepares ``ρ(T)`` instead, and ``channel = (name, p)`` applies
    that channel of :data:`~hqnn_forge.noise.CHANNELS` to ρ after every
    segment; the function also builds that noisy version of itself for
    :mod:`hqnn_forge.noise`, as ``func._hqnn_channel_after_segments(name, p)``
    (*Gate-model noise with dephasing* in the module docstring).
    """
    wires = list(range(pulse.register.n_atoms))
    operators = None if channel is None else CHANNELS[channel[0]].operators(channel[1])

    def circuit(
        inputs: torch.Tensor, weights: torch.Tensor
    ) -> list[qml.measurements.ExpectationMP]:
        for unitary in _segment_unitaries(pulse, inputs, weights):
            qml.QubitUnitary(unitary, wires=wires)
        return measure_z(len(wires), readout)

    def dephased_circuit(
        inputs: torch.Tensor, weights: torch.Tensor
    ) -> list[qml.measurements.ExpectationMP]:
        if inputs.ndim > 1:
            # default.mixed does not broadcast QubitDensityMatrix (PennyLane 0.45);
            # the layer's qlayer reads its own batch from ρ(T) in torch, and runs any
            # other QNode (noise, shots) sample by sample (_DephasedTorchLayer).
            raise ValueError(
                f"The circuit of AnalogRydbergLayer with gamma > 0 prepares one density "
                f"matrix and takes one sample of shape ({len(wires)},) at a time; got inputs "
                f"of shape {tuple(inputs.shape)}."
            )
        rho = _final_density_matrix(pulse, inputs, weights, operators)
        qml.QubitDensityMatrix(rho, wires=wires)
        return measure_z(len(wires), readout)

    def with_channel(
        name: Channel, p: float
    ) -> Callable[[torch.Tensor, torch.Tensor], list[qml.measurements.ExpectationMP]]:
        return _make_analog_circuit(pulse, readout, (name, p))

    if pulse.gamma > 0:
        setattr(dephased_circuit, _CHANNEL_AFTER_SEGMENTS, with_channel)
        return dephased_circuit
    return circuit


def _z_expectations(rho: torch.Tensor, wires: Sequence[int]) -> torch.Tensor:
    """
    ``⟨Z_i⟩ = Tr ρ − 2 ⟨n_i⟩`` for the atoms ``wires``, from ``ρ`` of shape ``(*batch, 2^N, 2^N)``.

    ``float64``, shape ``(*batch, len(wires))``, in the order of ``wires``;
    derived in *The readout of a batch with dephasing* in the module
    docstring.
    """
    trace = rho.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True)
    return (trace - 2 * readout(rho))[..., list(wires)]


class _DephasedTorchLayer(qml.qnn.TorchLayer):  # type: ignore[misc]
    """
    The ``TorchLayer`` of the circuit with ``gamma > 0``: its readout batched in torch, other QNodes per sample.

    While ``qnode`` is the QNode the layer was built with, ``forward``
    computes ``ρ(T)`` of the whole batch by :func:`_final_density_matrix`, the
    function that circuit calls, and reads ``⟨Z_i⟩`` of the atoms ``wires``
    from its diagonal, without the QNode (*The readout of a batch with
    dephasing* in the module docstring).  Any other QNode (the training-noise
    one, one swapped in by :func:`~hqnn_forge.noise.apply_depolarizing_noise`
    or :func:`~hqnn_forge.noise.apply_shots`) starts from
    ``qml.QubitDensityMatrix``, which ``default.mixed`` does not broadcast
    over a batch, and runs once per sample; that result equals what one
    broadcast call would return.  A layer pickled before #925 has no
    ``_hqnn_own_qnode`` and runs every QNode per sample.
    """

    def __init__(
        self,
        qnode: qml.QNode,
        weight_shapes: dict[str, tuple[int, ...]],
        *,
        pulse: _AnalogPulse,
        wires: Sequence[int],
    ) -> None:
        super().__init__(qnode, weight_shapes)
        self._hqnn_own_qnode = qnode
        self._hqnn_pulse = pulse
        self._hqnn_readout_wires = list(wires)

    def runs_own_qnode(self) -> bool:
        """
        Whether ``qnode`` is the QNode the layer was built with, not one swapped in.

        Then ``forward`` and the kernels (:mod:`hqnn_forge.kernels`) compute
        ``ρ(T)`` of a whole batch with :meth:`final_density_matrix` instead of
        running the circuit once per sample.
        """
        return self.qnode is getattr(self, "_hqnn_own_qnode", None)

    def final_density_matrix(
        self,
        inputs: torch.Tensor,
        weights: torch.Tensor,
        operators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        ``ρ(T)`` of the inputs ``(*batch, N)``, by the function the circuit calls.

        :func:`_final_density_matrix` with the layer's pulse settings and the
        raw ``weights`` ``(K, 3)``; ``operators``, Kraus operators
        ``(k, 2, 2)``, act on every atom after every segment.  Shape
        ``(*batch, 2^N, 2^N)``, ``complex128``.
        """
        return _final_density_matrix(self._hqnn_pulse, inputs, weights, operators)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.runs_own_qnode():
            # As TorchLayer: the rows of every batch axis, the weights in the
            # inputs' dtype, the result cast to it.
            rows = inputs.reshape(-1, inputs.shape[-1])
            weights = self.qnode_weights["weights"].to(inputs)
            rho = self.final_density_matrix(rows, weights)
            out = _z_expectations(rho, self._hqnn_readout_wires).to(inputs.dtype)
            return out.reshape(*inputs.shape[:-1], out.shape[-1])
        if inputs.ndim < 2:
            return super().forward(inputs)  # type: ignore[no-any-return]
        rows = inputs.reshape(-1, inputs.shape[-1])
        # Bound here: a zero-argument super() inside the comprehension fails
        # before Python 3.12, which runs a comprehension as a nested function.
        run = super().forward
        outputs = torch.stack([run(row) for row in rows])
        return outputs.reshape(*inputs.shape[:-1], *outputs.shape[1:])


def build_analog_rydberg_qnode(
    register: AtomRegister,
    *,
    c6: float = DEFAULT_C6,
    interactions: bool = True,
    omega_max: float = _DEFAULT_OMEGA_MAX,
    detuning_max: float | None = None,
    local_detuning_max: float | None = None,
    segment_duration: float | None = None,
    readout: Readout = "all",
    seed: int | None = None,
    gamma: float = 0.0,
    n_steps: int | None = None,
) -> qml.QNode:
    """
    The QNode of :class:`AnalogRydbergLayer`, with backprop.

    On ``default.qubit`` with one ``QubitUnitary`` per segment; with
    ``gamma > 0`` on ``default.mixed``, preparing ``ρ(T)`` with one
    ``QubitDensityMatrix``, for one sample at a time (see the module
    docstring).  Its arguments are ``inputs`` and ``weights`` (shape
    ``(K, 3)``, any ``K ≥ 1``); the keyword options are those of the layer,
    which documents them and their defaults.

    Raises
    ------
    ValueError
        As :class:`AnalogRydbergLayer` for the same options.
    """
    pulse = _pulse_settings(
        register,
        c6,
        interactions,
        omega_max,
        detuning_max,
        local_detuning_max,
        segment_duration,
        gamma,
        n_steps,
    )
    readout_wires(register.n_atoms, readout)  # validates readout
    device_name = "default.mixed" if pulse.gamma > 0 else "default.qubit"
    device = resolve_device(device_name, register.n_atoms, seed=seed)
    return qml.QNode(
        func=_make_analog_circuit(pulse, readout),
        device=device,
        diff_method="backprop",
        interface="torch",
    )


def _pulse_settings(
    register: AtomRegister,
    c6: float,
    interactions: bool,
    omega_max: float,
    detuning_max: float | None,
    local_detuning_max: float | None,
    segment_duration: float | None,
    gamma: float = 0.0,
    n_steps: int | None = None,
) -> _AnalogPulse:
    """Validate the fixed settings and fill in the defaults of the module docstring."""
    if not isinstance(register, AtomRegister):
        raise TypeError(f"register must be an AtomRegister; got {type(register).__name__}.")
    if register.n_atoms > MAX_ATOMS:
        raise ValueError(
            f"AnalogRydbergLayer simulates a dense 2^n state and accepts at most "
            f"{MAX_ATOMS} atoms; got {register.n_atoms} (4^{register.n_atoms} matrix "
            f"entries per sample and segment)."
        )
    omega_max = _finite_number(omega_max, "omega_max", positive=True)
    default_detuning = math.sqrt(3) * omega_max
    gamma = _non_negative_number(gamma, "gamma")
    # Each segment takes steps of segment_duration / n_steps.
    steps = _solver_steps(n_steps, gamma)
    if gamma > 0 and steps is None:
        raise ValueError(
            "n_steps is required when gamma > 0: each segment is evolved by evolve's "
            "splitting, whose error is of order (segment_duration / n_steps)^2, and no step "
            "count is assumed (see hqnn_forge.rydberg.evolve)."
        )
    return _AnalogPulse(
        register=register,
        c6=_finite_number(c6, "c6"),
        interactions=bool(interactions),
        omega_max=omega_max,
        detuning_max=(
            default_detuning
            if detuning_max is None
            else _finite_number(detuning_max, "detuning_max", positive=True)
        ),
        local_detuning_max=(
            default_detuning
            if local_detuning_max is None
            else _finite_number(local_detuning_max, "local_detuning_max", positive=True)
        ),
        segment_duration=(
            math.pi / omega_max
            if segment_duration is None
            else _finite_number(segment_duration, "segment_duration", positive=True)
        ),
        gamma=gamma,
        n_steps=steps,
    )


def _per_segment(value: Any, name: str, n_segments: int) -> torch.Tensor:
    """``value`` as a finite ``float64`` tensor of shape ``(n_segments,)``; a scalar is repeated."""
    tensor = torch.as_tensor(value, dtype=torch.float64).detach()
    if tensor.ndim == 0:
        tensor = tensor.expand(n_segments)
    if tensor.shape != (n_segments,):
        raise ValueError(
            f"{name} must be a scalar or hold one value per segment ({n_segments}); "
            f"got shape {tuple(tensor.shape)}."
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must be finite; got {tensor.tolist()}.")
    return tensor


class AnalogRydbergLayer(TrainingNoiseMixin, nn.Module):
    """
    Analog neutral-atom encoding: a trainable piecewise-constant pulse on a register.

    ``n_qubits`` atoms evolve from ``|g…g⟩`` under ``n_segments`` segments of
    the Rydberg Hamiltonian, each with a trainable global Rabi frequency
    ``Ω_k ∈ (0, omega_max)``, global detuning ``Δ_k ∈ (−detuning_max,
    detuning_max)`` and drive phase ``φ_k``, while input ``x_i`` sets the
    local detuning ``local_detuning_max · σ(x_i)`` of atom ``i``.  The
    outputs are ``⟨Z_i⟩ = 1 − 2⟨n_i⟩``.  The Hamiltonian, the bounds and their
    inverse, the readout order and the defaults are derived in the module
    docstring (:mod:`hqnn_forge.encoding.analog_rydberg`).

    Input range: any finite real; σ maps it into ``(0, 1)``.  The models feed
    ``tanh(·)·π ∈ (−π, π)``, which uses 4 % to 96 % of the local range.

    Parameters
    ----------
    n_qubits:
        Number of atoms ``N``, 1 to :data:`~hqnn_forge.rydberg.MAX_ATOMS`;
        also the input width.
    n_segments:
        Number of pulse segments ``K``, an integer from 1 to
        ``(2^63 − 1) // 24``, the most segments whose ``(K, 3)`` ``float64``
        pulse (:meth:`pulse`) torch holds (#884).  ``weights`` has shape
        ``(n_segments, 3)``; ``n_layers`` is the same number.
    register:
        Atom positions in µm, an :class:`~hqnn_forge.rydberg.AtomRegister` of
        ``n_qubits`` atoms.  Default: :func:`hqnn_forge.circuits.rydberg_chain`,
        an open chain at 6 µm.
    c6:
        ``C6`` in rad/µs · µm⁶.  Default :data:`~hqnn_forge.rydberg.DEFAULT_C6`.
    interactions:
        ``False`` drops the ``V_ij n_i n_j`` term: the non-interacting control.
    omega_max:
        Upper bound of ``Ω_k`` in rad/µs, ``> 0``.  Default ``4π``.
    detuning_max:
        Bound of ``|Δ_k|`` in rad/µs, ``> 0``.  Default ``√3 · omega_max``.
    local_detuning_max:
        Range of the data-carrying local detuning in rad/µs, ``> 0``.
        Default ``√3 · omega_max``.
    segment_duration:
        Duration τ of each segment in µs, ``> 0``.  Default ``π/omega_max``.
    readout:
        ``"all"`` (default): ``⟨Z_i⟩`` of every atom.  ``"first"``: atom 0 only.
    device_name, diff_method:
        ``"auto"`` or ``"default.qubit"``, and ``"auto"`` or ``"backprop"``:
        the propagators are computed in torch inside the QNode, so only
        backprop on ``default.qubit`` differentiates them.  Accepted for the
        models' sake, which pass their resolved names; anything else raises.
    noise_level, noise_position, noise_method, noise_trajectories, noise_channel, readout_error:
        Training-time noise as in
        :class:`~hqnn_forge.encoding.QuantumEncodingLayer`; a channel at
        ``"all"`` acts on every atom after every pulse segment, with
        ``gamma > 0`` too, where ``noise_method="trajectories"`` at
        ``"all"`` is refused (module docstring, *Gate-model noise with
        dephasing*).
    shots:
        Must be ``None``: the layer computes exact expectation values, since
        backprop, the only method that differentiates its propagators,
        cannot run on samples.
    seed:
        Seed of the device, as for the other layers.
    gamma:
        Dephasing rate γ in rad/µs, ``>= 0``, of the collapse operators
        ``√γ n_i`` acting on every atom during the whole pulse (a single-atom
        coherence decays at ``γ/2``).  Default ``0.0``: the unitary circuit.
        With ``gamma > 0`` the layer evolves the density matrix segment by
        segment and runs on ``default.mixed`` whatever ``device_name`` says;
        see *Dephasing during the pulse* in the module docstring.  Its
        ``forward`` then reads a whole batch from ``ρ(T)`` in torch, and
        runs the circuit once per sample only for the options that need it
        (training noise in train mode, ``apply_depolarizing_noise`` at
        ``p > 0``, ``apply_shots``); *The readout of a batch with dephasing*
        in the module docstring lists every option's path.
    n_steps:
        Splitting steps of :func:`~hqnn_forge.rydberg.evolve` per segment, an
        integer ``>= 1``.  Required when ``gamma > 0``, without a default:
        the step that is small enough depends on γ and on the spread of the
        energies of every ``H_k``, so on the weights.  :meth:`step_count`
        gives a count for a tolerance at the weights the layer holds.  With
        ``gamma > 0`` less than ``2^1024 − 2^970``, as
        :func:`~hqnn_forge.rydberg.evolve` takes it.  Not used when
        ``gamma = 0``, where any count is accepted.

    Attributes
    ----------
    qlayer : qml.qnn.TorchLayer
        The circuit, with the trainable raw pulse ``weights`` ``(n_segments, 3)``.
    n_qubits, n_features, n_outputs, n_segments, n_layers : int
    register : AtomRegister
    c6, omega_max, detuning_max, local_detuning_max, segment_duration, duration : float
        ``duration = n_segments · segment_duration``, in µs.
    interactions : bool
    gamma : float
    n_steps : int or None

    Raises
    ------
    TypeError
        If ``register`` is not an ``AtomRegister``.
    ValueError
        For more than :data:`~hqnn_forge.rydberg.MAX_ATOMS` atoms, a register
        of another size than ``n_qubits``, a bound or duration that is not a
        finite number ``> 0``, ``n_segments`` not an integer from 1 to
        ``(2^63 − 1) // 24``, ``shots``, a device or differentiation method
        other than the above, or an unknown ``readout`` or noise option; for
        ``gamma`` not a finite number ``>= 0``, ``n_steps`` not an integer
        ``>= 1``, or missing or at least ``2^1024 − 2^970`` with
        ``gamma > 0``, or ``noise_method="trajectories"`` with
        ``noise_position="all"``, ``noise_level > 0`` and ``gamma > 0``.

    Examples
    --------
    >>> import torch
    >>> from hqnn_forge.encoding import AnalogRydbergLayer
    >>> layer = AnalogRydbergLayer(n_qubits=3, n_segments=2)
    >>> layer.pulse().shape  # (Ω_k, Δ_k, φ_k) per segment
    torch.Size([2, 3])
    >>> layer(torch.zeros(4, 3)).shape
    torch.Size([4, 3])
    """

    n_qubits: int
    n_features: int
    n_segments: int
    n_layers: int
    n_outputs: int
    readout: Readout
    register: AtomRegister
    c6: float
    interactions: bool
    omega_max: float
    detuning_max: float
    local_detuning_max: float
    segment_duration: float
    duration: float
    gamma: float
    n_steps: int | None
    seed: int | None
    _pulse: _AnalogPulse

    def __init__(
        self,
        n_qubits: int = 4,
        n_segments: int = 2,
        *,
        register: AtomRegister | None = None,
        c6: float = DEFAULT_C6,
        interactions: bool = True,
        omega_max: float = _DEFAULT_OMEGA_MAX,
        detuning_max: float | None = None,
        local_detuning_max: float | None = None,
        segment_duration: float | None = None,
        readout: Readout = "all",
        device_name: DeviceName = "auto",
        diff_method: DiffMethod = "auto",
        noise_level: float = 0.0,
        noise_position: Position = "all",
        noise_method: NoiseMethod = "density",
        noise_trajectories: int = 1,
        shots: int | None = None,
        noise_channel: Channel = "depolarizing",
        seed: int | None = None,
        readout_error: tuple[float, float] | None = None,
        gamma: float = 0.0,
        n_steps: int | None = None,
    ) -> None:
        super().__init__()
        n_qubits = _positive_integer(n_qubits, "n_qubits")
        # The weights are (n_segments, 3) in torch's default dtype, 8 bytes at most,
        # and every run converts them to float64 (_bounded_pulse), as pulse()
        # returns them: 24 bytes per segment.
        n_segments = _held_count(
            _positive_integer(n_segments, "n_segments"),
            n_segments,
            "n_segments",
            24,
            "segments whose (n_segments, 3) float64 pulse",
        )
        if n_qubits > MAX_ATOMS:
            raise ValueError(
                f"AnalogRydbergLayer simulates a dense 2^n state and accepts at most "
                f"{MAX_ATOMS} atoms; got {n_qubits} (4^{n_qubits} matrix entries per sample "
                f"and segment)."
            )
        if shots is not None:
            raise ValueError(
                f"AnalogRydbergLayer computes exact expectation values: its propagators are "
                f"built in torch and differentiated by backprop, which cannot run on samples; "
                f"got shots={shots!r}."
            )
        if device_name not in ("auto", "default.qubit") or diff_method not in (
            "auto",
            "backprop",
        ):
            raise ValueError(
                f"AnalogRydbergLayer builds its propagators in torch inside the QNode, so it is "
                f"differentiated by backprop on default.qubit only; got "
                f"device_name={device_name!r}, diff_method={diff_method!r}."
            )
        register = rydberg_chain(int(n_qubits)) if register is None else register
        if isinstance(register, AtomRegister) and register.n_atoms != n_qubits:
            raise ValueError(
                f"register has {register.n_atoms} atoms; n_qubits={n_qubits} needs one atom "
                f"per qubit."
            )
        pulse = _pulse_settings(
            register,
            c6,
            interactions,
            omega_max,
            detuning_max,
            local_detuning_max,
            segment_duration,
            gamma,
            n_steps,
        )
        self.n_qubits = int(n_qubits)
        self.n_features = self.n_qubits
        self.n_segments = int(n_segments)
        self.n_layers = self.n_segments
        self.readout = readout
        self.n_outputs = len(readout_wires(self.n_qubits, readout))
        self.register = pulse.register
        self.c6 = pulse.c6
        self.interactions = pulse.interactions
        self.omega_max = pulse.omega_max
        self.detuning_max = pulse.detuning_max
        self.local_detuning_max = pulse.local_detuning_max
        self.segment_duration = pulse.segment_duration
        self.duration = self.n_segments * self.segment_duration
        self.gamma = pulse.gamma
        self.n_steps = pulse.n_steps
        self._pulse = pulse

        qnode = build_analog_rydberg_qnode(
            pulse.register,
            c6=pulse.c6,
            interactions=pulse.interactions,
            omega_max=pulse.omega_max,
            detuning_max=pulse.detuning_max,
            local_detuning_max=pulse.local_detuning_max,
            segment_duration=pulse.segment_duration,
            readout=readout,
            seed=seed,
            gamma=pulse.gamma,
            n_steps=pulse.n_steps,
        )
        weight_shapes: dict[str, tuple[int, ...]] = {"weights": (self.n_segments, 3)}
        if pulse.gamma > 0:
            self.qlayer = _DephasedTorchLayer(
                qnode, weight_shapes, pulse=pulse, wires=readout_wires(self.n_qubits, readout)
            )
        else:
            self.qlayer = qml.qnn.TorchLayer(qnode, weight_shapes)
        # The constructor's pulse: every raw value 0, i.e. Ω_k = Ω_max/2, Δ_k = 0, φ_k = 0.
        with torch.no_grad():
            self.qlayer.weights.zero_()
        self._init_training_noise(
            qnode,
            self.n_qubits,
            noise_level,
            noise_position,
            noise_method,
            noise_trajectories,
            shots=None,
            noise_channel=noise_channel,
            readout_error=readout_error,
        )
        self.seed = validate_seed(seed)

    # ------------------------------------------------------------------
    def pulse(self) -> torch.Tensor:
        """
        The pulse the layer runs: ``(Ω_k, Δ_k, φ_k)`` per segment, shape ``(K, 3)``.

        ``float64``, detached, in rad/µs and radians, computed from the raw
        ``weights`` by the reparameterisation of the module docstring.
        """
        omega, detuning, phase = _bounded_pulse(
            self.qlayer.weights.detach(), self.omega_max, self.detuning_max
        )
        return torch.stack([omega, detuning, phase], dim=-1)

    def set_pulse(
        self,
        omega: float | Sequence[float] | torch.Tensor | None = None,
        detuning: float | Sequence[float] | torch.Tensor | None = None,
        phase: float | Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        """
        Set the raw ``weights`` so that the layer runs this pulse.

        Each argument is a scalar for every segment, one value per segment,
        or ``None`` to keep the current one.  The raw values come from the
        inverse of the reparameterisation (module docstring),
        ``u = log Ω − log(Ω_max − Ω)`` and ``v = atanh(Δ/Δ_max)``, and are
        stored in the dtype of ``weights``: in ``float32`` (the default) the
        pulse that runs, :meth:`pulse`, is the requested one to about 1e-7
        relative.

        Raises
        ------
        ValueError
            If a value is not finite, has another length than
            ``n_segments``, or lies outside the open range the
            reparameterisation reaches: ``0 < Ω < omega_max`` and
            ``|Δ| < detuning_max``.
        """
        weights = self.qlayer.weights
        k = self.n_segments
        columns: list[tuple[int, torch.Tensor]] = []
        if omega is not None:
            value = _per_segment(omega, "omega", k)
            if not bool(((value > 0) & (value < self.omega_max)).all()):
                raise ValueError(
                    f"omega must lie in (0, omega_max) = (0, {self.omega_max}); "
                    f"got {value.tolist()}."
                )
            columns.append((0, torch.log(value) - torch.log(self.omega_max - value)))
        if detuning is not None:
            value = _per_segment(detuning, "detuning", k)
            if not bool((value.abs() < self.detuning_max).all()):
                raise ValueError(
                    f"detuning must lie in (-detuning_max, detuning_max) = "
                    f"({-self.detuning_max}, {self.detuning_max}); got {value.tolist()}."
                )
            columns.append((1, torch.atanh(value / self.detuning_max)))
        if phase is not None:
            columns.append((2, _per_segment(phase, "phase", k)))
        with torch.no_grad():
            for column, raw in columns:
                weights[:, column] = raw.to(weights.dtype)

    def local_detunings(self, x: torch.Tensor) -> torch.Tensor:
        """``δ_i(x_i) = local_detuning_max · σ(x_i)`` in rad/µs, ``float64``, the shape of ``x``."""
        x = self.prepare_inputs(x)
        return self.local_detuning_max * torch.sigmoid(x.to(torch.float64))

    def unitaries(self, x: torch.Tensor) -> torch.Tensor:
        """
        The segment propagators ``U_k = e^(−i H_k(x) τ)``: shape ``(K, *batch, 2^N, 2^N)``.

        ``complex128``, with gradients to the weights and ``x``; segment 0
        acts first.  Exactly the matrices the circuit applies.
        """
        return _segment_unitaries(self._pulse, self.prepare_inputs(x), self.qlayer.weights)

    def states(self, x: torch.Tensor) -> torch.Tensor:
        """
        ``ψ(T) = U_{K−1} ⋯ U_0 |g…g⟩`` in torch, shape ``(*batch, 2^N)``, ``complex128``.

        The state the circuit prepares before its readout, without noise and
        without the dephasing ``gamma`` (see :meth:`density_matrices`);
        basis ordering as in the module docstring (atom 0 the most
        significant bit).
        """
        unitaries = self.unitaries(x)
        psi = unitaries[0][..., :, 0]  # U_0 |g…g⟩ is the first column of U_0
        for unitary in unitaries[1:]:
            psi = (unitary @ psi.unsqueeze(-1)).squeeze(-1)
        return psi

    def density_matrices(self, x: torch.Tensor) -> torch.Tensor:
        """
        ``ρ(T)`` under the pulse and the dephasing ``gamma``, shape ``(*batch, 2^N, 2^N)``.

        ``complex128``, with gradients to the weights and ``x``.  Each segment
        is evolved by :func:`~hqnn_forge.rydberg.evolve` from the previous
        segment's state, with ``n_steps`` steps of its splitting (module
        docstring, *Dephasing during the pulse*); with ``gamma = 0`` it is
        ``ψψ†`` of :meth:`states` to rounding.  With ``gamma > 0`` it is the
        state the circuit prepares before its readout, without the gate-model
        noise options, and the state ``forward`` reads its outputs from
        when no QNode is swapped in (*The readout of a batch with
        dephasing*).  Basis ordering as in the module docstring.
        """
        return _final_density_matrix(self._pulse, self.prepare_inputs(x), self.qlayer.weights)

    @torch.no_grad()
    def step_count(
        self,
        x: torch.Tensor,
        *,
        tol: float,
        target: Literal["features", "state"] = "features",
    ) -> int:
        """
        A step count for this layer whose estimated feature or state error is at most ``tol``.

        :meth:`hqnn_forge.rydberg.RydbergFeatureMap.step_count` for the
        layer's chain of segments: one integer for the inputs ``x`` **at the
        weights the layer holds now**, the smallest count tried at which the
        estimated error of ``⟨n_i⟩`` and ``⟨n_i n_j⟩`` of ``ρ(T)``
        (``target="features"``, the default) or the trace distance of
        ``ρ(T)`` itself (``target="state"``, see *The state*) is at most
        ``tol`` for every sample, to pass as ``n_steps`` to a layer with the
        same settings (see Notes).  It does not depend on the layer's own
        ``n_steps``.  The layer evolves its ``K`` segments with ``n_steps``
        steps each, chained through ``rho0`` (*Dephasing during the pulse* in
        the module docstring), and their Hamiltonians ``H_k(x)`` differ in
        ``Ω_k``, ``Δ_k`` and ``φ_k``, so the count is taken from the chain
        itself, as for the feature map's ramped drive (#760, #769).

        **The target** is that of :func:`~hqnn_forge.rydberg.step_count` and
        ``RydbergFeatureMap.step_count``: with ``target="features"`` the
        largest error, over the samples, of ``⟨n_i⟩`` and ``⟨n_i n_j⟩`` (no
        unit) of the state :meth:`density_matrices` returns.  The layer's
        outputs are ``⟨Z_i⟩ = 1 − 2⟨n_i⟩``, so an error ``e`` of ``⟨n_i⟩`` is an error
        ``2e`` of ``⟨Z_i⟩``, and the outputs are within about ``2 · tol``.  A
        readout error, ``⟨Z⟩ ↦ (1 − p01 − p10) ⟨Z⟩ + (p10 − p01)`` after the
        state, scales that by ``|1 − p01 − p10| <= 1``.  The gate-model
        channels of ``noise_level`` and
        :func:`~hqnn_forge.noise.apply_depolarizing_noise` are left out: the
        count is for the state without them.

        **Why the two-run estimate holds for the chain.**  Segment ``k``
        (Liouvillian ``𝓛_k`` of ``H_k(x)`` and γ, for ``τ`` µs) is evolved by
        ``P_k(n) = S_k(τ/n)^n``, the Strang splitting of
        :func:`~hqnn_forge.rydberg.evolve`, whose logarithm has odd powers of
        ``dt = τ/n`` only, so::

            P_k(n) = exp(𝓛_k τ + τ³ C_k / n² + O(n⁻⁴)) = E_k + D_k / n² + O(n⁻⁴)

        with ``E_k = exp(𝓛_k τ)`` the exact map of the segment and ``D_k``
        fixed by ``H_k`` and γ, independent of ``n``.  Every segment takes the
        same ``n``, so the chain is::

            P_(K−1)(n) ⋯ P_0(n) = E_(K−1) ⋯ E_0 + (1/n²) Σ_k E_(K−1) ⋯ E_(k+1) D_k E_(k−1) ⋯ E_0 + O(n⁻⁴)

        the exact chain plus ``1/n²`` times a map that does not depend on
        ``n``.  Every feature is linear in ρ, so ``F_n = F + A/n² + O(n⁻⁴)``
        and ``F_n − F_2n = (3/4) A/n² = 3 (F_2n − F)``: **the finer run is
        off by a third of their difference**.  This needs one doubling for
        all segments.  The largest count of
        :func:`~hqnn_forge.rydberg.step_count` on each ``H_k`` alone, from
        ``|g…g⟩``, is not one: at 40 random raw weights ``2 · N(0, 1)`` (1 to
        3 atoms, ``K`` 2 and 4, ``V/Ω_max`` 0 to 10, ``γ/Ω_max`` 0.1 to 10,
        ``tol = 1e-6``) it left the chain off by up to ``1.45 tol``, and
        elsewhere asked for up to 3.4 times this method's count, whose error
        was at most ``0.998 tol`` in all 40.

        **The state** (``target="state"``, #774).  The error is that of
        ``step_count(..., target="state")``: the trace distance
        ``D(ρ_n, ρ) = ½ ‖ρ_n − ρ‖₁`` (no unit) of ``ρ(T)`` as
        :meth:`density_matrices` returns it.  The expansion of the chain is
        one of maps on ρ, so it holds for the matrix itself before any
        readout, ``ρ_n = ρ + B / n² + O(n⁻⁴)`` with
        ``B = Σ_k E_(K−1) ⋯ E_(k+1) D_k E_(k−1) ⋯ E_0 ρ₀``
        (``ρ₀ = |g…g⟩⟨g…g|``) independent of ``n``, and
        ``ρ_n − ρ_2n = 3 (ρ_2n − ρ)`` as matrices to that order.  ``D`` is
        half a norm and scales with its argument, so the estimate at ``2n``
        steps is the largest ``D(ρ_n, ρ_2n) / 3`` over the samples, from one
        ``eigvalsh`` of the Hermitian ``ρ_n − ρ_2n`` each.  What ``step_count``
        derives from ``D`` holds here: every ``⟨n_i⟩`` and ``⟨n_i n_j⟩`` is
        off by at most ``D``, so every output ``⟨Z_i⟩`` by at most ``2D``
        and the count is at least the features' count up to rounding; every
        entry of ρ by at most ``D``; and the state kernel ``Tr[ρ(x) ρ(x′)]``
        of :func:`~hqnn_forge.kernels.quantum_kernel_matrix` by at most
        ``D(x) + D(x′)``.  Both runs are held for the whole of ``x``, as
        :meth:`density_matrices` holds one, so the memory is that of two
        calls of it.

        **The starting count.**  Every segment needs its step to resolve its
        generator, ``(τ/n) · (W_k + Nγ/2) <= 1/2``, ``W_k = E_max − E_min``
        the spread of the energies of ``H_k(x)``, the largest over the
        samples (rad/µs; ``Nγ/2`` the largest rate of the dissipator, ``τ``
        in µs), so the coarsest run has::

            n₀ = max over k of ceil(2τ · (W_k + Nγ/2)),    at least 1

        steps per segment, and the counts tried are ``2n₀, 4n₀, …``, each a
        run of the whole chain, :meth:`density_matrices` at that count.  The
        first whose estimate is at most ``tol`` comes back: ``2^k n₀`` with
        ``k >= 1``.

        **Counts the estimate cannot back** (#815).  The rounding of a run
        grows by up to about one machine epsilon of ``float64``,
        ``ε = 2^-52``, per solver step, and the two-run estimate sees a
        fraction of it (:func:`~hqnn_forge.rydberg.step_count` and
        ``RydbergFeatureMap.step_count``, *Counts the estimate cannot
        back*).  A run at ``n`` takes ``n`` steps on each of the ``K``
        segments, ``S(n) = K n`` solver steps, and every count that can come
        back is at least ``2n₀``, so where::

            ε S(2n₀) = 2 K n₀ ε > tol        (no unit, as tol)

        no such count would be backed: ``step_count`` raises a
        ``RuntimeError`` before its first run, naming ``n₀``, ``K`` and
        ``ε S(2n₀)``, the line of ``step_count`` and of the feature map with
        the steps of the layer's own run.  With ``tol >= 1e-9`` it needs
        ``2 K n₀ > tol/ε >= 4.5e6``: a spread ``W_k`` of ``V = C6/r⁶`` deep
        in the blockade, or very many segments.  The doubling stops at the
        same line (#818), as ``step_count``'s does: after a count ``n`` whose
        estimate is above ``tol``, where ``ε S(2n) = 2 K n ε > tol``, it
        raises a ``RuntimeError`` before the run at ``2n``, naming ``n``,
        ``2n``, ``S(n)``, ``S(2n)`` and their roundings, so every count tried
        and returned has ``K n ε <= tol``.

        **Measured** against the exponential of the full Liouvillian per
        segment, chained, on the features of two random inputs per case: 1
        to 3 atoms, ``K`` 1, 2, 4, ``V/Ω_max`` 0, 1, 10, ``γ/Ω_max`` 0.1, 1,
        10, the constructor's pulse and random raw weights (126 cases).  At
        ``2n₀`` the error was 0.993 to 1.007 times a third of the difference,
        as for the feature map's chain (0.987 to 1.018, #760) and one segment
        (0.987 to 1.084, #598).

        Parameters
        ----------
        x:
            The inputs the layer receives, shape ``(n_qubits,)`` or
            ``(batch, n_qubits)``, finite, with at least one sample.  **Pass
            all inputs at once**: the count is a maximum over the samples.  In
            a model with ``encoding_type="analog"`` the layer is
            ``model.quantum_layer`` and its inputs are
            ``model.classical_encoder(X) * π``, or ``X`` itself with
            ``use_classical_encoder=False``.
        tol:
            The largest estimated error of ``⟨n_i⟩`` and ``⟨n_i n_j⟩``, or of
            the trace distance of ``ρ(T)``, over the samples, a finite number
            ``>= 1e-9``, without a default, as for
            :func:`~hqnn_forge.rydberg.step_count`.
        target:
            ``"features"`` (the default) for ``⟨n_i⟩`` and ``⟨n_i n_j⟩``,
            what the outputs ``⟨Z_i⟩`` are read from; ``"state"`` for ``ρ(T)``
            in the trace distance, what :meth:`density_matrices` returns and
            the kernels compare (see *The state*).

        Returns
        -------
        int
            The step count per segment, ``2^k n₀`` with ``k >= 1`` and
            ``K 2^k n₀ ε <= tol``; 1 when ``gamma = 0``, where the layer does
            not use ``n_steps``.

        Raises
        ------
        ValueError
            If ``x`` is refused by :meth:`prepare_inputs` or holds no sample,
            if ``tol`` is not a finite number ``>= 1e-9``, or if ``target`` is
            neither ``"features"`` nor ``"state"``.
        RuntimeError
            If an estimate above ``tol`` is more than half of the one before,
            as for :func:`~hqnn_forge.rydberg.step_count`: the solver's
            rounding has taken over.  Also if an estimate is not finite,
            naming the count it is for: with ``target="state"``, a run
            returned a state with an entry that is NaN or infinite (#787).
            With ``"features"`` :func:`~hqnn_forge.rydberg.readout` refuses
            such a state first, with a ``ValueError`` (``rho must be
            finite``); its estimate is not finite only for a finite state
            whose features overflow.  And before the first run, if the
            rounding of the smallest count it can return, ``2 K n₀ ε``, is
            above ``tol``, naming ``n₀`` (*Counts the estimate cannot back*,
            #815); and after a count ``n`` whose estimate is above ``tol``,
            before the run at ``2n``, if ``2 K n ε`` is above ``tol`` (#818).

        Notes
        -----
        * **The weights.**  ``H_k`` depends on the trainable pulse, so the
          count holds for the weights the layer holds when it is called, and
          training changes it: for 3 atoms, ``K = 2``, ``γ = 10 Ω_max``,
          ``tol = 1e-6`` and 8 inputs ``π · tanh(N(0, 1))``, the count was
          1696 at the constructor's pulse and 446 to 3792 at 12 random raw
          weights ``2 · N(0, 1)`` (#769).  The
          layer's ``n_steps`` is fixed at construction, so the count does not
          follow the weights during training, which would change the
          function being trained and the ``n_steps`` a checkpoint records.
          Take a count at the initial weights to train with, and call this
          again on the trained layer: a larger count means the trained
          layer's outputs are off by more than the estimate allows.
        * **Using it.**  ``n_steps`` is a constructor argument: build the
          layer (for a model, the model) again with ``n_steps=n`` and the
          same settings, and load the old one's ``state_dict``.
        * **Cost.**  One ``eigvalsh`` per segment and sample for ``n₀``, then
          ``k + 1`` runs of :meth:`density_matrices` on ``x``, at ``n₀, 2n₀,
          …, 2^k n₀`` steps per segment: ``2 · result − n₀`` steps per
          segment in all, without gradients.  ``target="state"`` adds one
          ``eigvalsh`` per sample and comparison of two runs, and holds the
          states of two runs, ``2 · batch · 4^N`` ``complex128`` entries.

        Examples
        --------
        >>> import math
        >>> import torch
        >>> from hqnn_forge.encoding import AnalogRydbergLayer
        >>> probe = AnalogRydbergLayer(n_qubits=2, n_segments=2, gamma=4 * math.pi, n_steps=1)
        >>> x = torch.tensor([[-1.0, 2.0], [0.5, 0.5], [3.0, -2.0]])
        >>> n = probe.step_count(x, tol=1e-6)
        >>> n  # n₀ = ceil(2τ (W + γ)) = 64, W ≈ 114 rad/µs (V of the chain at 6 µm)
        256
        >>> layer = AnalogRydbergLayer(n_qubits=2, n_segments=2, gamma=4 * math.pi, n_steps=n)
        >>> layer.load_state_dict(probe.state_dict())
        <All keys matched successfully>

        For :meth:`density_matrices` and the kernels, one doubling more here:

        >>> probe.step_count(x, tol=1e-6, target="state")
        512
        """
        tol = _tolerance(tol)
        target = _target(target)
        x = self.prepare_inputs(x)
        if x.shape[:-1].numel() == 0:
            raise ValueError(
                "x must hold at least one sample: the count is fixed by all inputs at once; "
                "got an empty batch."
            )
        if self.gamma == 0:  # the unitary circuit is exact without steps: any count, so 1
            return 1
        weights = self.qlayer.weights.detach()
        # n₀: the largest resolution count over the segments, each with the
        # largest spread W_k over the samples; every segment lasts τ.
        start = max(
            _starting_count(_spread(h), self.segment_duration, self.n_qubits, self.gamma)
            for h in _segment_hamiltonians(self._pulse, x, weights)
        )

        # Counts the estimate cannot back: the chain of K segments takes S(n) = K n
        # solver steps, and every count that can come back is at least 2n₀ (#815);
        # the doubling checks every later count against the same line (#818).
        def solver_steps(n_steps: int) -> int:
            return self.n_segments * n_steps

        steps = solver_steps(2 * start)
        rounding = _ROUNDING_PER_STEP * steps
        if rounding > tol:
            raise RuntimeError(
                f"no count step_count can try for this layer is backed at tol={tol:g}: the "
                f"start is n₀ = {start} steps per segment, the largest resolution count "
                f"ceil(2τ (W_k + Nγ/2)) over its {self.n_segments} segments of "
                f"τ = {self.segment_duration!r} µs.  Every count it can return is at least "
                f"2n₀ = {2 * start}, which takes {steps} solver steps over the "
                f"{self.n_segments} segments, and their rounding, about one machine epsilon "
                f"(2^-52) per step, is {rounding:.3g}, above tol; the two-run estimate does "
                "not see it.  Raise tol; the layer at its own n_steps is not affected."
            )

        def state(n_steps: int) -> torch.Tensor:
            # ρ(T), the state density_matrices returns, at n_steps per segment
            return _final_density_matrix(self._pulse._replace(n_steps=n_steps), x, weights)

        # The message names S where the start's does: over the K segments.
        chain = f" over the {self.n_segments} segments"
        if target == "state":
            return _doubling_count(
                start,
                state,
                tol,
                solver_steps=solver_steps,
                chain=chain,
                distance=_largest_trace_distance,
            )
        # ⟨n_i⟩ and ⟨n_i n_j⟩ of that state
        return _doubling_count(
            start,
            lambda n_steps: readout(state(n_steps), pairs=True),
            tol,
            solver_steps=solver_steps,
            chain=chain,
        )

    def prepare_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Check that ``x`` has ``n_qubits`` finite features; the values are used as given.

        This is the classical step ``forward`` applies before the QNode; the
        local detuning ``local_detuning_max · σ(x_i)`` is part of the circuit.
        """
        check_inputs(x, self.n_qubits)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evolve a batch of inputs under the pulse and return ⟨Z_i⟩."""
        x = self.prepare_inputs(x)
        return self._run_circuit(x)

    def extra_repr(self) -> str:
        options = ""
        if self.gamma:
            options += f", gamma={self.gamma:.4g}, n_steps={self.n_steps}"
        if not self.interactions:
            options += ", interactions=False"
        if self.readout != "all":
            options += f", readout={self.readout!r}"
        options += self._noise_repr()
        return (
            f"n_qubits={self.n_qubits}, "
            f"n_segments={self.n_segments}, "
            f"segment_duration={self.segment_duration:.4g}, "
            f"omega_max={self.omega_max:.4g}, "
            f"n_params={sum(p.numel() for p in self.parameters())}{options}"
            f"{shots_repr(self.shots, self.seed)}{backend_repr(self.qlayer)}"
        )
