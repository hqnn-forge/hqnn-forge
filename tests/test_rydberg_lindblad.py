"""
tests/test_rydberg_lindblad.py
==============================
``evolve`` and ``readout`` (#497) against the closed-form limits of
``docs/rydberg-model.md``: the detuned and the damped Rabi oscillation of one
atom, the product state without interactions, the blockade of two atoms, the
maximally mixed state under strong dephasing, and the order of the splitting;
the figures that the "Choosing ``n_steps``" note of ``evolve`` quotes, from
the points they come from and, opt-in, from the seeded sweep behind them
(#627); ``step_count`` (#598) by the feature error of the count it returns,
over a subset of #598's sweep, with its counts there pinned to the integer
(#759), and with ``target="state"`` by the trace distance of ρ over that
subset (the whole sweep opt-in, ``HQNN_FORGE_REPRODUCE=1``), and
``RydbergFeatureMap.step_count`` (#760) by that of a ramped drive and of a
jittered register, against the chained exponential of the Liouvillian per
segment, with the per-segment step counts of #782, and with
``target="state"`` (#774) by the trace distance of the mixture ``ρ̄`` there
(#768's sweep opt-in for both, ``HQNN_FORGE_REPRODUCE=1``), and its refusal
of a start whose rounding, one machine epsilon per solver step, is above
``tol`` (#808), with a short ramp edge and with close readout times; and the
same refusal by all three counts, ``step_count``,
``AnalogRydbergLayer.step_count`` and ``RydbergFeatureMap.step_count``, of a
start the spread puts past that line (#815), and the stop of their doubling
before a count past it (#818); the refusal of ``hamiltonian`` and
``rho0`` on different devices (#870); and the refusal, with dephasing, of an
``n_steps`` whose step ``t / n_steps`` is not a ``float64`` (#884).

Every expected value is obtained another way than the solver obtains it:

* a closed form typed in from the model page;
* ``scipy.linalg.expm`` applied to the state vector (``γ = 0``);
* :func:`liouvillian_reference`, the exponential of the full ``4^N × 4^N``
  Lindblad generator assembled from Kronecker products of the collapse
  operators ``√γ n_i``.  It uses neither an eigendecomposition, nor a
  splitting, nor the Hamming-distance form of the dissipator.

:func:`checked_evolve` is how the tests call the solver: it asserts trace 1,
Hermiticity and non-negative eigenvalues on every state it returns, so those
hold at every tested point.
"""

from __future__ import annotations

import itertools
import math
import os
import random
import re
import sys
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import pytest
import torch

from hqnn_forge.encoding import AnalogRydbergLayer, analog_rydberg
from hqnn_forge.kernels import kernel_from_density_matrices
from hqnn_forge.rydberg import (
    DEFAULT_C6,
    MAX_ATOMS,
    AtomRegister,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    evolve,
    lindblad,
    readout,
    rydberg_hamiltonian,
    step_count,
)
from hqnn_forge.rydberg.lindblad import _populations_to_features

C128 = torch.complex128
F64 = torch.float64
ONE_ATOM = AtomRegister([[0.0, 0.0]])


def one(n_steps: int) -> int:
    """``S(n) = n``: the solver steps of one segment, for the doubling's line (#818)."""
    return n_steps


def checked_evolve(
    hamiltonian: torch.Tensor,
    t: float,
    *,
    gamma: float = 0.0,
    n_steps: int | None = None,
    rho0: torch.Tensor | None = None,
) -> torch.Tensor:
    """``evolve``, with every returned state checked to be a density matrix."""
    rho = evolve(hamiltonian, t, gamma=gamma, n_steps=n_steps, rho0=rho0)
    assert rho.dtype == C128
    assert rho.shape == hamiltonian.shape
    trace = rho.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    # U = V e^(−iE dt) V† is unitary to rounding only, and the same U is applied
    # in every step, so the trace drifts by a few 1e-16 per step (measured:
    # −4e-16), not as a random walk.  ``evolve`` documents up to 1.4e-15 per step;
    # two atoms at V = γ = 100 Ω drift by 1.1e-15 per step over 10 096 steps.
    # The budget is this call's steps, so the drift is counted from the trace of
    # ``rho0``: a chained ``rho0`` already carries the drift of the calls before
    # it, which their own checks bounded (#881).
    steps_taken = (n_steps or 0) if gamma > 0 else 0
    drift = 1e-12 + 2e-15 * steps_taken
    start = 1.0 if rho0 is None else rho0.diagonal(dim1=-2, dim2=-1).sum(dim=-1).to(C128)
    assert torch.allclose(trace, torch.ones_like(trace) * start, rtol=0, atol=drift)
    assert torch.allclose(rho, rho.mH, rtol=0, atol=1e-12)
    # eigvalsh reads one triangle only; Hermiticity was asserted just above
    assert torch.linalg.eigvalsh(rho).min().item() >= -1e-12
    return rho


def number_operator(atom: int, n_atoms: int) -> torch.Tensor:
    """``n_i = 1 ⊗ … ⊗ |r⟩⟨r| ⊗ … ⊗ 1`` with the projector at factor ``atom`` from the left."""
    op = torch.ones(1, 1, dtype=C128)
    for j in range(n_atoms):
        factor = torch.tensor([[0.0, 0.0], [0.0, 1.0]]) if j == atom else torch.eye(2)
        op = torch.kron(op, factor.to(C128))
    return op


def liouvillian_reference(
    h: torch.Tensor, t: float, gamma: float, rho0: torch.Tensor | None = None
) -> torch.Tensor:
    """
    ``ρ(t) = exp(𝓛 t) ρ(0)`` from the full generator, for one Hamiltonian.

    With ρ flattened row by row, ``vec(A ρ B) = (A ⊗ Bᵀ) vec(ρ)``, so::

        𝓛 = −i (H ⊗ 1 − 1 ⊗ Hᵀ) + γ Σ_i ( n_i ⊗ n_i − ½ n_i ⊗ 1 − ½ 1 ⊗ n_i )

    which is ``−i[H, ρ] + Σ_i (L_i ρ L_i† − ½ {L_i† L_i, ρ})`` for
    ``L_i = √γ n_i`` (``n_i`` is real and diagonal, so ``n_iᵀ = n_i`` and
    ``n_i² = n_i``).  ``ρ(0)`` is ``rho0``, or all atoms in ``|g⟩`` without it.
    """
    dim = h.shape[-1]
    n_atoms = dim.bit_length() - 1
    eye = torch.eye(dim, dtype=C128)
    transpose = h.T.contiguous()
    generator = -1j * (torch.kron(h, eye) - torch.kron(eye, transpose))
    for atom in range(n_atoms):
        n = number_operator(atom, n_atoms)
        generator = generator + gamma * (
            torch.kron(n, n) - 0.5 * torch.kron(n, eye) - 0.5 * torch.kron(eye, n)
        )
    if rho0 is None:
        start = torch.zeros(dim * dim, dtype=C128)
        start[0] = 1.0
    else:
        start = rho0.to(C128).reshape(dim * dim)
    return (torch.linalg.matrix_exp(generator * t) @ start).reshape(dim, dim)


def single_atom(omega: float, delta: float) -> torch.Tensor:
    """``[[0, Ω/2], [Ω/2, −Δ]]`` in the basis ``(|g⟩, |r⟩)``, typed in."""
    return torch.tensor([[0.0, omega / 2], [omega / 2, -delta]], dtype=C128)


def kron_all(factors: list[torch.Tensor]) -> torch.Tensor:
    """``factors[0] ⊗ factors[1] ⊗ …``: atom 0 is the leftmost factor."""
    out = torch.ones(1, 1, dtype=C128)
    for factor in factors:
        out = torch.kron(out, factor)
    return out


def damped_rabi(omega: float, gamma: float, t: float) -> float:
    """``⟨n⟩(t)`` of one resonant atom under dephasing: the three cases of the model page."""
    if gamma < 4 * omega:
        lam = math.sqrt(omega**2 - gamma**2 / 16)
        bracket = math.cos(lam * t) + gamma / (4 * lam) * math.sin(lam * t)
        return 0.5 - 0.5 * math.exp(-gamma * t / 4) * bracket
    if gamma == 4 * omega:
        return 0.5 - 0.5 * math.exp(-omega * t) * (1 + omega * t)
    kappa = math.sqrt(gamma**2 / 16 - omega**2)
    bracket = math.cosh(kappa * t) + gamma / (4 * kappa) * math.sinh(kappa * t)
    return 0.5 - 0.5 * math.exp(-gamma * t / 4) * bracket


class TestReadout:
    """Hand-built diagonals: which basis state counts towards which atom and pair."""

    #: populations of |ggg⟩, |ggr⟩, |grg⟩, |grr⟩, |rgg⟩, |rgr⟩, |rrg⟩, |rrr⟩ (sum 1)
    P3 = (0.02, 0.03, 0.05, 0.07, 0.11, 0.13, 0.17, 0.42)

    def test_two_atoms_by_hand(self) -> None:
        """Order ``|gg⟩, |gr⟩, |rg⟩, |rr⟩``: atom 0 is excited in the last two states."""
        rho = torch.diag(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=C128))
        assert readout(rho).tolist() == pytest.approx([0.3 + 0.4, 0.2 + 0.4], rel=1e-15)
        assert readout(rho, pairs=True).tolist() == pytest.approx([0.7, 0.6, 0.4], rel=1e-15)

    def test_three_atoms_by_hand_with_the_pairs_in_the_order_of_the_model_page(self) -> None:
        """``⟨n_0⟩, ⟨n_1⟩, ⟨n_2⟩``, then the pairs (0,1), (0,2), (1,2)."""
        rho = torch.diag(torch.tensor(self.P3, dtype=C128))
        n0 = 0.11 + 0.13 + 0.17 + 0.42  # |r..⟩
        n1 = 0.05 + 0.07 + 0.17 + 0.42  # |.r.⟩
        n2 = 0.03 + 0.07 + 0.13 + 0.42  # |..r⟩
        n01 = 0.17 + 0.42  # |rr.⟩
        n02 = 0.13 + 0.42  # |r.r⟩
        n12 = 0.07 + 0.42  # |.rr⟩
        assert readout(rho).tolist() == pytest.approx([n0, n1, n2], rel=1e-15)
        assert readout(rho, pairs=True).tolist() == pytest.approx(
            [n0, n1, n2, n01, n02, n12], rel=1e-15
        )

    def test_equals_the_traces_with_the_number_operators(self) -> None:
        """``Tr[ρ n_i]`` and ``Tr[ρ n_i n_j]`` of a random full density matrix of 4 atoms."""
        generator = torch.Generator().manual_seed(3)
        a = torch.randn(16, 16, generator=generator, dtype=C128)
        rho = a @ a.mH
        rho = rho / torch.trace(rho)
        n = [number_operator(i, 4) for i in range(4)]
        singles = [torch.trace(rho @ n[i]).real.item() for i in range(4)]
        pairs = [
            torch.trace(rho @ n[i] @ n[j]).real.item() for i in range(4) for j in range(i + 1, 4)
        ]
        assert readout(rho).tolist() == pytest.approx(singles, rel=1e-13)
        assert readout(rho, pairs=True).tolist() == pytest.approx(singles + pairs, rel=1e-13)

    def test_only_the_diagonal_is_read(self) -> None:
        diagonal = torch.diag(torch.tensor(self.P3, dtype=C128))
        generator = torch.Generator().manual_seed(5)
        noise = torch.randn(8, 8, generator=generator, dtype=C128)
        off_diagonal = noise - torch.diag(noise.diagonal())
        assert torch.equal(
            readout(diagonal + off_diagonal, pairs=True), readout(diagonal, pairs=True)
        )

    def test_a_batch_is_read_sample_by_sample(self) -> None:
        first = torch.diag(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=C128))
        second = torch.diag(torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=C128))
        features = readout(torch.stack([first, second]), pairs=True)
        assert features.dtype == F64
        assert features.shape == (2, 3)
        assert features.tolist() == [
            pytest.approx([0.7, 0.6, 0.4], rel=1e-15),
            pytest.approx([0.3, 0.4, 0.1], rel=1e-15),
        ]

    def test_one_atom_has_no_pair(self) -> None:
        rho = torch.diag(torch.tensor([0.25, 0.75], dtype=C128))
        assert readout(rho).tolist() == [0.75]
        assert readout(rho, pairs=True).tolist() == [0.75]

    def test_a_real_matrix_is_accepted(self) -> None:
        rho = torch.diag(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F64))
        assert readout(rho).tolist() == pytest.approx([0.7, 0.6], rel=1e-15)

    def test_leading_batch_axes_are_read_matrix_by_matrix(self) -> None:
        """
        ``(..., 2^N, 2^N)``, e.g. the ``(n_samples, n_times, 2^N, 2^N)`` states of a
        feature map with readout times (#804): each matrix as if read alone, to
        rounding.  The batch and the lone matrix are different matrix products,
        which the backend may sum in different orders (torch 2.16 does, and
        differs in the last bit).  Each feature is a sum of at most ``2^N``
        non-negative terms, populations of ``a a†`` times 0 or 1, and any two
        orders of a sum of ``n`` non-negative terms lie within
        ``(n − 1) ε/2`` of its exact value each, so within ``(n − 1) ε`` of
        each other, relative to it.
        """
        generator = torch.Generator().manual_seed(4)
        a = torch.randn(2, 3, 2, 8, 8, generator=generator, dtype=C128)
        rho = a @ a.mH
        features = readout(rho, pairs=True)
        assert features.shape == (2, 3, 2, 6)
        rtol = (8 - 1) * torch.finfo(F64).eps
        for index in np.ndindex(2, 3, 2):
            alone = readout(rho[index], pairs=True)
            torch.testing.assert_close(features[index], alone, rtol=rtol, atol=0)

    @pytest.mark.parametrize(
        "shape",
        [
            (4,),
            (3, 3),
            (4, 2),
            (2, 2, 4, 2),
            (2, 2, 3, 3),
            (1, 1),
            (2 ** (MAX_ATOMS + 1), 2 ** (MAX_ATOMS + 1)),
        ],
    )
    def test_rejects_a_matrix_of_the_wrong_shape(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match=r"rho must have shape \(2\^n, 2\^n\)"):
            readout(torch.zeros(shape, dtype=torch.complex64))

    def test_rejects_something_that_is_not_a_tensor(self) -> None:
        with pytest.raises(TypeError, match="rho must be a torch.Tensor"):
            readout([[1.0, 0.0], [0.0, 0.0]])  # type: ignore[arg-type]

    def test_rejects_a_non_finite_matrix(self) -> None:
        rho = torch.diag(torch.tensor([math.nan, 1.0], dtype=C128))
        with pytest.raises(ValueError, match="rho must be finite"):
            readout(rho)

    def test_pairs_is_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="positional"):
            readout(torch.eye(2, dtype=C128) / 2, True)  # type: ignore[misc]


class TestPopulationsToFeatures:
    """``_populations_to_features``: features from diagonal populations or integer counts."""

    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("pairs", [False, True])
    def test_equivalence_with_readout_for_single_and_batched_states(
        self, n_atoms: int, pairs: bool
    ) -> None:
        dim = 2**n_atoms
        generator = torch.Generator().manual_seed(n_atoms)
        # 1D state
        a = torch.randn(dim, dim, generator=generator, dtype=C128)
        rho_1d = (a @ a.mH) / torch.trace(a @ a.mH)
        diag_1d = rho_1d.diagonal(dim1=-2, dim2=-1).real
        expected_1d = readout(rho_1d, pairs=pairs)
        actual_1d = _populations_to_features(diag_1d, pairs=pairs)
        assert torch.equal(actual_1d, expected_1d)

        # Batched 2D state
        b = torch.randn(3, dim, dim, generator=generator, dtype=C128)
        rho_2d = b @ b.mH
        diag_2d = rho_2d.diagonal(dim1=-2, dim2=-1).real
        expected_2d = readout(rho_2d, pairs=pairs)
        actual_2d = _populations_to_features(diag_2d, pairs=pairs)
        assert torch.equal(actual_2d, expected_2d)

    def test_exact_integer_counts_preserved(self) -> None:
        """Integer counts return exact integer feature counts with the same dtype."""
        counts = torch.zeros(8, dtype=torch.int64)
        counts[7] = 10  # state |rrr> (all atoms excited)
        counts[3] = 5  # state |grr> (atoms 1 and 2 excited)
        features = _populations_to_features(counts, pairs=True)
        assert features.dtype == torch.int64
        # singles: atom 0 -> 10, atom 1 -> 15, atom 2 -> 15
        # pairs: (0,1) -> 10, (0,2) -> 10, (1,2) -> 15
        assert features.tolist() == [10, 15, 15, 10, 10, 15]

    def test_one_atom_has_no_pair(self) -> None:
        counts = torch.tensor([4, 6], dtype=torch.int64)
        assert _populations_to_features(counts).tolist() == [6]
        assert _populations_to_features(counts, pairs=True).tolist() == [6]


class TestOneAtomWithoutDephasing:
    """``⟨n⟩(t) = Ω²/Ω_eff² · sin²(Ω_eff t / 2)`` with ``Ω_eff = √(Ω² + Δ²)``."""

    @pytest.mark.parametrize(
        ("omega", "delta"),
        [(2.0, 0.0), (2.0, 1.5), (2.0, -1.5), (4 * math.pi, 7.5), (0.8, 3.0)],
    )
    @pytest.mark.parametrize("omega_t", [0.3, 1.0, math.pi, 4.0, 11.0])
    def test_detuned_rabi_formula(self, omega: float, delta: float, omega_t: float) -> None:
        t = omega_t / omega
        rho = checked_evolve(rydberg_hamiltonian(ONE_ATOM, omega, [delta], c6=DEFAULT_C6), t)
        effective = math.sqrt(omega**2 + delta**2)
        expected = omega**2 / effective**2 * math.sin(effective * t / 2) ** 2
        assert readout(rho).item() == pytest.approx(expected, rel=1e-12, abs=1e-14)

    def test_omega_is_the_rabi_frequency_a_pi_pulse_excites_the_atom(self) -> None:
        """``ΩT = π`` on resonance: ``⟨n⟩ = sin²(π/2) = 1``.  With ``H = Ω X`` it would be 0."""
        omega = 4 * math.pi
        rho = checked_evolve(
            rydberg_hamiltonian(ONE_ATOM, omega, [0.0], c6=DEFAULT_C6), math.pi / omega
        )
        assert readout(rho).item() == pytest.approx(1.0, rel=1e-13)

    def test_the_pulse_of_the_model_page_has_its_first_zero_at_delta_max(self) -> None:
        """``ΩT = π``, ``Δ = √3 Ω``: ``s = 2`` and ``f(s) = sin²(π)/4 = 0``; 0.437 at half range."""
        omega = 4 * math.pi
        delta = torch.tensor([[math.sqrt(3) * omega], [math.sqrt(3) * omega / 2]], dtype=F64)
        rho = checked_evolve(
            rydberg_hamiltonian(ONE_ATOM, omega, delta, c6=DEFAULT_C6), math.pi / omega
        )
        features = readout(rho)[:, 0].tolist()
        assert features[0] == pytest.approx(0.0, abs=1e-13)
        s = math.sqrt(1 + 3 / 4)
        assert features[1] == pytest.approx(math.sin(math.pi * s / 2) ** 2 / s**2, rel=1e-12)
        assert features[1] == pytest.approx(0.437, abs=5e-4)  # the value quoted on the page

    @pytest.mark.parametrize("omega_t", [0.4, 2.0, 5.0])
    def test_time_runs_forward_the_coherence_is_plus_i_sin_omega_t_over_2(
        self, omega_t: float
    ) -> None:
        """
        On resonance ``ψ(t) = (cos(Ωt/2), −i sin(Ωt/2))``, so
        ``ρ_gr = ψ_g ψ_r* = +(i/2) sin(Ωt)``.  The populations cannot see the
        sign: ``exp(+iHt)`` gives the complex conjugate state and the same
        ``⟨n⟩``.  It is the sign that makes ``dp/dt = Ω · Im ρ_gr`` positive
        at the start of the pulse.
        """
        omega = 2.0
        rho = checked_evolve(
            rydberg_hamiltonian(ONE_ATOM, omega, [0.0], c6=DEFAULT_C6), omega_t / omega
        )
        assert rho[0, 1].real.item() == pytest.approx(0.0, abs=1e-14)
        assert rho[0, 1].imag.item() == pytest.approx(0.5 * math.sin(omega_t), rel=1e-12)

    def test_at_time_zero_every_atom_is_in_the_ground_state(self) -> None:
        h = rydberg_hamiltonian(AtomRegister.chain(3, 5.0), 2.0, [0.3, -0.2, 0.9], c6=1.0e4)
        expected = torch.zeros(8, 8, dtype=C128)
        expected[0, 0] = 1.0  # |ggg⟩⟨ggg|
        assert torch.allclose(checked_evolve(h, 0.0), expected, rtol=0, atol=1e-14)
        damped = checked_evolve(h, 0.0, gamma=0.7, n_steps=3)  # V V† = 1 to rounding only
        assert torch.allclose(damped, expected, rtol=0, atol=1e-14)


class TestDampedRabi:
    """One resonant atom: the damped oscillation of the model page, in all three cases."""

    OMEGA = 2.0
    #: Steps per unit of ``Ωt`` at ``γ ≤ 4Ω``, and of ``γt/4`` above it: the
    #: step has to resolve ``1/γ`` as well as ``1/Ω``.  The global error is of
    #: second order (``TestSecondOrder`` checks the order itself); with this
    #: step it was below ``7 × 10⁻⁷`` in every case below, against the
    #: tolerance of ``10⁻⁶``.
    STEPS = 400

    def n_of_t(self, gamma_over_omega: float, omega_t: float) -> float:
        h = rydberg_hamiltonian(ONE_ATOM, self.OMEGA, [0.0], c6=DEFAULT_C6)
        rho = checked_evolve(
            h,
            omega_t / self.OMEGA,
            gamma=gamma_over_omega * self.OMEGA,
            n_steps=math.ceil(self.STEPS * omega_t * max(1.0, gamma_over_omega / 4)),
        )
        return readout(rho).item()

    @pytest.mark.parametrize(
        "gamma_over_omega",
        [
            0.1,  # underdamped, many oscillations
            1.0,  # underdamped
            3.9,  # underdamped, λ small
            4.0,  # critical
            4.1,  # overdamped, κ small
            8.0,  # overdamped
        ],
    )
    @pytest.mark.parametrize("omega_t", [0.5, math.pi, 6.0])
    def test_closed_form_in_all_three_cases(self, gamma_over_omega: float, omega_t: float) -> None:
        expected = damped_rabi(self.OMEGA, gamma_over_omega * self.OMEGA, omega_t / self.OMEGA)
        assert self.n_of_t(gamma_over_omega, omega_t) == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("gamma_over_omega", [0.1, 1.0, 3.9, 4.0, 4.1, 8.0, 100.0])
    @pytest.mark.parametrize("omega_t", [0.5, math.pi, 6.0, 10.0])
    def test_the_closed_forms_solve_the_lindblad_equation(
        self, gamma_over_omega: float, omega_t: float
    ) -> None:
        """
        Guards the expected values themselves: the three formulas as typed in
        ``damped_rabi`` against the exponential of the single-atom generator,
        which involves no step size.
        """
        gamma, t = gamma_over_omega * self.OMEGA, omega_t / self.OMEGA
        reference = liouvillian_reference(single_atom(self.OMEGA, 0.0), t, gamma)
        assert damped_rabi(self.OMEGA, gamma, t) == pytest.approx(
            reference[1, 1].real.item(), abs=1e-12
        )

    def test_a_weakly_damped_pi_pulse_loses_pi_gamma_over_8_omega(self) -> None:
        """
        ``γ ≪ Ω`` after a π pulse: ``⟨n⟩ ≈ 1 − πγ/(8Ω)``, the envelope
        ``e^(−γt/4)`` of a coherence decaying at ``γ/2``.  A dissipator twice
        or half as strong (a coherence decaying at ``γ``, as with
        ``√(γ/2) Z_i``, or at ``γ/4``) gives a slope of ``π/4`` or ``π/16``
        instead of ``π/8``; ``√γ Z_i`` is four times as strong.
        """
        g = 0.01
        deficit = 1 - self.n_of_t(g, math.pi)
        # the next order is (πg/8)²/2-sized: 0.4 % of the leading term at g = 0.01
        assert deficit == pytest.approx(math.pi * g / 8, rel=1e-2)

    def test_gamma_t_much_larger_than_1_does_not_mean_mixed(self) -> None:
        """
        ``γ = 100 Ω``, ``Ωt = 10``: ``γt = 1000`` and ``⟨n⟩ = 0.0905``, not ½.
        40 000 steps (``γ dt = 0.025``): the error was ``4.3 × 10⁻⁶`` at half
        as many, so about ``1.1 × 10⁻⁶`` here.
        """
        h = rydberg_hamiltonian(ONE_ATOM, self.OMEGA, [0.0], c6=DEFAULT_C6)
        rho = checked_evolve(h, 10 / self.OMEGA, gamma=100 * self.OMEGA, n_steps=40000)
        expected = damped_rabi(self.OMEGA, 100 * self.OMEGA, 10 / self.OMEGA)
        assert expected == pytest.approx(0.0905, abs=5e-5)  # the value quoted on the page
        assert readout(rho).item() == pytest.approx(expected, abs=5e-6)


class TestInteractionsOff:
    """Without the pair term ρ is the tensor product of single-atom states."""

    OMEGA = 2.0
    DELTA = (0.4, 1.7, 3.1)
    T = 1.3

    def hamiltonian(self) -> torch.Tensor:
        return rydberg_hamiltonian(
            AtomRegister.chain(3, 5.0), self.OMEGA, list(self.DELTA), c6=1.0e6, interactions=False
        )

    def test_without_dephasing_rho_is_the_product_of_single_atom_states(self) -> None:
        rho = checked_evolve(self.hamiltonian(), self.T)
        factors = [
            liouvillian_reference(single_atom(self.OMEGA, d), self.T, 0.0) for d in self.DELTA
        ]
        assert torch.allclose(rho, kron_all(factors), rtol=0, atol=1e-12)

    def test_with_dephasing_rho_is_the_product_of_single_atom_states(self) -> None:
        """Each factor solves the single-atom Lindblad equation for its own ``Δ_i``."""
        gamma = 0.7 * self.OMEGA
        rho = checked_evolve(self.hamiltonian(), self.T, gamma=gamma, n_steps=2000)
        factors = [
            liouvillian_reference(single_atom(self.OMEGA, d), self.T, gamma) for d in self.DELTA
        ]
        assert torch.allclose(rho, kron_all(factors), rtol=0, atol=1e-6)

    def test_the_splitting_itself_factorises_at_any_step_size(self) -> None:
        """
        Both halves of a step are products over the atoms (``U`` of a
        Kronecker sum, and ``exp(−γτ d_H/2) = Π_i exp(−γτ |a_i − b_i|/2)``),
        so three atoms in 7 coarse steps equal the product of three
        single-atom runs of 7 steps to rounding, not just to ``O(dt²)``.
        """
        gamma = 0.7 * self.OMEGA
        rho = checked_evolve(self.hamiltonian(), self.T, gamma=gamma, n_steps=7)
        factors = [
            checked_evolve(single_atom(self.OMEGA, d), self.T, gamma=gamma, n_steps=7)
            for d in self.DELTA
        ]
        assert torch.allclose(rho, kron_all(factors), rtol=0, atol=1e-14)

    def test_each_feature_is_the_rabi_formula_of_its_own_detuning(self) -> None:
        """Three different detunings: a permuted atom order in the readout would show."""
        features = readout(checked_evolve(self.hamiltonian(), self.T)).tolist()
        for feature, delta in zip(features, self.DELTA, strict=True):
            effective = math.sqrt(self.OMEGA**2 + delta**2)
            expected = self.OMEGA**2 / effective**2 * math.sin(effective * self.T / 2) ** 2
            assert feature == pytest.approx(expected, rel=1e-12)

    def test_pair_correlations_of_a_product_state_factorise(self) -> None:
        gamma = 0.7 * self.OMEGA
        rho = checked_evolve(self.hamiltonian(), self.T, gamma=gamma, n_steps=50)
        n0, n1, n2, n01, n02, n12 = readout(rho, pairs=True).tolist()
        assert [n01, n02, n12] == pytest.approx([n0 * n1, n0 * n2, n1 * n2], rel=1e-12)

    def test_with_interactions_the_state_is_not_that_product(self) -> None:
        """The control is not vacuous: at ``V = Ω`` the same pulse gives another state."""
        h = rydberg_hamiltonian(
            AtomRegister.chain(3, 1.0), self.OMEGA, list(self.DELTA), c6=self.OMEGA
        )
        rho = checked_evolve(h, self.T)
        assert (rho - checked_evolve(self.hamiltonian(), self.T)).abs().max().item() > 0.05


class TestBlockade:
    """Two resonant atoms with ``V ≫ Ω`` share one excitation, driven at ``√2 Ω``."""

    OMEGA = 2.0

    def states(self, v_over_omega: float, omega_t: torch.Tensor) -> torch.Tensor:
        """
        ``ρ`` at every ``Ωt`` of the grid in one call.  Without dephasing
        ``ρ(t)`` depends on ``H t`` only, so the batch holds ``H · t_k`` and is
        evolved for one unit of time.
        """
        # spacing 1 µm, so V = C6
        h = rydberg_hamiltonian(
            AtomRegister.chain(2, 1.0), self.OMEGA, [0.0, 0.0], c6=v_over_omega * self.OMEGA
        )
        return checked_evolve(h * (omega_t / self.OMEGA)[:, None, None], 1.0)

    @pytest.mark.parametrize(
        ("v_over_omega", "ratio"), [(10.0, 0.57), (30.0, 0.52), (100.0, 0.51)]
    )
    def test_doubly_excited_population_stays_below_omega_over_v_squared(
        self, v_over_omega: float, ratio: float
    ) -> None:
        """
        Over ``Ωt ≤ 20`` the maximum of ``ρ_rr,rr`` is the fraction of
        ``(Ω/V)²`` the model page states.  The population oscillates at about
        ``V``, so the grid resolves ``V t`` in steps of 0.02 rad.
        """
        omega_t = torch.linspace(0.0, 20.0, int(1000 * v_over_omega) + 1, dtype=F64)
        doubly_excited = self.states(v_over_omega, omega_t)[:, 3, 3].real
        bound = 1 / v_over_omega**2
        assert doubly_excited.max().item() < bound
        assert doubly_excited.max().item() / bound == pytest.approx(ratio, abs=5e-3)

    @pytest.mark.parametrize("v_over_omega", [30.0, 100.0, 1000.0])
    def test_total_excitation_oscillates_at_sqrt_2_omega(self, v_over_omega: float) -> None:
        """
        ``⟨n_0 + n_1⟩ → sin²(√2 Ωt / 2)`` as ``Ω/V → 0``.  The doubly excited
        state shifts the symmetric state by ``−Ω²/(2V)`` in second order, so
        the deviation is of order ``(Ω/V)²`` in amplitude plus a phase that
        grows as ``(Ω/V)² Ωt``: below ``(1 + Ωt) · (Ω/V)²`` over the two
        periods tested.
        """
        omega_t = torch.linspace(0.0, 2 * math.sqrt(2) * math.pi, 201, dtype=F64)
        total = readout(self.states(v_over_omega, omega_t)).sum(dim=-1)
        expected = torch.sin(math.sqrt(2) * omega_t / 2) ** 2
        tolerance = (1 + omega_t) / v_over_omega**2
        assert bool(((total - expected).abs() <= tolerance).all())

    def test_it_is_not_the_oscillation_of_two_independent_atoms(self) -> None:
        """
        At ``Ωt = π/√2`` the blockaded pair holds one excitation.  Two free
        atoms would hold ``2 sin²(π/(2√2)) = 1.61``, which the same call
        returns with the interaction switched off.
        """
        omega_t = math.pi / math.sqrt(2)
        total = readout(self.states(1000.0, torch.tensor([omega_t], dtype=F64))).sum().item()
        assert total == pytest.approx(1.0, abs=1e-5)
        free = rydberg_hamiltonian(
            AtomRegister.chain(2, 1.0), self.OMEGA, [0.0, 0.0], c6=1.0, interactions=False
        )
        free_total = readout(checked_evolve(free, omega_t / self.OMEGA)).sum().item()
        assert free_total == pytest.approx(2 * math.sin(omega_t / 2) ** 2, rel=1e-12)
        assert free_total == pytest.approx(1.61, abs=5e-3)

    def test_both_atoms_are_excited_equally(self) -> None:
        omega_t = torch.linspace(0.0, 5.0, 11, dtype=F64)
        features = readout(self.states(100.0, omega_t))
        assert torch.allclose(features[:, 0], features[:, 1], rtol=0, atol=1e-13)


class TestStrongDephasing:
    """``γ = 4Ω``, ``Ωt = 100``, the strong-dephasing row of the model page."""

    OMEGA = 2.0
    GAMMA = 4 * OMEGA
    T = 100 / OMEGA
    #: ``dt = 0.05/Ω``.  The maximally mixed state is a fixed point of every
    #: step at any ``dt`` (the damping factor is 1 on the diagonal and
    #: ``U 1 U† = 1``), so the step size only perturbs the rate of approach.
    N_STEPS = 2000

    def detunings(self, n_atoms: int) -> torch.Tensor:
        """The ends of ``[0, Δ_max]`` for every atom, a mixed row, and random rows."""
        delta_max = math.sqrt(3) * self.OMEGA
        generator = torch.Generator().manual_seed(n_atoms)
        random = torch.rand(3, n_atoms, generator=generator, dtype=F64) * delta_max
        ends = torch.tensor([[0.0] * n_atoms, [delta_max] * n_atoms], dtype=F64)
        mixed = torch.tensor([[delta_max * (i % 2) for i in range(n_atoms)]], dtype=F64)
        return torch.cat([ends, mixed, random])

    @pytest.mark.parametrize("v_over_omega", [0.0, 1.0])
    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 4])
    def test_rho_is_maximally_mixed_whatever_the_input(
        self, n_atoms: int, v_over_omega: float
    ) -> None:
        """
        ``g ≥ 0.289 Ω`` over the detuning range at ``γ = 4Ω`` without
        interactions (model page), so ``e^(−gt) ≤ e^(−28.9) = 3 × 10⁻¹³``;
        the page reports every element within ``10⁻¹²`` at ``V/Ω`` of 0 and 1
        (largest distance here: ``6 × 10⁻¹³``, one atom).
        """
        h = rydberg_hamiltonian(
            AtomRegister.chain(n_atoms, 1.0),  # spacing 1 µm, so V = C6
            self.OMEGA,
            self.detunings(n_atoms),
            c6=v_over_omega * self.OMEGA,
            interactions=v_over_omega > 0,
        )
        rho = checked_evolve(h, self.T, gamma=self.GAMMA, n_steps=self.N_STEPS)
        mixed = torch.eye(2**n_atoms, dtype=C128) / 2**n_atoms
        assert (rho - mixed).abs().max().item() < 1e-12
        features = readout(rho, pairs=True)
        assert torch.allclose(
            features[:, :n_atoms], torch.full_like(features[:, :n_atoms], 0.5), rtol=0, atol=1e-10
        )
        assert torch.allclose(
            features[:, n_atoms:], torch.full_like(features[:, n_atoms:], 0.25), rtol=0, atol=1e-10
        )

    def test_early_in_the_same_evolution_the_state_is_not_mixed(self) -> None:
        """The limit is reached, not built in: at ``Ωt = 1`` the atom is at 0.264."""
        h = rydberg_hamiltonian(ONE_ATOM, self.OMEGA, [0.0], c6=DEFAULT_C6)
        rho = checked_evolve(h, 1 / self.OMEGA, gamma=self.GAMMA, n_steps=400)
        expected = 0.5 - 0.5 * math.exp(-1.0) * 2  # critical damping at Ωt = 1
        assert readout(rho).item() == pytest.approx(expected, abs=1e-6)


class TestAgainstScipyExpm:
    """``γ = 0``: ``ρ = ψψ†`` with ``ψ = expm(−iHt) |g…g⟩``."""

    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 4, 5])
    def test_state_matches_expm_applied_to_the_state_vector(
        self, n_atoms: int, interactions: bool
    ) -> None:
        """The reference pulse in real units: ``Ω = 4π rad/µs``, ``T = 0.25 µs``, ``V ≈ Ω``."""
        linalg = pytest.importorskip("scipy.linalg")
        omega = 4 * math.pi
        generator = torch.Generator().manual_seed(n_atoms)
        delta = torch.rand(3, n_atoms, generator=generator, dtype=F64) * math.sqrt(3) * omega
        register = AtomRegister.chain(n_atoms, 8.69)
        h = rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6, interactions=interactions)
        t = 0.25
        rho = checked_evolve(h, t)
        for b in range(3):
            psi = linalg.expm(-1j * h[b].numpy() * t)[:, 0]  # column 0: applied to |g…g⟩
            expected = torch.as_tensor(psi[:, None] * psi.conj()[None, :], dtype=C128)
            assert torch.allclose(rho[b], expected, rtol=0, atol=1e-12)

    def test_a_long_evolution_deep_in_the_blockade(self) -> None:
        """``V/Ω = 100``, ``Ωt = 20``: 2000 rad of phase on the doubly excited state."""
        linalg = pytest.importorskip("scipy.linalg")
        h = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 2.0, [0.3, -0.2], c6=200.0)
        rho = checked_evolve(h, 10.0)
        psi = linalg.expm(-1j * h.numpy() * 10.0)[:, 0]
        expected = torch.as_tensor(psi[:, None] * psi.conj()[None, :], dtype=C128)
        assert torch.allclose(rho, expected, rtol=0, atol=1e-10)


class TestAgainstTheFullLiouvillian:
    """Interactions and dephasing together, where no closed form exists."""

    @pytest.mark.parametrize("gamma_over_omega", [0.0, 0.3, 2.0])
    @pytest.mark.parametrize("n_atoms", [2, 3])
    def test_state_matches_the_exponential_of_the_generator(
        self, n_atoms: int, gamma_over_omega: float
    ) -> None:
        """Different Δ on every atom and an irregular register: nothing is symmetric."""
        omega = 2.0
        positions = [[0.0, 0.0], [1.0, 0.1], [0.4, 1.3]][:n_atoms]
        delta = [0.5, -1.2, 2.1][:n_atoms]
        h = rydberg_hamiltonian(AtomRegister(positions), omega, delta, c6=1.5 * omega)
        t = 2.5 / omega
        gamma = gamma_over_omega * omega
        rho = checked_evolve(h, t, gamma=gamma, n_steps=4000 if gamma > 0 else None)
        expected = liouvillian_reference(h, t, gamma)
        assert torch.allclose(rho, expected, rtol=0, atol=1e-6 if gamma > 0 else 1e-12)


class TestWhatGammaMeans:
    """
    A weak resonant drive: to lowest order in ``Ωt`` the atom stays in ``|g⟩``
    (``p = 0``) and the single-atom equation of the model page,
    ``dc/dt = −(γ/2) c − i (Ω/2)(2p − 1)`` for ``c = ρ_gr``, becomes
    ``dc/dt = −(γ/2) c + iΩ/2``, so::

        c(t) = (iΩ/γ) · (1 − e^(−γt/2))

    The coherence saturates at the rate ``γ/2`` at which it decays.  Read as a
    rate γ per coherence (collapse operators ``√(γ/2) Z_i``), it would be
    ``(iΩ/2γ)(1 − e^(−γt))``: 0.52 times this value at ``γt = 6``.
    """

    OMEGA = 1.0e-3  # Ωt = 10⁻³: the neglected terms are of relative order (Ωt)² = 10⁻⁶
    GAMMA = 6.0
    T = 1.0
    N_STEPS = 2000  # γ dt = 0.003

    def coherence(self) -> complex:
        return 1j * self.OMEGA / self.GAMMA * (1 - math.exp(-self.GAMMA * self.T / 2))

    def test_single_atom_coherence_saturates_at_rate_gamma_over_2(self) -> None:
        h = rydberg_hamiltonian(ONE_ATOM, self.OMEGA, [0.0], c6=DEFAULT_C6)
        rho = checked_evolve(h, self.T, gamma=self.GAMMA, n_steps=self.N_STEPS)
        expected = self.coherence()
        assert rho[0, 1].real.item() == pytest.approx(0.0, abs=1e-12)
        assert rho[0, 1].imag.item() == pytest.approx(expected.imag, rel=1e-5)
        # the other convention is far outside that tolerance
        other = self.OMEGA / (2 * self.GAMMA) * (1 - math.exp(-self.GAMMA * self.T))
        assert other / expected.imag == pytest.approx(0.52, abs=5e-3)

    def test_two_atoms_each_element_sits_where_the_basis_ordering_puts_it(self) -> None:
        """
        Without interactions ``ρ = ρ_0 ⊗ ρ_1``.  In the order
        ``|gg⟩, |gr⟩, |rg⟩, |rr⟩``: ``ρ[0, 1] = ρ[0, 2] = c`` (one atom
        differs) and ``ρ[0, 3] = c²``, ``ρ[1, 2] = |c|²`` (both differ).
        """
        h = rydberg_hamiltonian(
            AtomRegister.chain(2, 1.0), self.OMEGA, [0.0, 0.0], c6=1.0, interactions=False
        )
        rho = checked_evolve(h, self.T, gamma=self.GAMMA, n_steps=self.N_STEPS)
        c = self.coherence()
        assert rho[0, 1].imag.item() == pytest.approx(c.imag, rel=1e-5)
        assert rho[0, 2].imag.item() == pytest.approx(c.imag, rel=1e-5)
        assert rho[0, 3].real.item() == pytest.approx((c * c).real, rel=1e-5)
        assert rho[1, 2].real.item() == pytest.approx(abs(c) ** 2, rel=1e-5)


class TestSecondOrder:
    """Halving ``dt`` divides the error by about 4."""

    OMEGA = 2.0
    GAMMA = 1.0 * OMEGA
    T = math.pi / OMEGA

    def hamiltonian(self) -> torch.Tensor:
        # V = Ω between neighbours, a different detuning on every atom
        return rydberg_hamiltonian(
            AtomRegister.chain(3, 1.0), self.OMEGA, [0.5, 1.9, 3.1], c6=self.OMEGA
        )

    def errors(self, reference: torch.Tensor, steps: list[int]) -> list[float]:
        h = self.hamiltonian()
        return [
            (checked_evolve(h, self.T, gamma=self.GAMMA, n_steps=n) - reference).abs().max().item()
            for n in steps
        ]

    def test_error_against_a_fine_run_falls_by_4_per_halving(self) -> None:
        """Reference: 64 times the finest tested step count, so its own error is 1/4096 of that."""
        steps = [20, 40, 80, 160]
        reference = checked_evolve(
            self.hamiltonian(), self.T, gamma=self.GAMMA, n_steps=64 * steps[-1]
        )
        errors = self.errors(reference, steps)
        for coarse, fine in itertools.pairwise(errors):
            assert coarse / fine == pytest.approx(4.0, rel=0.01)

    def test_error_against_the_exact_generator_falls_by_4_per_halving(self) -> None:
        """The same against a reference that shares nothing with the solver."""
        steps = [20, 40, 80, 160]
        reference = liouvillian_reference(self.hamiltonian(), self.T, self.GAMMA)
        errors = self.errors(reference, steps)
        assert errors[0] > 1e-5  # the coarse run is measurably off: the ratios are not noise
        for coarse, fine in itertools.pairwise(errors):
            assert coarse / fine == pytest.approx(4.0, rel=0.01)

    def test_without_a_drive_the_splitting_is_exact_in_one_step(self) -> None:
        """
        ``Ω = 0``: ``H`` is diagonal, so the commutator and the dissipator
        both act elementwise and commute.  From ``|g…g⟩`` nothing moves.
        """
        h = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 0.0, [0.7, -0.4], c6=3.0)
        rho = checked_evolve(h, 5.0, gamma=2.0, n_steps=1)
        expected = torch.zeros(4, 4, dtype=C128)
        expected[0, 0] = 1.0
        assert torch.allclose(rho, expected, rtol=0, atol=1e-15)

    def test_n_steps_is_not_used_without_dephasing(self) -> None:
        """``γ = 0`` is exact from one eigendecomposition, whatever ``n_steps`` says."""
        h = self.hamiltonian()
        assert torch.equal(
            checked_evolve(h, self.T, n_steps=1), checked_evolve(h, self.T, n_steps=None)
        )


class TestChoosingTheStepCount:
    """
    The "Choosing ``n_steps``" note of ``evolve``: when two runs with ``n``
    and ``2n`` steps tell how far off the finer one is, and when they do not.
    """

    OMEGA = 4.0 * math.pi  # the reference Ω of the model page

    def test_coarse_runs_can_agree_while_both_are_wrong(self) -> None:
        """
        One resonant atom, ``ΩT = 16π``: with ``n <= 16`` steps ``Ω dt`` is a
        whole multiple of π.  At ``n = 1, 2, 4, 8`` it is an even multiple and
        ``U(dt) = ±1`` leaves ``|g⟩`` in place; at ``n = 16`` it is π and
        ``U(dt)`` swaps ``|g⟩`` and ``|r⟩``.  Either way the atom is in a
        basis state between steps, and the dephasing finds no coherence to
        act on.
        """
        gamma = 0.1 * self.OMEGA
        t = 16 * math.pi / self.OMEGA
        h = single_atom(self.OMEGA, 0.0)
        exact = damped_rabi(self.OMEGA, gamma, t)
        assert exact == pytest.approx(0.3578, abs=1e-4)
        for n in (1, 2, 4, 8, 16):
            assert readout(checked_evolve(h, t, gamma=gamma, n_steps=n)).item() < 1e-12
        # the first count that resolves the drive is close
        assert readout(checked_evolve(h, t, gamma=gamma, n_steps=32)).item() == pytest.approx(
            exact, abs=1e-4
        )

    @pytest.mark.parametrize(
        ("n_atoms", "v_over_omega", "gamma_over_omega", "omega_t", "delta_over_omega"),
        [
            (1, 0.0, 10.0, 16 * math.pi, [0.0]),
            (1, 0.0, 100.0, 10.0, [0.0]),
            (2, 100.0, 1.0, math.pi, [0.0, math.sqrt(3)]),
            (4, 10.0, 10.0, 4 * math.pi, [0.0, 0.6, math.sqrt(3), 1.1]),
            (4, 1.0, 0.1, math.pi, [0.3, 1.5, 0.9, 0.0]),
        ],
    )
    def test_once_dt_resolves_the_generator_a_third_of_the_difference_is_the_error(
        self,
        n_atoms: int,
        v_over_omega: float,
        gamma_over_omega: float,
        omega_t: float,
        delta_over_omega: list[float],
    ) -> None:
        """
        ``n = ceil(2t · (W + Nγ/2))``, so ``dt · (W + Nγ/2) <= 1/2``, ``W`` the
        spread of the energies of ``H``: the largest error of the ``2n``-step
        features against the exponential of the full generator is a third of
        the largest ``|F_n − F_2n|`` within 10 % at these five points.  The
        first point is the one that needs the factor 2: with
        ``dt · (W + Nγ/2) <= 1`` its ratio is 1.37, while the other four stay
        near 1 either way.  The range over the whole parameter domain is
        checked by :class:`TestTheSeededSweep` (#627).
        """
        omega = self.OMEGA
        gamma = gamma_over_omega * omega
        t = omega_t / omega
        # V = c6 / 1^6 between neighbours at unit spacing
        h = rydberg_hamiltonian(
            AtomRegister.chain(n_atoms, 1.0),
            omega,
            [d * omega for d in delta_over_omega],
            c6=v_over_omega * omega,
        )
        energies = torch.linalg.eigvalsh(h)
        spread = (energies.max() - energies.min()).item()
        n = math.ceil(2 * t * (spread + n_atoms * gamma / 2))
        pairs = n_atoms > 1
        exact = readout(liouvillian_reference(h, t, gamma), pairs=pairs)
        coarse = readout(checked_evolve(h, t, gamma=gamma, n_steps=n), pairs=pairs)
        fine = readout(checked_evolve(h, t, gamma=gamma, n_steps=2 * n), pairs=pairs)
        error = (fine - exact).abs().max().item()
        estimate = (coarse - fine).abs().max().item() / 3
        # 10x above the rounding floor of about 1e-10, so the ratio is not noise;
        # the smallest error at these points is 1.7e-8
        assert error > 1e-9
        assert error / estimate == pytest.approx(1.0, rel=0.1)


#: The reference Ω of the model page, in rad/µs, at which the seeded sweep runs.
#: Every axis of a case is relative to Ω, so Ω only scales the units.
SWEEP_OMEGA = 4.0 * math.pi
#: The seeds of the sweep behind the "Choosing ``n_steps``" note of ``evolve``
#: (#599, #627), in the order the note's figures were first measured.
SWEEP_SEEDS = (599, 1, 2, 3, 4)
#: Cases drawn per seed.
SWEEP_CASES_PER_SEED = 300
#: The rounding floor of the note: below a largest feature error of about this,
#: the error stops falling by 4 per halving of ``dt``, and the share within
#: 10 % and the extremes of the largest-error ratio count only the cases above it.
ROUNDING_FLOOR = 1e-10
#: The per-feature ratios count only the features whose own error is above
#: this, ten times the floor, as #627's script did.
FEATURE_FLOOR = 1e-9


def seeded_sweep(seed: int) -> list[SweepCase]:
    """
    The 300 cases of one seed of the sweep, in the order #627's script drew them.

    Per case, from ``random.Random(seed)`` and in this order: the number of
    atoms, from {1, 2, 4}, in a chain at unit spacing (so ``V`` is the
    interaction of neighbours, ``c6 = V``); ``V/Ω``, 0 with probability 0.15
    and log-uniform on [0.1, 100] otherwise; ``γ/Ω``, log-uniform on
    [0.1, 100]; ``ΩT``, uniform on [π, 16π]; one detuning ``Δ_i/Ω`` per
    atom, uniform on [−2, 2].  The order of the draws is part of what the
    seed means: drawing the same axes in another order gives other cases.
    """
    rng = random.Random(seed)
    cases: list[SweepCase] = []
    for _ in range(SWEEP_CASES_PER_SEED):
        n_atoms = rng.choice([1, 2, 4])
        v_over_omega = 0.0 if rng.random() < 0.15 else 10 ** rng.uniform(-1, 2)
        gamma_over_omega = 10 ** rng.uniform(-1, 2)
        omega_t = rng.uniform(math.pi, 16 * math.pi)
        delta_over_omega = [rng.uniform(-2, 2) for _ in range(n_atoms)]
        cases.append((n_atoms, v_over_omega, gamma_over_omega, omega_t, delta_over_omega))
    return cases


def sweep_problem(case: SweepCase) -> tuple[torch.Tensor, float, float]:
    """``(H, t, γ)`` of a case at ``Ω = SWEEP_OMEGA``: ``H`` and γ in rad/µs, ``t`` in µs."""
    n_atoms, v_over_omega, gamma_over_omega, omega_t, delta_over_omega = case
    h = rydberg_hamiltonian(
        AtomRegister.chain(n_atoms, 1.0),
        SWEEP_OMEGA,
        [d * SWEEP_OMEGA for d in delta_over_omega],
        c6=v_over_omega * SWEEP_OMEGA,  # V = c6 / 1⁶ between neighbours
    )
    return h, omega_t / SWEEP_OMEGA, gamma_over_omega * SWEEP_OMEGA


def resolving_count(case: SweepCase, bound: float) -> int:
    """
    The smallest ``n`` with ``dt · (W + Nγ/2) <= bound`` at ``dt = t/n``.

    ``n = ceil(t (W + Nγ/2) / bound)``, ``W = E_max − E_min`` from
    ``eigvalsh`` of ``H`` and ``N`` the number of atoms; ``W`` and γ in
    rad/µs, ``t`` in µs, so the product is a number.  ``bound = 1/2`` is the
    note's condition, ``ceil(2t (W + Nγ/2))`` as in
    :class:`TestChoosingTheStepCount` (dividing by 1/2 doubles exactly in
    floating point, so the two give the same count).
    """
    h, t, gamma = sweep_problem(case)
    energies = torch.linalg.eigvalsh(h)
    spread = (energies.max() - energies.min()).item()
    return math.ceil(t * (spread + case[0] * gamma / 2) / bound)


def two_run_errors(case: SweepCase, n_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ``(|F_2n − F|, |F_n − F_2n| / 3)`` per feature, at ``n = n_steps``.

    ``F`` are ``⟨n_i⟩`` and ``⟨n_i n_j⟩`` (``readout(..., pairs=True)``),
    exact from :func:`liouvillian_reference`, ``F_n`` from ``evolve`` with
    ``n`` steps.  The first is the finer run's error, the second the note's
    estimate of it: with ``F_n = F + a/n² + O(n⁻⁴)``,
    ``F_n − F_2n = (3/4) a/n² = 3 (F_2n − F)``.  Both are probabilities, with
    no unit; their ratio is 1 in the second-order regime.
    """
    h, t, gamma = sweep_problem(case)
    exact = exact_features(h, t, gamma)[0]
    coarse = features_of(h, t, gamma, n_steps)[0]
    fine = features_of(h, t, gamma, 2 * n_steps)[0]
    return (fine - exact).abs(), (coarse - fine).abs() / 3


class TestTheRecordedPoints:
    """
    The four single-atom points behind "an estimate, not a bound" in the
    "Choosing ``n_steps``" note of ``evolve``: the two extremes of the seeded
    sweep at ``dt · (W + Nγ/2) <= 1/2`` (seed 2, case 24 and seed 4, case 31,
    the largest-error ratios furthest above 1), and two points within the
    sweep's ranges that it did not draw (#627), the one furthest below 1 and
    one more above it.  The note quotes the lowest and the highest of these,
    0.83 and 1.64.  The ratio is the finer run's largest feature error over a
    third of the largest difference of the two runs; at the next halving it
    moves toward 1 at every point, as the second order says it must.
    """

    @pytest.mark.parametrize(
        ("case", "n_steps", "ratio", "next_ratio"),
        [
            pytest.param(seeded_sweep(2)[24], 65, 1.587, 1.095, id="seed 2, case 24"),
            pytest.param(seeded_sweep(4)[31], 128, 1.642, 1.098, id="seed 4, case 31"),
            pytest.param((1, 0.0, 2.339, 4.49, [-0.312]), 20, 0.830, 0.949, id="not drawn, low"),
            pytest.param((1, 0.0, 0.222, 11.03, [-1.034]), 35, 1.183, 1.038, id="not drawn, high"),
        ],
    )
    def test_the_ratio_and_the_next_halving(
        self, case: SweepCase, n_steps: int, ratio: float, next_ratio: float
    ) -> None:
        assert case[0] == 1
        assert resolving_count(case, 1 / 2) == n_steps
        error, estimate = two_run_errors(case, n_steps)
        # 100x above the rounding floor (the smallest of the four is 6.6e-8),
        # so the ratio is the splitting's, not rounding's
        assert error.max().item() > 1e-8
        measured = error.max().item() / estimate.max().item()
        assert measured == pytest.approx(ratio, abs=1e-3)
        next_error, next_estimate = two_run_errors(case, 2 * n_steps)
        next_measured = next_error.max().item() / next_estimate.max().item()
        assert next_measured == pytest.approx(next_ratio, abs=1e-3)
        assert abs(next_measured - 1) < abs(measured - 1)


class SweepRow(NamedTuple):
    """One case of the seeded sweep at one bound: where it came from and what it gave."""

    seed: int
    case: int  # its index among the seed's cases
    n_atoms: int
    n_steps: int  # of the coarser run
    error: torch.Tensor  # |F_2n − F| per feature
    estimate: torch.Tensor  # |F_n − F_2n| / 3 per feature

    @property
    def largest_error(self) -> float:
        return self.error.max().item()

    @property
    def ratio(self) -> float:
        """The finer run's largest error over a third of the largest difference."""
        return self.largest_error / self.estimate.max().item()


def sweep_rows(bound: float) -> list[SweepRow]:
    """Every case of every seed, the coarser run at ``dt · (W + Nγ/2) <= bound``."""
    rows = []
    for seed in SWEEP_SEEDS:
        for index, case in enumerate(seeded_sweep(seed)):
            n_steps = resolving_count(case, bound)
            error, estimate = two_run_errors(case, n_steps)
            rows.append(SweepRow(seed, index, case[0], n_steps, error, estimate))
    return rows


def above_the_floor(rows: list[SweepRow]) -> list[SweepRow]:
    return [row for row in rows if row.largest_error > ROUNDING_FLOOR]


def share_within_10_percent(rows: list[SweepRow]) -> float:
    return sum(abs(row.ratio - 1) <= 0.1 for row in rows) / len(rows)


def feature_ratios(rows: list[SweepRow]) -> list[float]:
    """Each feature's error over a third of its own difference, where above ``FEATURE_FLOOR``."""
    return [
        error / estimate
        for row in rows
        for error, estimate in zip(row.error.tolist(), row.estimate.tolist(), strict=True)
        if error > FEATURE_FLOOR
    ]


def sweep_summary(bound: float, rows: list[SweepRow]) -> str:
    """The figures of one bound, as the note quotes them; printed with ``-s``."""
    above = above_the_floor(rows)
    below = [row for row in rows if row.largest_error <= ROUNDING_FLOOR]
    low, high = min(above, key=lambda r: r.ratio), max(above, key=lambda r: r.ratio)
    per_feature = feature_ratios(rows)
    within = sum(abs(row.ratio - 1) <= 0.1 for row in above)
    largest_n = max(row.n_steps for row in rows)
    lines = [
        f"dt (W + N gamma/2) <= {bound:g}: {len(rows)} cases, coarse n up to {largest_n}",
        f"  error > {ROUNDING_FLOOR:g}: {len(above)} cases, {within} within 10 %",
        f"  largest-error ratio {low.ratio:.3f} to {high.ratio:.3f}",
        f"  lowest: seed {low.seed}, case {low.case}, N = {low.n_atoms}",
        f"  highest: seed {high.seed}, case {high.case}, N = {high.n_atoms}",
        f"  per feature (error > {FEATURE_FLOOR:g}): {min(per_feature):.3f} to "
        + f"{max(per_feature):.3f}",
        f"  error <= {ROUNDING_FLOOR:g}: {len(below)} cases, ratio "
        + f"{min(row.ratio for row in below):.3f} to {max(row.ratio for row in below):.3f}",
    ]
    for seed in SWEEP_SEEDS:
        ratios = [row.ratio for row in above if row.seed == seed]
        within = sum(abs(ratio - 1) <= 0.1 for ratio in ratios)
        lines.append(
            f"  seed {seed}: {within} of {len(ratios)} within 10 %, "
            + f"ratio {min(ratios):.3f} to {max(ratios):.3f}"
        )
    return "\n".join(lines)


@pytest.fixture(scope="module")
def seeded_rows() -> dict[float, list[SweepRow]]:
    """:func:`sweep_rows` at both bounds, run once for :class:`TestTheSeededSweep`; printed."""
    rows = {bound: sweep_rows(bound) for bound in (1 / 2, 1.0)}
    for bound, bound_rows in rows.items():
        print(sweep_summary(bound, bound_rows))
    return rows


@pytest.mark.reproducibility
@pytest.mark.slow
@pytest.mark.may_skip  # opt-in: skips in CI even under HQNN_FORGE_FAIL_ON_SKIP=1
@pytest.mark.skipif(
    os.environ.get("HQNN_FORGE_REPRODUCE") != "1",
    reason="opt-in: set HQNN_FORGE_REPRODUCE=1 (about 5 minutes; see TestTheSeededSweep)",
)
class TestTheSeededSweep:
    """
    The sweep behind the figures of the "Choosing ``n_steps``" note of
    ``evolve`` (#599, #627): five seeds of :func:`seeded_sweep`, 300 cases
    each, every case at ``dt · (W + Nγ/2) <= 1/2`` (the note's condition) and
    at ``<= 1``, against :func:`liouvillian_reference`.

    Opt-in, as the reproduction of the published SHNN is: the 3000 pairs of
    runs reach 60 000 steps and exponentiate the ``256 × 256`` generator of
    four atoms, 5.4 minutes on a 16-core laptop, so the class skips
    unless ``HQNN_FORGE_REPRODUCE=1`` and is marked ``reproducibility``,
    ``slow`` and ``may_skip``.  Run it with::

        HQNN_FORGE_REPRODUCE=1 uv run --frozen --all-extras \\
            pytest tests/test_rydberg_lindblad.py -k TestTheSeededSweep -s

    ``-s`` prints the figures of both bounds and per seed.  Each test checks
    one figure of the note to the precision the note quotes it, so a change
    to ``evolve``, to :func:`liouvillian_reference` or to the sampler that
    moves a figure fails here, and the note has to follow.  The one
    exception is the spread below the floor: rounding sets it, so another
    torch or BLAS can move it, and only its being wide is checked.  Measured on
    2026-11-19 (torch 2.15.0, CPU): at ``<= 1/2``, 1452 of the 1463 cases above
    the floor within 10 % (99.2 %), the largest-error ratio 0.906 to 1.642,
    per feature 0.837 to 5.025, 0.572 to 11.66 below the floor; at ``<= 1``,
    1329 of 1470 (90.4 %) and 0.715 to 3.481.
    """

    def test_every_seed_and_case_ran(self, seeded_rows: dict[float, list[SweepRow]]) -> None:
        for bound_rows in seeded_rows.values():
            assert [(row.seed, row.case) for row in bound_rows] == [
                (seed, index) for seed in SWEEP_SEEDS for index in range(SWEEP_CASES_PER_SEED)
            ]

    def test_at_one_half_99_percent_are_within_10_percent(
        self, seeded_rows: dict[float, list[SweepRow]]
    ) -> None:
        """
        The note: "within 10 % ... in 99 % of the cases whose error was above
        the rounding floor ... (1452 of 1463)".  The counts are checked too,
        since the note quotes them.
        """
        above = above_the_floor(seeded_rows[1 / 2])
        assert share_within_10_percent(above) >= 0.99
        assert (sum(abs(row.ratio - 1) <= 0.1 for row in above), len(above)) == (1452, 1463)

    def test_at_one_half_the_extremes_are_single_atoms_at_0_91_and_1_64(
        self, seeded_rows: dict[float, list[SweepRow]]
    ) -> None:
        """The note: "the largest error was 0.91 to 1.64 times it, both extremes single atoms"."""
        above = above_the_floor(seeded_rows[1 / 2])
        low, high = min(above, key=lambda r: r.ratio), max(above, key=lambda r: r.ratio)
        assert round(low.ratio, 2) == 0.91
        assert round(high.ratio, 2) == 1.64
        assert low.n_atoms == high.n_atoms == 1
        # the highest is the second point of TestTheRecordedPoints
        assert (high.seed, high.case) == (4, 31)

    def test_at_one_half_a_single_feature_is_0_84_to_5_0(
        self, seeded_rows: dict[float, list[SweepRow]]
    ) -> None:
        """The note: a single feature's error was 0.84 to 5.0 times a third of its difference."""
        ratios = feature_ratios(seeded_rows[1 / 2])
        assert round(min(ratios), 2) == 0.84
        assert round(max(ratios), 1) == 5.0

    def test_below_the_floor_the_estimate_says_nothing(
        self, seeded_rows: dict[float, list[SweepRow]]
    ) -> None:
        """
        The note: below about ``1e-10`` "the estimate says nothing".  The
        cases under the floor leave the range that the cases above it keep, on
        both sides and not in one outlier only, while the cases above it stay
        within the note's 0.91 to 1.64 (the test before), so the floor sits
        where the note puts it.  The note's 0.57 and 11.7 are not pinned:
        they are ratios of rounding errors near ``1e-13`` (measured: 14 of
        the 37 cases outside the range above the floor, 7 beyond twice its
        largest ratio), which another torch or BLAS can move.
        """
        below = [row.ratio for row in seeded_rows[1 / 2] if row.largest_error <= ROUNDING_FLOOR]
        above = [row.ratio for row in above_the_floor(seeded_rows[1 / 2])]
        assert min(below) < min(above)
        assert max(below) > 2 * max(above)
        outside = [ratio for ratio in below if not min(above) <= ratio <= max(above)]
        assert len(outside) >= len(below) / 5

    def test_at_one_it_is_clearly_worse(self, seeded_rows: dict[float, list[SweepRow]]) -> None:
        """
        The condition itself, not only the ratios under it: at
        ``dt · (W + Nγ/2) <= 1`` the share within 10 % falls to 90 % and the
        ratios spread to 0.71 and 3.5, the note's figures, clearly worse than
        at ``<= 1/2``.  Dropping the factor 2 from the note's condition is
        therefore caught over the whole sweep, not only at the one point of
        :class:`TestChoosingTheStepCount` that fails without it.
        """
        half, one = above_the_floor(seeded_rows[1 / 2]), above_the_floor(seeded_rows[1.0])
        assert round(share_within_10_percent(one), 2) == 0.90
        assert round(min(row.ratio for row in one), 2) == 0.71
        assert round(max(row.ratio for row in one), 1) == 3.5
        assert share_within_10_percent(one) < share_within_10_percent(half) - 0.05
        assert max(row.ratio for row in one) > 1.5 * max(row.ratio for row in half)


def features_of(h: torch.Tensor, t: float, gamma: float, n_steps: int) -> torch.Tensor:
    """``⟨n_i⟩`` and ``⟨n_i n_j⟩`` of ``evolve`` at ``n_steps``, one row per sample."""
    batch = h if h.ndim == 3 else h[None]
    return readout(checked_evolve(batch, t, gamma=gamma, n_steps=n_steps), pairs=True)


def exact_features(h: torch.Tensor, t: float, gamma: float) -> torch.Tensor:
    """The same features from :func:`liouvillian_reference`, sample by sample."""
    batch = h if h.ndim == 3 else h[None]
    return torch.stack([readout(liouvillian_reference(s, t, gamma), pairs=True) for s in batch])


def two_run_estimate(h: torch.Tensor, t: float, gamma: float, n_steps: int) -> float:
    """A third of the largest ``|F_(n/2) − F_n|`` over samples and features."""
    coarse = features_of(h, t, gamma, n_steps // 2)
    return (coarse - features_of(h, t, gamma, n_steps)).abs().max().item() / 3


#: One case of the sweep of #598: atoms in a unit chain, ``V/Ω`` between
#: neighbours, ``γ/Ω``, ``ΩT`` and the detunings ``Δ_i/Ω``, at the reference
#: ``Ω = 4π`` rad/µs.
SweepCase = tuple[int, float, float, float, list[float]]

#: 23 of the 216 cases of #598's sweep.  Every value of every axis appears
#: (1, 2 and 4 atoms; ``V/Ω`` 0, 1, 10, 100; ``γ/Ω`` 0.1, 1, 10, 100; ``ΩT``
#: π, 4π, 16π; detunings all 0 or spread over ``[0, Δ_max = √3]``), and so do
#: the cases that make the design: the false agreement (first row), the point
#: where the estimate is furthest from the error (one atom, ``γ = 10 Ω``,
#: ``ΩT = 16π``, 1.08), the issue's four-atom counter-example (``V = γ = 10 Ω``,
#: ``ΩT = 4π``), and points where the starting count alone leaves an error
#: below the rounding floor (``V/Ω = 100``).  Left out for run time: the 61
#: cases that take more than half a second at ``tol = 1e-6`` (all of
#: ``γ = 100 Ω`` beyond ``ΩT = π`` and the longest ``V/Ω = 10`` runs), up to
#: 13 s and 400 000 steps each; one of them is the slow test below.  The full
#: sweep, run by hand for #598, met ``1e-6`` in all 216 cases.
SWEEP: list[SweepCase] = [
    (1, 0.0, 0.1, 16 * math.pi, [0.0]),
    (1, 0.0, 0.1, 4 * math.pi, [1.23]),
    (1, 0.0, 1.0, math.pi, [0.0]),
    (1, 0.0, 10.0, math.pi, [0.77]),
    (1, 0.0, 10.0, 16 * math.pi, [0.0]),
    (1, 0.0, 100.0, math.pi, [0.0]),
    (2, 0.0, 1.0, 4 * math.pi, [0.41, 1.57]),
    (2, 1.0, 0.1, 16 * math.pi, [1.05, 0.2]),
    (2, 1.0, 1.0, 16 * math.pi, [0.0, 0.0]),
    (2, 10.0, 0.1, math.pi, [0.41, 1.57]),
    (2, 10.0, 10.0, 4 * math.pi, [1.05, 0.2]),
    (2, 100.0, 1.0, math.pi, [0.0, 0.0]),
    (2, 100.0, 10.0, math.pi, [0.41, 1.57]),
    (2, 100.0, 100.0, math.pi, [0.0, 0.0]),
    (4, 0.0, 0.1, 16 * math.pi, [0.3, 1.5, 0.9, 1.7]),
    (4, 0.0, 10.0, math.pi, [0.0, 0.0, 0.0, 0.0]),
    (4, 1.0, 1.0, 4 * math.pi, [0.3, 1.5, 0.9, 1.7]),
    (4, 1.0, 10.0, 4 * math.pi, [0.0, 0.0, 0.0, 0.0]),
    (4, 10.0, 10.0, 4 * math.pi, [0.0, 0.0, 0.0, 0.0]),
    (4, 10.0, 1.0, math.pi, [0.3, 1.5, 0.9, 1.7]),
    (4, 100.0, 0.1, math.pi, [0.0, 0.0, 0.0, 0.0]),
    (4, 100.0, 10.0, 4 * math.pi, [0.3, 1.5, 0.9, 1.7]),
    (4, 100.0, 100.0, math.pi, [0.3, 1.5, 0.9, 1.7]),
]


class TestStepCount:
    """
    ``step_count`` (#598) against the exponential of the full Liouvillian and
    the closed forms of ``docs/rydberg-model.md``: the count it returns gives
    features within ``tol``, not only an integer.
    """

    OMEGA = 4.0 * math.pi  # the reference Ω of the model page

    def case(self, case: SweepCase) -> tuple[torch.Tensor, float, float]:
        """``(H, t, γ)`` of a sweep case; ``V = c6 / 1⁶`` between neighbours."""
        n_atoms, v_over_omega, gamma_over_omega, omega_t, delta_over_omega = case
        h = rydberg_hamiltonian(
            AtomRegister.chain(n_atoms, 1.0),
            self.OMEGA,
            [d * self.OMEGA for d in delta_over_omega],
            c6=v_over_omega * self.OMEGA,
        )
        return h, omega_t / self.OMEGA, gamma_over_omega * self.OMEGA

    @pytest.mark.parametrize("case", SWEEP)
    def test_the_count_meets_tol_over_the_sweep(self, case: SweepCase) -> None:
        tol = 1e-6
        h, t, gamma = self.case(case)
        n = step_count(h, t, gamma=gamma, tol=tol)
        error = (features_of(h, t, gamma, n) - exact_features(h, t, gamma)).abs().max().item()
        assert error <= tol

    @pytest.mark.slow
    def test_the_count_meets_tol_at_gamma_100_omega_over_four_pi_pulses(self) -> None:
        """One of the cases left out of :data:`SWEEP` for run time: 82 000 steps."""
        tol = 1e-6
        h, t, gamma = self.case((1, 0.0, 100.0, 4 * math.pi, [0.0]))
        n = step_count(h, t, gamma=gamma, tol=tol)
        error = (features_of(h, t, gamma, n) - exact_features(h, t, gamma)).abs().max().item()
        assert error <= tol

    def test_the_false_agreement_does_not_stop_it(self) -> None:
        """
        One resonant atom, ``ΩT = 16π``, ``γ = 0.1 Ω``: doubling from one step
        would stop at once, since 1 and 2 steps agree to rounding, at
        ``⟨n⟩ = 0`` where the damped-Rabi closed form gives 0.358.  The count
        returned starts from ``2t (W + γ/2)``, with ``W = Ω`` for one resonant
        atom: 106 steps, so at least 212 come back.
        """
        tol = 1e-4
        h = single_atom(self.OMEGA, 0.0)
        gamma = 0.1 * self.OMEGA
        t = 16 * math.pi / self.OMEGA
        exact = damped_rabi(self.OMEGA, gamma, t)
        assert exact == pytest.approx(0.3578, abs=1e-4)
        assert two_run_estimate(h, t, gamma, 2) < 1e-12  # the false agreement
        assert features_of(h, t, gamma, 2).item() < 1e-12
        n = step_count(h, t, gamma=gamma, tol=tol)
        assert n >= 2 * math.ceil(2 * t * (self.OMEGA + gamma / 2)) == 212
        assert features_of(h, t, gamma, n).item() == pytest.approx(exact, abs=tol)

    @pytest.mark.slow
    def test_the_counter_example_of_the_model_page(self) -> None:
        """
        ``γ = 100 Ω``, ``Ωt = 10``: ``⟨n⟩ = 0.0905`` by the overdamped closed
        form, 0.128 with 200 steps (#507).  At ``tol = 1e-6`` the count meets it.
        """
        tol = 1e-6
        h = single_atom(self.OMEGA, 0.0)
        gamma = 100 * self.OMEGA
        t = 10 / self.OMEGA
        exact = damped_rabi(self.OMEGA, gamma, t)
        assert exact == pytest.approx(0.0905, abs=1e-4)
        assert features_of(h, t, gamma, 200).item() == pytest.approx(0.128, abs=1e-3)
        n = step_count(h, t, gamma=gamma, tol=tol)
        assert features_of(h, t, gamma, n).item() == pytest.approx(exact, abs=tol)

    @pytest.mark.parametrize(
        ("delta_over_omega", "gamma_over_omega", "omega_t"),
        [(0.0, 1.0, math.pi), (0.77, 10.0, math.pi), (1.23, 0.1, 4 * math.pi)],
    )
    def test_it_is_the_smallest_count_tried_from_the_resolution_condition(
        self, delta_over_omega: float, gamma_over_omega: float, omega_t: float
    ) -> None:
        """
        One atom, ``H = [[0, Ω/2], [Ω/2, −Δ]]``: its energies are
        ``(−Δ ± √(Ω² + Δ²))/2``, so ``W = √(Ω² + Δ²)`` and the coarsest run has
        ``n₀ = ceil(2t (W + γ/2))`` steps.  The counts tried are ``2n₀, 4n₀, …``
        (the run with ``n₀`` steps is only ever the coarser one); with a
        ``tol`` every estimate meets, the first comes back.  With a tight
        ``tol``, the returned count's estimate meets it and that of the count
        before it, if one was tried, does not.
        """
        omega = self.OMEGA
        delta = delta_over_omega * omega
        gamma = gamma_over_omega * omega
        t = omega_t / omega
        h = single_atom(omega, delta)
        start = math.ceil(2 * t * (math.sqrt(omega**2 + delta**2) + gamma / 2))
        assert step_count(h, t, gamma=gamma, tol=1.0) == 2 * start
        tol = 1e-7
        n = step_count(h, t, gamma=gamma, tol=tol)
        doublings = math.log2(n / start)
        assert doublings == int(doublings) >= 1
        assert two_run_estimate(h, t, gamma, n) <= tol
        if n > 2 * start:
            assert two_run_estimate(h, t, gamma, n // 2) > tol

    def test_one_count_for_a_batch_meets_tol_for_every_sample(self) -> None:
        """Six samples of the four-atom counter-example of #598 with their own detunings."""
        tol = 1e-5
        generator = torch.Generator().manual_seed(598)
        delta = math.sqrt(3) * self.OMEGA * torch.rand(6, 4, generator=generator, dtype=F64)
        h = rydberg_hamiltonian(AtomRegister.chain(4, 1.0), self.OMEGA, delta, c6=10 * self.OMEGA)
        t = 4 * math.pi / self.OMEGA
        gamma = 10 * self.OMEGA
        n = step_count(h, t, gamma=gamma, tol=tol)
        errors = (features_of(h, t, gamma, n) - exact_features(h, t, gamma)).abs().amax(dim=-1)
        assert errors.shape == (6,)
        assert bool((errors <= tol).all())
        # the order of the samples does not matter: the count is a maximum over them
        assert step_count(h.flip(0), t, gamma=gamma, tol=tol) == n

    def test_a_count_from_all_inputs_gives_the_feature_map_features_within_tol(self) -> None:
        """
        The use the docstring prescribes: one call on the Hamiltonians of all
        inputs, the result passed to ``RydbergFeatureMap(n_steps=...)``, where
        ``get_config()`` records it.  The map's features are then within
        ``tol`` of the exponential of the Liouvillian, sample by sample.
        """
        tol = 1e-5
        omega = self.OMEGA
        register = AtomRegister.chain(3, AtomRegister.blockade_radius(DEFAULT_C6, omega))
        encoding = PulseEncoding(3, omega=omega)
        gamma = 2.0 * omega
        X = torch.tensor([[-1.0, 0.0, 2.0], [0.5, 0.5, 0.5], [3.0, -2.0, 0.1]], dtype=F64)
        h = rydberg_hamiltonian(register, omega, encoding.detunings(X), c6=DEFAULT_C6)
        n = step_count(h, encoding.t, gamma=gamma, tol=tol)
        feature_map = RydbergFeatureMap(
            register, encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=n, correlations=True
        )
        assert feature_map.get_config()["n_steps"] == n
        features = feature_map.transform(X)
        exact = exact_features(h, encoding.t, gamma)
        assert (features - exact).abs().max().item() <= tol

    def test_without_dephasing_one_step_is_exact(self) -> None:
        """
        ``γ = 0``: ``evolve`` is exact and does not use ``n_steps``, so the
        smallest count, 1, meets any ``tol``; nothing is evolved for it.
        """
        h, t, _ = self.case((4, 10.0, 1.0, 4 * math.pi, [0.3, 1.5, 0.9, 1.7]))
        assert step_count(h, t, gamma=0.0, tol=1e-9) == 1
        exact = exact_features(h, t, 0.0)
        assert torch.allclose(features_of(h, t, 0.0, 1), exact, rtol=0, atol=1e-12)

    def test_it_raises_where_rounding_stops_the_estimate_falling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        A solver whose rounding grows with the step count, ``−2e-12 · n`` in
        ``⟨n⟩``, as the trace drift of ``evolve`` does, only faster.  One
        resonant atom, ``γ = Ω``, ``ΩT = π``: the splitting's own error is
        positive (``+4.6e-4`` at 10 steps), so the drift adds to the
        difference of two runs, ``2e-12 · n`` for ``n`` and ``2n`` steps.  The
        estimate falls by about 4 per doubling up to 2560 steps (``8.0e-9``),
        by 2.3 to 5120 (``3.5e-9``), and grows after that (``3.9e-9``), so it
        never comes down to ``tol = 1e-9`` and no count is returned.  It has
        to raise at 10 240 steps; a solver asked for more fails the test,
        which would otherwise run forever without the check.
        """
        real_evolve = lindblad.evolve

        def drifting(h: torch.Tensor, t: float, *, gamma: float, n_steps: int) -> torch.Tensor:
            if n_steps > 10_240:
                pytest.fail(f"step_count went on to {n_steps} steps after the estimate rose")
            rho = real_evolve(h, t, gamma=gamma, n_steps=n_steps).clone()
            rho[..., 1, 1] -= 2e-12 * n_steps
            rho[..., 0, 0] += 2e-12 * n_steps
            return rho

        monkeypatch.setattr(lindblad, "evolve", drifting)
        h = single_atom(self.OMEGA, 0.0)
        with pytest.raises(RuntimeError, match="stopped falling"):
            step_count(h, math.pi / self.OMEGA, gamma=self.OMEGA, tol=1e-9)


#: ``step_count`` of the :data:`SWEEP` case at that index, at ``tol = 1e-4``
#: and ``1e-6``, as ``main`` returned them at 3f8ca86, before a target for ρ
#: (#759) was considered.  Every one is ``2^k n₀`` with ``k >= 1``.
FEATURE_COUNTS: dict[int, tuple[int, int]] = {
    0: (212, 424),
    1: (84, 672),
    2: (40, 320),
    3: (320, 2560),
    4: (1208, 1208),
    5: (1284, 10272),
    6: (200, 800),
    7: (474, 948),
    8: (666, 666),
    9: (126, 126),
    10: (1012, 8096),
    11: (1280, 1280),
    12: (1380, 2760),
    13: (2524, 10096),
    14: (1280, 2560),
    15: (302, 2416),
    16: (354, 708),
    17: (1274, 10192),
    18: (2602, 10408),
    19: (396, 396),
    20: (3830, 3830),
    21: (16162, 16162),
    22: (6304, 12608),
}

#: The same at ``tol = 1e-9``, for the cases that take less than half a
#: second there (the others reach 403 456 steps).
FEATURE_COUNTS_AT_THE_SMALLEST_TOL: dict[int, int] = {
    0: 13568,
    2: 10240,
    8: 666,
    9: 4032,
    11: 20480,
    19: 12672,
    20: 7660,
}


class TestStepCountKeepsItsResults:
    """
    The counts ``step_count`` returns for the features, pinned to the integer,
    so that a target for the state (#759) cannot change a call made today.
    """

    @pytest.mark.parametrize("index", sorted(FEATURE_COUNTS))
    def test_the_feature_counts_of_the_sweep_are_unchanged(self, index: int) -> None:
        h, t, gamma = TestStepCount().case(SWEEP[index])
        expected = FEATURE_COUNTS[index]
        assert step_count(h, t, gamma=gamma, tol=1e-4) == expected[0]
        assert step_count(h, t, gamma=gamma, tol=1e-6) == expected[1]
        # the default target is the features
        assert step_count(h, t, gamma=gamma, tol=1e-6, target="features") == expected[1]

    @pytest.mark.parametrize("index", sorted(FEATURE_COUNTS_AT_THE_SMALLEST_TOL))
    def test_the_feature_counts_at_the_smallest_tol_are_unchanged(self, index: int) -> None:
        h, t, gamma = TestStepCount().case(SWEEP[index])
        expected = FEATURE_COUNTS_AT_THE_SMALLEST_TOL[index]
        assert step_count(h, t, gamma=gamma, tol=1e-9) == expected


def states_of(h: torch.Tensor, t: float, gamma: float, n_steps: int) -> torch.Tensor:
    """ρ from ``evolve`` at ``n_steps``, one matrix per sample."""
    batch = h if h.ndim == 3 else h[None]
    return checked_evolve(batch, t, gamma=gamma, n_steps=n_steps)


def exact_states(h: torch.Tensor, t: float, gamma: float) -> torch.Tensor:
    """ρ from :func:`liouvillian_reference`, sample by sample."""
    batch = h if h.ndim == 3 else h[None]
    return torch.stack([liouvillian_reference(s, t, gamma) for s in batch])


def trace_distance(rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    ``½ ‖ρ − σ‖₁`` per sample, from the singular values (``ord="nuc"``), not
    from the eigenvalues ``step_count`` uses.
    """
    return 0.5 * torch.linalg.matrix_norm(rho - sigma, ord="nuc")


def two_run_state_estimate(h: torch.Tensor, t: float, gamma: float, n_steps: int) -> float:
    """A third of the largest ``D(ρ_(n/2), ρ_n)`` over the samples."""
    coarse = states_of(h, t, gamma, n_steps // 2)
    return trace_distance(coarse, states_of(h, t, gamma, n_steps)).max().item() / 3


def whole_sweep() -> list[SweepCase]:
    """
    The 216 cases of #598, in the units of :data:`SWEEP`: 1, 2 and 4 atoms;
    ``V/Ω`` 0, 1, 10, 100 (one atom has no pair, so 0 only); ``γ/Ω`` 0.1, 1,
    10, 100; ``ΩT`` π, 4π, 16π; detunings all 0, or uniform in ``[0, √3]``
    from one generator seeded 759, drawn in this order.
    """
    generator = torch.Generator().manual_seed(759)
    cases: list[SweepCase] = []
    for n_atoms in (1, 2, 4):
        for v in (0.0,) if n_atoms == 1 else (0.0, 1.0, 10.0, 100.0):
            for g in (0.1, 1.0, 10.0, 100.0):
                for omega_t in (math.pi, 4 * math.pi, 16 * math.pi):
                    cases.append((n_atoms, v, g, omega_t, [0.0] * n_atoms))
                    drawn = math.sqrt(3) * torch.rand(n_atoms, generator=generator, dtype=F64)
                    cases.append((n_atoms, v, g, omega_t, drawn.tolist()))
    return cases


class TestStepCountForTheState:
    """
    ``step_count(..., target="state")`` (#759) against the exponential of the
    full Liouvillian: the count it returns gives states within ``tol`` in the
    trace distance, and the inequalities its docstring derives hold.
    """

    OMEGA = TestStepCount.OMEGA

    @pytest.mark.parametrize("index", range(len(SWEEP)))
    def test_the_count_meets_tol_over_the_sweep(self, index: int) -> None:
        """
        Over :data:`SWEEP`, at ``tol = 1e-6``; the count is never below the
        features' at the same ``tol`` (:data:`FEATURE_COUNTS`), since ``D``
        bounds every feature's error.
        """
        tol = 1e-6
        h, t, gamma = TestStepCount().case(SWEEP[index])
        n = step_count(h, t, gamma=gamma, tol=tol, target="state")
        error = trace_distance(states_of(h, t, gamma, n), exact_states(h, t, gamma))
        assert error.max().item() <= tol
        assert n >= FEATURE_COUNTS[index][1]

    @pytest.mark.reproducibility
    @pytest.mark.slow
    @pytest.mark.may_skip  # opt-in: skips in CI even under HQNN_FORGE_FAIL_ON_SKIP=1
    def test_the_count_meets_tol_over_the_whole_sweep_of_598(self) -> None:
        """
        All 216 cases of :func:`whole_sweep` at ``tol = 1e-6``: 17 minutes
        on a laptop, so opt-in (``HQNN_FORGE_REPRODUCE=1``).  At the count
        returned the error is at most ``tol`` and, where the estimate is above
        the rounding floor, 0.9 to 1.2 times it (measured: 0.986 to 1.084).
        """
        if os.environ.get("HQNN_FORGE_REPRODUCE") != "1":
            pytest.skip("opt-in: set HQNN_FORGE_REPRODUCE=1 (the 216 cases of #598's sweep)")
        tol = 1e-6
        failures = []
        for case in whole_sweep():
            h, t, gamma = TestStepCount().case(case)
            n = step_count(h, t, gamma=gamma, tol=tol, target="state")
            error = trace_distance(states_of(h, t, gamma, n), exact_states(h, t, gamma))
            estimate = two_run_state_estimate(h, t, gamma, n)
            ratio = error.max().item() / estimate if estimate > 1e-10 else 1.0
            if error.max().item() > tol or not 0.9 <= ratio <= 1.2:
                failures.append((case, n, error.max().item(), estimate))
        assert failures == []

    @pytest.mark.parametrize(
        ("delta_over_omega", "gamma_over_omega", "omega_t"),
        [(0.0, 1.0, math.pi), (0.77, 10.0, math.pi), (1.23, 0.1, 4 * math.pi)],
    )
    def test_it_is_the_smallest_count_tried_from_the_resolution_condition(
        self, delta_over_omega: float, gamma_over_omega: float, omega_t: float
    ) -> None:
        """
        As for the features: one atom, ``W = √(Ω² + Δ²)``, the counts tried
        are ``2n₀, 4n₀, …``, and the one returned is the first whose estimate,
        recomputed here from the singular values, meets ``tol``.
        """
        omega = self.OMEGA
        delta = delta_over_omega * omega
        gamma = gamma_over_omega * omega
        t = omega_t / omega
        h = single_atom(omega, delta)
        start = math.ceil(2 * t * (math.sqrt(omega**2 + delta**2) + gamma / 2))
        assert step_count(h, t, gamma=gamma, tol=1.0, target="state") == 2 * start
        tol = 1e-7
        n = step_count(h, t, gamma=gamma, tol=tol, target="state")
        doublings = math.log2(n / start)
        assert doublings == int(doublings) >= 1
        assert two_run_state_estimate(h, t, gamma, n) <= tol
        if n > 2 * start:
            assert two_run_state_estimate(h, t, gamma, n // 2) > tol

    def test_one_count_for_a_batch_meets_tol_for_every_sample(self) -> None:
        """
        Two atoms at ``V = γ = Ω``, ``ΩT = 4π``: five resonant samples and one
        detuned (``Δ = 8 Ω, 9 Ω``) whose error is 17 times theirs.  The count
        is set by the largest error, not a typical one, so every sample meets
        ``tol``, and the order of the samples does not matter.
        """
        tol = 1e-6
        delta = torch.tensor([[0.0, 0.0]] * 5 + [[8.0, 9.0]], dtype=F64) * self.OMEGA
        h = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), self.OMEGA, delta, c6=self.OMEGA)
        t = 4 * math.pi / self.OMEGA
        gamma = self.OMEGA
        n = step_count(h, t, gamma=gamma, tol=tol, target="state")
        errors = trace_distance(states_of(h, t, gamma, n), exact_states(h, t, gamma))
        assert errors.shape == (6,)
        assert bool((errors <= tol).all())
        assert errors[-1].item() > 10 * errors[0].item()
        assert step_count(h.flip(0), t, gamma=gamma, tol=tol, target="state") == n

    def test_the_trace_distance_bounds_the_features_the_entries_and_the_kernel(self) -> None:
        """
        The inequalities of *The state*: for ``Δ = ρ_n − ρ`` of each of four
        samples (four atoms, ``V = γ = 10 Ω``, ``ΩT = 4π``, the
        counter-example of #598), every feature error and every entry is at
        most ``D``, the Hilbert–Schmidt norm at most ``√2 D``, and the state
        kernel ``Tr[ρ ρ′]`` of every pair is off by at most ``D + D′``.  They
        need only that every ``ρ_n`` is a state, which it is at any count, so
        they are checked at 16 steps, far below the resolution condition
        (``n₀ = 1269``), where the errors are large.
        """
        generator = torch.Generator().manual_seed(759)
        delta = math.sqrt(3) * self.OMEGA * torch.rand(4, 4, generator=generator, dtype=F64)
        h = rydberg_hamiltonian(AtomRegister.chain(4, 1.0), self.OMEGA, delta, c6=10 * self.OMEGA)
        t = 4 * math.pi / self.OMEGA
        gamma = 10 * self.OMEGA
        rho = states_of(h, t, gamma, 16)
        exact = exact_states(h, t, gamma)
        d = trace_distance(rho, exact)
        assert bool((d > 1e-2).all())  # far above rounding
        feature_error = (readout(rho, pairs=True) - readout(exact, pairs=True)).abs().amax(-1)
        assert bool((feature_error <= d).all())
        assert bool(((rho - exact).abs().amax(dim=(-2, -1)) <= d).all())
        assert bool((torch.linalg.matrix_norm(rho - exact) <= math.sqrt(2) * d).all())
        kernel_error = (
            kernel_from_density_matrices(rho) - kernel_from_density_matrices(exact)
        ).abs()
        assert bool((kernel_error <= d[:, None] + d[None, :]).all())

    def test_the_hilbert_schmidt_norm_does_not_bound_the_features(self) -> None:
        """
        Why the target is not ``‖Δ‖₂``: four uncoupled atoms at ``γ = Ω``,
        ``ΩT = 16π`` with drawn detunings (case 131 of :func:`whole_sweep`),
        at ``2n₀ = 1484`` steps, the largest feature error (``4.0e-8``) is
        above the Hilbert–Schmidt norm of ``Δ = ρ_n − ρ`` (``2.5e-8``), so a
        count for ``‖Δ‖₂ <= tol`` can leave the features above ``tol``.  The
        trace distance is above both.
        """
        case = whole_sweep()[131]
        assert case[:4] == (4, 0.0, 1.0, 16 * math.pi)
        h, t, gamma = TestStepCount().case(case)
        n = 2 * math.ceil(2 * t * (lindblad._spread(h) + 4 * gamma / 2))
        assert n == 1484
        rho = states_of(h, t, gamma, n)
        exact = exact_states(h, t, gamma)
        feature_error = (readout(rho, pairs=True) - readout(exact, pairs=True)).abs().max()
        hilbert_schmidt = torch.linalg.matrix_norm(rho - exact).max()
        assert feature_error.item() > hilbert_schmidt.item() > 1e-9
        assert trace_distance(rho, exact).max().item() >= feature_error.item()

    def test_the_trace_distance_of_two_pure_states(self) -> None:
        """
        ``D(ψψ†, φφ†) = √(1 − |⟨ψ|φ⟩|²)`` for pure states, typed in; the
        largest over a batch comes back.
        """
        psi = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=C128)
        angles = torch.tensor([0.3, 1.1], dtype=F64)
        phi = torch.stack([torch.cos(angles), 1j * torch.sin(angles)], dim=-1).to(C128)
        rho = psi[:, :, None] * psi[:, None, :].conj()
        sigma = phi[:, :, None] * phi[:, None, :].conj()
        # |⟨ψ|φ⟩| = cos(angle), so D = sin(angle); the larger is sin(1.1)
        assert lindblad._largest_trace_distance(rho, sigma) == pytest.approx(
            math.sin(1.1), abs=1e-14
        )
        assert lindblad._largest_trace_distance(rho[:1], sigma[:1]) == pytest.approx(
            math.sin(0.3), abs=1e-14
        )

    def test_the_trace_distance_of_two_mixed_states(self) -> None:
        """
        Four-atom mixed states, typed in: ``σ = 1/16`` and ``ρ = σ + Δ`` with
        ``Δ = U diag(ε/8 ×8, −ε/8 ×8) U†`` for a seeded random unitary ``U``,
        so ``D = ½ · 16 · ε/8 = ε``, while ``‖Δ‖₂ = 4 · ε/8 = ε/2``, ``‖Δ‖₁``
        is ``2ε`` and no entry is above ``ε/8``: Hilbert–Schmidt, the norm
        without the ``½`` and the largest entry each miss ``D`` by a factor of
        at least 2 here, on full, non-diagonal matrices.  Two samples, the
        larger second, so the maximum over the batch is ``ε = 0.1``, not the
        mean or the first sample.
        """
        generator = torch.Generator().manual_seed(759)
        gaussian = torch.randn(2, 16, 16, generator=generator, dtype=F64) + 1j * torch.randn(
            2, 16, 16, generator=generator, dtype=F64
        )
        unitary, _ = torch.linalg.qr(gaussian.to(C128))
        epsilon = torch.tensor([0.025, 0.1], dtype=F64)
        signs = torch.tensor([1.0] * 8 + [-1.0] * 8, dtype=F64)
        spectrum = (epsilon[:, None] / 8 * signs).to(C128)
        delta = unitary @ torch.diag_embed(spectrum) @ unitary.mH
        sigma = torch.eye(16, dtype=C128).expand(2, 16, 16) / 16
        rho = sigma + delta
        # both are states: eigenvalues 1/16 ± ε/8 with ε ≤ 0.1, trace 1
        assert torch.linalg.eigvalsh(rho).min().item() > 0.04
        assert torch.allclose(
            rho.diagonal(dim1=-2, dim2=-1).sum(-1).real, torch.ones(2, dtype=F64)
        )
        assert lindblad._largest_trace_distance(rho, sigma) == pytest.approx(0.1, abs=1e-14)
        assert lindblad._largest_trace_distance(sigma, rho) == pytest.approx(0.1, abs=1e-14)
        assert lindblad._largest_trace_distance(rho[:1], sigma[:1]) == pytest.approx(
            0.025, abs=1e-14
        )
        # what the other norms give for the larger sample, all at least 2 away from D
        assert torch.linalg.matrix_norm(delta[1]).item() == pytest.approx(0.05, abs=1e-14)
        assert torch.linalg.matrix_norm(delta[1], ord="nuc").item() == pytest.approx(
            0.2, abs=1e-14
        )
        assert delta[1].abs().max().item() <= 0.1 / 8 + 1e-15

    def test_without_dephasing_one_step_is_exact(self) -> None:
        """``γ = 0``: 1 comes back for the state too, and ρ is exact at it."""
        h, t, _ = TestStepCount().case((4, 10.0, 1.0, 4 * math.pi, [0.3, 1.5, 0.9, 1.7]))
        assert step_count(h, t, gamma=0.0, tol=1e-9, target="state") == 1
        error = trace_distance(states_of(h, t, 0.0, 1), exact_states(h, t, 0.0))
        assert error.max().item() < 1e-12


class TestStepCountValidation:
    H = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 2.0, [0.1, 0.2], c6=1.0)

    @pytest.mark.parametrize("target", ["State", "trace", "", None, 1])
    def test_rejects_an_unknown_target(self, target: object) -> None:
        with pytest.raises(ValueError, match="target must be one of 'features', 'state'"):
            step_count(self.H, 1.0, gamma=0.5, tol=1e-6, target=target)  # type: ignore[arg-type]

    def test_tol_is_required_and_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="tol"):
            step_count(self.H, 1.0, gamma=0.5)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="positional"):
            step_count(self.H, 1.0, 0.5, 1e-6)  # type: ignore[misc]

    @pytest.mark.parametrize("tol", [0.0, -1e-6, 1e-10, math.nan, math.inf, "1e-6", True, None])
    def test_rejects_a_tol_that_is_not_a_number_of_at_least_1e_9(self, tol: object) -> None:
        """Below about ``1e-10`` rounding decides the estimate; ``1e-9`` keeps a factor 10."""
        with pytest.raises(ValueError, match=r"tol must be a finite number >= 1e-09"):
            step_count(self.H, 1.0, gamma=0.5, tol=tol)  # type: ignore[arg-type]

    def test_the_smallest_tol_is_accepted(self) -> None:
        assert step_count(self.H, 0.1, gamma=0.5, tol=1e-9) >= 2

    @pytest.mark.parametrize("t", [-0.1, math.nan, "1.0", True])
    def test_rejects_a_bad_time(self, t: object) -> None:
        with pytest.raises(ValueError, match="t must be a finite number >= 0"):
            step_count(self.H, t, gamma=0.5, tol=1e-6)  # type: ignore[arg-type]

    @pytest.mark.parametrize("gamma", [-0.1, math.nan, None])
    def test_rejects_a_bad_rate(self, gamma: object) -> None:
        with pytest.raises(ValueError, match="gamma must be a finite number >= 0"):
            step_count(self.H, 1.0, gamma=gamma, tol=1e-6)  # type: ignore[arg-type]

    def test_rejects_what_evolve_rejects(self) -> None:
        with pytest.raises(TypeError, match="hamiltonian must be a torch.Tensor"):
            step_count([[0.0, 1.0], [1.0, 0.0]], 1.0, gamma=0.5, tol=1e-6)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"hamiltonian must have shape \(2\^n, 2\^n\)"):
            step_count(torch.zeros(3, 3, dtype=C128), 1.0, gamma=0.5, tol=1e-6)
        bad = self.H.clone()
        bad[0, 1] = bad[0, 1] + 0.5
        with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
            step_count(bad, 1.0, gamma=0.5, tol=1e-6)

    def test_rejects_an_empty_batch(self) -> None:
        """No sample, no count: the result is meant to be fixed by all inputs."""
        with pytest.raises(ValueError, match="at least one sample"):
            step_count(torch.zeros(0, 4, 4, dtype=C128), 1.0, gamma=0.5, tol=1e-6)


def trapezoid_segments(
    omega: float, t: float, t_ramp: float, n_segments: int | None
) -> list[tuple[float, float]]:
    """
    ``(Ω_k, τ_k)`` of the ramped drive, typed in from #732, in time order.

    ``n`` segments of ``t_ramp/n`` per edge at the midpoint values
    ``Ω (k + ½)/n`` rising and the same values in reverse falling, the plateau
    ``(Ω, T − t_ramp)`` between them where it is not empty; ``[(Ω, T)]``
    without a ramp.
    """
    if n_segments is None:
        return [(omega, t)]
    tau = t_ramp / n_segments
    rising = [(omega * (k + 0.5) / n_segments, tau) for k in range(n_segments)]
    plateau = [(omega, t - t_ramp)] if t > t_ramp else []
    return rising + plateau + rising[::-1]


def halvings(tau: float, t: float) -> int:
    """
    ``p``, the largest integer ``>= 0`` with ``2^p τ <= T`` (#782), by doubling ``τ``.

    Multiplying a float by a power of two is exact in binary, so each
    comparison is of the exact ``2^(p+1) τ``; not the library's ``frexp`` form.
    """
    p = 0
    while tau > 0 and 2 ** (p + 1) * tau <= t:
        p += 1
    return p


def resolved_start(counts: list[tuple[float, int]], t: float) -> int:
    """
    ``n₀`` of #782 from each segment's ``(τ_k, c_k)``, ``c_k`` its resolution count:
    the smallest multiple of ``2^P`` that is at least every ``2^p_k max(c_k, 1)``.
    """
    unit = 2 ** max(halvings(tau, t) for tau, _ in counts)
    start = max(2 ** halvings(tau, t) * max(c, 1) for tau, c in counts)
    return math.ceil(start / unit) * unit


def displaced_registers(
    register: AtomRegister, sigma: float, samples: int | None, seed: int | None
) -> list[AtomRegister]:
    """
    The registers of position jitter, drawn by hand as the feature map documents.

    One ``torch.randn((K, N, 2), float64)`` from a CPU generator seeded with
    ``seed``: entry ``[k, i, c]`` displaces coordinate ``c`` of atom ``i`` in
    realisation ``k`` by ``σ`` times it.  ``[register]`` without jitter.
    """
    if samples is None or seed is None:
        return [register]
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn((samples, register.n_atoms, 2), generator=generator, dtype=F64)
    return [AtomRegister(register.positions + sigma * z[k]) for k in range(samples)]


def chained_features(
    registers: list[AtomRegister],
    segments: list[tuple[float, float]],
    delta: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """
    ``⟨n_i⟩``, ``⟨n_i n_j⟩`` of the exact chained evolution, averaged over ``registers``.

    For every sample (row of ``delta``, in rad/µs) and register: the
    exponential of the full Liouvillian of each segment ``(Ω_k, τ_k)`` in
    turn (:func:`liouvillian_reference`), the first from ``|g…g⟩`` and each
    other from the state the one before left; then the mean over the
    registers of the final states' features.  No splitting, no
    eigendecomposition and no mixture of states, so nothing of the feature
    map's own path.
    """
    rows = []
    for detunings in delta:
        per_register = []
        for register in registers:
            rho: torch.Tensor | None = None
            for omega, tau in segments:
                h = rydberg_hamiltonian(register, omega, detunings, c6=DEFAULT_C6)
                rho = liouvillian_reference(h, tau, gamma, rho)
            assert rho is not None
            per_register.append(readout(rho, pairs=True))
        rows.append(torch.stack(per_register).mean(dim=0))
    return torch.stack(rows)


#: A feature map case of #760: atoms in a chain with ``V/Ω`` between
#: neighbours, ``γ/Ω``, the ramp as a fraction of ``T`` with its segments per
#: edge (``0.0, None``: the square pulse of a ``PulseEncoding``), and the
#: jitter ``σ`` in µm with ``K`` (``0.0, None``: none), at the reference
#: ``Ω = 4π`` rad/µs and ``T = π/Ω``.
MapCase = tuple[int, float, float, float, int | None, float, int | None]


class TestFeatureMapStepCount:
    """
    ``RydbergFeatureMap.step_count`` (#760): one count for a map that runs
    more than one ``evolve`` per sample, the segments of a ramped drive and
    the displaced registers of position jitter.  The expected features are
    those of :func:`chained_features`: the exponential of the full
    Liouvillian per segment, chained, and averaged over the registers drawn by
    hand.  The segments are typed in, the detunings are ``√3 Ω σ(x)``.
    """

    OMEGA = 4.0 * math.pi  # the reference Ω of the model page
    T = math.pi / OMEGA
    SEED = 760
    X = torch.tensor([[-1.0, 0.4, 2.0], [0.3, -0.6, 0.0]], dtype=F64)

    def build(self, case: MapCase) -> tuple[RydbergFeatureMap, torch.Tensor]:
        """The map of ``case`` (with a placeholder ``n_steps = 1``) and its inputs."""
        n_atoms, v_over_omega, gamma_over_omega, ramp, segments, sigma, samples = case
        omega = self.OMEGA
        spacing = (DEFAULT_C6 / (v_over_omega * omega)) ** (1 / 6)
        encoding: PulseEncoding | GlobalDrivePulseEncoding = (
            PulseEncoding(n_atoms, omega=omega)
            if segments is None
            else GlobalDrivePulseEncoding(
                n_atoms, omega=omega, levels=None, t_ramp=ramp * self.T, n_ramp_segments=segments
            )
        )
        jitter: dict[str, float | int | None] = (
            {}
            if samples is None
            else {"position_jitter": sigma, "jitter_samples": samples, "jitter_seed": self.SEED}
        )
        feature_map = RydbergFeatureMap(
            AtomRegister.chain(n_atoms, spacing),
            encoding,
            c6=DEFAULT_C6,
            gamma=gamma_over_omega * omega,
            n_steps=1,
            correlations=True,
            **jitter,  # type: ignore[arg-type]
        )
        return feature_map, self.X[:, :n_atoms]

    def exact(
        self, case: MapCase, feature_map: RydbergFeatureMap, x: torch.Tensor
    ) -> torch.Tensor:
        _, _, _, ramp, segments, sigma, samples = case
        registers = displaced_registers(feature_map.register, sigma, samples, self.SEED)
        drive = trapezoid_segments(self.OMEGA, self.T, ramp * self.T, segments)
        delta = math.sqrt(3) * self.OMEGA * torch.sigmoid(x)
        return chained_features(registers, drive, delta, feature_map.gamma)

    def starting_count(
        self, case: MapCase, feature_map: RydbergFeatureMap, x: torch.Tensor
    ) -> int:
        """
        ``n₀`` of :func:`resolved_start`, from ``c_k = max ceil(2 τ_k (W + Nγ/2))``
        over the registers drawn by hand and the samples for each typed-in
        segment, ``W`` from ``eigvalsh``.
        """
        n_atoms, _, _, ramp, segments, sigma, samples = case
        registers = displaced_registers(feature_map.register, sigma, samples, self.SEED)
        delta = math.sqrt(3) * self.OMEGA * torch.sigmoid(x)
        counts = []
        for omega, tau in trapezoid_segments(self.OMEGA, self.T, ramp * self.T, segments):
            count = 1
            for register in registers:
                energies = torch.linalg.eigvalsh(
                    rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6)
                )
                spread = (energies.amax(dim=-1) - energies.amin(dim=-1)).max().item()
                rate = spread + n_atoms * feature_map.gamma / 2
                count = max(count, math.ceil(2 * tau * rate))
            counts.append((tau, count))
        return resolved_start(counts, self.T)

    @staticmethod
    def features_at(feature_map: RydbergFeatureMap, x: torch.Tensor, n_steps: int) -> torch.Tensor:
        rebuilt = RydbergFeatureMap(**{**feature_map.get_config(), "n_steps": n_steps})
        return rebuilt.transform(x)

    #: Ramped drives, a triangle, a jittered register under the square pulse,
    #: and both at once.
    CASES: list[MapCase] = [
        (2, 1.0, 1.0, 0.2, 3, 0.0, None),
        (3, 1.0, 0.1, 0.5, 2, 0.0, None),
        (2, 10.0, 10.0, 1.0, 2, 0.0, None),
        (3, 1.0, 1.0, 0.0, None, 0.5, 3),
        (2, 10.0, 4.0, 0.2, 2, 0.3, 2),
    ]

    @pytest.mark.parametrize("case", CASES)
    def test_the_count_meets_tol_against_the_chained_liouvillian(self, case: MapCase) -> None:
        tol = 1e-6
        feature_map, x = self.build(case)
        n = feature_map.step_count(x, tol=tol)
        doublings = math.log2(n / self.starting_count(case, feature_map, x))
        assert doublings == int(doublings) >= 1  # one doubling sequence for the whole pulse
        error = (self.features_at(feature_map, x, n) - self.exact(case, feature_map, x)).abs()
        assert error.max().item() <= tol

    @pytest.mark.parametrize("case", CASES)
    def test_a_third_of_the_difference_is_the_error_of_the_chain(self, case: MapCase) -> None:
        """
        The design of #760, measured: with ``n₀`` from the largest rate over
        every segment and register, the features of the whole map at ``2n₀``
        steps per segment are off the chained exponential by a third of their
        largest difference from ``n₀`` steps, within 10 %, as for one
        segment (``TestChoosingTheStepCount``).
        """
        feature_map, x = self.build(case)
        start = self.starting_count(case, feature_map, x)
        coarse = self.features_at(feature_map, x, start)
        fine = self.features_at(feature_map, x, 2 * start)
        error = (fine - self.exact(case, feature_map, x)).abs().max().item()
        estimate = (coarse - fine).abs().max().item() / 3
        assert error > 1e-9  # above the rounding floor, so the ratio is not noise
        assert error / estimate == pytest.approx(1.0, rel=0.1)

    @pytest.mark.reproducibility
    @pytest.mark.slow
    @pytest.mark.may_skip  # opt-in: skips in CI even under HQNN_FORGE_FAIL_ON_SKIP=1
    def test_the_count_meets_tol_over_the_sweep_of_768(self) -> None:
        """
        The figures that the docstring of ``RydbergFeatureMap.step_count``
        quotes for the features (#778): the cases of :func:`map_sweep` at
        ``tol = 1e-6``, against :func:`chained_features`, with the
        per-segment counts of #782.  A few minutes on a laptop, so opt-in
        (``HQNN_FORGE_REPRODUCE=1``); run it with::

            HQNN_FORGE_REPRODUCE=1 uv run --frozen --all-extras pytest -s \\
                tests/test_rydberg_lindblad.py -k "sweep_of_768 and not ForTheState"

        ``-s`` prints the figures (:func:`map_sweep_summary`).  As the
        state's test does, it checks the case counts and every count
        against ``tol``; as #627's sweep does, it checks each figure the
        docstring quotes to the precision it quotes it, so the ratios are
        held to the bands of the recorded run, not to 10 %:

        * 419 cases, 316 of them ramped and 146 jittered;
        * at ``2n₀`` the error is above ``1e-9`` in all 419, and 0.977 to
          1.019 times a third of the largest ``|F_n₀ − F_2n₀|``;
        * at the count returned the largest error is ``0.9987 tol``, and in
          all 419 the estimate is above the rounding floor ``1e-10`` and the
          error 0.9988 to 1.0025 times it.

        A count above ``tol``, one case more or fewer, or a band that moves
        in its last quoted digit fails: #768's 0.987 at ``2n₀`` (on inputs
        it did not record) as well as the 0.953 that these inputs gave with
        the start before #782 (#777).
        """
        if os.environ.get("HQNN_FORGE_REPRODUCE") != "1":
            pytest.skip("opt-in: set HQNN_FORGE_REPRODUCE=1 (the cases of #768's sweep)")
        tol = 1e-6
        rows = []
        for case, x in map_sweep():
            feature_map = sweep_map(case)
            registers, segments = sweep_parts(case, feature_map)
            delta = math.sqrt(3) * self.OMEGA * torch.sigmoid(x)
            exact = chained_features(registers, segments, delta, feature_map.gamma)
            start = sweep_starting_count(case, feature_map, x)
            coarse = self.features_at(feature_map, x, start)
            fine = self.features_at(feature_map, x, 2 * start)
            n = feature_map.step_count(x, tol=tol)
            at_n = self.features_at(feature_map, x, n)
            before = self.features_at(feature_map, x, n // 2)
            rows.append(
                MapSweepRow(
                    case=case,
                    start=start,
                    error_at_start=(fine - exact).abs().max().item(),
                    estimate_at_start=(coarse - fine).abs().max().item() / 3,
                    n_steps=n,
                    error=(at_n - exact).abs().max().item(),
                    estimate=(before - at_n).abs().max().item() / 3,
                )
            )
        print(map_sweep_summary(rows, tol))
        assert [row for row in rows if row.error > tol] == []
        figures = map_sweep_figures(rows, tol)
        # Exact after rounding: the closest figures to a rounding edge are the largest
        # error (0.9986536, 3.6e-12 above 0.99865) and the top ratio at the count
        # (1.0024567, 7e-6 above 1.00245); under the declared floors (Python 3.11,
        # torch 2.3, numpy 2.0) and the lock (3.14, torch 2.15) every per-case error
        # and estimate agreed to 1.1e-15, every count was the same (#802).
        assert figures == {
            "cases": 419,
            "ramped": 316,
            "jittered": 146,
            "error above 1e-9 at 2n0": 419,
            "ratio at 2n0": (0.977, 1.019),
            "largest error / tol": 0.9987,
            "estimate above 1e-10 at the count": 419,
            "ratio at the count": (0.9988, 1.0025),
        }

    # Which segment sets n₀: the edges (short, or long and just below T/2), the plateau.
    @pytest.mark.parametrize(
        ("ramp", "segments", "expected", "setting"),
        [
            (0.2, 2, 16, [8, 16, 10, 16, 8]),
            (0.0, None, 13, [13]),
            (0.45, 1, 10, [10, 7, 10]),
            (0.9, 1, 16, [10, 16, 10]),
            (0.3, 1, 10, [8, 9, 8]),
        ],
    )
    def test_the_start_is_the_largest_over_the_segments(
        self, ramp: float, segments: int | None, expected: int, setting: list[int]
    ) -> None:
        """
        One atom, ``Δ = √3 σ(0.4) Ω ≈ 1.04 Ω``, ``γ = Ω``: segment ``k`` has
        ``W_k = √(Ω_k² + Δ²)`` and ``c_k = ceil(2 τ_k (W_k + γ/2))``, and it
        takes ``n/2^p_k`` steps, so it needs ``n >= 2^p_k c_k``: ``setting``,
        typed in with ``p_k`` from :func:`halvings`.  ``n₀`` is the largest
        of these rounded up to a multiple of ``2^P``; with a ``tol`` that
        every estimate meets, ``2 n₀`` comes back.  At ``0.2 T`` with two
        segments the edge segments next to the plateau (``Ω_k = 3Ω/4``,
        ``τ = T/10``, ``p = 3``) need ``8 · 2`` against the plateau's 10; at ``0.45 T`` the edges
        (``p = 1``) need ``2 · 5`` against the plateau's 7; at ``0.9 T`` the
        plateau (``τ = T/10``) needs ``8 · 2``; at ``0.3 T`` the plateau sets
        9, which ``2^P = 2`` rounds up to 10.
        """
        omega, gamma, x = self.OMEGA, self.OMEGA, 0.4
        delta = math.sqrt(3) * omega / (1 + math.exp(-x))
        drive = trapezoid_segments(omega, self.T, ramp * self.T, segments)
        counts = [
            (tau, math.ceil(2 * tau * (math.sqrt(omega_k**2 + delta**2) + gamma / 2)))
            for omega_k, tau in drive
        ]
        assert [2 ** halvings(tau, self.T) * c for tau, c in counts] == setting
        assert resolved_start(counts, self.T) == expected
        feature_map, _ = self.build((1, 1.0, 1.0, ramp, segments, 0.0, None))
        assert feature_map.step_count([[x]], tol=1.0) == 2 * expected

    def test_the_start_is_the_largest_over_the_displaced_registers(self) -> None:
        """
        Two atoms 5 µm apart (``V ≈ 28 Ω``), ``σ = 0.3`` µm: the displaced
        registers have other couplings, hence other ``W``, and the start is
        the largest of their counts, not the undisplaced register's.
        """
        omega, gamma = self.OMEGA, self.OMEGA
        register = AtomRegister.chain(2, 5.0)
        feature_map = RydbergFeatureMap(
            register,
            PulseEncoding(2, omega=omega),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=1,
            position_jitter=0.3,
            jitter_samples=3,
            jitter_seed=self.SEED,
        )
        x = self.X[:1, :2]
        delta = math.sqrt(3) * omega * torch.sigmoid(x)

        def count(r: AtomRegister) -> int:
            energies = torch.linalg.eigvalsh(rydberg_hamiltonian(r, omega, delta, c6=DEFAULT_C6))
            return math.ceil(2 * self.T * ((energies.max() - energies.min()).item() + gamma))

        counts = [count(r) for r in displaced_registers(register, 0.3, 3, self.SEED)]
        assert max(counts) != count(register)
        assert feature_map.step_count(x, tol=1.0) == 2 * max(counts)

    #: ``(s_g, σ_c / Ω, σ_s / Ω, δ / Ω)`` of #896, #897 and #906 on top of #889's options, or
    #: all off.
    GLOBAL = [
        pytest.param((0.0, 0.0, 0.0, 0.0), id="889"),
        pytest.param((0.3, 4.0, 0.0, 0.0), id="896"),
        pytest.param((0.3, 4.0, 2.0, 0.0), id="897"),
        pytest.param((0.3, 4.0, 2.0, -3.0), id="906"),
    ]

    def offset_map(
        self, global_options: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    ) -> tuple[RydbergFeatureMap, torch.Tensor]:
        """
        Two atoms 5 µm apart under a ramped drive, with all three options of
        #889 (``σ = 0.3`` µm, ``σ_Δ = 2Ω``, ``s = 0.2``, ``K = 3``) and, with
        ``global_options`` other than 0, the two of #896 (``s_g``, ``σ_c / Ω``),
        the static detuning pattern of #897 (``σ_s / Ω``) and the fixed offset
        of #906 (``δ / Ω``).
        """
        omega = self.OMEGA
        fluctuation, common, spread, offset = global_options
        feature_map = RydbergFeatureMap(
            AtomRegister.chain(2, 5.0),
            GlobalDrivePulseEncoding(
                2, omega=omega, levels=None, t_ramp=0.2 * self.T, n_ramp_segments=2
            ),
            c6=DEFAULT_C6,
            gamma=omega,
            n_steps=1,
            correlations=True,
            position_jitter=0.3,
            detuning_jitter=2 * omega,
            rabi_spread=0.2,
            global_rabi_jitter=fluctuation,
            global_detuning_jitter=common * omega,
            detuning_spread=spread * omega,
            global_detuning_offset=offset * omega,
            jitter_samples=3,
            jitter_seed=self.SEED,
        )
        return feature_map, self.X[:, :2]

    def offset_realisations(
        self, feature_map: RydbergFeatureMap, x: torch.Tensor
    ) -> list[tuple[AtomRegister, torch.Tensor, torch.Tensor]]:
        """
        ``(register, Ω factors, detunings)`` of each realisation of :meth:`offset_map`.

        Drawn by hand in the documented order: ``u = randn((N,))``, with the
        option of #897 ``v = randn((N,))`` (#907), ``z = randn((K, N, 2))``,
        ``w = randn((K, N))``, then, with the options of #896,
        ``g = randn((K,))`` and ``c = randn((K,))``: the factors
        ``(1 + s_g g_k)(1 + s u)`` and the detunings
        ``Δ + σ_Δ w_k + σ_c c_k + σ_s v + δ`` (``δ`` drawn from nothing, #906).
        """
        fluctuation = feature_map.global_rabi_jitter
        common = feature_map.global_detuning_jitter
        spread = feature_map.detuning_spread
        offset = feature_map.global_detuning_offset
        generator = torch.Generator().manual_seed(self.SEED)
        u = torch.randn((2,), generator=generator, dtype=F64)
        v = torch.randn((2,), generator=generator, dtype=F64) if spread > 0 else None
        z = torch.randn((3, 2, 2), generator=generator, dtype=F64)
        w = torch.randn((3, 2), generator=generator, dtype=F64)
        g = torch.randn((3,), generator=generator, dtype=F64) if fluctuation > 0 else None
        c = torch.randn((3,), generator=generator, dtype=F64) if common > 0 else None
        delta = math.sqrt(3) * self.OMEGA * torch.sigmoid(x)
        positions = feature_map.register.positions
        return [
            (
                AtomRegister(positions + 0.3 * z[k]),
                (1.0 if g is None else 1 + fluctuation * float(g[k])) * (1 + 0.2 * u),
                delta
                + 2 * self.OMEGA * w[k]
                + (0.0 if c is None else common * float(c[k]))
                + (0.0 if v is None else spread * v)
                + offset,
            )
            for k in range(3)
        ]

    @pytest.mark.parametrize("global_options", GLOBAL)
    def test_the_start_is_the_largest_over_the_realisations_with_offsets(
        self, global_options: tuple[float, float, float, float]
    ) -> None:
        """
        With detuning offsets and the Rabi-frequency pattern, ``n₀`` is taken
        over every realisation's Hamiltonian, ``Ω_seg (1 + s u)`` and
        ``Δ + σ_Δ w_k`` on the ``k``-th displaced register (with #896's
        options ``Ω_seg (1 + s_g g_k)(1 + s u)`` and ``Δ + σ_Δ w_k + σ_c c_k``,
        with #897's ``+ σ_s v`` and with #906's ``+ δ``):
        at ``tol = 1`` the first count tried, ``2 n₀``, comes back, with ``n₀``
        from ``eigvalsh`` by hand (:func:`resolved_start`).  The offsets and
        the factors matter: the nominal detunings and Ω alone give another
        ``n₀``.
        """
        feature_map, x = self.offset_map(global_options)
        realisations = self.offset_realisations(feature_map, x)
        drive = trapezoid_segments(self.OMEGA, self.T, 0.2 * self.T, 2)

        def start(cases: list[tuple[AtomRegister, Any, torch.Tensor]]) -> int:
            counts = []
            for omega, tau in drive:
                count = 1
                for register, factors, delta in cases:
                    energies = torch.linalg.eigvalsh(
                        rydberg_hamiltonian(register, omega * factors, delta, c6=DEFAULT_C6)
                    )
                    spread = (energies.amax(dim=-1) - energies.amin(dim=-1)).max().item()
                    count = max(count, math.ceil(2 * tau * (spread + 2 * feature_map.gamma / 2)))
                counts.append((tau, count))
            return resolved_start(counts, self.T)

        expected = start(realisations)
        nominal = math.sqrt(3) * self.OMEGA * torch.sigmoid(x)
        assert start([(r, 1.0, nominal) for r, _, _ in realisations]) != expected
        if global_options != (0.0, 0.0, 0.0, 0.0):  # and so do the later options, each
            fluctuation, common, spread, offset = global_options
            if offset != 0:
                earlier = (fluctuation, common, spread, 0.0)
            elif spread != 0:
                earlier = (fluctuation, common, 0.0, 0.0)
            else:
                earlier = (0.0, 0.0, 0.0, 0.0)
            without, _ = self.offset_map(earlier)
            assert start(self.offset_realisations(without, x)) != expected
        assert feature_map.step_count(x, tol=1.0) == 2 * expected

    @pytest.mark.parametrize("global_options", GLOBAL)
    def test_with_offsets_the_count_meets_tol_against_the_chained_liouvillian(
        self, global_options: tuple[float, float, float, float]
    ) -> None:
        """
        :meth:`offset_map` at ``tol = 1e-6``: the features at the count are
        within ``tol`` of the mean over the realisations of the exponential of
        the full Liouvillian per segment, chained, at each realisation's Ω
        factors and offset detunings (as :func:`chained_features`).
        """
        tol = 1e-6
        feature_map, x = self.offset_map(global_options)
        n = feature_map.step_count(x, tol=tol)
        drive = trapezoid_segments(self.OMEGA, self.T, 0.2 * self.T, 2)
        per_realisation = []
        for register, factors, delta in self.offset_realisations(feature_map, x):
            rows = []
            for detunings in delta:
                rho: torch.Tensor | None = None
                for omega, tau in drive:
                    h = rydberg_hamiltonian(register, omega * factors, detunings, c6=DEFAULT_C6)
                    rho = liouvillian_reference(h, tau, feature_map.gamma, rho)
                assert rho is not None
                rows.append(readout(rho, pairs=True))
            per_realisation.append(torch.stack(rows))
        exact = torch.stack(per_realisation).mean(dim=0)
        error = (self.features_at(feature_map, x, n) - exact).abs().max().item()
        assert error <= tol

    def test_without_ramp_or_jitter_it_is_step_count_on_the_maps_hamiltonians(self) -> None:
        """The recipe of ``step_count``'s Notes, bit for bit: one segment, one register."""
        tol = 1e-6
        feature_map, x = self.build((3, 1.0, 1.0, 0.0, None, 0.0, None))
        encoding = feature_map.encoding
        h = rydberg_hamiltonian(
            feature_map.register, encoding.omega, encoding.detunings(x), c6=DEFAULT_C6
        )
        n = step_count(h, encoding.t, gamma=feature_map.gamma, tol=tol)
        assert feature_map.step_count(x, tol=tol) == n

    def test_the_chunk_size_does_not_change_it(self) -> None:
        feature_map, x = self.build(self.CASES[-1])
        whole = feature_map.step_count(x, tol=1e-4)
        assert feature_map.step_count(x, tol=1e-4, chunk_size=1) == whole

    @pytest.mark.parametrize("case", [CASES[0], CASES[3]])
    def test_it_is_the_smallest_count_tried_for_the_maps_features(self, case: MapCase) -> None:
        """
        The estimate at the returned count, from two runs of the whole map at
        ``n/2`` and ``n`` steps, meets ``tol``, and that of the count before
        it does not.  With jitter it is the estimate of the mixture, the
        features the map returns: in the second case bounding each displaced
        register alone, as a map of its own, would need twice the count (two of
        the three miss ``tol`` at it).
        """
        tol = 1e-6
        feature_map, x = self.build(case)
        n = feature_map.step_count(x, tol=tol)
        assert n > 2 * self.starting_count(case, feature_map, x)  # a count before it was tried

        def estimate(m: RydbergFeatureMap, steps: int) -> float:
            coarse = self.features_at(m, x, steps // 2)
            return (coarse - self.features_at(m, x, steps)).abs().max().item() / 3

        assert estimate(feature_map, n) <= tol < estimate(feature_map, n // 2)
        if case[-1] is not None:
            alone = [
                RydbergFeatureMap(
                    **cast(
                        dict[str, Any],
                        {
                            **feature_map.get_config(),
                            "register": register.positions.tolist(),
                            "position_jitter": 0.0,
                            "jitter_samples": None,
                            "jitter_seed": None,
                        },
                    )
                )
                for register in displaced_registers(
                    feature_map.register, case[5], case[6], self.SEED
                )
            ]
            assert max(estimate(m, n) for m in alone) > tol

    def test_settings_after_the_state_do_not_change_it(self) -> None:
        """
        The map's own ``n_steps``, ``correlations`` and ``readout_error`` do not
        enter: the target is ``⟨n_i⟩``, ``⟨n_i n_j⟩`` of the state the map reads.
        In this case the pairs set the count (``⟨n_i⟩`` alone would meet
        ``tol`` at half of it), so ``correlations=False`` would show.
        """
        feature_map, x = self.build(self.CASES[1])
        n = feature_map.step_count(x, tol=1e-6)
        config = feature_map.get_config()
        for changed in (
            {"n_steps": 977},
            {"correlations": False},
            {"readout_error": (0.05, 0.1)},
        ):
            other = RydbergFeatureMap(**{**config, **changed})
            assert other.step_count(x, tol=1e-6) == n

    def test_without_dephasing_one_step_is_exact(self) -> None:
        """``γ = 0``: every segment is exact in one step, so 1 comes back, with jitter and ramp."""
        feature_map, x = self.build(self.CASES[-1])
        noiseless = RydbergFeatureMap(**{**feature_map.get_config(), "gamma": 0.0})
        assert noiseless.step_count(x, tol=1e-9) == 1
        exact = self.exact(self.CASES[-1], noiseless, x)
        torch.testing.assert_close(noiseless.transform(x), exact, rtol=0, atol=1e-12)

    def test_tol_is_required_and_keyword_only(self) -> None:
        feature_map, x = self.build(self.CASES[0])
        with pytest.raises(TypeError, match="tol"):
            feature_map.step_count(x)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="positional"):
            feature_map.step_count(x, 1e-6)  # type: ignore[misc]

    @pytest.mark.parametrize("tol", [0.0, 1e-10, math.nan, "1e-6", True, None])
    def test_rejects_the_tol_step_count_rejects(self, tol: object) -> None:
        feature_map, x = self.build(self.CASES[0])
        with pytest.raises(ValueError, match=r"tol must be a finite number >= 1e-09"):
            feature_map.step_count(x, tol=tol)  # type: ignore[arg-type]

    def test_rejects_inputs_transform_rejects(self) -> None:
        feature_map, x = self.build(self.CASES[0])
        with pytest.raises(ValueError, match=r"X must have shape \(n_samples, 2\)"):
            feature_map.step_count(self.X, tol=1e-6)
        with pytest.raises(
            ValueError, match=r"^chunk_size must be None or a positive int; got 0\.$"
        ):
            feature_map.step_count(x, tol=1e-6, chunk_size=0)

    def test_rejects_an_empty_batch(self) -> None:
        feature_map, _ = self.build(self.CASES[0])
        with pytest.raises(ValueError, match="at least one sample"):
            feature_map.step_count(torch.zeros(0, 2, dtype=F64), tol=1e-6)


def chained_states(
    registers: list[AtomRegister],
    segments: list[tuple[float, float]],
    delta: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """
    ``ρ̄`` of the exact chained evolution: the mean over ``registers`` of the final states.

    As :func:`chained_features`, the exponential of the full Liouvillian of
    each segment in turn per sample and register, then the mean of the
    ``K`` final states, summed in register order.
    """
    rows = []
    for detunings in delta:
        total = torch.zeros(2 ** len(detunings), 2 ** len(detunings), dtype=C128)
        for register in registers:
            rho: torch.Tensor | None = None
            for omega, tau in segments:
                h = rydberg_hamiltonian(register, omega, detunings, c6=DEFAULT_C6)
                rho = liouvillian_reference(h, tau, gamma, rho)
            assert rho is not None
            total = total + rho
        rows.append(total / len(registers))
    return torch.stack(rows)


#: A case of #768's sweep: as :data:`MapCase`, with ``ΩT`` after ``γ/Ω``.
SweepMapCase = tuple[int, float, float, float, float, int | None, float, int | None]


def map_sweep() -> list[tuple[SweepMapCase, torch.Tensor]]:
    """
    The grid of #768's sweep, and two inputs per case, at ``Ω = 4π`` rad/µs.

    1 to 4 atoms in a chain; ``V/Ω`` 0, 1, 10, 100 (one atom: 0 only);
    ``γ/Ω`` 0.1, 1, 10, 100; ``ΩT`` π and 4π; the square pulse, ramps of
    ``0.2 T`` with 1 and 4 segments per edge, and a triangle
    (``t_ramp = T``) with 2; each without jitter and, where ``V > 0``, with
    ``σ = 0.3`` µm, ``K = 3``.  Kept are the cases whose ``n₀`` (over the
    segments, registers and both inputs) is at most 1000, or 800 for 4
    atoms.  #768 did not record its inputs; here each case draws
    ``torch.randn(2, N)`` in this order from one generator seeded 768.
    With the starting count of #782 (a multiple of ``2^P``) this keeps 419
    cases (316 ramped, 146 jittered); with the one before it, the same
    inputs kept 443 (340, 159), and #768 kept 446 (342, 163).
    """
    generator = torch.Generator().manual_seed(768)
    cases: list[tuple[SweepMapCase, torch.Tensor]] = []
    for n_atoms in (1, 2, 3, 4):
        for v in (0.0,) if n_atoms == 1 else (0.0, 1.0, 10.0, 100.0):
            for g in (0.1, 1.0, 10.0, 100.0):
                for omega_t in (math.pi, 4 * math.pi):
                    for ramp, segments in ((0.0, None), (0.2, 1), (0.2, 4), (1.0, 2)):
                        jitters: list[tuple[float, int | None]] = [(0.0, None)]
                        if v > 0:
                            jitters.append((0.3, 3))
                        for sigma, samples in jitters:
                            case = (n_atoms, v, g, omega_t, ramp, segments, sigma, samples)
                            x = torch.randn(2, n_atoms, generator=generator, dtype=F64)
                            limit = 800 if n_atoms == 4 else 1000
                            if sweep_starting_count(case, sweep_map(case), x) <= limit:
                                cases.append((case, x))
    return cases


def sweep_map(case: SweepMapCase) -> RydbergFeatureMap:
    """The map of a :func:`map_sweep` case, ``n_steps = 1``; ``V = 0`` is 1 mm apart."""
    n_atoms, v, g, omega_t, ramp, segments, sigma, samples = case
    omega = TestFeatureMapStepCount.OMEGA
    t = omega_t / omega
    spacing = 1000.0 if v == 0 else (DEFAULT_C6 / (v * omega)) ** (1 / 6)
    encoding: PulseEncoding | GlobalDrivePulseEncoding = (
        PulseEncoding(n_atoms, omega=omega, t=t)
        if segments is None
        else GlobalDrivePulseEncoding(
            n_atoms, omega=omega, levels=None, t=t, t_ramp=ramp * t, n_ramp_segments=segments
        )
    )
    jitter: dict[str, float | int | None] = (
        {}
        if samples is None
        else {"position_jitter": sigma, "jitter_samples": samples, "jitter_seed": 768}
    )
    return RydbergFeatureMap(
        AtomRegister.chain(n_atoms, spacing),
        encoding,
        c6=DEFAULT_C6,
        gamma=g * omega,
        n_steps=1,
        correlations=True,
        **jitter,  # type: ignore[arg-type]
    )


def sweep_parts(
    case: SweepMapCase, feature_map: RydbergFeatureMap
) -> tuple[list[AtomRegister], list[tuple[float, float]]]:
    """The registers drawn by hand and the typed-in segments of a sweep case."""
    _, _, _, omega_t, ramp, segments, sigma, samples = case
    t = omega_t / TestFeatureMapStepCount.OMEGA
    registers = displaced_registers(feature_map.register, sigma, samples, 768)
    return registers, trapezoid_segments(TestFeatureMapStepCount.OMEGA, t, ramp * t, segments)


def sweep_starting_count(
    case: SweepMapCase, feature_map: RydbergFeatureMap, x: torch.Tensor
) -> int:
    """
    ``n₀`` of :func:`resolved_start`, from ``c_k = max ceil(2 τ_k (W + Nγ/2))``
    over the registers and samples for each segment.
    """
    registers, segments = sweep_parts(case, feature_map)
    delta = math.sqrt(3) * TestFeatureMapStepCount.OMEGA * torch.sigmoid(x)
    counts = []
    for omega, tau in segments:
        count = 1
        for register in registers:
            energies = torch.linalg.eigvalsh(
                rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6)
            )
            spread = (energies.amax(dim=-1) - energies.amin(dim=-1)).max().item()
            count = max(count, math.ceil(2 * tau * (spread + case[0] * feature_map.gamma / 2)))
        counts.append((tau, count))
    return resolved_start(counts, case[3] / TestFeatureMapStepCount.OMEGA)


class MapSweepRow(NamedTuple):
    """
    A case of :func:`map_sweep`: its runs at ``n₀``, ``2n₀`` and the count.

    For the features the errors are ``max |F_n − F|``; for the state
    (``target="state"``) they are ``max D(ρ̄_n, ρ̄)``, the estimates a third
    of ``max D(ρ̄_(n/2), ρ̄_n)``, and ``feature_steps`` is the features'
    count of the same case.
    """

    case: SweepMapCase
    start: int  # n₀
    error_at_start: float  # max |F_2n₀ − F|
    estimate_at_start: float  # max |F_n₀ − F_2n₀| / 3
    n_steps: int  # the count returned
    error: float  # max |F_n − F|
    estimate: float  # max |F_(n/2) − F_n| / 3
    feature_steps: int | None = None  # with the state: the features' count

    @property
    def ratio_at_start(self) -> float:
        return self.error_at_start / self.estimate_at_start

    @property
    def ratio(self) -> float:
        return self.error / self.estimate


def map_sweep_figures(
    rows: list[MapSweepRow], tol: float, *, count_digits: int = 4
) -> dict[str, object]:
    """
    The figures of the features' sweep as the docstring of
    ``RydbergFeatureMap.step_count`` quotes them: the ratios at ``2n₀`` over
    the cases whose error is above ``1e-9``, to 3 decimals, those at the count
    over the cases whose estimate is above the rounding floor ``1e-10``, and
    the largest error in units of ``tol``, to 4.  The docstring quotes the
    state's ratios at the count to 3 decimals (:func:`state_sweep_figures`),
    hence ``count_digits``.
    """
    at_start = [row.ratio_at_start for row in rows if row.error_at_start > 1e-9]
    at_count = [row.ratio for row in rows if row.estimate > 1e-10]
    return {
        "cases": len(rows),
        "ramped": sum(row.case[5] is not None for row in rows),
        "jittered": sum(row.case[7] is not None for row in rows),
        "error above 1e-9 at 2n0": len(at_start),
        "ratio at 2n0": (round(min(at_start), 3), round(max(at_start), 3)),
        "largest error / tol": round(max(row.error for row in rows) / tol, 4),
        "estimate above 1e-10 at the count": len(at_count),
        "ratio at the count": (
            round(min(at_count), count_digits),
            round(max(at_count), count_digits),
        ),
    }


def state_sweep_figures(rows: list[MapSweepRow], tol: float) -> dict[str, object]:
    """
    The figures of the state's sweep as the docstring of
    ``RydbergFeatureMap.step_count`` quotes them: those of
    :func:`map_sweep_figures` in the trace distance, the ratios at the count
    to 3 decimals, and how many cases have a state count of 1, 2, 4, …
    times the features' count.
    """
    split: dict[float, int] = {}
    for row in rows:
        assert row.feature_steps is not None
        times = row.n_steps / row.feature_steps
        split[times] = split.get(times, 0) + 1
    return {
        **map_sweep_figures(rows, tol, count_digits=3),
        "state count / features' count": dict(sorted(split.items())),
    }


def map_sweep_summary(
    rows: list[MapSweepRow], tol: float, target: Literal["features", "state"] = "features"
) -> str:
    """
    The figures of the features' or the state's sweep to more digits, and
    its extremes; printed with ``-s``.  For the state also the cases by
    their count over the features' count.
    """
    above = [row for row in rows if row.error_at_start > 1e-9]
    low = min(above, key=lambda row: row.ratio_at_start)
    high = max(above, key=lambda row: row.ratio_at_start)
    counted = [row for row in rows if row.estimate > 1e-10]
    worst = max(rows, key=lambda row: row.error)
    subsets = {
        "square, no jitter": [row for row in rows if row.case[5] is None and row.case[7] is None],
        "ramped, no jitter": [
            row for row in rows if row.case[5] is not None and row.case[7] is None
        ],
        "jittered": [row for row in rows if row.case[7] is not None],
    }
    by_subset = []
    for name, subset in subsets.items():
        starts = [row.ratio_at_start for row in subset if row.error_at_start > 1e-9]
        ends = [row.ratio for row in subset if row.estimate > 1e-10]
        by_subset.append(
            f"  {name}: {len(subset)} cases, at 2 n0 {min(starts):.4f} to {max(starts):.4f}, "
            + f"at the count {min(ends):.4f} to {max(ends):.4f}, "
            + f"largest error {max(row.error for row in subset) / tol:.4f} tol"
        )
    split = []
    if target == "state":
        times = state_sweep_figures(rows, tol)["state count / features' count"]
        split.append(f"  state count / features' count: {times}")
    return "\n".join(
        [
            f"{target} over map_sweep(), tol = {tol:g}: {len(rows)} cases, "
            + f"{sum(row.case[5] is not None for row in rows)} ramped, "
            + f"{sum(row.case[7] is not None for row in rows)} jittered",
            f"  at 2 n0: {len(above)} cases with error > 1e-9, ratio "
            + f"{low.ratio_at_start:.6f} to {high.ratio_at_start:.6f}",
            f"  lowest: {low.case}, n0 = {low.start}",
            f"  highest: {high.case}, n0 = {high.start}",
            f"  at the count: {len(counted)} cases with estimate > 1e-10, ratio "
            + f"{min(row.ratio for row in counted):.6f} to "
            + f"{max(row.ratio for row in counted):.6f}",
            f"  largest error {worst.error / tol:.7f} tol: {worst.case}, n = {worst.n_steps}",
            f"  count / n0: {sorted({row.n_steps // row.start for row in rows})}",
            *split,
            *by_subset,
        ]
    )


#: The feature counts of ``RydbergFeatureMap.step_count`` for
#: ``TestFeatureMapStepCount.CASES``, at ``tol = 1e-4`` and ``1e-6``.  The
#: square pulse (the fourth) as ``main`` returned it at c6ce325, before the
#: map had a state target (#774); the ramped drives as the per-segment counts
#: of #782 give them.  Where ``main`` returned ``n`` steps on every segment
#: (``(34, 544)``, ``(24, 192)``, ``(124, 992)``, ``(230, 920)``), the drive
#: at ``tol = 1e-6`` now takes 672 steps in all instead of ``7 · 544 = 3808``,
#: 288 instead of 960 and 1440 instead of 4600; the triangle (``τ = T/2``,
#: ``p = 1``) takes ``1984/2 = 992`` per segment, as before.
MAP_FEATURE_COUNTS: list[tuple[int, int]] = [
    (48, 384),
    (48, 192),
    (248, 1984),
    (66, 264),
    (240, 960),
]


class TestFeatureMapStepCountForTheState:
    """
    ``RydbergFeatureMap.step_count(..., target="state")`` (#774): the count
    for ``states(X)``, whose trace distance from the exact ``ρ̄`` is at most
    ``tol`` for every sample.  The expected states are those of
    :func:`chained_states`: the exponential of the full Liouvillian per
    segment, chained, and averaged over the registers drawn by hand, the
    segments typed in, as for the features (``TestFeatureMapStepCount``).
    """

    MAPS = TestFeatureMapStepCount()
    CASES = TestFeatureMapStepCount.CASES

    def exact(
        self, case: MapCase, feature_map: RydbergFeatureMap, x: torch.Tensor
    ) -> torch.Tensor:
        _, _, _, ramp, segments, sigma, samples = case
        registers = displaced_registers(feature_map.register, sigma, samples, self.MAPS.SEED)
        drive = trapezoid_segments(self.MAPS.OMEGA, self.MAPS.T, ramp * self.MAPS.T, segments)
        delta = math.sqrt(3) * self.MAPS.OMEGA * torch.sigmoid(x)
        return chained_states(registers, drive, delta, feature_map.gamma)

    @staticmethod
    def states_at(feature_map: RydbergFeatureMap, x: torch.Tensor, n_steps: int) -> torch.Tensor:
        rebuilt = RydbergFeatureMap(**{**feature_map.get_config(), "n_steps": n_steps})
        return rebuilt.states(x)

    def estimate(self, feature_map: RydbergFeatureMap, x: torch.Tensor, n_steps: int) -> float:
        """A third of the largest ``D(ρ̄_(n/2), ρ̄_n)``, from the singular values."""
        coarse = self.states_at(feature_map, x, n_steps // 2)
        fine = self.states_at(feature_map, x, n_steps)
        return trace_distance(coarse, fine).max().item() / 3

    @pytest.mark.parametrize("index", range(len(CASES)))
    def test_the_count_meets_tol_against_the_chained_liouvillian(self, index: int) -> None:
        """
        At the returned count ``states(X)`` is within ``tol`` of the exact
        ``ρ̄`` in the trace distance, the count is ``2^k n₀`` with the same
        hand-built ``n₀`` as the features', and it is at least their count.
        """
        tol = 1e-6
        case = self.CASES[index]
        feature_map, x = self.MAPS.build(case)
        n = feature_map.step_count(x, tol=tol, target="state")
        doublings = math.log2(n / self.MAPS.starting_count(case, feature_map, x))
        assert doublings == int(doublings) >= 1
        error = trace_distance(self.states_at(feature_map, x, n), self.exact(case, feature_map, x))
        assert error.max().item() <= tol
        assert n >= MAP_FEATURE_COUNTS[index][1]

    @pytest.mark.parametrize("case", CASES)
    def test_a_third_of_the_difference_is_the_error_of_the_chain(self, case: MapCase) -> None:
        """
        The derivation for ``ρ̄`` as a matrix, measured: at ``2n₀`` steps per
        segment the trace distance from the exact ``ρ̄`` is a third of
        ``D(ρ̄_n₀, ρ̄_2n₀)``, within 10 %, as for the features.
        """
        feature_map, x = self.MAPS.build(case)
        start = self.MAPS.starting_count(case, feature_map, x)
        fine = self.states_at(feature_map, x, 2 * start)
        error = trace_distance(fine, self.exact(case, feature_map, x)).max().item()
        estimate = self.estimate(feature_map, x, 2 * start)
        assert error > 1e-9  # above the rounding floor, so the ratio is not noise
        assert error / estimate == pytest.approx(1.0, rel=0.1)

    @pytest.mark.reproducibility
    @pytest.mark.slow
    @pytest.mark.may_skip  # opt-in: skips in CI even under HQNN_FORGE_FAIL_ON_SKIP=1
    def test_the_count_meets_tol_over_the_sweep_of_768(self) -> None:
        """
        The figures that the docstring of ``RydbergFeatureMap.step_count``
        quotes for the state (#803): the cases of :func:`map_sweep` at
        ``tol = 1e-6``, against :func:`chained_states`, with the per-segment
        counts of #782.  Several minutes on a laptop, so opt-in
        (``HQNN_FORGE_REPRODUCE=1``); run it with::

            HQNN_FORGE_REPRODUCE=1 uv run --frozen --all-extras pytest -s \\
                tests/test_rydberg_lindblad.py -k "sweep_of_768 and ForTheState"

        ``-s`` prints the figures (:func:`map_sweep_summary`).  As the
        features' test does (#778), it checks every count against ``tol`` in
        the trace distance and each figure the docstring quotes to the
        precision it quotes it, from the recorded run:

        * 419 cases, 316 of them ramped and 146 jittered;
        * at ``2n₀`` the error is above ``1e-9`` in all 419, and 0.989 to
          1.019 times a third of the largest ``D(ρ̄_n₀, ρ̄_2n₀)``;
        * at the count returned the largest error is ``0.9956 tol``, and in
          all 419 the estimate is above the rounding floor ``1e-10`` and the
          error 0.998 to 1.001 times it;
        * the count is the features' count in 241 cases, twice it in 176 and
          four times it in 2.

        A count above ``tol``, one case more or fewer, a band that moves in
        its last quoted digit or one case that moves in the split fails.
        Before #782, with ``n`` steps on every segment, the 443 cases of the
        start before it gave 0.989 to 1.019, ``0.9997 tol`` and 0.998 to
        1.001.
        """
        if os.environ.get("HQNN_FORGE_REPRODUCE") != "1":
            pytest.skip("opt-in: set HQNN_FORGE_REPRODUCE=1 (the cases of #768's sweep)")
        tol = 1e-6
        rows = []
        for case, x in map_sweep():
            feature_map = sweep_map(case)
            registers, segments = sweep_parts(case, feature_map)
            delta = math.sqrt(3) * self.MAPS.OMEGA * torch.sigmoid(x)
            exact = chained_states(registers, segments, delta, feature_map.gamma)
            start = sweep_starting_count(case, feature_map, x)
            coarse = self.states_at(feature_map, x, start)
            fine = self.states_at(feature_map, x, 2 * start)
            n = feature_map.step_count(x, tol=tol, target="state")
            at_n = self.states_at(feature_map, x, n)
            before = self.states_at(feature_map, x, n // 2)
            rows.append(
                MapSweepRow(
                    case=case,
                    start=start,
                    error_at_start=trace_distance(fine, exact).max().item(),
                    estimate_at_start=trace_distance(coarse, fine).max().item() / 3,
                    n_steps=n,
                    error=trace_distance(at_n, exact).max().item(),
                    estimate=trace_distance(before, at_n).max().item() / 3,
                    feature_steps=feature_map.step_count(x, tol=tol),
                )
            )
        print(map_sweep_summary(rows, tol, target="state"))
        assert [row for row in rows if row.error > tol] == []
        # Exact after rounding: the closest figures to a rounding edge are the largest
        # error (0.9956286, 2.1e-5 below 0.99565) and the low ratio at the count (0.998437,
        # 6.3e-5 below 0.9985).  Each count of the split is the first whose estimate is at
        # most tol; the closest of these estimates to tol, before or at either count, was
        # tol / 1.0013 (the features' count of (2, 10.0, 1.0, π, 0.2, 1, 0.3, 3)).  Under
        # the declared floors (Python 3.11, torch 2.3, numpy 2.0) and the lock (3.14,
        # torch 2.15) every count tried was the same, the estimates agreed to a relative
        # 2.2e-9, and the figures were the same (#803).
        assert state_sweep_figures(rows, tol) == {
            "cases": 419,
            "ramped": 316,
            "jittered": 146,
            "error above 1e-9 at 2n0": 419,
            "ratio at 2n0": (0.989, 1.019),
            "largest error / tol": 0.9956,
            "estimate above 1e-10 at the count": 419,
            "ratio at the count": (0.998, 1.001),
            "state count / features' count": {1.0: 241, 2.0: 176, 4.0: 2},
        }

    @pytest.mark.parametrize("case", [CASES[0], CASES[3]])
    def test_it_is_the_smallest_count_tried_for_the_maps_states(self, case: MapCase) -> None:
        """
        The estimate at the returned count, from ``states`` at ``n/2`` and
        ``n``, meets ``tol``, and that of the count before it does not.  With
        jitter (the second case) it is the estimate of the mixture ``ρ̄`` that
        ``states`` returns.
        """
        tol = 1e-6
        feature_map, x = self.MAPS.build(case)
        n = feature_map.step_count(x, tol=tol, target="state")
        assert n > 2 * self.MAPS.starting_count(case, feature_map, x)  # a count before it
        assert self.estimate(feature_map, x, n) <= tol < self.estimate(feature_map, x, n // 2)

    def test_with_jitter_the_target_is_the_mixture_not_each_register(self) -> None:
        """
        The jittered case of :attr:`CASES` at ``tol = 3e-6``: the mixture
        ``ρ̄`` meets ``tol`` at 264 steps (estimate ``2.7e-6``), while one of
        the three displaced registers, as a map of its own, is estimated at
        ``3.3e-6`` there and would need 528.  A count over the registers'
        own states instead of ``ρ̄`` would return 528.
        """
        tol = 3e-6
        case = self.CASES[3]
        feature_map, x = self.MAPS.build(case)
        n = feature_map.step_count(x, tol=tol, target="state")
        assert n == 264
        assert self.estimate(feature_map, x, n) <= tol
        alone = [
            RydbergFeatureMap(
                **cast(
                    dict[str, Any],
                    {
                        **feature_map.get_config(),
                        "register": register.positions.tolist(),
                        "position_jitter": 0.0,
                        "jitter_samples": None,
                        "jitter_seed": None,
                    },
                )
            )
            for register in displaced_registers(
                feature_map.register, case[5], case[6], self.MAPS.SEED
            )
        ]
        assert max(self.estimate(m, x, n) for m in alone) > tol

    def test_without_ramp_or_jitter_it_is_step_count_on_the_maps_hamiltonians(self) -> None:
        """
        ``step_count(..., target="state")`` of the map's Hamiltonians, bit for
        bit, in a case where the state needs twice the features' count.
        """
        tol = 1e-6
        feature_map, x = self.MAPS.build((2, 1.0, 1.0, 0.0, None, 0.0, None))
        encoding = feature_map.encoding
        h = rydberg_hamiltonian(
            feature_map.register, encoding.omega, encoding.detunings(x), c6=DEFAULT_C6
        )
        n = step_count(h, encoding.t, gamma=feature_map.gamma, tol=tol, target="state")
        assert feature_map.step_count(x, tol=tol, target="state") == n
        assert n == 2 * feature_map.step_count(x, tol=tol) == 672

    @pytest.mark.parametrize("chunk_size", [1, 2])
    def test_the_chunk_size_does_not_change_it(self, chunk_size: int) -> None:
        """
        One chunk holds the finer run for the next doubling; several chunks
        recompute the coarser one (``chunk_size=1``, and 2 for three
        samples, the last chunk short).  The count is the same.
        """
        feature_map, _ = self.MAPS.build(self.CASES[-1])
        x = torch.tensor([[-1.0, 0.4], [0.3, -0.6], [2.0, 1.5]], dtype=F64)
        whole = feature_map.step_count(x, tol=1e-5, target="state")
        assert feature_map.step_count(x, tol=1e-5, target="state", chunk_size=chunk_size) == whole

    @pytest.mark.parametrize("binding", [0, 1, 2])
    @pytest.mark.parametrize("chunk_size", [1, 2, 3])
    def test_any_chunk_can_set_the_count(self, binding: int, chunk_size: int) -> None:
        """
        ``_chunked_doubling_count`` on hand-built states ``ρ_n = σ + A_s / n²``
        of three samples, ``A_s = a_s diag(1, −1)``: ``ρ_n − ρ_2n = (3/4) A_s / n²``
        has eigenvalues ``±(3/4) a_s / n²``, so the estimate is
        ``D / 3 = a_s / (4n²)``.  From ``n₀ = 1`` with ``a = 1`` for one sample
        and ``0.01`` for the others, ``tol = 1e-4`` first holds at ``n = 64``
        (``1/(4 · 64²) = 6.1e-5``; ``n = 32`` gives ``2.4e-4``), so 128
        comes back, wherever that sample sits and however it is chunked
        (``chunk_size=3`` is one chunk, the path that recomputes nothing);
        the others alone would stop at 16.
        """
        sigma = torch.eye(2, dtype=C128) / 2
        a = torch.full((3,), 0.01, dtype=F64)
        a[binding] = 1.0
        shape = torch.diag(torch.tensor([1.0, -1.0], dtype=C128))

        def states(chunk: slice, n_steps: int) -> torch.Tensor:
            return sigma + a[chunk, None, None].to(C128) * shape / n_steps**2

        chunks = [slice(first, first + chunk_size) for first in range(0, 3, chunk_size)]
        assert (
            lindblad._chunked_doubling_count(1, states, chunks, 1e-4, solver_steps=one, chain="")
            == 128
        )
        others = [slice(s, s + 1) for s in range(3) if s != binding]
        assert (
            lindblad._chunked_doubling_count(1, states, others, 1e-4, solver_steps=one, chain="")
            == 16
        )

    def test_several_chunks_hold_one_chunk_at_a_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        The solver runs of ``chunk_size=1`` on three samples: every run is of
        one sample, and each doubling from ``n`` runs every chunk at ``n`` and
        at ``2n``, chunk by chunk.  With one chunk each count runs once.
        """
        feature_map, _ = self.MAPS.build(self.CASES[-1])
        x = torch.tensor([[-1.0, 0.4], [0.3, -0.6], [2.0, 1.5]], dtype=F64)
        runs: list[tuple[int, int]] = []
        real = RydbergFeatureMap._evolve_with

        def recorded(
            self: RydbergFeatureMap, delta: torch.Tensor, n_steps: int | None
        ) -> torch.Tensor:
            assert n_steps is not None
            runs.append((delta.shape[0], n_steps))
            return real(self, delta, n_steps)

        monkeypatch.setattr(RydbergFeatureMap, "_evolve_with", recorded)
        n = feature_map.step_count(x, tol=1e-5, target="state", chunk_size=1)
        start = self.MAPS.starting_count(self.CASES[-1], feature_map, x)
        counts = [start * 2**j for j in range(round(math.log2(n / start)))]
        assert len(counts) >= 2  # a doubling after the first, which recomputes a run
        assert runs == [(1, m) for c in counts for _ in range(3) for m in (c, 2 * c)]
        runs.clear()
        assert feature_map.step_count(x, tol=1e-5, target="state") == n
        assert runs == [(3, start * 2**j) for j in range(len(counts) + 1)]

    @pytest.mark.parametrize("index", range(len(CASES)))
    def test_the_default_target_keeps_the_feature_counts(self, index: int) -> None:
        feature_map, x = self.MAPS.build(self.CASES[index])
        assert feature_map.step_count(x, tol=1e-4) == MAP_FEATURE_COUNTS[index][0]
        assert feature_map.step_count(x, tol=1e-6) == MAP_FEATURE_COUNTS[index][1]
        assert (
            feature_map.step_count(x, tol=1e-6, target="features") == MAP_FEATURE_COUNTS[index][1]
        )

    def test_settings_after_the_state_do_not_change_it(self) -> None:
        """``n_steps``, ``correlations`` and ``readout_error`` act after (or beside) ρ̄."""
        feature_map, x = self.MAPS.build(self.CASES[1])
        n = feature_map.step_count(x, tol=1e-6, target="state")
        config = feature_map.get_config()
        for changed in ({"n_steps": 977}, {"correlations": False}, {"readout_error": (0.05, 0.1)}):
            other = RydbergFeatureMap(**{**config, **changed})
            assert other.step_count(x, tol=1e-6, target="state") == n

    def test_without_dephasing_one_step_is_exact(self) -> None:
        """``γ = 0``: 1 comes back, and ``states`` is exact at it, with ramp and jitter."""
        case = self.CASES[-1]
        feature_map, x = self.MAPS.build(case)
        noiseless = RydbergFeatureMap(**{**feature_map.get_config(), "gamma": 0.0})
        assert noiseless.step_count(x, tol=1e-9, target="state") == 1
        error = trace_distance(noiseless.states(x), self.exact(case, noiseless, x))
        assert error.max().item() < 1e-12

    @pytest.mark.parametrize("target", ["State", "trace", "", None, 1])
    def test_rejects_an_unknown_target(self, target: object) -> None:
        feature_map, x = self.MAPS.build(self.CASES[0])
        with pytest.raises(ValueError, match="target must be one of 'features', 'state'"):
            feature_map.step_count(x, tol=1e-6, target=target)  # type: ignore[arg-type]

    def test_target_is_keyword_only(self) -> None:
        feature_map, x = self.MAPS.build(self.CASES[0])
        with pytest.raises(TypeError, match="positional"):
            feature_map.step_count(x, 1e-6, "state")  # type: ignore[misc, arg-type]


class TestFeatureMapStepCountRefusesAnUnbackedStart:
    """
    ``RydbergFeatureMap.step_count`` (#808, #815) refuses, before its first
    run, a map whose start puts every count it can try past the line
    ``ε S(2n₀) > tol``: ``S(n)`` the solver steps of the chain read last at
    ``n``, ``Σ_k n / 2^p_k`` over its segments, and ``ε = 2^-52`` the
    rounding of a step (*Counts the estimate cannot back* in its
    docstring).  A short ramp edge and two close readout times are the two
    ways to a short segment, whose ``p`` forces ``n₀ >= 2^p``; a large
    spread raises ``n₀`` above ``2^P`` (#815).  The advice follows the line
    of the durations alone, ``ε S(2^(P+1))``: lengthening the segment or
    raising ``tol`` where it is crossed (#808), raising ``tol`` where only
    the start's is.  A start the spread alone
    sets is refused by all three counts alike
    (:class:`TestTheThreeStepCountsRefuseAStartPastTheLine`).
    Every ``S`` is typed in from the segments, with ``p`` from
    :func:`halvings`; the solver is replaced, so a test that would run the
    unfixed doubling fails at its first run instead of running ``2^51``
    steps.
    """

    OMEGA = 4.0 * math.pi
    T = math.pi / OMEGA
    EPS = 2.0**-52  # float64's machine epsilon, the rounding of a step

    def one_atom(self, encoding: GlobalDrivePulseEncoding, **kwargs: object) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            ONE_ATOM,
            encoding,
            c6=DEFAULT_C6,
            gamma=self.OMEGA,
            n_steps=1,
            **kwargs,  # type: ignore[arg-type]
        )

    def plateau_count(self, tau: float, x: float) -> int:
        """``c = ceil(2τ (W + γ/2))`` of one atom at Ω, ``W = √(Ω² + Δ²)``, ``Δ = √3 σ(x) Ω``."""
        delta = math.sqrt(3) * self.OMEGA / (1 + math.exp(-x))
        return math.ceil(2 * tau * (math.hypot(self.OMEGA, delta) + self.OMEGA / 2))

    @staticmethod
    def no_run(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
        raise AssertionError(f"step_count ran the map at {n_steps} steps before refusing")

    def assert_refused(
        self,
        feature_map: RydbergFeatureMap,
        target: Literal["features", "state"],
        tol: float,
        *,
        tau: float,
        p: int,
        steps: int,
        start: int | None = None,
        floor_steps: int | None = None,
    ) -> None:
        """
        ``steps`` is ``S(2n₀)``, ``start`` the map's ``n₀`` and ``floor_steps``
        ``S(2^(p+1))``, the line of the durations alone; ``2^p`` and ``steps``
        if not given (``n₀ = 2^p``, where the two lines are one).

        Where ``ε S(2^(p+1)) > tol`` the message advises lengthening the
        segment or raising ``tol`` (#808), and names that rounding too where
        ``n₀ > 2^p``; where it is at most ``tol``, it names it and advises
        raising ``tol`` alone.  Its whole ending is asserted, so it names no
        other change (#832).
        """
        start = 2**p if start is None else start
        floor_steps = steps if floor_steps is None else floor_steps
        with pytest.raises(RuntimeError, match="the two-run estimate does not see it") as info:
            feature_map.step_count([[0.3]], tol=tol, target=target)
        message = str(info.value)
        first = steps // 2  # S(n) is linear in n on multiples of 2^p
        assert f"shortest segment, {tau!r} µs" in message
        assert f"has p = {p} " in message
        assert f"the start is n₀ = {start}, whose run takes {first} solver steps" in message
        assert f"at least 2n₀ = {2 * start}, which takes {steps} solver steps" in message
        assert f"is {self.EPS * steps:.3g}" in message
        assert f"tol={tol:g}" in message
        floor = (
            f"at 2^{p + 1} = {2 ** (p + 1)}, the smallest count they allow, the chain takes "
            f"{floor_steps} solver steps, a rounding of {self.EPS * floor_steps:.3g}."
        )
        closing = "; transform at the map's own n_steps is not affected."
        if self.EPS * floor_steps > tol:
            assert "Lengthen that segment (t_ramp, n_ramp_segments, or readout times" in message
            assert "or raise tol" in message
            assert (f"past the line as well: {floor}" in message) == (start > 2**p)
            before = f"past the line as well: {floor}" if start > 2**p else "does not see it."
            assert message.endswith(
                f"{before}  Lengthen that segment (t_ramp, n_ramp_segments, or readout times "
                f"further apart) or raise tol{closing}"
            )
        else:
            assert start > 2**p
            assert "Lengthen" not in message
            assert f"not past the line: {floor}" in message
            assert f"n₀ is above 2^{p} because" in message
            assert "Raise tol" in message
            assert message.endswith(
                f"not past the line: {floor}  n₀ is above 2^{p} because a segment's resolution "
                f"count ceil(2τ_k (W_k + Nγ/2)) times 2^p_k is.  Raise tol{closing}"
            )

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_a_short_ramp_edge_is_refused_before_any_run(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        ``main``'s path (#808): one segment per edge of ``6e-17`` µs at
        ``T = π/Ω = 0.25`` µs, so ``p = 51``.  The plateau (``p = 0``) needs
        ``c ≈ 12`` steps and each edge 1, both below ``2^51``, so
        ``n₀ = 2^51``; at ``2n₀`` the plateau takes ``2^52`` steps and each
        edge ``2^52 / 2^51 = 2``: ``S = 2^52 + 4`` and ``ε S = 1 + 2^-50``,
        above any ``tol`` up to 1, 1 included.
        """
        t_ramp = 6e-17
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
        )
        p = halvings(t_ramp, self.T)
        assert (p, halvings(self.T - t_ramp, self.T)) == (51, 0)
        assert self.plateau_count(self.T - t_ramp, 0.3) < 2**p
        steps = 2**52 + 4
        assert self.EPS * steps == 1 + 2.0**-50
        feature_map = self.one_atom(encoding)
        monkeypatch.setattr(feature_map, "_evolve_with", self.no_run)
        self.assert_refused(feature_map, target, 1e-6, tau=t_ramp, p=p, steps=steps)
        self.assert_refused(feature_map, target, 0.5, tau=t_ramp, p=p, steps=steps)
        self.assert_refused(feature_map, target, 1.0, tau=t_ramp, p=p, steps=steps)

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_close_readout_times_are_refused_before_any_run(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        #804's path (#808): the preset's edge before #838, ``t_ramp = 0.0503`` µs in 4
        segments (``τ_e = 0.012575``, ``p = 4``), read at ``0.2``, the float
        below ``evolution_time = 0.3003`` and ``evolution_time``.  The
        plateau of program ``k`` is ``P_k = (t_k − t_ramp) − t_ramp``, of
        the last the encoding's ``T − t_ramp``, and the pieces are
        ``P_1``, ``P_2 − P_1`` and ``P_3 − P_2``, the last one ulp of the
        clock: ``5.55e-17`` µs, ``p = 52``.  The chain read last is the
        rising edge, the three pieces and the falling edge; every segment
        needs less than ``2^52`` (the longest, ``P_1``, has ``p = 1``).
        """
        t_ramp, end = 0.0503, self.T + 0.0503
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=4
        )
        assert encoding.duration == end
        times = (0.2, math.nextafter(end, 0.0), end)
        plateaus = [(times[0] - t_ramp) - t_ramp, (times[1] - t_ramp) - t_ramp, self.T - t_ramp]
        pieces = [plateaus[0], plateaus[1] - plateaus[0], plateaus[2] - plateaus[1]]
        edge = [t_ramp / 4] * 4
        chain = edge + pieces + edge
        p = halvings(pieces[2], self.T)
        assert (p, halvings(pieces[1], self.T), halvings(edge[0], self.T)) == (52, 1, 4)
        assert pieces[2] == math.ulp(end)
        assert max(halvings(tau, self.T) for tau in chain) == p
        assert self.plateau_count(pieces[1], 0.3) * 2 < 2**p
        steps = sum(2 ** (p + 1) >> halvings(tau, self.T) for tau in chain)
        feature_map = self.one_atom(encoding, readout_times=times)
        monkeypatch.setattr(feature_map, "_evolve_with", self.no_run)
        self.assert_refused(feature_map, target, 1e-6, tau=pieces[2], p=p, steps=steps)

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_line_is_one_epsilon_per_step_at_tol(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        An edge of ``0.9 T/2^23`` (``p = 23``) gives ``n₀ = 2^23`` and, at
        ``2n₀ = 2^24``, ``S = 2^24 + 2 · 2``, so ``ε S = 2^-28 + 2^-50``
        exactly.  At that ``tol`` the start is kept and the doubling runs
        from ``n₀``; one float below it, the start is refused before any
        run.  The solver is replaced by one that returns ``|g⟩⟨g|`` at every
        count (an estimate of 0), so the kept start returns ``2n₀`` after
        the two runs at ``n₀`` and ``2n₀``, without ``2^24`` real steps.
        """
        t_ramp = 0.9 * self.T / 2**23
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
        )
        p = halvings(t_ramp, self.T)
        assert p == 23
        steps = 2**24 + 2 * 2
        line = self.EPS * steps
        assert line == 2.0**-28 + 2.0**-50
        runs: list[int | None] = []

        def ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            rho = torch.zeros(delta.shape[0], 1, 2, 2, dtype=C128)
            rho[..., 0, 0] = 1.0
            return rho

        feature_map = self.one_atom(encoding)
        monkeypatch.setattr(feature_map, "_evolve_with", ground)
        assert feature_map.step_count([[0.3]], tol=line, target=target) == 2**24
        assert runs == [2**23, 2**24]
        runs.clear()
        below = math.nextafter(line, 0.0)
        self.assert_refused(feature_map, target, below, tau=t_ramp, p=p, steps=steps)
        assert runs == []

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_a_start_the_spread_raises_above_2_to_the_p_is_refused_at_its_own_line(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        A short segment and a start the spread sets above ``2^P`` (#815): an
        edge of ``2e-10`` µs (``p = 30``) with ``γ = 1e10`` rad/µs.  The
        plateau needs ``c ≈ 2T · γ/2 ≈ 2.5e9`` steps, more than ``2 · 2^30``,
        and the edge at most 3 per segment, so ``n₀ = 3 · 2^30``.  At
        ``2n₀ = 6 · 2^30`` the plateau (``p = 0``) takes ``6 · 2^30`` steps
        and each edge 6: ``S(2n₀) = 3 (2^31 + 4)``, where the segment's own
        line is ``S(2^31) = 2^31 + 4``.  ``tol = 1e-6`` lies between the two
        (``ε S = 4.77e-7`` and ``1.43e-6``), so only the start's line refuses
        it; at ``tol = ε S(2n₀)`` the start is kept and returns ``2n₀`` after
        the runs at ``n₀`` and ``2n₀`` (the solver replaced by ``|g⟩⟨g|``),
        and one float below it is refused before any run, naming the
        segment's line and advising to raise ``tol``.  At ``tol = 1e-7``,
        below both lines, the durations alone refuse it, and the message
        keeps #808's advice to lengthen the edge or raise ``tol``, naming
        both roundings: the advice follows the line crossed.  That line is
        one float wide too: at ``tol = ε S(2^31)`` (exact, ``2^31 + 4 <
        2^53``), which #808's refusal keeps, the advice is to raise
        ``tol``; one float below it, which #808's refuses, it is #808's.
        """
        t_ramp, gamma = 2e-10, 1e10
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
        )
        p = halvings(t_ramp, self.T)
        assert p == 30
        delta = math.sqrt(3) * self.OMEGA / (1 + math.exp(-0.3))
        spread = math.hypot(self.OMEGA, delta)  # the plateau's; an edge's Ω is smaller
        plateau = math.ceil(2 * (self.T - t_ramp) * (spread + gamma / 2))
        assert 2 * 2**p < plateau <= 3 * 2**p
        assert math.ceil(2 * t_ramp * (spread + gamma / 2)) <= 3
        start = 3 * 2**p
        steps = 2 * start + 2 * (2 * start >> p)  # the plateau and the two edges at 2n₀
        assert steps == 3 * (2**31 + 4)
        assert self.EPS * (2**31 + 4) < 1e-6 < self.EPS * steps
        line = self.EPS * steps
        runs: list[int | None] = []

        def ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            rho = torch.zeros(delta.shape[0], 1, 2, 2, dtype=C128)
            rho[..., 0, 0] = 1.0
            return rho

        feature_map = RydbergFeatureMap(ONE_ATOM, encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=1)
        monkeypatch.setattr(feature_map, "_evolve_with", ground)
        assert feature_map.step_count([[0.3]], tol=line, target=target) == 2 * start
        assert runs == [start, 2 * start]
        runs.clear()
        floor = self.EPS * (2**31 + 4)  # the durations' line, ε S(2^31)
        for tol in (math.nextafter(line, 0.0), 1e-6, floor, math.nextafter(floor, 0.0), 1e-7):
            self.assert_refused(
                feature_map,
                target,
                tol,
                tau=t_ramp,
                p=p,
                steps=steps,
                start=start,
                floor_steps=2**31 + 4,
            )
        assert runs == []

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_lengthening_the_p_30_edge_to_p_24_keeps_the_start_at_tol_1_2e_minus_6(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        #832's first case, where only the start's line is crossed: the map
        of the test above (one atom, ``γ = 1e10`` rad/µs, ``x = 0.3``) with
        its edge lengthened from ``2e-10`` µs (``p = 30``) to ``1e-8`` µs
        (``p = 24``).  The edge (at ``Ω/2``) needs
        ``c = ceil(2 · 1e-8 · (W_e + γ/2)) = 101`` steps, so ``n >= 101 · 2^24``,
        and the plateau ``c = ceil(2 (T − 1e-8)(W + γ/2))``, between
        ``149 · 2^24`` and ``150 · 2^24``, so ``n₀ = 150 · 2^24 = 2516582400``,
        below the shorter edge's ``3 · 2^30 = 3221225472``.  At ``2n₀`` the
        plateau (``p = 0``) takes ``2n₀`` steps and each edge
        ``2n₀ / 2^24 = 300``: ``S(2n₀) = 5033165400`` and
        ``ε S(2n₀) = 629145675/2^49 ≈ 1.12e-6``, exact as a float
        (``S < 2^53``), against ``1610612739/2^50 ≈ 1.43e-6`` for the
        shorter edge.  ``tol = 1.2e-6`` lies between the two: it refuses the
        shorter edge before any run, and keeps the longer one, which returns
        ``2n₀`` after the runs at ``n₀`` and ``2n₀`` (the solver replaced by
        ``|g⟩⟨g|``), so a longer segment can lower a start above ``2^P``
        (#831's Decision).  One float below its own line, and at
        ``tol = 1e-7``, the longer edge is refused before any run, with the
        durations' line ``ε S(2^25) = ε (2^25 + 4) ≈ 7.45e-9`` below
        ``tol``.  Every one of these refusals has only the start's line
        crossed, and its message advises raising ``tol`` and nothing else
        (``assert_refused`` asserts its whole ending): a longer edge keeps
        the start here, but not in the next test (#832).
        """
        gamma = 1e10
        delta = math.sqrt(3) * self.OMEGA / (1 + math.exp(-0.3))
        runs: list[int | None] = []

        def ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            rho = torch.zeros(delta.shape[0], 1, 2, 2, dtype=C128)
            rho[..., 0, 0] = 1.0
            return rho

        def feature_map(t_ramp: float) -> RydbergFeatureMap:
            encoding = GlobalDrivePulseEncoding(
                1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
            )
            built = RydbergFeatureMap(ONE_ATOM, encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=1)
            monkeypatch.setattr(built, "_evolve_with", ground)
            return built

        short, long = 2e-10, 1e-8
        assert (halvings(short, self.T), halvings(long, self.T)) == (30, 24)
        edge = math.ceil(2 * long * (math.hypot(self.OMEGA / 2, delta) + gamma / 2))
        plateau = math.ceil(2 * (self.T - long) * (math.hypot(self.OMEGA, delta) + gamma / 2))
        assert edge == 101
        assert 149 * 2**24 < plateau <= 150 * 2**24
        start = 150 * 2**24
        assert start == 2516582400 < 3 * 2**30 == 3221225472
        steps = 2 * start + 2 * (2 * start >> 24)
        assert steps == 5033165400
        line = self.EPS * steps
        assert Fraction(line) == Fraction(629145675, 2**49)
        short_steps = 3 * (2**31 + 4)
        assert Fraction(self.EPS * short_steps) == Fraction(1610612739, 2**50)
        assert line < 1.2e-6 < self.EPS * short_steps

        self.assert_refused(
            feature_map(short),
            target,
            1.2e-6,
            tau=short,
            p=30,
            steps=short_steps,
            start=3 * 2**30,
            floor_steps=2**31 + 4,
        )
        assert runs == []
        assert feature_map(long).step_count([[0.3]], tol=1.2e-6, target=target) == 2 * start
        assert runs == [start, 2 * start]
        runs.clear()
        assert self.EPS * (2**25 + 4) < 1e-7
        for tol in (math.nextafter(line, 0.0), 1e-7):
            self.assert_refused(
                feature_map(long),
                target,
                tol,
                tau=long,
                p=24,
                steps=steps,
                start=start,
                floor_steps=2**25 + 4,
            )
        assert runs == []

    def test_no_edge_length_keeps_the_p_30_map_at_tol_1e_minus_7(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        #832's second case: the map above at ``tol = 1e-7``, below both
        lines of the ``2e-10`` µs edge.  Every segment of positive length
        has ``2^p_k τ_k > T/2`` (``p_k`` is the largest ``p`` with
        ``2^p τ_k <= T``), so::

            n₀ >= c_k 2^p_k >= 2^(p_k + 1) τ_k (W_k + γ/2) > T γ/2 = 1.25e9

        at any edge length, and without readout times the chain read last
        lasts ``T + t_ramp >= T``, so ``S(2n₀) = Σ_k 2n₀ / 2^p_k >= 2n₀``
        (``2^p_k <= T / τ_k``) and ``ε S(2n₀) > ε T γ ≈ 5.55e-7``, above
        ``1e-7``.  Checked on an edge at the top, the middle and near the
        bottom of every band ``p = 0 … 30`` (the triangle ``t_ramp = T``
        among them): each is refused before any run, with the ``n₀`` and
        ``S(2n₀)`` its message names above those bounds.  The bound is on
        ``n₀``, and the rounding counts the chain read last: one readout time
        at ``2 t_ramp``, the program of the two edges alone, leaves
        ``n₀ = 3 · 2^30`` but a chain of the two edges,
        ``S(2n₀) = 2 · 6 = 12``, and that map is kept, returning ``2n₀``.
        Every message ends with the advice its durations' line gives, #808's
        where ``ε S(2^(P+1)) > tol`` (the bands ``p = 28`` to ``30``) and
        raising ``tol`` alone elsewhere, and names no other change (#832).
        """
        gamma = 1e10
        bound = Fraction(self.T) * Fraction(gamma) / 2
        assert float(2 * bound * Fraction(self.EPS)) > 1e-7
        closing = "; transform at the map's own n_steps is not affected."
        lengthen = (
            "Lengthen that segment (t_ramp, n_ramp_segments, or readout times further apart) "
            f"or raise tol{closing}"
        )
        raise_tol = f"times 2^p_k is.  Raise tol{closing}"
        lengthened = 0
        for p in range(31):
            for fraction in (1.0, 0.75, 0.51):
                t_ramp = fraction * self.T / 2**p
                assert halvings(t_ramp, self.T) == p
                encoding = GlobalDrivePulseEncoding(
                    1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
                )
                feature_map = RydbergFeatureMap(
                    ONE_ATOM, encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=1
                )
                monkeypatch.setattr(feature_map, "_evolve_with", self.no_run)
                with pytest.raises(RuntimeError, match="does not see it") as info:
                    feature_map.step_count([[0.3]], tol=1e-7)
                message = str(info.value)
                found = re.search(r"the start is n₀ = (\d+),", message)
                assert found is not None
                start = int(found[1])
                found = re.search(rf"2n₀ = {2 * start}, which takes (\d+) solver steps", message)
                assert found is not None
                steps = int(found[1])
                assert start > bound
                assert steps >= 2 * start
                # the advice follows the durations' line and names nothing else (#832)
                found = re.search(r"the chain takes (\d+) solver steps, a rounding", message)
                assert found is not None
                if self.EPS * int(found[1]) > 1e-7:
                    assert message.endswith(lengthen)
                    lengthened += 1
                else:
                    assert message.endswith(raise_tol)
        # #808's advice in the bands p = 28 to 30 alone: from p = 2 on the edge sets P = p
        # and the plateau, longer than T/2, has p = 0, so S(2^(p+1)) = 2^(p+1) + 4; below
        # p = 2, P <= 2 and S(2^(P+1)) is a few steps
        assert self.EPS * (2**28 + 4) < 1e-7 < self.EPS * (2**29 + 4)
        assert lengthened == 3 * 3

        t_ramp = 2e-10
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
        )
        runs: list[int | None] = []

        def ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            rho = torch.zeros(delta.shape[0], 1, 2, 2, dtype=C128)
            rho[..., 0, 0] = 1.0
            return rho

        two_edges = RydbergFeatureMap(
            ONE_ATOM,
            encoding,
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=1,
            readout_times=(2 * t_ramp,),
        )
        monkeypatch.setattr(two_edges, "_evolve_with", ground)
        assert self.EPS * 12 < 1e-7
        assert two_edges.step_count([[0.3]], tol=1e-7) == 2 * 3 * 2**30
        assert runs == [3 * 2**30, 2 * 3 * 2**30]

    @pytest.mark.slow
    def test_a_short_edge_below_the_line_keeps_its_count(self) -> None:
        """
        The docstring's edge of ``1e-5`` µs (``p = 14``): ``n₀ = 2^14``, as the
        plateau needs ``c ≈ 12``, and ``S(2n₀) = 2^15 + 2 · 2``, so
        ``ε S ≈ 7.3e-12`` is far below ``tol = 1e-6``.  The real doubling
        runs, and the estimate at ``2n₀`` already meets ``tol``.
        """
        t_ramp = 1e-5
        encoding = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=t_ramp, n_ramp_segments=1
        )
        p = halvings(t_ramp, self.T)
        assert p == 14
        assert self.plateau_count(self.T - t_ramp, 0.3) < 2**p
        assert f"{self.EPS * (2**15 + 4):.2g}" == "7.3e-12"
        assert self.one_atom(encoding).step_count([[0.3]], tol=1e-6) == 2 ** (p + 1) == 32768

    @pytest.mark.slow
    def test_the_rounding_of_a_step_is_of_order_epsilon_and_unseen_by_the_estimate(
        self,
    ) -> None:
        """
        The measurement behind the line: one atom, ``Ω = 4π``, ``ΩT = π``,
        ``γ = Ω``, ``Δ = √3 σ(x) Ω`` for seven ``x``, at ``n = 2^18`` steps.
        The splitting's own error there is ``a/n²``, ``a`` read off the
        error at ``2^10`` steps, where rounding is negligible: below a
        twentieth of the error at ``2^18``, so what is left of the error
        against :func:`liouvillian_reference` is rounding.  It is of order
        ``n ε`` (0.24 to 1.20 times it when recorded), and the two-run
        estimate from ``2^17`` and ``2^18`` steps is a fraction of it (0.020
        to 0.33): the estimate does not see rounding.  The bounds asserted
        are wider than the recorded figures, which depend on the platform's
        arithmetic.
        """
        omega = self.OMEGA
        x = torch.tensor([[-2.0], [-1.0], [0.0], [0.3], [0.4], [1.0], [2.0]], dtype=F64)
        h = rydberg_hamiltonian(
            ONE_ATOM, omega, math.sqrt(3) * omega * torch.sigmoid(x), c6=DEFAULT_C6
        )
        exact = readout(
            torch.stack([liouvillian_reference(hk, self.T, omega) for hk in h]), pairs=True
        )

        def error_at(steps: int) -> torch.Tensor:
            features = readout(evolve(h, self.T, gamma=omega, n_steps=steps), pairs=True)
            return (features - exact).abs().amax(dim=-1)

        n = 2**18
        splitting = error_at(2**10) * (2**10 / n) ** 2  # a / n², a = error · n² at 2^10
        coarse = readout(evolve(h, self.T, gamma=omega, n_steps=n // 2), pairs=True)
        fine = readout(evolve(h, self.T, gamma=omega, n_steps=n), pairs=True)
        error = (fine - exact).abs().amax(dim=-1)
        assert (splitting < error / 20).all()
        estimate = (coarse - fine).abs().amax(dim=-1) / 3
        ratio = error / (n * self.EPS)
        assert 0.1 <= ratio.min().item() and ratio.max().item() <= 2.0
        assert ratio.max().item() >= 0.5  # it reaches the order of n ε
        assert (estimate < error / 2).all()


class TestTheThreeStepCountsRefuseAStartPastTheLine:
    """
    :func:`step_count`, ``AnalogRydbergLayer.step_count`` and
    ``RydbergFeatureMap.step_count`` refuse alike, before their first run, a
    start ``n₀`` whose ``ε S(2n₀)`` is above ``tol`` (#815): ``ε = 2^-52``
    the rounding of a solver step and ``S(n)`` the solver steps of their own
    run at ``n``, ``n`` for the one segment of ``step_count`` and of a map
    with no ramp and no jitter, ``K n`` for the layer's ``K`` segments.

    The case of #815 has no short segment: two atoms 0.5 µm apart,
    ``T = 1`` µs, ``Ω = γ = 4π``, ``x = 0.3``, where the spread
    ``W ≈ V = C6/0.5⁶`` alone sets ``n₀ = ceil(2T (W + 2γ/2)) = 693816475``,
    with ``W`` from a Hamiltonian built here with numpy.  The layer is given
    the same Hamiltonian: segments of ``T``, its constructor's pulse at
    ``Ω_max = 2Ω`` (``Ω_k = Ω_max σ(0) = Ω``, ``Δ_k = Δ_max tanh(0) = 0``,
    ``φ_k = 0``), and the map's ``Δ_max`` as ``local_detuning_max``.  Every
    solver is replaced by one that records the count it is asked for and
    returns ``|gg⟩⟨gg|`` (an estimate of 0), so a kept start returns ``2n₀``
    after the runs at ``n₀`` and ``2n₀``, and a refused one runs nothing.
    """

    OMEGA = 4.0 * math.pi
    T = 1.0
    EPS = 2.0**-52  # float64's machine epsilon, the rounding of a step
    #: #815's figure, checked against the numpy Hamiltonian in :meth:`numpy_start`.
    START = 693816475
    COUNTS = ["step_count", "layer", "map"]

    register = AtomRegister.chain(2, 0.5)
    encoding = PulseEncoding(2, omega=OMEGA, t=T)
    x = torch.tensor([[0.3, 0.3]], dtype=F64)

    def numpy_start(self, gamma: float | None = None) -> int:
        """``n₀ = ceil(2T (W + 2γ/2))``, ``γ = Ω`` unless given, ``W`` of :meth:`numpy_spread`."""
        gamma = self.OMEGA if gamma is None else gamma
        return math.ceil(2 * self.T * (self.numpy_spread() + 2 * gamma / 2))

    def numpy_spread(self) -> float:
        """``W``, the spread of ``Ω/2 (X₁ + X₂) − Δ₁n₁ − Δ₂n₂ + V n₁n₂``, in rad/µs."""
        delta = math.sqrt(3) * self.OMEGA / (1 + math.exp(-0.3))  # Δ_max σ(0.3), Δ_max = √3 Ω
        x_gate, n_gate, eye = np.array([[0, 1], [1, 0]]), np.diag([0.0, 1.0]), np.eye(2)
        h = (
            self.OMEGA / 2 * (np.kron(x_gate, eye) + np.kron(eye, x_gate))
            - delta * (np.kron(n_gate, eye) + np.kron(eye, n_gate))
            + DEFAULT_C6 / 0.5**6 * np.kron(n_gate, n_gate)
        )
        energies = np.linalg.eigvalsh(h)
        return float(energies[-1] - energies[0])

    @staticmethod
    def ground(batch: int, *times: int) -> torch.Tensor:
        """``|gg⟩⟨gg|`` for ``batch`` samples (and ``times`` readout times)."""
        rho = torch.zeros(batch, *times, 4, 4, dtype=C128)
        rho[..., 0, 0] = 1.0
        return rho

    def count(
        self,
        which: str,
        monkeypatch: pytest.MonkeyPatch,
        tol: float,
        target: Literal["features", "state"],
        runs: list[int | None],
        *,
        n_segments: int = 1,
    ) -> int:
        """The count ``which`` returns for #815's case, its solver recording into ``runs``."""

        def evolve_ground(h: torch.Tensor, t: float, **kwargs: object) -> torch.Tensor:
            runs.append(kwargs["n_steps"])  # type: ignore[arg-type]
            return self.ground(h.shape[0])

        if which == "step_count":
            monkeypatch.setattr(lindblad, "evolve", evolve_ground)
            hamiltonians = rydberg_hamiltonian(
                self.register, self.OMEGA, self.encoding.detunings(self.x), c6=DEFAULT_C6
            )
            return step_count(hamiltonians, self.T, gamma=self.OMEGA, tol=tol, target=target)
        if which == "layer":
            monkeypatch.setattr(analog_rydberg, "evolve", evolve_ground)
            layer = AnalogRydbergLayer(
                2,
                n_segments,
                register=self.register,
                omega_max=2 * self.OMEGA,
                local_detuning_max=self.encoding.get_config()["delta_max"],
                segment_duration=self.T,
                gamma=self.OMEGA,
                n_steps=1,
            )
            return layer.step_count(self.x, tol=tol, target=target)
        feature_map = RydbergFeatureMap(
            self.register, self.encoding, c6=DEFAULT_C6, gamma=self.OMEGA, n_steps=1
        )

        def evolve_with_ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            return self.ground(delta.shape[0], 1)

        monkeypatch.setattr(feature_map, "_evolve_with", evolve_with_ground)
        return feature_map.step_count(self.x, tol=tol, target=target)

    def refusal(
        self,
        which: str,
        monkeypatch: pytest.MonkeyPatch,
        tol: float,
        target: Literal["features", "state"],
        *,
        n_segments: int = 1,
    ) -> str:
        """The message of the refusal, asserted to come before any run."""
        runs: list[int | None] = []
        with pytest.raises(RuntimeError, match="the two-run estimate does not see it") as info:
            self.count(which, monkeypatch, tol, target, runs, n_segments=n_segments)
        assert runs == []
        return str(info.value)

    def test_the_start_is_that_of_the_issue(self) -> None:
        start = self.numpy_start()
        assert start == self.START
        assert f"{self.EPS * 2 * start:.2g}" == "3.1e-07"  # #815: ε · 2n₀ = 3.1e-7

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("which", COUNTS)
    def test_the_spread_case_is_refused_by_all_three_alike(
        self,
        monkeypatch: pytest.MonkeyPatch,
        which: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        At ``tol = 1e-9`` all three refuse, naming ``n₀``, ``2n₀``, its
        ``S(2n₀) = 2n₀`` solver steps and ``ε S(2n₀) = 3.08e-7``, and advise
        raising ``tol``: the spread set ``n₀``, not a short segment.
        """
        start = self.numpy_start()
        message = self.refusal(which, monkeypatch, 1e-9, target)
        assert "tol=1e-09" in message
        assert f"n₀ = {start}" in message
        assert f"2n₀ = {2 * start}" in message
        assert f"{2 * start} solver steps" in message
        assert f"is {self.EPS * 2 * start:.3g}, above tol" in message
        assert "is 3.08e-07, above tol" in message
        assert "raise tol" in message.lower()
        assert "Lengthen" not in message

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("which", COUNTS)
    def test_the_line_is_one_float_wide(
        self,
        monkeypatch: pytest.MonkeyPatch,
        which: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        At ``tol = ε · 2n₀`` (exact: ``2n₀ < 2^53``) the start is kept and
        ``2n₀`` comes back after the runs at ``n₀`` and ``2n₀``; one float
        below it the start is refused before any run.
        """
        start = self.numpy_start()
        line = self.EPS * 2 * start
        runs: list[int | None] = []
        assert self.count(which, monkeypatch, line, target, runs) == 2 * start
        assert runs == [start, 2 * start]
        message = self.refusal(which, monkeypatch, math.nextafter(line, 0.0), target)
        assert f"n₀ = {start}" in message

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_no_smaller_gamma_keeps_the_spread_case_at_tol_1e_minus_7(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        #832: ``n₀ = ceil(2T (W + 2γ/2))`` does not rise as γ falls (``W``
        does not depend on γ), but the map of #815's case is refused at
        ``tol = 1e-7`` at every ``0 < γ <= 0.39`` rad/µs too.  With the
        numpy ``W``, ``693816449 < 2TW`` and ``2T (W + 0.39) <= 693816450``,
        so ``n₀ = 693816450`` throughout (``693816475`` at ``γ = 4π``) and
        ``ε S(2n₀) = 693816450/2^51 ≈ 3.08e-7``, exact (``2n₀ < 2^53``).
        Checked at both ends, ``γ = 1e-6`` and ``0.39``: refused before any
        run, with a message that advises raising ``tol`` and nothing else.
        """
        spread = self.numpy_spread()
        start = 693816450
        assert 693816449 < 2 * self.T * spread
        assert 2 * self.T * (spread + 0.39) <= start
        assert start < self.START
        assert Fraction(self.EPS * 2 * start) == Fraction(start, 2**51)
        assert self.EPS * 2 * start > 1e-7
        runs: list[int | None] = []

        def evolve_with_ground(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            runs.append(n_steps)
            return self.ground(delta.shape[0], 1)

        for gamma in (1e-6, 0.39):
            assert self.numpy_start(gamma) == start
            feature_map = RydbergFeatureMap(
                self.register, self.encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=1
            )
            monkeypatch.setattr(feature_map, "_evolve_with", evolve_with_ground)
            with pytest.raises(RuntimeError, match="the two-run estimate does not see it") as info:
                feature_map.step_count(self.x, tol=1e-7, target=target)
            assert runs == []
            message = str(info.value)
            assert f"the start is n₀ = {start}," in message
            assert f"2n₀ = {2 * start}, which takes {2 * start} solver steps" in message
            assert "is 3.08e-07, above tol" in message
            assert message.endswith(
                "times 2^p_k is.  Raise tol; transform at the map's own n_steps is not affected."
            )

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_map_is_step_count_of_its_hamiltonians_at_and_past_the_line(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        The documented identity, with no ramp and no jitter the map's count
        is ``step_count`` of its Hamiltonians, holds refusals included: at
        the line both return the same count after the same runs, and one
        float below it and at ``tol = 1e-9`` both refuse, naming the same
        ``n₀``, ``2n₀`` and rounding.
        """
        start = self.numpy_start()
        line = self.EPS * 2 * start
        by_map: list[int | None] = []
        by_step_count: list[int | None] = []
        assert self.count("map", monkeypatch, line, target, by_map) == self.count(
            "step_count", monkeypatch, line, target, by_step_count
        )
        assert by_map == by_step_count == [start, 2 * start]
        figures = re.compile(r"\b2?n₀ = \d+|is [0-9.e+-]+, above tol")
        for tol in (math.nextafter(line, 0.0), 1e-9):
            from_map = figures.findall(self.refusal("map", monkeypatch, tol, target))
            from_step_count = figures.findall(self.refusal("step_count", monkeypatch, tol, target))
            assert from_map == from_step_count
            assert set(from_map) == {
                f"n₀ = {start}",
                f"2n₀ = {2 * start}",
                f"is {self.EPS * 2 * start:.3g}, above tol",
            }

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_layer_counts_the_steps_of_all_its_segments(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        Three equal segments: ``n₀`` is that of one, and the chain takes
        ``S(n) = 3n`` solver steps, so the line is at ``tol = ε · 3 · 2n₀``,
        three times that of one segment.  At it the count is ``2n₀``, each
        run evolving all three segments; one float below it, and at one
        segment's line, the start is refused, naming ``3 · 2n₀`` steps.
        """
        start = self.numpy_start()
        steps = 3 * 2 * start
        line = self.EPS * steps
        runs: list[int | None] = []
        assert self.count("layer", monkeypatch, line, target, runs, n_segments=3) == 2 * start
        assert runs == [start] * 3 + [2 * start] * 3
        for tol in (math.nextafter(line, 0.0), self.EPS * 2 * start):
            message = self.refusal("layer", monkeypatch, tol, target, n_segments=3)
            assert f"n₀ = {start} steps per segment" in message
            assert f"2n₀ = {2 * start}, which takes {steps} solver steps over the 3" in message
            assert f"is {line:.3g}, above tol" in message


class TestTheDoublingStopsAtTheLine:
    """
    The doubling of all three counts stops at the line (#818): after a count
    ``n`` whose estimate is above ``tol``, it raises a ``RuntimeError``
    before the run at ``2n`` when ``ε S(2n) > tol``, ``ε = 2^-52`` and ``S``
    the solver steps of their own run (on the map's chain read last),
    instead of trying ``2n``.  A start
    below the line had doubled past it: #818's case is a map with a ramp
    edge of ``0.9 T/2^20`` µs (``p = 20``) at ``tol = 1e-9``.

    Every solver is replaced by one whose features are a pure splitting
    error, ``F_n = a/n²``: the state ``diag(1 − a/n², a/n²)`` of one atom,
    whose ``⟨n⟩`` is ``a/n²`` and whose trace distance from the run at
    ``2n`` is ``(3/4) a/n²``.  With either target the estimate at ``2n`` is
    a third of that, ``a/(2n)²``, a quarter of the one before, so the check
    of a falling estimate never fires.  What comes back is worked out by
    :meth:`expected` with exact fractions from the rule as the docstrings
    state it, with ``S`` typed in from the segments (:meth:`solver_steps`).

    One atom, ``Ω = 4π``, ``T = π/Ω``, ``x = 0.3``, so ``Δ = √3 σ(0.3) Ω``
    and ``W = √(Ω² + Δ²)``.  ``γ = 1e5`` rad/µs sets
    ``n₀ = ceil(2T (W + γ/2)) = 25009`` for ``step_count``, the square map
    and the layer (each of its three segments lasts ``T`` with the same
    Hamiltonian), so that ``a/n₀²`` stays far below 1 with ``n₀`` a few
    doublings below the line.  The ramped map is #818's, where the edge
    sets ``n₀ = 2^20``.
    """

    OMEGA = 4.0 * math.pi
    T = math.pi / OMEGA
    X = 0.3
    GAMMA = 1e5
    TOL = 1e-9
    #: ``ε``, float64's machine epsilon, the rounding of a solver step.
    EPS = Fraction(1, 2**52)
    T_RAMP = 0.9 * T / 2**20
    CASES = ["step_count", "layer", "map", "ramped map"]
    #: Where each message counts ``S``, as the start's message of #815 does.
    CHAIN = {
        "step_count": "",
        "layer": " over the 3 segments",
        "map": " on the chain read last",
        "ramped map": " on the chain read last",
    }

    def start(self, which: str, gamma: float) -> int:
        """``n₀``: ``2^20`` from the ramped map's edge, else ``ceil(2T (W + γ/2))``."""
        if which == "ramped map":
            return 2**20
        delta = math.sqrt(3) * self.OMEGA / (1 + math.exp(-self.X))
        return math.ceil(2 * self.T * (math.hypot(self.OMEGA, delta) + gamma / 2))

    @staticmethod
    def solver_steps(which: str, n: int) -> int:
        """
        ``S(n)`` at a count ``n`` the doubling tries: ``n`` for one segment,
        ``3n`` for the layer's three, and for the ramped map ``n`` on the
        plateau (``p = 0``) and ``n/2^20`` on each edge (``n`` a multiple of
        ``2^20``).
        """
        if which == "layer":
            return 3 * n
        if which == "ramped map":
            assert n % 2**20 == 0
            return n + 2 * (n // 2**20)
        return n

    def expected(
        self, which: str, start: int, a: Fraction, tol: Fraction, *, line: bool = True
    ) -> tuple[int | None, list[int]]:
        """
        The count that comes back (``None`` for a stop at the line) and the
        counts run, from ``n₀`` on, in exact fractions: the estimate at
        ``2n`` is ``a/(2n)²``; ``line=False`` is the doubling before #818.
        """
        assert self.EPS * self.solver_steps(which, 2 * start) <= tol  # the start is kept
        runs, count = [start], 2 * start
        while True:
            runs.append(count)
            if a / count**2 <= tol:
                return count, runs
            if line and self.EPS * self.solver_steps(which, 2 * count) > tol:
                return None, runs
            count *= 2

    def last_below(self, which: str, start: int, tol: Fraction) -> int:
        """The largest count ``2^k n₀`` (``k >= 1``) with ``ε S <= tol``: one doubling below."""
        count = 2 * start
        while self.EPS * self.solver_steps(which, 2 * count) <= tol:
            count *= 2
        return count

    @staticmethod
    def state(a: float, n_steps: int, *batch: int) -> torch.Tensor:
        """``diag(1 − a/n², a/n²)`` of one atom, with leading axes ``batch``."""
        rho = torch.zeros(*batch, 2, 2, dtype=C128)
        rho[..., 0, 0] = 1.0 - a / n_steps**2
        rho[..., 1, 1] = a / n_steps**2
        return rho

    def count(
        self,
        which: str,
        monkeypatch: pytest.MonkeyPatch,
        a: float,
        tol: float,
        target: Literal["features", "state"],
        runs: list[int],
        *,
        gamma: float = GAMMA,
    ) -> int:
        """The count ``which`` returns, its solver giving ``F_n = a/n²`` and recording ``runs``."""
        x = torch.tensor([[self.X]], dtype=F64)
        encoding = PulseEncoding(1, omega=self.OMEGA, t=self.T)

        def evolve_stub(h: torch.Tensor, t: float, **kwargs: object) -> torch.Tensor:
            n_steps = kwargs["n_steps"]
            assert isinstance(n_steps, int)
            runs.append(n_steps)
            return self.state(a, n_steps, h.shape[0])

        if which == "step_count":
            monkeypatch.setattr(lindblad, "evolve", evolve_stub)
            h = rydberg_hamiltonian(ONE_ATOM, self.OMEGA, encoding.detunings(x), c6=DEFAULT_C6)
            return step_count(h, self.T, gamma=gamma, tol=tol, target=target)
        if which == "layer":
            monkeypatch.setattr(analog_rydberg, "evolve", evolve_stub)
            layer = AnalogRydbergLayer(
                1,
                3,
                register=ONE_ATOM,
                omega_max=2 * self.OMEGA,
                local_detuning_max=encoding.get_config()["delta_max"],
                segment_duration=self.T,
                gamma=gamma,
                n_steps=1,
            )
            return layer.step_count(x, tol=tol, target=target)
        if which == "ramped map":
            pulse: PulseEncoding | GlobalDrivePulseEncoding = GlobalDrivePulseEncoding(
                1, omega=self.OMEGA, levels=None, t_ramp=self.T_RAMP, n_ramp_segments=1
            )
        else:
            pulse = encoding
        feature_map = RydbergFeatureMap(ONE_ATOM, pulse, c6=DEFAULT_C6, gamma=gamma, n_steps=1)

        def evolve_with_stub(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            assert n_steps is not None
            runs.append(n_steps)
            return self.state(a, n_steps, delta.shape[0], 1)

        monkeypatch.setattr(feature_map, "_evolve_with", evolve_with_stub)
        return feature_map.step_count(x, tol=tol, target=target)

    @staticmethod
    def calls(which: str, counts: list[int]) -> list[int]:
        """The solver calls of runs at ``counts``: the layer evolves its three segments each."""
        return [n for n in counts for _ in range(3 if which == "layer" else 1)]

    def stopped(
        self,
        which: str,
        monkeypatch: pytest.MonkeyPatch,
        a: float,
        tol: float,
        target: Literal["features", "state"],
        runs: list[int],
        *,
        gamma: float = GAMMA,
    ) -> str:
        """The message of a stop at the line."""
        with pytest.raises(RuntimeError, match="past the rounding line") as info:
            self.count(which, monkeypatch, a, tol, target, runs, gamma=gamma)
        return str(info.value)

    def assert_names(self, message: str, which: str, last: int, tol: float) -> None:
        """
        The message names the last count tried, its ``S`` and rounding, and
        the next count's ``S`` and rounding, above ``tol``, with ``S``
        counted where the start's message counts it (:attr:`CHAIN`).
        """
        steps, after = self.solver_steps(which, last), self.solver_steps(which, 2 * last)
        chain = self.CHAIN[which]
        assert f"tol={tol:g}" in message
        assert f"the last count tried, {last}, takes {steps} solver steps{chain}, " in message
        assert f"a rounding of {float(self.EPS * steps):.3g}" in message
        assert f"the next, {2 * last}, would take {after} solver steps{chain}, " in message
        assert f"is {float(self.EPS * after):.3g}, above tol" in message
        assert "Raise tol" in message
        # the same advice and closing clause for every caller, and nothing else (#832)
        assert message.endswith(
            f"tries after {last} would be backed, and none is run.  "
            "Raise tol; a run at a given n_steps is not affected."
        )

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_case_of_the_issue_stops_after_the_run_at_2_to_the_22(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        #818's case: the ramped map at ``γ = Ω``, ``tol = 1e-9`` and
        ``a = 1.5 · 4e-9 · 2^46``.  The start is kept, ``ε S(2^21) =
        ε (2^21 + 4) = 4.66e-10``; the estimates at ``2^21``, ``2^22``,
        ``2^23``, ``2^24`` and ``2^25`` are ``9.6e-8``, ``2.4e-8``, ``6e-9``,
        ``1.5e-9`` and ``3.75e-10``, so the doubling before #818 ran at
        ``2^20`` to ``2^25`` and returned ``2^25``, with ``ε S(2^25) =
        ε (2^25 + 64) = 7.45e-9``, seven times ``tol``.  ``2^22`` is the last
        count below the line (``ε (2^22 + 8) = 9.31e-10``; ``2^23`` has
        ``ε (2^23 + 16) = 1.86e-9``): the doubling now stops after its run.
        """
        gamma, tol = self.OMEGA, Fraction(1, 10**9)
        a = 1.5 * 4e-9 * 2**46
        start = self.start("ramped map", gamma)
        assert halvings(self.T_RAMP, self.T) == 20
        assert self.start("map", gamma) < start  # the plateau needs 13
        steps = {k: self.solver_steps("ramped map", 2**k) for k in range(21, 26)}
        assert steps == {
            21: 2**21 + 4,
            22: 2**22 + 8,
            23: 2**23 + 16,
            24: 2**24 + 32,
            25: 2**25 + 64,
        }
        assert f"{float(self.EPS * steps[21]):.3g}" == "4.66e-10"
        assert f"{float(self.EPS * steps[25]):.3g}" == "7.45e-09"
        assert self.EPS * steps[22] <= tol < self.EPS * steps[23]
        before = self.expected("ramped map", start, Fraction(a), tol, line=False)
        assert before == (2**25, [2**k for k in range(20, 26)])
        assert self.expected("ramped map", start, Fraction(a), tol) == (
            None,
            [2**20, 2**21, 2**22],
        )
        runs: list[int] = []
        message = self.stopped("ramped map", monkeypatch, a, 1e-9, target, runs, gamma=gamma)
        assert runs == [2**20, 2**21, 2**22]
        self.assert_names(message, "ramped map", 2**22, 1e-9)
        assert "the two-run estimate is 2.4e-08 at 4194304 steps" in message
        assert "is 1.86e-09, above tol" in message

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("which", CASES)
    def test_one_doubling_below_the_line_returns_and_past_it_stops(
        self,
        monkeypatch: pytest.MonkeyPatch,
        which: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        ``L``, the last count below the line at ``tol = 1e-9``: ``a = (3/4)
        tol L²`` puts the estimate at ``L`` at ``(3/4) tol`` and at ``L/2``
        at ``3 tol``, so ``L`` comes back after the runs from ``n₀`` to
        ``L``.  Four times that ``a`` moves every estimate up by 4, so the
        doubling before #818 would return ``2L``, past the line; now it
        stops after the run at ``L``, without running ``2L``.
        """
        tol = Fraction(1, 10**9)
        start = self.start(which, self.GAMMA)
        last = self.last_below(which, start, tol)
        assert self.EPS * self.solver_steps(which, last) <= tol
        assert self.EPS * self.solver_steps(which, 2 * last) > tol
        assert last >= 4 * start  # a few doublings
        counts = [start * 2**k for k in range(last.bit_length() - start.bit_length() + 1)]
        assert counts[-1] == last
        kept = 0.75 * 1e-9 * last**2
        assert self.expected(which, start, Fraction(kept), tol) == (last, counts)
        runs: list[int] = []
        assert self.count(which, monkeypatch, kept, 1e-9, target, runs) == last
        assert runs == self.calls(which, counts)

        past = 4 * kept
        assert self.expected(which, start, Fraction(past), tol, line=False) == (
            2 * last,
            [*counts, 2 * last],
        )
        assert self.expected(which, start, Fraction(past), tol) == (None, counts)
        runs.clear()
        message = self.stopped(which, monkeypatch, past, 1e-9, target, runs)
        assert runs == self.calls(which, counts)
        self.assert_names(message, which, last, 1e-9)

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("which", CASES)
    def test_the_line_is_one_float_wide(
        self,
        monkeypatch: pytest.MonkeyPatch,
        which: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        ``L′ = 2L``, the first count past the line at ``1e-9``, and
        ``tol = ε S(L′)``, exact as a float (``S(L′) < 2^53``).  With
        ``a = tol L′²/2`` the estimate at ``L′`` is ``tol/2`` and at ``L``
        ``2 tol``: at that ``tol`` ``L′`` comes back after its run, and one
        float below it the doubling stops after the run at ``L``.
        """
        start = self.start(which, self.GAMMA)
        past = 2 * self.last_below(which, start, Fraction(1, 10**9))
        line = self.EPS * self.solver_steps(which, past)
        assert self.solver_steps(which, past) < 2**53
        tol = float(line)
        assert Fraction(tol) == line
        below = math.nextafter(tol, 0.0)
        a = tol * past**2 / 2
        counts = [start * 2**k for k in range(past.bit_length() - start.bit_length() + 1)]
        assert self.expected(which, start, Fraction(a), line) == (past, counts)
        assert self.expected(which, start, Fraction(a), Fraction(below)) == (None, counts[:-1])
        runs: list[int] = []
        assert self.count(which, monkeypatch, a, tol, target, runs) == past
        assert runs == self.calls(which, counts)
        runs.clear()
        message = self.stopped(which, monkeypatch, a, below, target, runs)
        assert runs == self.calls(which, counts[:-1])
        self.assert_names(message, which, past // 2, below)

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_square_map_stops_as_step_count_of_its_hamiltonians_does(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        The documented identity holds at the doubling's line too: with no
        ramp and no jitter the map and ``step_count`` run the same counts
        and stop with the same message, the same figures included, except
        that the map's says where it counts them, as its start's does.
        """
        start = self.start("map", self.GAMMA)
        last = self.last_below("map", start, Fraction(1, 10**9))
        a = 3 * 1e-9 * last**2
        by_map: list[int] = []
        by_step_count: list[int] = []
        from_map = self.stopped("map", monkeypatch, a, 1e-9, target, by_map)
        from_step_count = self.stopped("step_count", monkeypatch, a, 1e-9, target, by_step_count)
        assert from_step_count.count("solver steps,") == 2
        assert from_map == from_step_count.replace(
            "solver steps,", "solver steps on the chain read last,"
        )
        assert by_map == by_step_count
        assert by_map[-1] == last

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("several", ["readout times", "jitter"])
    def test_the_map_counts_s_on_the_chain_read_last(
        self,
        monkeypatch: pytest.MonkeyPatch,
        several: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        #818's ramped map with a run of more than one chain: read at ``T/2``
        and ``T``, or with three jitter registers.  Read at two times, the
        plateau is two pieces of about ``T/2`` (``p = 1``), so the chain
        read last takes ``S(n) = n/2^20 + n/2 + n/2 + n/2^20``, as without
        readout times, and the falling edge is evolved again after the first
        read, ``n/2^20`` more in all; three registers are three chains of
        ``S(n)`` each.  The run at ``2^22`` thus takes ``2^22 + 12`` or
        ``3 (2^22 + 8)`` solver steps in all, but the rounding is counted on
        the one chain, ``2^22 + 8``: the doubling stops after the same runs
        as in #818's case, and the message says where it counts ``S``.
        """
        gamma, a = self.OMEGA, 1.5 * 4e-9 * 2**46
        assert halvings(self.T / 2 - self.T_RAMP, self.T) == 1
        assert halvings((self.T - self.T_RAMP) - (self.T / 2 - self.T_RAMP), self.T) == 1
        options: dict[str, Any] = (
            {"readout_times": (self.T / 2, self.T)}
            if several == "readout times"
            else {"position_jitter": 0.01, "jitter_samples": 3, "jitter_seed": 818}
        )
        pulse = GlobalDrivePulseEncoding(
            1, omega=self.OMEGA, levels=None, t_ramp=self.T_RAMP, n_ramp_segments=1
        )
        feature_map = RydbergFeatureMap(
            ONE_ATOM, pulse, c6=DEFAULT_C6, gamma=gamma, n_steps=1, **options
        )
        segment_steps: list[int] = []

        def evolve_stub(h: torch.Tensor, t: float, **kwargs: object) -> torch.Tensor:
            n_steps = kwargs["n_steps"]
            assert isinstance(n_steps, int)
            segment_steps.append(n_steps)
            return self.state(0.0, 1, *h.shape[:-2])

        monkeypatch.setattr("hqnn_forge.rydberg.feature_map.evolve", evolve_stub)
        real = feature_map._evolve_with
        runs: list[int] = []
        totals: dict[int, int] = {}

        def evolve_with_stub(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            assert n_steps is not None
            segment_steps.clear()
            reads = real(delta, n_steps).shape[1]
            runs.append(n_steps)
            totals[n_steps] = sum(segment_steps)
            return self.state(a, n_steps, delta.shape[0], reads)

        monkeypatch.setattr(feature_map, "_evolve_with", evolve_with_stub)
        x = torch.tensor([[self.X]], dtype=F64)
        with pytest.raises(RuntimeError, match="past the rounding line") as info:
            feature_map.step_count(x, tol=1e-9, target=target)
        assert runs == [2**20, 2**21, 2**22]
        chain = {n: self.solver_steps("ramped map", n) for n in runs}
        if several == "readout times":
            assert totals == {n: chain[n] + n // 2**20 for n in runs}
        else:
            assert totals == {n: 3 * chain[n] for n in runs}
        self.assert_names(str(info.value), "ramped map", 2**22, 1e-9)

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("which", CASES)
    def test_raising_tol_to_the_last_estimate_returns_the_last_count(
        self,
        monkeypatch: pytest.MonkeyPatch,
        which: str,
        target: Literal["features", "state"],
    ) -> None:
        """
        ``step_count``'s docstring: raising ``tol`` to the last estimate
        returns that count or an earlier one.  With ``a = 3 tol L²`` the
        doubling stops after the run at ``L`` (as in
        :meth:`test_one_doubling_below_the_line_returns_and_past_it_stops`),
        whose estimate is ``3 tol``, the one before it ``12 tol``.  At
        ``tol`` equal to that estimate as the code computed it, ``L`` comes
        back after the same runs.
        """
        start = self.start(which, self.GAMMA)
        last = self.last_below(which, start, Fraction(1, 10**9))
        a = 3 * 1e-9 * last**2
        counts = [start * 2**k for k in range(last.bit_length() - start.bit_length() + 1)]
        estimates: list[float] = []
        real = lindblad._doubling

        def recording(
            start: int, estimate: Callable[[int], float], tol: float, **kwargs: Any
        ) -> int:
            def recorded(n: int) -> float:
                estimates.append(estimate(n))
                return estimates[-1]

            return real(start, recorded, tol, **kwargs)

        monkeypatch.setattr(lindblad, "_doubling", recording)
        runs: list[int] = []
        message = self.stopped(which, monkeypatch, a, 1e-9, target, runs)
        assert runs == self.calls(which, counts)
        assert estimates[-1] == pytest.approx(3e-9, rel=1e-9)
        assert f"the two-run estimate is {estimates[-1]:.3g} at {last} steps" in message
        runs.clear()
        assert self.count(which, monkeypatch, a, estimates[-1], target, runs) == last
        assert runs == self.calls(which, counts)

    def test_a_falling_estimate_is_checked_before_the_line(self) -> None:
        """
        ``_doubling`` directly, with ``S(n) = 2^40 n``, so ``ε S(n) = n/4096``
        and at ``tol = 1e-3`` the counts 2 and 4 are below the line and 8 is
        past it.  An estimate at 4 that has not fallen by 2 is reported as
        such; one that has is stopped at the line; one at most ``tol``
        returns 4.  The estimate for 8 (``estimate(4)``) is never asked for.
        """
        tol = 1e-3
        asked: list[int] = []
        for at_four, raised in ((0.6, "stopped falling"), (0.25, "past the rounding line")):
            asked.clear()

            def estimate(n: int, at_four: float = at_four) -> float:
                asked.append(n)
                return {1: 1.0, 2: at_four}[n]

            with pytest.raises(RuntimeError, match=raised) as info:
                lindblad._doubling(1, estimate, tol, solver_steps=lambda n: 2**40 * n, chain="")
            assert asked == [1, 2]
            if raised == "past the rounding line":
                assert "the last count tried, 4, takes 4398046511104 solver steps" in str(
                    info.value
                )
                assert "the next, 8, would take 8796093022208 solver steps" in str(info.value)
        kept = {1: 1.0, 2: 5e-4}.__getitem__
        assert lindblad._doubling(1, kept, tol, solver_steps=lambda n: 2**40 * n, chain="") == 4


class TestStepCountRefusesANonFiniteEstimate:
    """
    A non-finite estimate raises a ``RuntimeError`` naming the count (#787)
    instead of returning a count or doubling without end.

    The hand-built states are those of ``test_any_chunk_can_set_the_count``
    with ``a = 0.01`` for all three samples: ``ρ_n = σ + 0.01 diag(1, −1)/n²``,
    ``σ = 1/2``, so ``ρ_n − ρ_2n = 0.0075 diag(1, −1)/n²``, ``D(ρ_n, ρ_2n) =
    0.0075/n²`` and the estimate is ``D/3 = 0.0025/n²``.  From ``n₀ = 1`` at
    ``tol = 1e-6`` it first holds at ``n = 64`` (``6.1e-7``; ``n = 32`` gives
    ``2.4e-6``), so 128 comes back.  The populations (the diagonal) have the
    same largest difference, ``0.0075/n²``, so as features they give 128 too.

    One entry of one sample is then made non-finite in every run from
    ``first`` steps on.  The estimate from the runs at ``n`` and ``2n`` is the
    first to see it at ``2n = max(2, first)`` (``first`` a power of 2), which
    the error has to name, and no run beyond that count may be made.  A run
    asked for more than :attr:`MOST_STEPS` fails the test, which would
    otherwise double without end (an ``OverflowError`` after 33 runs before
    #787).  ``first = 128`` puts the NaN into the run whose finite estimate
    returns 128.
    """

    TOL = 1e-6
    #: The largest count a run may be asked for: the finite case needs 128.
    MOST_STEPS = 1024
    #: ``(first, named)``: the NaN from the run at ``first`` steps, the count
    #: the error names.
    FROM = [(1, 2), (16, 16), (128, 128)]

    def hand_built(
        self,
        first: int | None = None,
        *,
        sample: int = 1,
        entry: tuple[int, int] = (0, 0),
        value: complex = math.nan,
    ) -> tuple[Callable[[slice, int], torch.Tensor], list[int]]:
        """``states(chunk, n)`` of the three samples, and the list of the counts it was run at."""
        shape = torch.diag(torch.tensor([1.0, -1.0], dtype=C128))
        runs: list[int] = []

        def states(chunk: slice, n_steps: int) -> torch.Tensor:
            if n_steps > self.MOST_STEPS:
                pytest.fail(f"the doubling went on to {n_steps} steps on a non-finite estimate")
            runs.append(n_steps)
            rho = torch.eye(2, dtype=C128) / 2 + 0.01 * shape / n_steps**2
            rho = rho.expand(3, 2, 2).clone()
            if first is not None and n_steps >= first:
                rho[(sample, *entry)] = torch.tensor(value, dtype=C128)
            return rho[chunk]

        return states, runs

    @staticmethod
    def chunks(chunk_size: int) -> list[slice]:
        return [slice(first, first + chunk_size) for first in range(0, 3, chunk_size)]

    @staticmethod
    def populations(rho: torch.Tensor) -> torch.Tensor:
        """The diagonal of each state, as one row of features per sample."""
        return rho.diagonal(dim1=-2, dim2=-1).real

    @pytest.mark.parametrize("chunk_size", [1, 3], ids=["three chunks", "one chunk"])
    def test_finite_states_give_the_closed_form_count(self, chunk_size: int) -> None:
        states, _ = self.hand_built()
        assert (
            lindblad._chunked_doubling_count(
                1, states, self.chunks(chunk_size), self.TOL, solver_steps=one, chain=""
            )
            == 128
        )
        assert (
            lindblad._doubling_count(
                1,
                lambda n: self.populations(states(slice(None), n)),
                self.TOL,
                solver_steps=one,
                chain="",
            )
            == 128
        )

    @pytest.mark.parametrize(("first", "named"), FROM)
    @pytest.mark.parametrize("sample", [0, 1, 2])
    @pytest.mark.parametrize("entry", [(0, 0), (0, 1)], ids=["diagonal", "off-diagonal"])
    @pytest.mark.parametrize("chunk_size", [1, 3], ids=["three chunks", "one chunk"])
    def test_a_nan_in_one_state_raises(
        self, chunk_size: int, entry: tuple[int, int], sample: int, first: int, named: int
    ) -> None:
        """
        The four rows of #787: three chunks (``max`` dropped the NaN) and one
        (``eigvalsh`` made a diagonal NaN 0, an off-diagonal one doubled
        without end), each with the NaN on and off the diagonal, in any sample.
        """
        states, runs = self.hand_built(first, sample=sample, entry=entry)
        with pytest.raises(RuntimeError, match=rf"not finite at {named} steps"):
            lindblad._chunked_doubling_count(
                1, states, self.chunks(chunk_size), self.TOL, solver_steps=one, chain=""
            )
        assert max(runs) == named

    @pytest.mark.parametrize(("first", "named"), FROM)
    def test_a_nan_feature_raises(self, first: int, named: int) -> None:
        """The feature target, ``_largest_difference``: the NaN doubled without end."""
        states, runs = self.hand_built(first)
        with pytest.raises(RuntimeError, match=rf"not finite at {named} steps"):
            lindblad._doubling_count(
                1,
                lambda n: self.populations(states(slice(None), n)),
                self.TOL,
                solver_steps=one,
                chain="",
            )
        assert max(runs) == named

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, complex(0.0, math.nan)])
    @pytest.mark.parametrize("entry", [(0, 0), (0, 1), (1, 0), (1, 1)])
    @pytest.mark.parametrize("finer", [False, True], ids=["coarse", "fine"])
    def test_the_trace_distance_of_a_non_finite_state_is_nan(
        self, finer: bool, entry: tuple[int, int], value: complex
    ) -> None:
        """``ρ_4 − ρ_8 = 0.01 · (3/64) diag(1, −1)``: ``D = 0.0075/16``, then NaN, never 0."""
        states, _ = self.hand_built()
        coarse, fine = states(slice(None), 4), states(slice(None), 8)
        assert lindblad._largest_trace_distance(coarse, fine) == pytest.approx(
            0.0075 / 16, abs=1e-15
        )
        (fine if finer else coarse)[(1, *entry)] = torch.tensor(value, dtype=C128)
        assert math.isnan(lindblad._largest_trace_distance(coarse, fine))

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("finer", [False, True], ids=["coarse", "fine"])
    def test_the_largest_difference_of_non_finite_features_is_nan(
        self, finer: bool, value: float
    ) -> None:
        """The same populations: ``0.0075/16``, then NaN (an infinity gave ``inf``)."""
        states, _ = self.hand_built()
        coarse = self.populations(states(slice(None), 4))
        fine = self.populations(states(slice(None), 8))
        assert lindblad._largest_difference(coarse, fine) == pytest.approx(0.0075 / 16, abs=1e-15)
        (fine if finer else coarse)[1, 0] = value
        assert math.isnan(lindblad._largest_difference(coarse, fine))

    @pytest.mark.parametrize("named", [named for _, named in FROM])
    @pytest.mark.parametrize("value", [math.nan, math.inf])
    def test_the_loop_raises_on_a_non_finite_estimate(self, value: float, named: int) -> None:
        """
        ``_doubling`` with the closed-form estimate ``0.0025/n²`` at ``2n``
        (128 from ``n₀ = 1``), non-finite from ``2n = named`` on.  An
        infinity first, with ``inf`` as the estimate before it, doubled without
        end; after a finite estimate it was taken for one that stopped falling.
        """
        calls: list[int] = []

        def estimate(n: int) -> float:
            if n > self.MOST_STEPS:
                pytest.fail(f"the doubling went on to {2 * n} steps on a non-finite estimate")
            calls.append(n)
            return value if 2 * n >= named else 0.0025 / n**2

        assert (
            lindblad._doubling(1, lambda n: 0.0025 / n**2, self.TOL, solver_steps=one, chain="")
            == 128
        )
        with pytest.raises(RuntimeError, match=rf"not finite at {named} steps") as raised:
            lindblad._doubling(1, estimate, self.TOL, solver_steps=one, chain="")
        assert "stopped falling" not in str(raised.value)
        assert 2 * calls[-1] == named
        assert calls == [2**j for j in range(len(calls))]

    #: What a run returning a NaN state raises, per target: the state's
    #: estimate is NaN; the features never get one, since ``readout``
    #: refuses the state first (``rho must be finite``), as it did before #787.
    REFUSALS: dict[str, tuple[type[Exception], str]] = {
        "state": (RuntimeError, "not finite at {} steps"),
        "features": (ValueError, "rho must be finite"),
    }

    @pytest.mark.parametrize("target", ["features", "state"])
    def test_step_count_raises_on_a_nan_population(
        self, monkeypatch: pytest.MonkeyPatch, target: Literal["features", "state"]
    ) -> None:
        """
        One resonant atom, ``γ = Ω``, ``ΩT = π``: ``W = Ω`` (energies
        ``±Ω/2``), so ``n₀ = ceil(2 · π/Ω · 3Ω/2) = ceil(3π) = 10``.  The
        solver returns a NaN ``⟨n⟩`` from 40 steps on, so the estimate from
        the runs at 20 and 40 is the first to see it: 40 is named, and no run
        beyond it is made.  Before #787 the state target went on past 40:
        ``eigvalsh`` does not carry a NaN on the diagonal through (here it
        gave finite eigenvalues).  The features are refused by
        ``readout`` at the same run (:attr:`REFUSALS`).
        """
        real_evolve = lindblad.evolve
        runs: list[int] = []

        def poisoned(h: torch.Tensor, t: float, *, gamma: float, n_steps: int) -> torch.Tensor:
            if n_steps > 40:
                pytest.fail(f"step_count went on to {n_steps} steps on a non-finite estimate")
            runs.append(n_steps)
            rho = real_evolve(h, t, gamma=gamma, n_steps=n_steps).clone()
            if n_steps >= 40:
                rho[..., 1, 1] = math.nan
            return rho

        monkeypatch.setattr(lindblad, "evolve", poisoned)
        omega = TestStepCount.OMEGA
        error, message = self.REFUSALS[target]
        with pytest.raises(error, match=message.format(40)):
            step_count(
                single_atom(omega, 0.0),
                math.pi / omega,
                gamma=omega,
                tol=1e-9,
                target=target,
            )
        assert runs == [10, 20, 40]

    def test_step_count_raises_on_features_that_overflow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        The feature target's own ``RuntimeError``: a finite state whose
        features are not, so ``readout`` accepts it and ``_largest_difference``
        sees the infinity.  Two uncoupled resonant atoms, ``H = Ω/2 (X⊗1 +
        1⊗X)`` with energies ``−Ω, 0, 0, Ω``, so ``W = 2Ω``; with ``γ = Ω`` and
        ``T = π/Ω``, ``n₀ = ceil(2T (W + 2γ/2)) = ceil(6π) = 19``.  From 38
        steps on, ``ρ_22 = ρ_33 = 1e308`` (``|rg⟩``, ``|rr⟩``): every entry is
        finite, but ``⟨n_0⟩ = ρ_22 + ρ_33 = 2e308`` is above the largest
        ``float64`` (``1.8e308``) and comes out ``inf``.  The estimate from the
        runs at 19 and 38 is the first to see it, so 38 is named.  Before #787
        that estimate was ``inf`` against a first ``previous`` of ``inf``, and
        the loop doubled without end.
        """
        omega = TestStepCount.OMEGA
        real_evolve = lindblad.evolve
        runs: list[int] = []

        def overflowing(h: torch.Tensor, t: float, *, gamma: float, n_steps: int) -> torch.Tensor:
            if n_steps > 38:
                pytest.fail(f"step_count went on to {n_steps} steps on a non-finite estimate")
            runs.append(n_steps)
            rho = real_evolve(h, t, gamma=gamma, n_steps=n_steps).clone()
            if n_steps >= 38:
                rho[2, 2] = rho[3, 3] = 1e308
                assert bool(torch.isfinite(rho).all())
                assert readout(rho)[0].item() == math.inf
            return rho

        monkeypatch.setattr(lindblad, "evolve", overflowing)
        atom = single_atom(omega, 0.0)
        identity = torch.eye(2, dtype=C128)
        hamiltonian = kron_all([atom, identity]) + kron_all([identity, atom])
        with pytest.raises(RuntimeError, match="not finite at 38 steps"):
            step_count(hamiltonian, math.pi / omega, gamma=omega, tol=1e-9, target="features")
        assert runs == [19, 38]

    @pytest.mark.parametrize("chunk_size", [None, 1], ids=["one chunk", "three chunks"])
    @pytest.mark.parametrize("target", ["features", "state"])
    def test_the_maps_step_count_raises_on_a_nan_population(
        self,
        monkeypatch: pytest.MonkeyPatch,
        target: Literal["features", "state"],
        chunk_size: int | None,
    ) -> None:
        """
        ``RydbergFeatureMap.step_count`` with ramp and jitter, three samples,
        ``ρ_00`` (the population of ``|g…g⟩``) of the last made NaN in every
        run: the estimate at ``2n₀``
        (``n₀`` from the Hamiltonians, typed-in segments) is the first, and it
        is named.  With three chunks the NaN is in the last one.  The features
        are refused by ``readout`` at the first run (:attr:`REFUSALS`).
        """
        maps = TestFeatureMapStepCount()
        case = maps.CASES[-1]
        feature_map, _ = maps.build(case)
        x = torch.tensor([[-1.0, 0.4], [0.3, -0.6], [2.0, 1.5]], dtype=F64)
        start = maps.starting_count(case, feature_map, x)
        bad = feature_map.encoding.detunings(x[2:])
        real = RydbergFeatureMap._evolve_with
        runs: list[int] = []

        def poisoned(
            self: RydbergFeatureMap, delta: torch.Tensor, n_steps: int | None
        ) -> torch.Tensor:
            assert n_steps is not None
            if n_steps > 2 * start:
                pytest.fail(f"step_count went on to {n_steps} steps on a non-finite estimate")
            runs.append(n_steps)
            rho = real(self, delta, n_steps).clone()
            rho[(delta == bad).flatten(1).all(-1), 0, 0] = math.nan
            return rho

        monkeypatch.setattr(RydbergFeatureMap, "_evolve_with", poisoned)
        error, message = self.REFUSALS[target]
        with pytest.raises(error, match=message.format(2 * start)):
            feature_map.step_count(x, tol=1e-6, target=target, chunk_size=chunk_size)
        assert sorted(set(runs)) == ([start, 2 * start] if target == "state" else [start])


def random_density_matrix(n_atoms: int, seed: int) -> torch.Tensor:
    """``A A† / Tr(A A†)`` for a complex Gaussian ``A``: a full-rank mixed state, nothing symmetric."""
    generator = torch.Generator().manual_seed(seed)
    dim = 2**n_atoms
    a = torch.randn(dim, dim, generator=generator, dtype=F64) + 1j * torch.randn(
        dim, dim, generator=generator, dtype=F64
    )
    rho = a @ a.mH
    return rho / rho.diagonal().sum()


class TestInitialState:
    """
    ``rho0``: the evolution starts from a given ``ρ(0)``, so a piecewise-constant
    pulse is a chain of calls, each starting from the previous segment's state.
    """

    REGISTER = AtomRegister([[0.0, 0.0], [1.0, 0.1], [0.4, 1.3]])
    OMEGA = 2.0

    def hamiltonian(self, delta: list[float], n_atoms: int = 3) -> torch.Tensor:
        register = AtomRegister(self.REGISTER.positions[:n_atoms].tolist())
        return rydberg_hamiltonian(register, self.OMEGA, delta[:n_atoms], c6=1.5 * self.OMEGA)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.6, 40)])
    def test_the_ground_state_given_explicitly_is_the_default(
        self, gamma: float, n_steps: int | None
    ) -> None:
        h = self.hamiltonian([0.5, -1.2, 2.1])
        ground = torch.zeros(8, 8, dtype=C128)
        ground[0, 0] = 1.0
        default = checked_evolve(h, 1.3, gamma=gamma, n_steps=n_steps)
        given = checked_evolve(h, 1.3, gamma=gamma, n_steps=n_steps, rho0=ground)
        assert torch.allclose(given, default, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("gamma_over_omega", [0.0, 0.3, 2.0])
    @pytest.mark.parametrize("n_atoms", [1, 2, 3])
    def test_a_mixed_initial_state_matches_the_exponential_of_the_generator(
        self, n_atoms: int, gamma_over_omega: float
    ) -> None:
        """A full-rank random ``ρ(0)``: every element of it is evolved, not only ``ρ_00``."""
        h = self.hamiltonian([0.5, -1.2, 2.1], n_atoms)
        rho0 = random_density_matrix(n_atoms, seed=n_atoms)
        t = 2.5 / self.OMEGA
        gamma = gamma_over_omega * self.OMEGA
        rho = checked_evolve(h, t, gamma=gamma, n_steps=4000 if gamma > 0 else None, rho0=rho0)
        expected = liouvillian_reference(h, t, gamma, rho0)
        assert torch.allclose(rho, expected, rtol=0, atol=1e-6 if gamma > 0 else 1e-12)

    @pytest.mark.parametrize("gamma_over_omega", [0.0, 0.3, 2.0])
    def test_two_segments_match_the_product_of_their_generators(
        self, gamma_over_omega: float
    ) -> None:
        """``ρ = e^(𝓛₂ τ₂) e^(𝓛₁ τ₁) ρ(0)``: the piecewise-constant pulse the analog layer runs."""
        first = self.hamiltonian([0.5, -1.2, 2.1])
        second = rydberg_hamiltonian(
            AtomRegister(self.REGISTER.positions.tolist()),
            0.7 * self.OMEGA,
            [-0.3, 0.8, 0.1],
            c6=1.5 * self.OMEGA,
            phase=1.1,
        )
        gamma = gamma_over_omega * self.OMEGA
        steps = 4000 if gamma > 0 else None
        middle = checked_evolve(first, 0.6, gamma=gamma, n_steps=steps)
        rho = checked_evolve(second, 0.9, gamma=gamma, n_steps=steps, rho0=middle)
        expected = liouvillian_reference(
            second, 0.9, gamma, liouvillian_reference(first, 0.6, gamma)
        )
        assert torch.allclose(rho, expected, rtol=0, atol=2e-6 if gamma > 0 else 1e-12)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.6, 7)])
    def test_two_calls_with_the_same_step_are_one_call(
        self, gamma: float, n_steps: int | None
    ) -> None:
        """
        With the same ``dt``, the half steps where the calls meet merge into
        one full step, so ``S(dt)^7 S(dt)^7 = S(dt)^14`` term by term; without
        dephasing ``U(t₂) U(t₁) = U(t₁ + t₂)`` exactly.
        """
        h = self.hamiltonian([0.5, -1.2, 2.1])
        middle = checked_evolve(h, 0.7, gamma=gamma, n_steps=n_steps)
        chained = checked_evolve(h, 0.7, gamma=gamma, n_steps=n_steps, rho0=middle)
        whole = checked_evolve(h, 1.4, gamma=gamma, n_steps=None if n_steps is None else 14)
        assert torch.allclose(chained, whole, rtol=0, atol=1e-13)

    def test_a_batch_of_initial_states_is_evolved_sample_by_sample(self) -> None:
        h = torch.stack([self.hamiltonian([0.5, -1.2, 2.1]), self.hamiltonian([0.1, 0.2, 0.3])])
        rho0 = torch.stack([random_density_matrix(3, seed=1), random_density_matrix(3, seed=2)])
        rho = checked_evolve(h, 0.8, gamma=0.6, n_steps=9, rho0=rho0)
        for b in range(2):
            alone = checked_evolve(h[b], 0.8, gamma=0.6, n_steps=9, rho0=rho0[b])
            assert torch.allclose(rho[b], alone, rtol=0, atol=1e-14)

    def test_one_initial_state_is_shared_by_a_batch(self) -> None:
        h = torch.stack([self.hamiltonian([0.5, -1.2, 2.1]), self.hamiltonian([0.1, 0.2, 0.3])])
        rho0 = random_density_matrix(3, seed=1)
        rho = checked_evolve(h, 0.8, gamma=0.6, n_steps=9, rho0=rho0)
        for b in range(2):
            alone = checked_evolve(h[b], 0.8, gamma=0.6, n_steps=9, rho0=rho0)
            assert torch.allclose(rho[b], alone, rtol=0, atol=1e-14)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.6, 5)])
    def test_gradients_reach_the_initial_state(self, gamma: float, n_steps: int | None) -> None:
        """
        ``⟨n_i⟩(t)`` is linear in ``ρ(0)``; its derivative along a traceless
        Hermitian direction matches central differences.
        """
        h = self.hamiltonian([0.5, -1.2], n_atoms=2)
        base = random_density_matrix(2, seed=3)
        direction = random_density_matrix(2, seed=4) - torch.eye(4, dtype=C128) / 4

        def features(s: torch.Tensor) -> torch.Tensor:
            return readout(evolve(h, 0.9, gamma=gamma, n_steps=n_steps, rho0=base + s * direction))

        s = torch.zeros((), dtype=F64, requires_grad=True)
        jacobian = torch.autograd.functional.jacobian(features, s)
        expected = central_differences(features, s)
        assert torch.allclose(jacobian, expected, rtol=0, atol=1e-9)
        assert jacobian.abs().max().item() > 1e-2

    def test_without_it_the_hamiltonian_alone_fixes_the_shape(self) -> None:
        """``rho0=None`` is the old call: ``|g…g⟩⟨g…g|``, batch from ``hamiltonian``."""
        h = torch.stack([self.hamiltonian([0.5, -1.2, 2.1])] * 2)
        assert checked_evolve(h, 0.3, rho0=None).shape == (2, 8, 8)


class TestInitialStateValidation:
    H = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 2.0, [0.1, 0.2], c6=1.0)

    def test_rejects_something_that_is_not_a_tensor(self) -> None:
        with pytest.raises(TypeError, match="rho0 must be a torch.Tensor"):
            evolve(self.H, 1.0, rho0=[[1.0, 0.0], [0.0, 0.0]])  # type: ignore[arg-type]

    def test_rejects_an_integer_matrix(self) -> None:
        with pytest.raises(TypeError, match="rho0 must be a real or complex floating"):
            evolve(self.H, 1.0, rho0=torch.eye(4, dtype=torch.int64))

    @pytest.mark.parametrize("shape", [(2, 2), (8, 8), (3, 4, 4), (1, 4, 4), (4,)])
    def test_rejects_a_state_of_another_shape(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="rho0 must have shape"):
            evolve(self.H, 1.0, rho0=torch.zeros(shape, dtype=C128))

    def test_a_batched_state_needs_a_batch_of_hamiltonians_of_its_size(self) -> None:
        batch = torch.stack([self.H, self.H])
        with pytest.raises(ValueError, match=r"rho0 must have shape \(4, 4\) or \(2, 4, 4\)"):
            evolve(batch, 1.0, rho0=torch.zeros(3, 4, 4, dtype=C128))
        with pytest.raises(
            ValueError, match=r"rho0 must have shape \(4, 4\), that of hamiltonian"
        ):
            evolve(self.H, 1.0, rho0=torch.zeros(2, 4, 4, dtype=C128))

    def test_rejects_a_non_finite_state(self) -> None:
        rho0 = torch.eye(4, dtype=C128) / 4
        rho0[1, 2] = math.nan
        with pytest.raises(ValueError, match="rho0 must be finite"):
            evolve(self.H, 1.0, rho0=rho0)

    def test_a_real_initial_state_is_accepted(self) -> None:
        rho0 = torch.eye(4, dtype=F64) / 4
        assert torch.equal(evolve(self.H, 0.4, rho0=rho0), evolve(self.H, 0.4, rho0=rho0.to(C128)))

    def test_rho0_is_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="positional"):
            evolve(self.H, 1.0, 0.5, 10, torch.eye(4))  # type: ignore[misc]


def device_refusal(hamiltonian_device: str, rho0_device: str) -> str:
    """The refusal of ``hamiltonian`` and ``rho0`` on different devices, typed in."""
    return (
        f"hamiltonian and rho0 must be on one device, as torch requires of the tensors of one "
        f"computation; got hamiltonian on {hamiltonian_device} and rho0 on {rho0_device}. "
        f"Move one with .to(...)."
    )


class _OnMps(torch.Tensor):
    """A CPU tensor that reports the MPS device, which neither CI nor Linux has."""

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("mps")


def mps_refusal(name: str) -> str:
    """The message of the MPS refusal for the argument ``name``, typed in."""
    return (
        f"{name} must be on a device with float64, in which the Rydberg model is computed; "
        f"got a tensor on mps, and MPS has no float64. Pass {name}.cpu() to compute on the CPU."
    )


class TestDevices:
    """
    #870: ``hamiltonian`` and ``rho0`` on different devices are refused naming both.

    The rule of :func:`~hqnn_forge.rydberg.rydberg_hamiltonian` (#528, #869),
    checked before any value is read.  Before, torch refused the pair only
    at ``U ρ(0) U†``, after the eigendecomposition, with an error naming
    neither.  CI has no GPU: the refusal reads only ``.device`` and
    ``.ndim``, so the meta device, which holds no values (reading one
    raises), exercises it on the CPU.  The state on CUDA is checked where a
    GPU exists.
    """

    REGISTER = AtomRegister([[0.0, 0.0], [1.0, 0.1], [0.4, 1.3]])

    def hamiltonians(self) -> torch.Tensor:
        """Two samples of 3 atoms, ``Ω = 2``, ``C6 = 3``; ``‖H‖₂`` is 4.8 and 4.6."""
        return torch.stack(
            [
                rydberg_hamiltonian(self.REGISTER, 2.0, delta, c6=3.0)
                for delta in ([0.5, -1.2, 2.1], [0.1, 0.2, 0.3])
            ]
        )

    @pytest.mark.parametrize(
        ("hamiltonian_device", "rho0_device"), [("meta", "cpu"), ("cpu", "meta")]
    )
    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.6, 40)])
    def test_tensors_on_different_devices_are_refused_naming_both(
        self,
        hamiltonian_device: str,
        rho0_device: str,
        batched: bool,
        gamma: float,
        n_steps: int | None,
    ) -> None:
        """
        Each argument on meta in turn: reading its values (finiteness,
        Hermiticity, the eigendecomposition) would raise torch's own error
        there, so this message proves the devices are compared first.
        """
        h = self.hamiltonians()
        h = (h if batched else h[0]).to(hamiltonian_device)
        rho0 = random_density_matrix(3, seed=1).to(rho0_device)
        message = device_refusal(hamiltonian_device, rho0_device)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(h, 1.3, gamma=gamma, n_steps=n_steps, rho0=rho0)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.6, 40)])
    def test_on_one_device_the_state_is_evolved(self, gamma: float, n_steps: int | None) -> None:
        """
        The control: the same call with both on the CPU gives the state of
        the full generator, ``1e-12`` without dephasing and ``1e-5`` with
        40 steps (the splitting error, 4.9e-6 here).
        """
        h = self.hamiltonians()[0]
        rho0 = random_density_matrix(3, seed=1)
        rho = checked_evolve(h, 1.3, gamma=gamma, n_steps=n_steps, rho0=rho0)
        expected = liouvillian_reference(h, 1.3, gamma, rho0)
        assert torch.allclose(rho, expected, rtol=0, atol=1e-12 if gamma == 0 else 1e-5)

    @pytest.mark.parametrize("name", ["hamiltonian", "rho0"])
    def test_mps_is_refused_before_the_devices_are_compared(self, name: str) -> None:
        """
        An MPS tensor next to a CPU one gets the MPS refusal, which names
        the fix that works (``.cpu()``), not a move to MPS, which has no
        ``complex128``.  No runner has MPS: ``_OnMps`` is a CPU tensor whose
        ``device`` says ``mps``, which is all the check reads.  Following the
        hint gives one resonant atom's ``⟨n⟩ = sin²(Ωt/2)``.
        """
        h = rydberg_hamiltonian(ONE_ATOM, 2.0, [0.0], c6=1.0)
        ground = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=C128)
        arguments = {"hamiltonian": h, "rho0": ground}
        arguments[name] = torch.Tensor._make_subclass(_OnMps, arguments[name])
        assert arguments[name].device.type == "mps"
        with pytest.raises(TypeError, match=f"^{re.escape(mps_refusal(name))}$"):
            evolve(arguments["hamiltonian"], 0.7, rho0=arguments["rho0"])
        population = readout(evolve(h, 0.7, rho0=ground)).item()
        assert population == pytest.approx(math.sin(2.0 * 0.7 / 2) ** 2, abs=1e-14)

    @pytest.mark.may_skip  # no CUDA device on the CI runners
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_on_cuda_the_state_equals_the_cpu_state(self) -> None:
        """
        ``ρ(t)`` on CUDA is the CPU's to rounding, and stays on CUDA.

        The two devices decompose ``H`` with different libraries, whose
        eigenvectors may differ by phases or, in a degenerate eigenspace, by
        a rotation; ``U = V e^(−iEτ) V†`` does not depend on that choice, so
        only rounding is left.  On the CPU, eigenvector phases drawn at
        random change these states by at most ``4e-15``, and a random
        unitary change of basis by ``1.4e-15`` without dephasing; ``1e-12``,
        the bound against ``scipy.linalg.expm`` (``TestAgainstScipyExpm``),
        leaves a factor 250.  Without dephasing the CUDA state is also held
        to the full generator directly.
        """
        cuda = torch.device("cuda", torch.cuda.current_device())
        h = self.hamiltonians()
        shared = random_density_matrix(3, seed=1)
        per_sample = torch.stack([shared, random_density_matrix(3, seed=2)])
        for gamma, n_steps in ((0.0, None), (0.6, 40)):
            for rho0 in (None, shared, per_sample):
                cpu = checked_evolve(h, 1.3, gamma=gamma, n_steps=n_steps, rho0=rho0)
                on_cuda = checked_evolve(
                    h.to(cuda),
                    1.3,
                    gamma=gamma,
                    n_steps=n_steps,
                    rho0=None if rho0 is None else rho0.to(cuda),
                )
                assert on_cuda.device == cuda
                assert torch.allclose(on_cuda.cpu(), cpu, rtol=0, atol=1e-12)
                if gamma == 0:
                    for b in range(2):
                        start = None if rho0 is None else (rho0 if rho0.ndim == 2 else rho0[b])
                        expected = liouvillian_reference(h[b], 1.3, 0.0, start)
                        assert torch.allclose(on_cuda[b].cpu(), expected, rtol=0, atol=1e-12)

        name = str(cuda)
        rho0 = shared.to(cuda)
        for hamiltonian, start, refusal in (
            (h.to(cuda), shared, (name, "cpu")),
            (h, rho0, ("cpu", name)),
            (h[0].to(cuda), shared, (name, "cpu")),
        ):
            with pytest.raises(ValueError, match=f"^{re.escape(device_refusal(*refusal))}$"):
                evolve(hamiltonian, 1.3, gamma=0.6, n_steps=40, rho0=start)


class TestBatch:
    N = 3
    BATCH = 4

    def hamiltonians(self) -> torch.Tensor:
        generator = torch.Generator().manual_seed(11)
        delta = torch.rand(self.BATCH, self.N, generator=generator, dtype=F64) * 3
        return rydberg_hamiltonian(AtomRegister.chain(self.N, 1.0), 2.0, delta, c6=2.0)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (1.5, 40)])
    def test_a_batch_equals_a_loop_over_its_samples(
        self, gamma: float, n_steps: int | None
    ) -> None:
        h = self.hamiltonians()
        rho = checked_evolve(h, 0.9, gamma=gamma, n_steps=n_steps)
        assert rho.shape == (self.BATCH, 8, 8)
        for b in range(self.BATCH):
            single = checked_evolve(h[b], 0.9, gamma=gamma, n_steps=n_steps)
            assert single.shape == (8, 8)
            assert torch.allclose(rho[b], single, rtol=0, atol=1e-13)

    def test_a_batch_of_one_keeps_its_batch_axis(self) -> None:
        h = self.hamiltonians()[:1]
        assert checked_evolve(h, 0.9, gamma=1.5, n_steps=5).shape == (1, 8, 8)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (1.5, 5)])
    def test_an_empty_batch_comes_back_empty(self, gamma: float, n_steps: int | None) -> None:
        """``rydberg_hamiltonian`` returns ``(0, 2^N, 2^N)`` for no samples; so does this."""
        h = rydberg_hamiltonian(
            AtomRegister.chain(self.N, 1.0), 2.0, torch.zeros(0, self.N, dtype=F64), c6=2.0
        )
        assert h.shape == (0, 8, 8)
        rho = evolve(h, 0.9, gamma=gamma, n_steps=n_steps)
        assert rho.shape == (0, 8, 8)
        assert rho.dtype == C128
        assert readout(rho, pairs=True).shape == (0, 6)

    def test_a_single_precision_hamiltonian_is_evolved_in_double_precision(self) -> None:
        h = self.hamiltonians()[0]
        rho = checked_evolve(h.to(torch.complex64).to(C128), 0.9)
        assert torch.equal(evolve(h.to(torch.complex64), 0.9), rho)

    def test_a_hamiltonian_computed_in_single_precision_is_accepted(self) -> None:
        """
        A basis rotation carried out in ``complex64`` leaves ``H`` Hermitian to
        single-precision rounding only (here ``1e-7`` of its largest entry),
        far above the double-precision bound.
        """
        h = self.hamiltonians()[0].to(torch.complex64)
        generator = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(
            torch.complex(
                torch.randn(8, 8, generator=generator), torch.randn(8, 8, generator=generator)
            )
        )
        rotated = q @ h @ q.mH
        relative = ((rotated - rotated.mH).abs().max() / rotated.abs().max()).item()
        assert 1e-9 < relative < 1e-6
        rho = evolve(rotated, 0.9)
        assert rho.dtype == C128
        # the same matrix in double precision is held to the double-precision bound
        with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
            evolve(rotated.to(C128), 0.9)

    def test_a_real_symmetric_matrix_is_accepted(self) -> None:
        h = self.hamiltonians()[0]
        assert torch.equal(evolve(h.real, 0.9), evolve(h, 0.9))


def central_differences(
    function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """
    ``∂f/∂x_j ≈ (f(x + ε e_j) − f(x − ε e_j)) / (2ε)``, with ``j`` on new trailing axes.

    The truncation error is ``ε² f‴/6``, about ``1e-12`` for the smooth features
    here, and rounding adds about ``1e-16/ε = 1e-10``.
    """
    flat = x.detach().reshape(-1)
    columns = []
    for j in range(flat.numel()):
        step = torch.zeros_like(flat)
        step[j] = eps
        plus = function((flat + step).reshape(x.shape))
        minus = function((flat - step).reshape(x.shape))
        columns.append((plus - minus) / (2 * eps))
    return torch.stack(columns, dim=-1).reshape(*columns[0].shape, *x.shape)


def uncoupled_pair(gamma: float, n_steps: int | None) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    ``⟨n_0⟩, ⟨n_1⟩, ⟨n_0 n_1⟩`` of #505's two atoms without interactions.

    ``H = h_0 ⊗ 1 + 1 ⊗ h_1``, so its energies are the sums ``e_0 + e_1`` of
    single-atom energies.  With equal detunings ``h_0 = h_1`` and the two
    mixed sums coincide: the spectrum is degenerate exactly where the two
    inputs are equal.
    """
    register = AtomRegister.chain(2, 1.0)

    def features(delta: torch.Tensor) -> torch.Tensor:
        h = rydberg_hamiltonian(register, 2.0, delta, c6=1.3, interactions=False)
        return readout(evolve(h, 0.8, gamma=gamma, n_steps=n_steps), pairs=True)

    return features


#: #505's degenerate point; a point ``1e-9`` away from it, whose two mixed
#: energies differ by about ``1e-9`` rad/µs, where a divided difference
#: ``(f(E_m) − f(E_k)) / (E_m − E_k)`` would cancel to a few digits; and a batch
#: holding both and a non-degenerate point.
DEGENERATE_POINTS = {
    "degenerate": [0.4, 0.4],
    "near-degenerate": [0.4, 0.4 + 1e-9],
    "batch": [[0.4, 0.4], [0.4, 0.4 + 1e-9], [0.4, 1.1]],
}
DEPHASING = [(0.0, None), (0.8, 6)]


class TestGradients:
    """
    Derivatives through ``evolve`` in every autograd mode, against central
    finite differences.  At a degenerate spectrum the backward pass of
    ``eigh`` returns a finite but wrong gradient (#505), and so did forward
    mode through it (#674).  ``evolve`` differentiates its propagator in the
    eigenbasis instead, by the Daleckii–Krein formula of the module docstring.
    """

    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    @pytest.mark.parametrize("pairs", [False, True])
    def test_gradient_at_a_degenerate_spectrum_matches_finite_differences(
        self, gamma: float, n_steps: int | None, pairs: bool
    ) -> None:
        """Equal detunings without interactions produce a degeneracy (#505)."""
        register = AtomRegister.chain(2, 1.0)

        def features(delta: torch.Tensor) -> torch.Tensor:
            h = rydberg_hamiltonian(register, 2.0, delta, c6=1.3, interactions=False)
            return readout(
                evolve(h, 0.8, gamma=gamma, n_steps=n_steps),
                pairs=pairs,
            )

        delta = torch.tensor([0.4, 0.4], dtype=F64, requires_grad=True)
        assert torch.autograd.gradcheck(features, (delta,), eps=1e-6, atol=1e-7)

    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    def test_gradient_of_the_features_matches_finite_differences(
        self, gamma: float, n_steps: int | None
    ) -> None:
        """Interacting atoms with different detunings: a non-degenerate spectrum."""
        register = AtomRegister.chain(2, 1.0)

        def features(delta: torch.Tensor) -> torch.Tensor:
            h = rydberg_hamiltonian(register, 2.0, delta, c6=1.3)
            return readout(evolve(h, 0.8, gamma=gamma, n_steps=n_steps), pairs=True)

        delta = torch.tensor([0.4, 1.1], dtype=F64, requires_grad=True)
        assert torch.autograd.gradcheck(features, (delta,), eps=1e-6, atol=1e-7)

    @pytest.mark.parametrize("point", DEGENERATE_POINTS)
    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    @pytest.mark.parametrize(
        "jacobian", [torch.func.jacfwd, torch.func.jacrev], ids=["jacfwd", "jacrev"]
    )
    def test_jacobian_at_a_degenerate_spectrum_matches_finite_differences(
        self,
        jacobian: Callable[..., Callable[[torch.Tensor], torch.Tensor]],
        gamma: float,
        n_steps: int | None,
        point: str,
    ) -> None:
        """``torch.func`` in forward and in reverse mode (#674)."""
        features = uncoupled_pair(gamma, n_steps)
        delta = torch.tensor(DEGENERATE_POINTS[point], dtype=F64)
        expected = central_differences(features, delta)
        torch.testing.assert_close(jacobian(features)(delta), expected, rtol=0, atol=1e-8)

    @pytest.mark.parametrize(
        ("gamma", "n_steps", "value"), [(0.0, None, -0.02279), (0.8, 6, -0.01892)]
    )
    def test_jacfwd_gives_the_finite_differences_of_the_issue(
        self, gamma: float, n_steps: int | None, value: float
    ) -> None:
        """
        ``∂(⟨n_0⟩ + ⟨n_1⟩)/∂Δ_i`` at ``Δ = (0.4, 0.4)``, to the 4 digits #505
        reports.  Through ``eigh``, ``jacfwd`` gave ``[−0.0209, −0.0287]`` and
        ``[+0.0120, −0.0017]`` (#674); the function is symmetric in the two
        atoms, so the two entries must be equal.
        """
        features = uncoupled_pair(gamma, n_steps)

        def total(delta: torch.Tensor) -> torch.Tensor:
            return features(delta)[:2].sum()

        grad = torch.func.jacfwd(total)(torch.tensor([0.4, 0.4], dtype=F64))
        torch.testing.assert_close(grad, torch.full((2,), value, dtype=F64), rtol=0, atol=5e-6)

    @pytest.mark.parametrize("point", ["degenerate", "near-degenerate"])
    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    def test_dual_tensors_match_finite_differences(
        self, gamma: float, n_steps: int | None, point: str
    ) -> None:
        """``torch.autograd.forward_ad``, which ``gradcheck`` drives, besides backward."""
        delta = torch.tensor(DEGENERATE_POINTS[point], dtype=F64, requires_grad=True)
        assert torch.autograd.gradcheck(
            uncoupled_pair(gamma, n_steps), (delta,), eps=1e-6, atol=1e-7, check_forward_ad=True
        )

    @pytest.mark.parametrize("point", ["degenerate", "near-degenerate"])
    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    def test_second_derivatives_match_finite_differences(
        self, gamma: float, n_steps: int | None, point: str
    ) -> None:
        """Reverse over reverse and forward over reverse, against differences of the gradient."""
        delta = torch.tensor(DEGENERATE_POINTS[point], dtype=F64, requires_grad=True)
        assert torch.autograd.gradgradcheck(
            uncoupled_pair(gamma, n_steps), (delta,), eps=1e-6, atol=1e-6, check_fwd_over_rev=True
        )

    @pytest.mark.parametrize(("gamma", "n_steps"), DEPHASING)
    def test_the_hessian_of_torch_func_matches_finite_differences(
        self, gamma: float, n_steps: int | None
    ) -> None:
        """``torch.func.hessian`` (forward over reverse) at #505's degenerate point."""
        features = uncoupled_pair(gamma, n_steps)

        def total(delta: torch.Tensor) -> torch.Tensor:
            return features(delta).sum()

        delta = torch.tensor([0.4, 0.4], dtype=F64)
        expected = central_differences(torch.func.grad(total), delta, eps=1e-5)
        torch.testing.assert_close(torch.func.hessian(total)(delta), expected, rtol=0, atol=1e-8)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.5, 4)])
    def test_the_state_does_not_depend_on_the_autograd_mode(
        self, gamma: float, n_steps: int | None
    ) -> None:
        """
        A strong blockade, ``‖H‖₂ ≈ 6e8`` rad/µs (6 atoms 0.6 µm apart,
        ``DEFAULT_C6``), for ``t = 4`` µs: with ``matrix_exp`` on the gradient
        path, ``ρ`` differed from the ``no_grad`` one by ``3.6e-8`` and its
        trace from 1 by ``7e-8`` (#674).  Every mode runs the same
        eigendecomposition now, so the states are equal bit for bit.
        """
        register = AtomRegister.chain(6, 0.6)

        def state(delta: torch.Tensor) -> torch.Tensor:
            h = rydberg_hamiltonian(register, 2.0, delta, c6=DEFAULT_C6)
            return evolve(h, 4.0, gamma=gamma, n_steps=n_steps)

        delta = torch.linspace(-1.0, 1.0, 6, dtype=F64)
        with torch.no_grad():
            reference = state(delta)
        assert abs(reference.diagonal().sum().item() - 1) < 1e-12
        tangent = torch.ones_like(delta)
        with torch.autograd.forward_ad.dual_level():
            dual = state(torch.autograd.forward_ad.make_dual(delta, tangent))
            dual_primal = torch.autograd.forward_ad.unpack_dual(dual).primal.detach()
        states = {
            "requires_grad": state(delta.clone().requires_grad_(True)).detach(),
            "torch.func.jvp": torch.func.jvp(state, (delta,), (tangent,))[0],
            "torch.func.vjp": torch.func.vjp(state, delta)[0],
            "forward_ad": dual_primal,
        }
        for mode, rho in states.items():
            assert torch.equal(rho, reference), mode

    @pytest.mark.slow
    def test_a_backward_pass_at_max_atoms_costs_about_a_forward_pass(self) -> None:
        """
        The backward pass reuses the forward pass's eigendecomposition and adds
        four ``2^N × 2^N`` matrix products: forward and backward together took
        1.8 to 2.2 times the forward pass alone at 10 atoms (2 and 16 threads).
        With ``matrix_exp`` on the gradient path they took 22 to 45 times as
        long (#674).  The bound of 4 leaves room for a noisy machine.
        """
        register = AtomRegister.chain(MAX_ATOMS, 3.0)
        delta = torch.linspace(-1.0, 1.0, MAX_ATOMS, dtype=F64)

        def seconds(backward: bool) -> float:
            times = []
            for _ in range(3):
                x = delta.clone().requires_grad_(backward)
                start = time.perf_counter()
                h = rydberg_hamiltonian(register, 2.0, x, c6=DEFAULT_C6)
                total = readout(evolve(h, 4.0)).sum()
                if backward:
                    total.backward()
                times.append(time.perf_counter() - start)
            return min(times)

        assert seconds(backward=True) < 4 * seconds(backward=False)


class TestPropagatorDerivative:
    """
    The derivative of ``U = e^(−iHτ)`` that ``evolve`` uses (Daleckii–Krein),
    against ``scipy.linalg.expm_frechet``, which computes the same derivative
    by scaling and squaring, without an eigendecomposition.
    ``expm_frechet(A, E)`` is the derivative of ``e^A`` in direction ``E``, so
    ``d/dε e^(−iτ(H + εX)) = expm_frechet(−iτH, −iτX)``.
    """

    DIM = 8

    @staticmethod
    def jvp(
        function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, tangent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``torch.func.jvp`` for one tensor in and out: ``(f(x), L(x, tangent))``."""
        output = torch.func.jvp(function, (x,), (tangent,))
        return output[0], output[1]

    def random_complex(self, generator: torch.Generator) -> torch.Tensor:
        shape = (self.DIM, self.DIM)
        return torch.complex(
            torch.randn(shape, generator=generator, dtype=F64),
            torch.randn(shape, generator=generator, dtype=F64),
        )

    def hamiltonian(self, scale: float) -> torch.Tensor:
        """
        Complex Hermitian, with a threefold cluster: two equal energies and one
        ``1e-9`` above them, in a random eigenbasis.
        """
        generator = torch.Generator().manual_seed(3)
        q, _ = torch.linalg.qr(self.random_complex(generator))
        energies = torch.tensor([-1.0, 0.3, 0.3, 0.3 + 1e-9, 1.2, 2.0, 2.5, 4.0], dtype=F64)
        h = (q * (scale * energies).to(C128)) @ q.mH
        return (h + h.mH) / 2

    @pytest.mark.parametrize(("tau", "scale"), [(0.7, 1.0), (300.0, 10.0)])
    def test_forward_and_reverse_mode_match_expm_frechet(self, tau: float, scale: float) -> None:
        """
        A non-Hermitian complex direction: the formula holds for any ``X``.
        ``‖Hτ‖ = 2.8`` and ``1.2e4``.  Both methods round the phases ``E τ``,
        so they agree to about ``ε ‖Hτ‖`` relative to the largest entry
        (measured: ``1e-15`` and ``2.4e-12``); the bound is 10 times that.
        The gradient is checked by the adjoint identity
        ``Re Tr(G† L(H, X)) = Re Tr(grad_H† X)`` with ``L`` from scipy, a sum
        of ``8 × 8`` products with entries of ``G`` of order 1, hence
        ``64 · atol`` there.
        """
        linalg = pytest.importorskip("scipy.linalg")
        h = self.hamiltonian(scale)
        generator = torch.Generator().manual_seed(4)
        direction, cotangent = self.random_complex(generator), self.random_complex(generator)
        _, frechet = linalg.expm_frechet(-1j * tau * h.numpy(), -1j * tau * direction.numpy())
        expected = torch.as_tensor(frechet)
        relative = 10 * torch.finfo(F64).eps * tau * torch.linalg.matrix_norm(h, ord=2).item()
        atol = relative * expected.abs().max().item()

        def propagator(matrix: torch.Tensor) -> torch.Tensor:
            return lindblad._Propagator.apply(matrix, tau, False)[0]

        u, tangent = self.jvp(propagator, h, direction)
        unitary = torch.as_tensor(linalg.expm(-1j * tau * h.numpy()))
        assert torch.allclose(u, unitary, rtol=0, atol=relative)
        assert torch.allclose(tangent, expected, rtol=0, atol=atol)
        (grad,) = torch.func.vjp(propagator, h)[1](cotangent)
        assert torch.sum(grad.conj() * direction).real.item() == pytest.approx(
            torch.sum(cotangent.conj() * expected).real.item(), rel=0, abs=self.DIM**2 * atol
        )

    def test_the_first_column_is_the_first_column_with_its_derivatives(self) -> None:
        """``U e_0``, which ``gamma = 0`` evolves, and its derivatives, from the full ones."""
        h = self.hamiltonian(1.0)
        generator = torch.Generator().manual_seed(5)
        direction = self.random_complex(generator)
        cotangent = self.random_complex(generator)[:, :1]

        def column(matrix: torch.Tensor) -> torch.Tensor:
            return lindblad._Propagator.apply(matrix, 0.7, True)[0]

        def full(matrix: torch.Tensor) -> torch.Tensor:
            return lindblad._Propagator.apply(matrix, 0.7, False)[0]

        u, tangent = self.jvp(full, h, direction)
        u0, tangent0 = self.jvp(column, h, direction)
        assert u0.shape == (self.DIM, 1)
        torch.testing.assert_close(u0, u[:, :1], rtol=0, atol=1e-15)
        torch.testing.assert_close(tangent0, tangent[:, :1], rtol=0, atol=1e-15)
        padded = torch.nn.functional.pad(cotangent, (0, self.DIM - 1))
        (grad0,) = torch.func.vjp(column, h)[1](cotangent)
        (grad,) = torch.func.vjp(full, h)[1](padded)
        torch.testing.assert_close(grad0, grad, rtol=0, atol=1e-15)

    def test_the_divided_differences_at_a_gap_of_1e_9(self) -> None:
        """
        ``(e^(−iE_mτ) − e^(−iE_kτ)) / (E_m − E_k)`` computed with ``mpmath`` at
        50 digits, where float64 subtraction would keep about 7 of them.
        """
        mpmath = pytest.importorskip("mpmath")  # a dependency of torch, through sympy
        energies = [0.3, 0.3 + 1e-9, 0.3, -2.0]
        tau = 0.7
        actual = lindblad._divided_differences(torch.tensor(energies, dtype=F64), tau)
        with mpmath.workdps(50):
            for m, k in itertools.product(range(4), repeat=2):
                e_m, e_k = mpmath.mpf(energies[m]), mpmath.mpf(energies[k])
                t = mpmath.mpf(tau)
                if e_m == e_k:
                    exact = -1j * t * mpmath.expj(-e_m * t)
                else:
                    exact = (mpmath.expj(-e_m * t) - mpmath.expj(-e_k * t)) / (e_m - e_k)
                assert abs(complex(actual[m, k]) - complex(exact)) < 1e-15


class TestValidation:
    H = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 2.0, [0.1, 0.2], c6=1.0)

    def test_rejects_something_that_is_not_a_tensor(self) -> None:
        with pytest.raises(TypeError, match="hamiltonian must be a torch.Tensor"):
            evolve([[0.0, 1.0], [1.0, 0.0]], 1.0)  # type: ignore[arg-type]

    def test_rejects_an_integer_or_boolean_matrix(self) -> None:
        with pytest.raises(TypeError, match="hamiltonian must be a real or complex floating"):
            evolve(torch.eye(2, dtype=torch.int64), 1.0)

    @pytest.mark.parametrize("shape", [(), (4,), (3, 3), (4, 2), (2, 2, 4, 4), (1, 1)])
    def test_rejects_a_matrix_of_the_wrong_shape(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match=r"hamiltonian must have shape \(2\^n, 2\^n\)"):
            evolve(torch.zeros(shape, dtype=C128), 1.0)

    def test_rejects_more_atoms_than_the_dense_cap(self) -> None:
        dim = 2 ** (MAX_ATOMS + 1)
        with pytest.raises(ValueError, match=r"for 1 to 10 atoms; got shape \(2048, 2048\)"):
            evolve(torch.zeros(dim, dim, dtype=torch.complex64), 1.0)

    def test_rejects_a_matrix_that_is_not_hermitian(self) -> None:
        """``eigh`` reads one triangle only and would silently evolve another Hamiltonian."""
        h = self.H.clone()
        h[0, 1] = h[0, 1] + 0.5
        with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
            evolve(h, 1.0)

    def test_a_large_sample_does_not_hide_another_samples_asymmetry(self) -> None:
        """
        The bound is relative to each sample's own largest entry.  Two atoms
        1.5 µm apart have ``V = 4.8 × 10⁵``: against that scale an asymmetry of
        ``1e-8`` in another sample would pass, and a batch would not equal a
        loop over its samples.
        """
        strong = rydberg_hamiltonian(AtomRegister.chain(2, 1.5), 2.0, [0.1, 0.2], c6=DEFAULT_C6)
        assert strong.abs().max().item() == pytest.approx(4.76e5, rel=1e-2)
        for asymmetry, large in ((1e-8, strong), (0.5, self.H * 1e13)):
            bad = self.H.clone()
            bad[0, 1] = bad[0, 1] + asymmetry
            assert asymmetry < 1e-12 * large.abs().max().item()
            with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
                evolve(bad, 1.0)
            with pytest.raises(ValueError, match=r"\|H - H†\| entry of sample 1 is"):
                evolve(torch.stack([large, bad]), 1.0)

    def test_single_precision_does_not_excuse_a_real_asymmetry(self) -> None:
        """Largest entry 1, bound ``1.2e-5``: ten times that is refused."""
        h = self.H.to(torch.complex64)
        h[0, 1] = h[0, 1] + 1e-4
        with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
            evolve(h, 1.0)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_gets_the_single_precision_bound(self, dtype: torch.dtype) -> None:
        """100 ε of ``bfloat16`` is 0.78: a drive entry doubled in one triangle would pass."""
        h = self.H.real.to(dtype)
        evolve(h, 1.0)
        h[0, 1] = h[0, 1] + 0.0625  # exact in both dtypes
        with pytest.raises(ValueError, match="hamiltonian must be Hermitian"):
            evolve(h, 1.0)

    def test_rejects_a_non_finite_matrix(self) -> None:
        h = self.H.clone()
        h[1, 1] = math.nan
        with pytest.raises(ValueError, match="hamiltonian must be finite"):
            evolve(h, 1.0)

    @pytest.mark.parametrize("t", [-0.1, math.nan, math.inf, "1.0", True, 10**400])
    def test_rejects_a_bad_time(self, t: object) -> None:
        with pytest.raises(ValueError, match="t must be a finite number >= 0"):
            evolve(self.H, t)  # type: ignore[arg-type]

    @pytest.mark.parametrize("gamma", [-0.1, math.nan, math.inf, None, 10**400])
    def test_rejects_a_bad_rate(self, gamma: object) -> None:
        with pytest.raises(ValueError, match="gamma must be a finite number >= 0"):
            evolve(self.H, 1.0, gamma=gamma, n_steps=10)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("values", "kind", "shape"),
        [
            (torch.tensor([0.5, 0.5], dtype=torch.float64), "tensor", (2,)),
            (torch.full((2, 1), 0.5), "tensor", (2, 1)),
            (np.full(2, 0.5), "NumPy array", (2,)),
        ],
        ids=["tensor (2,)", "tensor (2, 1)", "ndarray (2,)"],
    )
    @pytest.mark.parametrize("name", ["t", "gamma"])
    def test_a_time_or_rate_of_more_than_one_element_is_refused(
        self, name: str, values: object, kind: str, shape: tuple[int, ...]
    ) -> None:
        """
        ``t`` and ``gamma`` are shared by the batch (#530): one value per
        sample is not read as such, whatever the batch size, even when every
        element is the same valid number.  The message names the shape, not
        ``.item()``, which would fail on more than one element.
        """
        batch = torch.stack([self.H, self.H])
        args = {"t": 1.0, "gamma": 0.5, name: values}
        message = f"{name} must be a single finite number >= 0, not a {kind} of shape {shape}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(batch, args["t"], gamma=args["gamma"], n_steps=10)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("make", "kind"),
        [
            (lambda: torch.tensor(0.5, dtype=torch.float64), "tensor"),
            (lambda: torch.tensor(0.5, dtype=torch.float64, requires_grad=True), "tensor"),
            (lambda: torch.tensor([0.5], dtype=torch.float64), "tensor"),
            (lambda: np.array(0.5), "NumPy array"),
        ],
        ids=["tensor ()", "tensor () requiring grad", "tensor (1,)", "ndarray ()"],
    )
    @pytest.mark.parametrize("name", ["t", "gamma"])
    def test_a_one_element_tensor_or_array_is_refused_naming_item(
        self, name: str, make: Callable[[], object], kind: str
    ) -> None:
        """
        Numbers only (#530, option A): ``float()`` would take a one-element
        tensor and drop its graph without a word, so it is refused, whether it
        requires grad or not, with a message naming ``.item()``.  What
        ``.item()`` returns is then accepted and evolves as the number does.
        """
        value = make()
        args: dict[str, object] = {"t": 0.5, "gamma": 0.5, name: value}
        message = (
            f"{name} must be a finite number >= 0, not a {kind}; got {value!r}. "
            f"Pass {name}.item() to use its value: no derivative with respect to "
            f"{name} is taken."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(self.H, args["t"], gamma=args["gamma"], n_steps=10)  # type: ignore[arg-type]
        args[name] = value.item()  # type: ignore[attr-defined]
        rho = evolve(self.H, args["t"], gamma=args["gamma"], n_steps=10)  # type: ignore[arg-type]
        assert torch.equal(rho, evolve(self.H, 0.5, gamma=0.5, n_steps=10))

    @pytest.mark.parametrize(
        ("make", "kind"),
        [
            (lambda: torch.tensor(math.nan, dtype=torch.float64), "tensor"),
            (lambda: torch.tensor(-1.0, dtype=torch.float64), "tensor"),
            (lambda: torch.tensor([math.inf], dtype=torch.float64), "tensor"),
            (lambda: torch.tensor(0.5 + 0j, dtype=torch.complex128), "tensor"),
            (lambda: torch.tensor(True), "tensor"),
            (lambda: torch.tensor(0.5, dtype=torch.float64, device="meta"), "tensor"),
            (lambda: np.array(math.nan), "NumPy array"),
        ],
        ids=["nan", "-1", "inf (1,)", "complex", "bool", "meta", "ndarray nan"],
    )
    @pytest.mark.parametrize("name", ["t", "gamma"])
    def test_a_one_element_tensor_or_array_of_a_bad_value_is_refused_without_item(
        self, name: str, make: Callable[[], object], kind: str
    ) -> None:
        """
        ``.item()`` is named only when its value would be accepted (#530):
        for a NaN, a negative, an infinite, a complex or a boolean element,
        or a meta tensor without a value, following the hint would only be
        refused again, so the message stops after the value.
        """
        value = make()
        args: dict[str, object] = {"t": 0.5, "gamma": 0.5, name: value}
        message = f"{name} must be a finite number >= 0, not a {kind}; got {value!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(self.H, args["t"], gamma=args["gamma"], n_steps=10)  # type: ignore[arg-type]

    @pytest.mark.parametrize("scalar", [np.float64, np.float32, np.int64])
    def test_numpy_scalars_are_numbers(self, scalar: Callable[[float], object]) -> None:
        """
        A NumPy scalar is a ``numbers.Real`` and stays accepted: one resonant
        atom ends at ``⟨n⟩ = sin²(Ωt/2)``, and ``gamma`` gives the state of
        the same Python float.
        """
        one = rydberg_hamiltonian(ONE_ATOM, 2.0, [0.0], c6=1.0)
        t = scalar(1)
        population = readout(evolve(one, t)).item()  # type: ignore[arg-type]
        assert population == pytest.approx(math.sin(2.0 * 1 / 2) ** 2, abs=1e-14)
        damped = evolve(one, 1.0, gamma=scalar(2), n_steps=20)  # type: ignore[arg-type]
        assert torch.equal(damped, evolve(one, 1.0, gamma=2.0, n_steps=20))

    def test_a_missing_step_count_is_reported_before_the_eigendecomposition(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cheapest argument error does not wait for the most expensive operation."""

        def no_eigh(*args: object, **kwargs: object) -> None:
            raise AssertionError("eigh ran before the arguments were checked")

        monkeypatch.setattr(torch.linalg, "eigh", no_eigh)
        with pytest.raises(ValueError, match="n_steps is required when gamma > 0"):
            evolve(self.H, 1.0, gamma=0.5)

    def test_dephasing_needs_a_step_count(self) -> None:
        """No default: the step the result is accurate at depends on γ and on ``H``."""
        with pytest.raises(ValueError, match="n_steps is required when gamma > 0"):
            evolve(self.H, 1.0, gamma=0.5)

    @pytest.mark.parametrize("n_steps", [0, -3, 2.0, True, "10"])
    @pytest.mark.parametrize("gamma", [0.0, 0.5])
    def test_rejects_a_bad_step_count_with_and_without_dephasing(
        self, gamma: float, n_steps: object
    ) -> None:
        with pytest.raises(ValueError, match="n_steps must be a positive int"):
            evolve(self.H, 1.0, gamma=gamma, n_steps=n_steps)  # type: ignore[arg-type]

    def test_gamma_and_n_steps_are_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="positional"):
            evolve(self.H, 1.0, 0.5, 10)  # type: ignore[misc]


#: The smallest ``int`` that ``float()`` refuses, ``2^1024 − 2^970`` (#884): the
#: midpoint between the largest ``float64``, ``2^1024 − 2^971``, and ``2^1024``,
#: which rounds to even, ``2^1024``, and overflows.
FLOAT_OVERFLOW = 2**1024 - 2**970

#: The refusal of a step count whose step ``t / n_steps`` is not a float (#884).
NO_STEP = "the counts that convert to a finite float64 for the step t / n_steps"

#: Step counts from ``2^1024 − 2^970`` on, each of which raised Python's bare
#: ``OverflowError: int too large to convert to float`` at ``dt = t / steps``.
BEYOND_THE_FLOAT_RANGE = [
    pytest.param(FLOAT_OVERFLOW, id="2^1024-2^970"),
    pytest.param(2**1024, id="2^1024"),
    pytest.param(10**400, id="10^400"),
]


class _Stepped(Exception):
    """Raised by a stand-in for ``_propagator`` with the step it is given."""


def stepped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the splitting stop at its first propagator, raising :class:`_Stepped` with ``dt``."""

    def first_step(h: torch.Tensor, tau: float) -> torch.Tensor:
        raise _Stepped(tau)

    monkeypatch.setattr(lindblad, "_propagator", first_step)


class TestStepCountsBeyondTheFloatRange:
    """
    #884: with ``gamma > 0``, ``n_steps`` from ``2^1024 − 2^970`` on is refused naming it.

    The step is ``dt = t / n_steps``, a Python ``float`` divided by an
    ``int``, which converts the ``int`` to ``float64`` first, whatever ``t``.
    Without dephasing ``n_steps`` is not used and takes any count.
    """

    H = rydberg_hamiltonian(AtomRegister.chain(2, 1.0), 2.0, [0.1, 0.2], c6=1.0)

    def test_float64_holds_every_count_below_2_1024_minus_2_970_and_none_from_it(self) -> None:
        assert float(FLOAT_OVERFLOW - 1) == sys.float_info.max == 2**1024 - 2**971
        with pytest.raises(OverflowError, match="^int too large to convert to float$"):
            float(FLOAT_OVERFLOW)
        # The step itself, at t = 0 as well: the int is converted before dividing.
        assert 0.1 / (FLOAT_OVERFLOW - 1) == 0.1 / sys.float_info.max > 0
        with pytest.raises(OverflowError, match="^int too large to convert to float$"):
            0.0 / FLOAT_OVERFLOW
        assert lindblad._FLOAT_OVERFLOW == FLOAT_OVERFLOW

    def test_the_largest_count_takes_its_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stepped(monkeypatch)
        with pytest.raises(_Stepped) as reached:
            evolve(self.H, 0.1, gamma=0.5, n_steps=FLOAT_OVERFLOW - 1)
        assert reached.value.args == (0.1 / sys.float_info.max,)

    @pytest.mark.parametrize("n_steps", BEYOND_THE_FLOAT_RANGE)
    def test_a_count_beyond_it_is_refused_naming_n_steps(
        self, n_steps: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_eigh(*args: object, **kwargs: object) -> None:
            raise AssertionError("eigh ran before n_steps was checked")

        monkeypatch.setattr(torch.linalg, "eigh", no_eigh)
        message = (
            f"n_steps must be less than 2^1024 - 2^970 when gamma > 0, {NO_STEP}; got {n_steps!r}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(self.H, 0.1, gamma=0.5, n_steps=n_steps)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(self.H, 0.0, gamma=0.5, n_steps=n_steps)

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        message = (
            f"n_steps must be less than 2^1024 - 2^970 when gamma > 0, {NO_STEP}; "
            "got an int of 5001 digits."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            evolve(self.H, 0.1, gamma=0.5, n_steps=10**5000)

    @pytest.mark.parametrize(
        "n_steps", [*BEYOND_THE_FLOAT_RANGE, pytest.param(10**5000, id="10^5000")]
    )
    def test_without_dephasing_any_count_gives_the_exact_state(self, n_steps: int) -> None:
        rho0 = torch.eye(4, dtype=C128) / 4
        assert torch.equal(evolve(self.H, 0.1, gamma=0.0, n_steps=n_steps), evolve(self.H, 0.1))
        assert torch.equal(
            evolve(self.H, 0.1, n_steps=n_steps, rho0=rho0), evolve(self.H, 0.1, rho0=rho0)
        )
