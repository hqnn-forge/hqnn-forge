"""
tests/test_rydberg_hamiltonian.py
=================================
``rydberg_hamiltonian`` (#496) against the closed-form limits of
``docs/rydberg-model.md``: the single-atom matrix, the doubly excited
diagonal entry, the Kronecker sum without interactions, the ``1/r^6`` tail,
the basis ordering, and the batched call.

Every expected matrix is built another way than the function builds it: typed
in by hand, assembled from ``torch.kron`` of single-atom factors, or returned
by ``qml.matrix`` for the same operator written in PennyLane.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import torch
from torch.autograd import forward_ad
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten

from hqnn_forge.rydberg import DEFAULT_C6, MAX_ATOMS, AtomRegister, rydberg_hamiltonian

C128 = torch.complex128


def single_atom(omega: float, delta: float) -> torch.Tensor:
    """``[[0, Ω/2], [Ω/2, −Δ]]`` in the basis ``(|g⟩, |r⟩)``, typed in."""
    return torch.tensor([[0.0, omega / 2], [omega / 2, -delta]], dtype=C128)


def kronecker_sum(factors: list[torch.Tensor]) -> torch.Tensor:
    """``Σ_i 1 ⊗ … ⊗ h_i ⊗ … ⊗ 1`` with factor ``i`` at position ``i`` from the left."""
    n = len(factors)
    total = torch.zeros(2**n, 2**n, dtype=C128)
    for i, factor in enumerate(factors):
        term = torch.ones(1, 1, dtype=C128)
        for j in range(n):
            term = torch.kron(term, factor if j == i else torch.eye(2, dtype=C128))
        total = total + term
    return total


def pennylane_matrix(
    register: AtomRegister,
    omega: list[float],
    delta: list[float],
    c6: float,
    interactions: bool,
) -> torch.Tensor:
    """The same operator written with PennyLane gates, atom ``i`` on wire ``i``."""
    n = register.n_atoms
    positions = register.positions.tolist()
    op = qml.s_prod(0.0, qml.Identity(0))
    for i in range(n):
        number = qml.Projector([1], wires=i)  # n_i = |r⟩⟨r|_i with |r⟩ = |1⟩
        op = op + qml.s_prod(omega[i] / 2, qml.PauliX(i)) - qml.s_prod(delta[i], number)
    if interactions:
        for i in range(n):
            for j in range(i + 1, n):
                v = c6 / math.dist(positions[i], positions[j]) ** 6
                pair = qml.Projector([1], wires=i) @ qml.Projector([1], wires=j)
                op = op + qml.s_prod(v, pair)
    return torch.as_tensor(qml.matrix(op, wire_order=range(n)), dtype=C128)


class TestOneAtom:
    @pytest.mark.parametrize(("omega", "delta"), [(2.0, 0.0), (4 * math.pi, 7.5), (1.3, -0.4)])
    def test_matrix_is_the_one_of_the_model_page(self, omega: float, delta: float) -> None:
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), omega, [delta], c6=DEFAULT_C6)
        assert h.dtype == C128
        assert h.shape == (2, 2)
        assert torch.equal(h, single_atom(omega, delta))

    def test_omega_is_the_rabi_frequency_not_half_of_it(self) -> None:
        """The splitting on resonance is Ω: eigenvalues ``±Ω/2``, not ``±Ω``."""
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), 3.0, [0.0], c6=DEFAULT_C6)
        assert torch.linalg.eigvalsh(h).tolist() == pytest.approx([-1.5, 1.5], rel=1e-14)

    def test_positive_detuning_lowers_the_rydberg_state(self) -> None:
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), 0.0, [2.5], c6=DEFAULT_C6)
        assert h.tolist() == [[0j, 0j], [0j, -2.5 + 0j]]


class TestTwoAtoms:
    OMEGA = 2.0
    DELTA = [0.7, -1.9]
    C6 = 1.0e6
    R = 5.0

    def test_doubly_excited_entry_is_minus_both_detunings_plus_the_interaction(self) -> None:
        """``⟨rr|H|rr⟩ = −Δ_0 − Δ_1 + C6 / r^6`` at index 3 = ``|rr⟩``."""
        register = AtomRegister([[1.0, 2.0], [1.0 + 3.0, 2.0 + 4.0]])  # 3-4-5: r = 5 µm
        h = rydberg_hamiltonian(register, self.OMEGA, self.DELTA, c6=self.C6)
        expected = -0.7 + 1.9 + 1.0e6 / 15625
        assert h[3, 3].real.item() == pytest.approx(expected, rel=1e-14)
        assert h[3, 3].imag.item() == 0.0

    def test_whole_matrix_by_hand(self) -> None:
        """Order ``|gg⟩, |gr⟩, |rg⟩, |rr⟩``: atom 0 is the left factor."""
        register = AtomRegister.chain(2, self.R)
        h = rydberg_hamiltonian(register, self.OMEGA, self.DELTA, c6=self.C6)
        v = 1.0e6 / 15625  # = 64
        expected = torch.tensor(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 1.9, 0.0, 1.0],  # |gr⟩: −Δ_1
                [1.0, 0.0, -0.7, 1.0],  # |rg⟩: −Δ_0
                [0.0, 1.0, 1.0, 1.2 + v],  # |rr⟩: −Δ_0 − Δ_1 + V
            ],
            dtype=C128,
        )
        assert torch.allclose(h, expected, rtol=1e-14, atol=0)

    def test_without_interactions_it_is_the_kronecker_sum(self) -> None:
        register = AtomRegister.chain(2, self.R)
        h = rydberg_hamiltonian(register, self.OMEGA, self.DELTA, c6=self.C6, interactions=False)
        expected = kronecker_sum([single_atom(self.OMEGA, d) for d in self.DELTA])
        assert torch.allclose(h, expected, rtol=1e-14, atol=0)

    def test_interactions_false_drops_the_pair_term_and_nothing_else(self) -> None:
        """The difference is ``V`` on ``|rr⟩⟨rr|`` and zero elsewhere."""
        register = AtomRegister.chain(2, self.R)
        on = rydberg_hamiltonian(register, self.OMEGA, self.DELTA, c6=self.C6)
        off = rydberg_hamiltonian(register, self.OMEGA, self.DELTA, c6=self.C6, interactions=False)
        expected = torch.zeros(4, 4, dtype=C128)
        expected[3, 3] = 1.0e6 / 15625
        assert torch.allclose(on - off, expected, rtol=1e-12, atol=0)

    def test_a_negative_c6_lowers_the_doubly_excited_state(self) -> None:
        h = rydberg_hamiltonian(AtomRegister.chain(2, 2.0), 1.0, [0.0, 0.0], c6=-64.0)
        assert h[3, 3] == -1.0


class TestThreeAtomChain:
    def test_next_nearest_coupling_is_one_64th_of_the_nearest(self) -> None:
        """Read off the diagonal at ``Δ = 0``: ``|rrg⟩`` = 6, ``|grr⟩`` = 3, ``|rgr⟩`` = 5."""
        h = rydberg_hamiltonian(AtomRegister.chain(3, 5.0), 2.0, [0.0, 0.0, 0.0], c6=1.0e6)
        diagonal = h.diagonal().real
        nearest = 1.0e6 / 5.0**6
        assert diagonal[0b110].item() == pytest.approx(nearest, rel=1e-14)
        assert diagonal[0b011].item() == pytest.approx(nearest, rel=1e-14)
        assert (diagonal[0b101] / diagonal[0b110]).item() == pytest.approx(1 / 64, rel=1e-13)
        # all three excited: both nearest pairs and the next-nearest one
        assert diagonal[0b111].item() == pytest.approx(nearest * (2 + 1 / 64), rel=1e-14)
        # at most one excitation: no pair, no interaction
        assert diagonal[[0b000, 0b001, 0b010, 0b100]].tolist() == [0.0, 0.0, 0.0, 0.0]

    def test_without_interactions_it_is_the_kronecker_sum(self) -> None:
        omega, delta = [1.0, 2.0, 3.0], [0.5, -0.25, 1.5]
        h = rydberg_hamiltonian(
            AtomRegister.chain(3, 5.0), omega, delta, c6=1.0e6, interactions=False
        )
        expected = kronecker_sum([single_atom(o, d) for o, d in zip(omega, delta, strict=True)])
        assert torch.allclose(h, expected, rtol=1e-14, atol=0)


class TestBasisOrdering:
    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 4])
    def test_a_detuning_on_one_atom_moves_exactly_the_entries_with_that_bit_set(
        self, n_atoms: int
    ) -> None:
        """Atom ``i`` is bit ``N − 1 − i`` of the index: atom 0 the most significant."""
        register = AtomRegister.chain(n_atoms, 6.0)
        zero = [0.0] * n_atoms
        base = rydberg_hamiltonian(register, 1.5, zero, c6=DEFAULT_C6)
        for atom in range(n_atoms):
            delta = list(zero)
            delta[atom] = 0.75
            moved = rydberg_hamiltonian(register, 1.5, delta, c6=DEFAULT_C6) - base
            expected = torch.zeros(2**n_atoms, dtype=torch.float64)
            for index in range(2**n_atoms):
                label = format(index, f"0{n_atoms}b")  # |b_0 b_1 … b_{N−1}⟩ as text
                if label[atom] == "1":
                    expected[index] = -0.75
            # −0.75 is added to entries that also hold V, so equal to rounding only
            assert torch.allclose(moved.diagonal().real, expected, rtol=0, atol=1e-12)
            off_diagonal = moved - torch.diag(moved.diagonal())
            assert torch.equal(off_diagonal, torch.zeros_like(off_diagonal))

    def test_two_atom_number_operator_of_the_model_page(self) -> None:
        """``n_0 = diag(0, 0, 1, 1)`` and ``n_1 = diag(0, 1, 0, 1)``: ``H = −n_i`` at Ω = 0."""
        register = AtomRegister.chain(2, 6.0)
        n0 = -rydberg_hamiltonian(register, 0.0, [1.0, 0.0], c6=DEFAULT_C6, interactions=False)
        n1 = -rydberg_hamiltonian(register, 0.0, [0.0, 1.0], c6=DEFAULT_C6, interactions=False)
        assert n0.diagonal().real.tolist() == [0.0, 0.0, 1.0, 1.0]
        assert n1.diagonal().real.tolist() == [0.0, 1.0, 0.0, 1.0]

    def test_a_drive_on_one_atom_flips_that_tensor_factor(self) -> None:
        """Ω on atom 0 of 3 only: ``(Ω/2) X ⊗ 1 ⊗ 1``.  An end atom: the middle one
        would sit on the same factor with the bit order reversed."""
        h = rydberg_hamiltonian(
            AtomRegister.chain(3, 6.0),
            [3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            c6=DEFAULT_C6,
            interactions=False,
        )
        x = torch.tensor([[0.0, 1.5], [1.5, 0.0]], dtype=C128)
        eye = torch.eye(2, dtype=C128)
        assert torch.equal(h, torch.kron(torch.kron(x, eye), eye))

    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize("shape", ["chain", "ring"])
    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 4, 5])
    def test_matches_pennylanes_matrix_in_its_wire_order(
        self, n_atoms: int, shape: str, interactions: bool
    ) -> None:
        """Per-atom Ω and Δ, all different, so a permuted atom would show."""
        register = getattr(AtomRegister, shape)(n_atoms, 5.5)
        omega = [1.0 + 0.37 * i for i in range(n_atoms)]
        delta = [0.9 - 0.61 * i for i in range(n_atoms)]
        h = rydberg_hamiltonian(register, omega, delta, c6=1.0e5, interactions=interactions)
        expected = pennylane_matrix(register, omega, delta, 1.0e5, interactions)
        assert h.shape == (2**n_atoms, 2**n_atoms)
        assert torch.allclose(h, expected, rtol=1e-12, atol=1e-12)

    def test_an_irregular_register_matches_pennylane(self) -> None:
        """No two distances equal, so every ``V_ij`` has to sit on its own pair."""
        register = AtomRegister([[0.0, 0.0], [4.1, 0.3], [1.2, 6.5], [9.0, 5.0]])
        omega = [2.0, 2.5, 3.0, 3.5]
        delta = [0.3, -1.1, 2.2, 0.8]
        h = rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6)
        expected = pennylane_matrix(register, omega, delta, DEFAULT_C6, True)
        assert torch.allclose(h, expected, rtol=1e-12, atol=1e-12)


class TestHermiticity:
    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize("n_atoms", [1, 2, 3, 6])
    def test_equal_to_its_conjugate_transpose_exactly(
        self, n_atoms: int, interactions: bool
    ) -> None:
        generator = torch.Generator().manual_seed(n_atoms)
        omega = torch.rand(4, n_atoms, generator=generator, dtype=torch.float64) * 10
        delta = torch.randn(4, n_atoms, generator=generator, dtype=torch.float64) * 10
        h = rydberg_hamiltonian(
            AtomRegister.ring(n_atoms, 5.0), omega, delta, c6=DEFAULT_C6, interactions=interactions
        )
        assert torch.equal(h, h.mH)
        assert torch.equal(h.imag, torch.zeros_like(h.imag))  # φ = 0: a real matrix

    def test_trace_is_the_sum_of_the_diagonal_terms(self) -> None:
        """``Tr n_i = 2^(N−1)``, ``Tr n_i n_j = 2^(N−2)``, ``Tr X_i = 0``."""
        register = AtomRegister.chain(3, 5.0)
        delta = [0.5, -0.25, 1.5]
        h = rydberg_hamiltonian(register, 2.0, delta, c6=1.0e6)
        v = 1.0e6 / 5.0**6
        expected = -4 * sum(delta) + 2 * (v + v + v / 64)
        assert torch.trace(h).real.item() == pytest.approx(expected, rel=1e-13)


class TestOmega:
    def test_a_scalar_drives_every_atom(self) -> None:
        register = AtomRegister.chain(3, 5.0)
        delta = [0.5, -0.25, 1.5]
        scalar = rydberg_hamiltonian(register, 2.0, delta, c6=1.0e6)
        per_atom = rydberg_hamiltonian(register, [2.0, 2.0, 2.0], delta, c6=1.0e6)
        zero_dim = rydberg_hamiltonian(register, torch.tensor(2.0), delta, c6=1.0e6)
        assert torch.equal(scalar, per_atom)
        assert torch.equal(scalar, zero_dim)

    def test_python_floats_keep_double_precision(self) -> None:
        """``torch.as_tensor`` alone would read them as float32: 0.1 → 0.10000000149."""
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), 0.2, [0.1], c6=DEFAULT_C6)
        assert h.real.tolist() == [[0.0, 0.1], [0.1, -0.1]]

    def test_float32_and_integer_inputs_give_the_float64_matrix(self) -> None:
        register = AtomRegister.chain(2, 5.0)
        h = rydberg_hamiltonian(register, 2, torch.tensor([1, -2]), c6=1.0e6)
        expected = rydberg_hamiltonian(register, 2.0, [1.0, -2.0], c6=1.0e6)
        assert h.dtype == C128
        assert torch.equal(h, expected)
        h32 = rydberg_hamiltonian(register, 2.0, torch.tensor([0.5, 0.25]), c6=1.0e6)
        assert h32.dtype == C128
        assert h32[1, 1] == -0.25


class TestBatch:
    N = 3
    BATCH = 5

    def setup_method(self) -> None:
        generator = torch.Generator().manual_seed(7)
        self.register = AtomRegister.chain(self.N, 5.0)
        self.delta = torch.randn(self.BATCH, self.N, generator=generator, dtype=torch.float64)
        self.omega = torch.rand(self.BATCH, self.N, generator=generator, dtype=torch.float64) + 1

    def loop(self, omega: object, delta: torch.Tensor, **kwargs: bool) -> torch.Tensor:
        """One unbatched call per sample; ``omega`` is indexed where it is batched."""
        rows = []
        for b in range(delta.shape[0]):
            omega_b = omega[b] if isinstance(omega, torch.Tensor) and omega.ndim == 2 else omega
            rows.append(
                rydberg_hamiltonian(self.register, omega_b, delta[b], c6=1.0e6, **kwargs)  # type: ignore[arg-type]
            )
        return torch.stack(rows)

    @pytest.mark.parametrize("interactions", [True, False])
    def test_batched_delta_with_a_scalar_omega_equals_a_loop(self, interactions: bool) -> None:
        h = rydberg_hamiltonian(
            self.register, 2.0, self.delta, c6=1.0e6, interactions=interactions
        )
        assert h.shape == (self.BATCH, 8, 8)
        assert torch.equal(h, self.loop(2.0, self.delta, interactions=interactions))

    def test_batched_delta_with_a_per_atom_omega_equals_a_loop(self) -> None:
        omega = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        h = rydberg_hamiltonian(self.register, omega, self.delta, c6=1.0e6)
        assert torch.equal(h, self.loop(omega, self.delta))

    def test_both_batched_equals_a_loop(self) -> None:
        h = rydberg_hamiltonian(self.register, self.omega, self.delta, c6=1.0e6)
        assert torch.equal(h, self.loop(self.omega, self.delta))

    def test_one_global_omega_per_sample_has_shape_batch_by_1(self) -> None:
        omega = self.omega[:, :1]  # (batch, 1)
        h = rydberg_hamiltonian(self.register, omega, self.delta, c6=1.0e6)
        expected = torch.stack(
            [
                rydberg_hamiltonian(self.register, omega[b, 0].item(), self.delta[b], c6=1.0e6)
                for b in range(self.BATCH)
            ]
        )
        assert torch.equal(h, expected)

    def test_a_batched_omega_alone_batches_the_result(self) -> None:
        delta = self.delta[0]
        h = rydberg_hamiltonian(self.register, self.omega, delta, c6=1.0e6)
        expected = torch.stack(
            [
                rydberg_hamiltonian(self.register, self.omega[b], delta, c6=1.0e6)
                for b in range(self.BATCH)
            ]
        )
        assert h.shape == (self.BATCH, 8, 8)
        assert torch.equal(h, expected)

    def test_a_batch_of_one_keeps_its_batch_axis(self) -> None:
        h = rydberg_hamiltonian(self.register, 2.0, self.delta[:1], c6=1.0e6)
        assert h.shape == (1, 8, 8)
        assert torch.equal(h[0], rydberg_hamiltonian(self.register, 2.0, self.delta[0], c6=1.0e6))

    def test_a_one_dimensional_omega_is_per_atom_even_when_the_batch_has_that_size(self) -> None:
        """Batch of 3 on 3 atoms: ``omega`` of shape ``(3,)`` is read along the atoms."""
        omega = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        delta = self.delta[:3]
        h = rydberg_hamiltonian(self.register, omega, delta, c6=1.0e6)
        # sample 0, atom 2 (least significant bit): ⟨000|H|001⟩ = Ω_2 / 2
        assert h[0, 0b000, 0b001] == 1.5
        assert h[2, 0b000, 0b100] == 0.5


class TestGradients:
    def test_derivatives_are_the_operators_of_the_hamiltonian(self) -> None:
        """``∂H/∂Δ_i = −n_i`` and ``∂H/∂Ω = ½ Σ_i X_i``, here contracted with a fixed matrix."""
        register = AtomRegister.chain(2, 5.0)
        omega = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        delta = torch.tensor([0.3, -0.8], dtype=torch.float64, requires_grad=True)
        probe = torch.arange(16, dtype=torch.float64).reshape(4, 4)
        h = rydberg_hamiltonian(register, omega, delta, c6=1.0e6)
        (h.real * probe).sum().backward()
        # n_0 = diag(0,0,1,1), n_1 = diag(0,1,0,1); probe diagonal is 0, 5, 10, 15
        assert delta.grad is not None
        assert omega.grad is not None
        assert delta.grad.tolist() == [-(10.0 + 15.0), -(5.0 + 15.0)]
        # X_0 + X_1 has ones at (0,1),(0,2),(1,3),(2,3) and transposes: probe sums to 60
        assert omega.grad.item() == pytest.approx(0.5 * 60.0, rel=1e-14)

    REGISTER = AtomRegister.chain(3, 5.0)

    @staticmethod
    def _list_refusal(name: str, container: str) -> str:
        return (
            f"{name} must be one tensor to keep a derivative, such as torch.stack(...) of its "
            f"elements; got a {container} holding a tensor that requires grad or has a "
            f"forward-mode tangent, which NumPy would convert without its derivative."
        )

    @pytest.mark.parametrize("name", ["omega", "delta", "phase"])
    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda p: [p, 2 * p, 3 * p], id="list"),
            pytest.param(lambda p: (p, 2 * p, 3 * p), id="tuple"),
            pytest.param(lambda p: [0.0, p, 0.0], id="one tensor among floats"),
            pytest.param(lambda p: [[0.0, 0.0, 0.0], [p, 0.0, 0.0]], id="nested batch"),
        ],
    )
    def test_a_list_of_tensors_that_require_grad_is_refused_naming_torch_stack(
        self, name: str, build: Callable[[torch.Tensor], Any]
    ) -> None:
        """#527 (D1): torch raised "Can't call numpy() on Tensor that requires grad"."""
        p = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        value = build(p)
        arguments: dict[str, Any] = {"omega": 1.0, "delta": [0.0, 0.0, 0.0], name: value}
        if name != "delta" and isinstance(value[0], list):
            arguments["delta"] = [[0.0, 0.0, 0.0]] * 2
        message = self._list_refusal(name, type(value).__name__)
        with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
            rydberg_hamiltonian(self.REGISTER, c6=DEFAULT_C6, **arguments)

    @pytest.mark.parametrize("name", ["omega", "delta"])
    def test_a_list_of_dual_tensors_is_refused_not_stripped_of_its_tangent(
        self, name: str
    ) -> None:
        """
        #527 (D1): a list of forward-mode dual tensors went through NumPy and lost its tangent.

        On the parent of this change ``rydberg_hamiltonian`` returned a matrix
        without a tangent for ``[dual, dual, dual]``, so ``jvp`` saw a zero
        derivative.  Both ways of making one are refused now.
        """
        message = f"^{re.escape(self._list_refusal(name, 'list'))}$"
        base: dict[str, Any] = {"omega": 1.0, "delta": [0.0, 0.0, 0.0]}
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(
                torch.tensor(0.5, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
            )
            assert not dual.requires_grad  # what a requires_grad check alone would miss
            with pytest.raises(TypeError, match=message):
                rydberg_hamiltonian(
                    self.REGISTER, c6=DEFAULT_C6, **{**base, name: [dual, 2 * dual, 3 * dual]}
                )

        def trace(p: torch.Tensor) -> torch.Tensor:
            arguments: dict[str, Any] = {**base, name: [p, 2 * p, 3 * p]}
            return rydberg_hamiltonian(self.REGISTER, c6=DEFAULT_C6, **arguments).real.sum()

        one = torch.tensor(1.0, dtype=torch.float64)
        with pytest.raises(TypeError, match=message):
            torch.func.jvp(trace, (one,), (one,))

    def test_the_stacked_list_keeps_the_derivatives_of_both_modes(self) -> None:
        """
        ``torch.stack`` of the refused list: derivatives counted from the matrix elements.

        For ``N = 3``, ``Δ = (p, 2p, 3p)``: ``Tr H = −Σ_i Δ_i 2^(N−1) + const``,
        since atom ``i`` is ``|r⟩`` in half of the ``2^N`` basis states, so
        ``d Tr H / dp = −(1 + 2 + 3) · 4 = −24``.  For ``Ω = (p, 2p, 3p)``, the
        sum of all entries holds ``Ω_i/2`` once per row for each atom,
        ``Σ_i Ω_i/2 · 2^N``, so its derivative is ``(1 + 2 + 3) · 4 = 24``.
        """
        p = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        delta = torch.stack([p, 2 * p, 3 * p])
        trace = rydberg_hamiltonian(self.REGISTER, 1.0, delta, c6=DEFAULT_C6).real.trace()
        (grad,) = torch.autograd.grad(trace, p)
        assert grad.item() == -24.0
        omega = torch.stack([p, 2 * p, 3 * p])
        total = rydberg_hamiltonian(self.REGISTER, omega, [0.0] * 3, c6=DEFAULT_C6).real.sum()
        (grad,) = torch.autograd.grad(total, p)
        assert grad.item() == 24.0

        def stacked_trace(q: torch.Tensor) -> torch.Tensor:
            h = rydberg_hamiltonian(self.REGISTER, 1.0, torch.stack([q, 2 * q, 3 * q]), c6=1.0)
            return h.real.trace()

        one = torch.tensor(1.0, dtype=torch.float64)
        tangent = torch.func.jvp(stacked_trace, (one,), (one,))[1]
        assert tangent.item() == -24.0

    def test_constant_tensors_in_a_list_convert_as_their_numbers(self) -> None:
        """``[q, 2q, 3q]`` without grad works as on the parent of #527, and so does
        a list of tensors that require grad under ``torch.no_grad()``, where no
        derivative is recorded either way."""
        q = torch.tensor(0.5)  # float32 values, exact in float64
        expected = rydberg_hamiltonian(self.REGISTER, 1.0, [0.5, 1.0, 1.5], c6=DEFAULT_C6)
        assert torch.equal(
            rydberg_hamiltonian(self.REGISTER, 1.0, [q, 2 * q, 3 * q], c6=DEFAULT_C6), expected
        )
        p = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            h = rydberg_hamiltonian(self.REGISTER, 1.0, [p, 2 * p, 3 * p], c6=DEFAULT_C6)
        assert torch.equal(h, expected)
        assert not h.requires_grad
        # the hand value of one entry: |rrr⟩ has −ΣΔ + V01 + V12 + V02 = −3 + 2·C6/5^6 + C6/10^6
        rrr = -3.0 + 2 * DEFAULT_C6 / 5**6 + DEFAULT_C6 / 10**6
        assert h[7, 7].real.item() == pytest.approx(rrr, rel=1e-14)


class TestAtomCount:
    def test_the_cap_is_the_documented_ten_atoms(self) -> None:
        assert MAX_ATOMS == 10

    def test_one_atom_over_the_cap_is_an_error_before_anything_is_allocated(self) -> None:
        register = AtomRegister.chain(MAX_ATOMS + 1, 5.0)
        with pytest.raises(ValueError, match=r"at most 10 atoms.*got 11"):
            rydberg_hamiltonian(register, 1.0, [0.0] * (MAX_ATOMS + 1), c6=DEFAULT_C6)

    def test_a_register_itself_may_be_larger(self) -> None:
        """The cap belongs to the dense matrix; a register of 30 atoms is fine (#418)."""
        assert AtomRegister.chain(30, 5.0).interaction_matrix(DEFAULT_C6).shape == (30, 30)

    def test_the_cap_itself_builds_and_keeps_the_ordering(self) -> None:
        n = MAX_ATOMS
        delta = [0.0] * n
        delta[0] = 1.0  # atom 0: the most significant bit, the upper half of the diagonal
        h = rydberg_hamiltonian(
            AtomRegister.chain(n, 5.0), 2.0, delta, c6=DEFAULT_C6, interactions=False
        )
        assert h.shape == (2**n, 2**n)
        diagonal = h.diagonal().real
        assert torch.equal(
            diagonal[: 2 ** (n - 1)], torch.zeros(2 ** (n - 1), dtype=diagonal.dtype)
        )
        assert torch.equal(
            diagonal[2 ** (n - 1) :], -torch.ones(2 ** (n - 1), dtype=diagonal.dtype)
        )
        # each row holds one entry Ω/2 per atom
        assert h.real.sum(dim=1)[0].item() == pytest.approx(n * 1.0, rel=1e-14)


class TestAllocation:
    @pytest.mark.parametrize("batched", [False, True])
    def test_no_intermediate_float64_dense_hamiltonian(
        self, batched: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dense Hamiltonian is allocated once as complex128 without float64 intermediate (#529, #591)."""
        n = 3
        dim = 2**n
        register = AtomRegister.chain(n, 5.0)
        omega: float | torch.Tensor = 2.0
        delta: list[float] | torch.Tensor = [0.1, 0.2, 0.3]
        if batched:
            omega = torch.tensor([[2.0], [3.0]], dtype=torch.float64)
            delta = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float64)

        dense_float64: list[tuple[str, torch.Size]] = []

        def check(tensor: Any, op_name: str) -> None:
            if (
                isinstance(tensor, torch.Tensor)
                and tensor.dtype == torch.float64
                and tensor.ndim >= 2
                and tensor.shape[-2:] == (dim, dim)
            ):
                dense_float64.append((op_name, tensor.shape))

        orig_diag_embed = torch.diag_embed

        def spy_diag_embed(input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            res = orig_diag_embed(input, *args, **kwargs)
            check(res, "diag_embed")
            return res

        orig_to = torch.Tensor.to

        def spy_to(self_tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            check(self_tensor, "Tensor.to(input)")
            res = orig_to(self_tensor, *args, **kwargs)
            check(res, "Tensor.to(output)")
            return res

        orig_zeros = torch.zeros

        def spy_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
            res = orig_zeros(*args, **kwargs)
            check(res, "zeros")
            return res

        orig_empty = torch.empty

        def spy_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
            res = orig_empty(*args, **kwargs)
            check(res, "empty")
            return res

        monkeypatch.setattr(torch, "diag_embed", spy_diag_embed)
        monkeypatch.setattr(torch.Tensor, "to", spy_to)
        monkeypatch.setattr(torch, "zeros", spy_zeros)
        monkeypatch.setattr(torch, "empty", spy_empty)

        h = rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6)

        assert h.dtype == C128
        assert not dense_float64, f"Found intermediate float64 dense Hamiltonian: {dense_float64}"


class TestValidation:
    REGISTER = AtomRegister.chain(3, 5.0)

    def test_rejects_something_that_is_not_a_register(self) -> None:
        with pytest.raises(TypeError, match="register must be an AtomRegister"):
            rydberg_hamiltonian([[0.0, 0.0]], 1.0, [0.0], c6=DEFAULT_C6)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "delta",
        [
            0.5,  # a scalar: delta is per atom
            [0.0, 0.0],  # one atom short
            [0.0, 0.0, 0.0, 0.0],  # one too many
            [[0.0, 0.0]],  # batched, one atom short
            [[[0.0, 0.0, 0.0]]],  # two batch axes
        ],
    )
    def test_rejects_a_delta_of_the_wrong_shape(self, delta: object) -> None:
        with pytest.raises(ValueError, match=r"delta must have shape \(3,\) or \(batch, 3\)"):
            rydberg_hamiltonian(self.REGISTER, 1.0, delta, c6=DEFAULT_C6)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "omega",
        [
            [1.0, 2.0],  # neither one value nor one per atom
            [[1.0, 2.0, 3.0]] * 4,  # batch of 4 against a batch of 2
            [[[1.0]]],  # two batch axes
            [1.0],  # one-dimensional, so per-atom, and two atoms short
            [[1.0, 2.0, 3.0]],  # batch of 1 against a batch of 2: not broadcast
            [[1.0]],  # the same for one global omega per sample
        ],
    )
    def test_rejects_an_omega_of_the_wrong_shape(self, omega: object) -> None:
        delta = torch.zeros(2, 3, dtype=torch.float64)
        with pytest.raises(ValueError, match=r"omega must be a scalar.*\(batch, 1\)"):
            rydberg_hamiltonian(self.REGISTER, omega, delta, c6=DEFAULT_C6)  # type: ignore[arg-type]

    @pytest.mark.parametrize("delta_shape", [(3,), (1, 3)])
    def test_a_one_long_omega_is_not_a_global_one_even_for_a_batch_of_1(
        self, delta_shape: tuple[int, ...]
    ) -> None:
        """``(batch,)`` with ``batch = 1`` on 3 atoms: refused like any other batch size."""
        delta = torch.zeros(delta_shape, dtype=torch.float64)
        with pytest.raises(ValueError, match=r"omega must be a scalar.*\(batch, 1\)"):
            rydberg_hamiltonian(self.REGISTER, torch.ones(1), delta, c6=DEFAULT_C6)

    def test_a_batch_of_1_delta_is_not_broadcast_to_the_batch_of_omega(self) -> None:
        delta = torch.zeros(1, 3, dtype=torch.float64)
        with pytest.raises(ValueError, match=r"omega must be a scalar.*\(batch, 1\)"):
            rydberg_hamiltonian(self.REGISTER, torch.ones(4, 1), delta, c6=DEFAULT_C6)

    def test_on_one_atom_a_one_long_omega_is_the_per_atom_shape(self) -> None:
        """``N = 1``: ``(1,)`` is ``(N,)`` and ``(batch, 1)`` is ``(batch, N)``; ``(batch,)`` raises."""
        one = AtomRegister([[0.0, 0.0]])
        delta = torch.tensor([[0.5], [0.25]], dtype=torch.float64)
        shared = rydberg_hamiltonian(one, [2.0], delta, c6=DEFAULT_C6)
        assert shared.real.tolist() == [[[0.0, 1.0], [1.0, -0.5]], [[0.0, 1.0], [1.0, -0.25]]]
        per_sample = rydberg_hamiltonian(one, [[2.0], [4.0]], delta, c6=DEFAULT_C6)
        assert per_sample.real.tolist() == [[[0.0, 1.0], [1.0, -0.5]], [[0.0, 2.0], [2.0, -0.25]]]
        with pytest.raises(ValueError, match=r"omega must be a scalar.*\(batch, 1\)"):
            rydberg_hamiltonian(one, [2.0, 4.0], delta, c6=DEFAULT_C6)

    def test_a_batch_long_omega_is_not_taken_for_one_value_per_sample(self) -> None:
        """Shape ``(batch,)`` is refused where it cannot be per-atom; ``(batch, 1)`` is meant."""
        delta = torch.zeros(4, 3, dtype=torch.float64)
        with pytest.raises(ValueError, match=r"omega must be a scalar.*\(batch, 1\)"):
            rydberg_hamiltonian(self.REGISTER, torch.ones(4), delta, c6=DEFAULT_C6)

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_rejects_non_finite_pulse_parameters(self, bad: float) -> None:
        with pytest.raises(ValueError, match="omega must be finite"):
            rydberg_hamiltonian(self.REGISTER, bad, [0.0, 0.0, 0.0], c6=DEFAULT_C6)
        with pytest.raises(ValueError, match="delta must be finite"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0, bad, 0.0], c6=DEFAULT_C6)

    def test_rejects_complex_pulse_parameters(self) -> None:
        with pytest.raises(TypeError, match="omega must hold real numbers"):
            rydberg_hamiltonian(self.REGISTER, torch.tensor(1j), [0.0, 0.0, 0.0], c6=DEFAULT_C6)
        with pytest.raises(TypeError, match="delta must hold real numbers"):
            rydberg_hamiltonian(
                self.REGISTER, 1.0, torch.zeros(3, dtype=torch.complex128), c6=DEFAULT_C6
            )

    @pytest.mark.parametrize("interactions", [True, False])
    def test_rejects_a_bad_c6_with_and_without_interactions(self, interactions: bool) -> None:
        with pytest.raises(ValueError, match="c6 must be a finite number"):
            rydberg_hamiltonian(
                self.REGISTER, 1.0, [0.0, 0.0, 0.0], c6=math.nan, interactions=interactions
            )

    def test_a_tensor_c6_is_refused_naming_item(self) -> None:
        """
        #527 (D2): ``c6`` is a number, as the scalar arguments of #770.

        Following the hint gives the matrix of the float: ``|rrg⟩`` (index 6)
        holds ``V_01 = 1e6 / 5^6 = 64`` at ``Δ = 0``.
        """
        c6 = torch.tensor(1e6, dtype=torch.float64)
        message = (
            f"c6 must be a finite number, not a tensor; got {c6!r}. Pass c6.item() to use "
            f"its value: no derivative with respect to c6 is taken."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0, 0.0, 0.0], c6=c6)  # type: ignore[arg-type]
        h = rydberg_hamiltonian(self.REGISTER, 1.0, [0.0, 0.0, 0.0], c6=c6.item())
        assert h[6, 6].real.item() == 64.0
        assert torch.equal(h, rydberg_hamiltonian(self.REGISTER, 1.0, [0.0] * 3, c6=1e6))

    @pytest.mark.parametrize("name", ["omega", "delta", "phase"])
    @pytest.mark.parametrize(
        ("value", "what"),
        [
            (None, "NoneType"),
            ("abc", "text"),
            ([0.0, "1", 0.0], "text"),
            ([0.0, None, 0.0], "an element of type NoneType"),
            ([0.0, object(), 0.0], "an element of type object"),
        ],
    )
    def test_rejects_values_that_are_not_numbers_naming_the_argument(
        self, name: str, value: object, what: str
    ) -> None:
        """#527: ``None`` and text failed inside NumPy or torch, without the argument's name."""
        arguments: dict[str, Any] = {"omega": 1.0, "delta": [0.0, 0.0, 0.0], name: value}
        with pytest.raises(
            TypeError, match=re.escape(f"{name} must hold real numbers; got {what}.")
        ):
            rydberg_hamiltonian(self.REGISTER, c6=DEFAULT_C6, **arguments)

    @pytest.mark.parametrize("name", ["omega", "delta", "phase"])
    def test_rejects_a_ragged_value_naming_the_argument(self, name: str) -> None:
        arguments: dict[str, Any] = {
            "omega": 1.0,
            "delta": [0.0, 0.0, 0.0],
            name: [[0.0, 0.0, 0.0], [0.0, 0.0]],
        }
        with pytest.raises(ValueError, match=f"^{name} must be rectangular"):
            rydberg_hamiltonian(self.REGISTER, c6=DEFAULT_C6, **arguments)

    @pytest.mark.parametrize("name", ["omega", "delta"])
    @pytest.mark.parametrize(
        "huge", [pytest.param(10**400, id="1e400"), pytest.param(-(10**400), id="-1e400")]
    )
    def test_an_integer_beyond_the_float_range_is_not_finite(self, name: str, huge: int) -> None:
        arguments: dict[str, Any] = {"omega": 1.0, "delta": [0.0, 0.0, 0.0]}
        arguments[name] = [0.0, huge, 0.0]
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            rydberg_hamiltonian(self.REGISTER, c6=DEFAULT_C6, **arguments)

    def test_integers_beyond_int64_are_their_floats(self) -> None:
        """``[[0, Ω/2], [Ω/2, −Δ]]`` with ``Ω = 2^71`` and ``Δ = −2^70``, exact in ``float64``."""
        one = AtomRegister([[0.0, 0.0]])
        h = rydberg_hamiltonian(one, 2**71, [-(2**70)], c6=DEFAULT_C6)
        assert h.real.tolist() == [[0.0, 2.0**70], [2.0**70, 2.0**70]]

    def test_a_read_only_array_gives_the_matrix_of_a_writable_one(self) -> None:
        values = np.array([0.5, 0.25, 1.0])
        frozen = np.broadcast_to(values, (2, 3))
        assert not frozen.flags.writeable
        expected = rydberg_hamiltonian(
            self.REGISTER, 1.0, torch.tensor(np.stack([values, values])), c6=1e3
        )
        assert torch.equal(rydberg_hamiltonian(self.REGISTER, 1.0, frozen, c6=1e3), expected)

    def test_c6_and_interactions_are_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="positional"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0, 0.0, 0.0], DEFAULT_C6)  # type: ignore[misc]


def pennylane_phased_matrix(
    register: AtomRegister,
    omega: list[float],
    delta: list[float],
    phase: list[float],
    c6: float,
) -> torch.Tensor:
    """``Ω_i/2 (cos φ_i X_i − sin φ_i Y_i) − Δ_i n_i + V_ij n_i n_j``, written in PennyLane."""
    n = register.n_atoms
    op = qml.s_prod(0.0, qml.Identity(0))
    for i in range(n):
        drive = qml.s_prod(math.cos(phase[i]), qml.PauliX(i)) - qml.s_prod(
            math.sin(phase[i]), qml.PauliY(i)
        )
        op = op + qml.s_prod(omega[i] / 2, drive)
    plain = pennylane_matrix(register, [0.0] * n, delta, c6, True)
    return torch.as_tensor(qml.matrix(op, wire_order=range(n)), dtype=C128) + plain


class TestPhase:
    """The drive phase φ of #420: ``Ω/2 · Σ_i (cos φ X_i − sin φ Y_i)``."""

    REGISTER = AtomRegister([[0.0, 0.0], [4.1, 0.3], [1.2, 6.5]])

    @pytest.mark.parametrize("phase", [0.3, -1.2, math.pi / 2, math.pi])
    def test_one_atom_matrix_typed_in(self, phase: float) -> None:
        """``[[0, Ω/2 e^{iφ}], [Ω/2 e^{−iφ}, −Δ]]``: the drive is ``Ω/2 (e^{iφ} |g⟩⟨r| + h.c.)``."""
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), 2.0, [0.5], c6=1.0, phase=phase)
        expected = torch.tensor(
            [
                [0.0, complex(math.cos(phase), math.sin(phase))],
                [complex(math.cos(phase), -math.sin(phase)), -0.5],
            ],
            dtype=C128,
        )
        assert torch.allclose(h, expected, rtol=0, atol=1e-15)

    def test_a_quarter_turn_drives_along_minus_y(self) -> None:
        h = rydberg_hamiltonian(AtomRegister([[0.0, 0.0]]), 2.0, [0.0], c6=1.0, phase=math.pi / 2)
        minus_y = torch.tensor([[0.0, 1j], [-1j, 0.0]], dtype=C128)  # −Y with Ω/2 = 1
        assert torch.allclose(h, minus_y, rtol=0, atol=1e-15)

    def test_the_default_is_phase_zero_bit_for_bit(self) -> None:
        delta = torch.tensor([[0.3, -1.1, 2.2], [0.1, 0.2, 0.3]], dtype=torch.float64)
        before = rydberg_hamiltonian(self.REGISTER, 2.0, delta, c6=DEFAULT_C6)
        assert torch.equal(
            before, rydberg_hamiltonian(self.REGISTER, 2.0, delta, c6=DEFAULT_C6, phase=0.0)
        )
        assert torch.equal(before.imag, torch.zeros_like(before.imag))
        # torch.equal takes −0.0 for 0.0; the real matrix converted to
        # complex128 (the matrix before the phase existed) has +0.0 throughout.
        assert not bool(torch.signbit(before.imag).any())
        # Ω = −0.0 gives −0.0 at both entries of a pair, as (Ω/2).to(complex128) did.
        h = rydberg_hamiltonian(self.REGISTER, -0.0, delta, c6=DEFAULT_C6, phase=0.0)
        assert torch.equal(torch.signbit(h.real), torch.signbit(h.real.mT))

    @pytest.mark.parametrize("per_atom", [False, True])
    def test_matches_pennylane_with_x_and_y(self, per_atom: bool) -> None:
        omega = [2.0, 2.5, 3.0]
        delta = [0.3, -1.1, 2.2]
        phase = [0.7, -2.1, 1.3] if per_atom else [0.7] * 3
        h = rydberg_hamiltonian(
            self.REGISTER,
            omega,
            delta,
            c6=DEFAULT_C6,
            phase=phase if per_atom else 0.7,
        )
        expected = pennylane_phased_matrix(self.REGISTER, omega, delta, phase, DEFAULT_C6)
        assert torch.allclose(h, expected, rtol=1e-12, atol=1e-12)

    def test_hermitian_exactly(self) -> None:
        h = rydberg_hamiltonian(
            self.REGISTER, [2.0, 2.5, 3.0], [0.3, -1.1, 2.2], c6=1e5, phase=0.9
        )
        assert torch.equal(h, h.mH)

    def test_batched_phase_equals_a_loop(self) -> None:
        delta = torch.tensor([[0.3, -1.1, 2.2], [0.1, 0.2, 0.3]], dtype=torch.float64)
        phase = torch.tensor([[0.4], [-2.0]], dtype=torch.float64)  # one global φ per sample
        h = rydberg_hamiltonian(self.REGISTER, 2.0, delta, c6=DEFAULT_C6, phase=phase)
        for b in range(2):
            single = rydberg_hamiltonian(
                self.REGISTER, 2.0, delta[b], c6=DEFAULT_C6, phase=float(phase[b, 0])
            )
            assert torch.equal(h[b], single)

    def test_derivative_is_the_rotated_drive(self) -> None:
        """``∂H/∂φ = Ω/2 · Σ_i (−sin φ X_i − cos φ Y_i)``, contracted with a fixed probe."""
        register = AtomRegister.chain(2, 5.0)
        phase = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
        probe = torch.arange(16, dtype=torch.float64).reshape(4, 4) * (1 + 0.5j)
        h = rydberg_hamiltonian(register, 2.0, [0.3, -0.8], c6=1.0e6, phase=phase)
        (h * probe).sum().real.backward()
        x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=C128)
        y = torch.tensor([[0.0, -1j], [1j, 0.0]], dtype=C128)
        eye = torch.eye(2, dtype=C128)
        derivative = (-math.sin(0.6) * x - math.cos(0.6) * y) * (2.0 / 2)
        dh = torch.kron(derivative, eye) + torch.kron(eye, derivative)
        assert phase.grad is not None
        assert phase.grad.item() == pytest.approx((dh * probe).sum().real.item(), rel=1e-13)

    def test_rejects_a_bad_phase(self) -> None:
        with pytest.raises(ValueError, match="phase must be finite"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0] * 3, c6=1.0, phase=math.nan)
        with pytest.raises(TypeError, match="phase must hold real numbers"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0] * 3, c6=1.0, phase=torch.tensor(1j))
        with pytest.raises(ValueError, match="phase must be a scalar"):
            rydberg_hamiltonian(self.REGISTER, 1.0, [0.0] * 3, c6=1.0, phase=[0.0, 0.0])


class _OnMps(torch.Tensor):
    """A CPU tensor that reports the MPS device, which neither CI nor Linux has."""

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("mps")


def on_mps(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s values, reporting ``device(type='mps')`` as a tensor on MPS would."""
    return torch.Tensor._make_subclass(_OnMps, tensor)


def mps_refusal(name: str) -> str:
    """The message of the MPS refusal for the argument ``name``, typed in."""
    return (
        f"{name} must be on a device with float64, in which the Rydberg model is computed; "
        f"got a tensor on mps, and MPS has no float64. Pass {name}.cpu() to compute on the CPU."
    )


class TestMps:
    """
    #528: MPS has no ``float64``, so a tensor on it is refused naming the argument and the reason.

    Before, ``value.to(torch.float64)`` in ``_real_tensor`` raised torch's own
    ``TypeError`` ("Cannot convert a MPS Tensor to float64 dtype …"), which
    names no argument.  No runner has MPS: ``on_mps`` is a CPU tensor whose
    ``device`` says ``mps``, which is all the check reads.  Following the hint
    gives the matrix typed in: one atom, ``Ω = 2``, ``Δ = 0.5``, ``φ = 0``,
    ``[[0, 1], [1, −0.5]]``.
    """

    ONE = AtomRegister([[0.0, 0.0]])

    @pytest.mark.parametrize("name", ["omega", "delta", "phase"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_a_pulse_argument_on_mps_is_refused_naming_float64(
        self, name: str, dtype: torch.dtype
    ) -> None:
        values: dict[str, Any] = {
            "omega": torch.tensor(2.0, dtype=dtype),
            "delta": torch.tensor([0.5], dtype=dtype),
            "phase": torch.tensor(0.0, dtype=dtype),
        }
        arguments: dict[str, Any] = {**values, name: on_mps(values[name])}
        assert arguments[name].device.type == "mps"
        with pytest.raises(TypeError, match=f"^{re.escape(mps_refusal(name))}$"):
            rydberg_hamiltonian(self.ONE, c6=1.0, **arguments)
        h = rydberg_hamiltonian(self.ONE, c6=1.0, **values)
        assert torch.equal(h, single_atom(2.0, 0.5))

    def test_register_positions_on_mps_are_refused_naming_float64(self) -> None:
        """The register shares the conversion; at 5 µm, ``V_01 = 1e6 / 5^6 = 64``."""
        positions = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=torch.float32)
        with pytest.raises(TypeError, match=f"^{re.escape(mps_refusal('positions'))}$"):
            AtomRegister(on_mps(positions))
        assert AtomRegister(positions).interaction_matrix(1e6)[0, 1].item() == 64.0

    def test_inputs_on_mps_are_refused_naming_float64(self) -> None:
        """``X`` of the encodings shares it too; ``Δ = Δ_max σ(0) = 2 · 1/2 = 1``."""
        from hqnn_forge.rydberg import PulseEncoding

        encoding = PulseEncoding(1, omega=1.0, delta_max=2.0)
        x = torch.zeros(1, 1, dtype=torch.float32)
        with pytest.raises(TypeError, match=f"^{re.escape(mps_refusal('X'))}$"):
            encoding.detunings(on_mps(x))
        assert encoding.detunings(x).tolist() == [[1.0]]


def device_refusal(first: str, first_device: str, second: str, second_device: str) -> str:
    """The message of the refusal of two tensors on different devices, typed in."""
    return (
        f"{first} and {second} must be on one device, as torch requires of the tensors of one "
        f"computation; got {first} on {first_device} and {second} on {second_device}. Move one "
        f"with .to(...); a Python number, list or NumPy array, or a 0-d CPU tensor, follows "
        f"the other arguments' device."
    )


class OneDevicePerCall(TorchFunctionMode):
    """
    Records each torch call given tensors on two devices, a 0-d CPU tensor excepted.

    That is the pair torch refuses on real devices; the meta device does not
    refuse it in every operation (``matmul`` takes a CPU operand), so a test on
    meta reads the record instead.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mixed: list[tuple[str, list[str]]] = []

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        leaves, _ = tree_flatten((args, kwargs))
        devices = {
            str(leaf.device)
            for leaf in leaves
            if isinstance(leaf, torch.Tensor)
            and not (leaf.ndim == 0 and leaf.device.type == "cpu")
        }
        if len(devices) > 1:
            self.mixed.append((getattr(func, "__name__", repr(func)), sorted(devices)))
        return func(*args, **kwargs)


class TestDevices:
    """
    #528: ``omega``, ``delta`` and ``phase`` follow torch's rule for one computation.

    Tensors on different devices are refused naming both; a number, list,
    NumPy array or 0-d CPU tensor (a number to torch) follows the others.  CI
    has no GPU: the refusal reads only ``.device`` and ``.ndim``, so the meta
    device, which holds no values, exercises it on the CPU, and the choice of
    the device is checked on :func:`_pulse_device` itself.  The matrix on CUDA
    is checked where a GPU exists.

    Every value is dyadic, so each entry is exact in any order of summation:
    a chain of 3 atoms 2 µm apart with ``C6 = 64`` has ``V_01 = V_12 = 64/2⁶ = 1``
    and ``V_02 = 64/4⁶ = 1/64``, ``Δ = (0.5, 0.25, 0.75)`` and ``Ω = 2``.
    """

    CHAIN = AtomRegister.chain(3, spacing=2.0)
    C6 = 64.0
    DELTA = [0.5, 0.25, 0.75]

    @classmethod
    def expected(cls) -> torch.Tensor:
        """The Kronecker sum of ``[[0, 1], [1, −Δ_i]]`` plus ``Σ_{i<j} V_ij b_i b_j``, by hand."""
        v = {(0, 1): 1.0, (1, 2): 1.0, (0, 2): 1 / 64}
        h = kronecker_sum([single_atom(2.0, d) for d in cls.DELTA])
        for k in range(8):
            b = [(k >> (2 - i)) & 1 for i in range(3)]
            h[k, k] += sum(vij * b[i] * b[j] for (i, j), vij in v.items())
        return h

    def test_the_expected_matrix_is_the_cpu_matrix(self) -> None:
        h = rydberg_hamiltonian(self.CHAIN, 2.0, self.DELTA, c6=self.C6)
        assert torch.equal(h, self.expected())
        assert h[7, 7].item() == -(0.5 + 0.25 + 0.75) + 1 + 1 + 1 / 64

    @pytest.mark.parametrize(
        ("arguments", "refusal"),
        [
            (
                {"omega": torch.ones(3, device="meta"), "delta": torch.zeros(3)},
                ("delta", "cpu", "omega", "meta"),
            ),
            (
                {"omega": torch.ones(3), "delta": torch.zeros(3, device="meta")},
                ("delta", "meta", "omega", "cpu"),
            ),
            (
                {"omega": 2.0, "delta": torch.zeros(3), "phase": torch.zeros(3, device="meta")},
                ("delta", "cpu", "phase", "meta"),
            ),
            # A 0-d tensor counts as a number only on the CPU, as in torch.
            (
                {"omega": torch.tensor(2.0, device="meta"), "delta": torch.zeros(3)},
                ("delta", "cpu", "omega", "meta"),
            ),
            (
                {
                    "omega": torch.ones(3, device="meta"),
                    "delta": [0.0] * 3,
                    "phase": torch.ones(3),
                },
                ("omega", "meta", "phase", "cpu"),
            ),
        ],
    )
    def test_tensors_on_different_devices_are_refused_naming_both(
        self, arguments: dict[str, Any], refusal: tuple[str, str, str, str]
    ) -> None:
        with pytest.raises(ValueError, match=f"^{re.escape(device_refusal(*refusal))}$"):
            rydberg_hamiltonian(self.CHAIN, c6=self.C6, **arguments)

    def test_torch_itself_refuses_the_same_pairs(self) -> None:
        """The rule is torch's: two devices raise, a 0-d CPU tensor joins the other device."""
        meta = torch.ones(3, device="meta")
        assert (torch.tensor(2.0) * meta).device.type == "meta"
        with pytest.raises(RuntimeError):
            _ = torch.ones(3) * meta
        with pytest.raises(RuntimeError):
            _ = torch.tensor(2.0, device="meta") * torch.ones(3)

    @pytest.mark.parametrize(
        ("arguments", "device"),
        [
            ({"delta": [0.0] * 3, "omega": 2.0, "phase": 0.0}, "cpu"),
            ({"delta": np.zeros(3), "omega": torch.tensor(2.0), "phase": 0.0}, "cpu"),
            ({"delta": torch.zeros(3), "omega": torch.ones(3), "phase": 0.0}, "cpu"),
            ({"delta": torch.zeros(3, device="meta"), "omega": 2.0, "phase": 0.0}, "meta"),
            (
                {
                    "delta": torch.zeros(3, device="meta"),
                    "omega": torch.tensor(2.0),
                    "phase": torch.tensor(0.0),
                },
                "meta",
            ),
            ({"delta": [0.0] * 3, "omega": torch.ones(3, device="meta"), "phase": 0.0}, "meta"),
            (
                {"delta": np.zeros(3), "omega": 2.0, "phase": torch.tensor(0.0, device="meta")},
                "meta",
            ),
        ],
    )
    def test_numbers_lists_arrays_and_0d_cpu_tensors_follow_the_tensor_arguments(
        self, arguments: dict[str, Any], device: str
    ) -> None:
        from hqnn_forge.rydberg.hamiltonian import _pulse_device

        assert _pulse_device(**arguments) == torch.device(device)

    def test_a_0d_cpu_tensor_gives_the_matrix_of_its_number(self) -> None:
        h = rydberg_hamiltonian(
            self.CHAIN,
            torch.tensor(2.0),
            np.array(self.DELTA),
            c6=self.C6,
            phase=torch.tensor(0.0),
        )
        assert h.device.type == "cpu"
        assert torch.equal(h, self.expected())

    def test_mps_is_refused_before_the_devices_are_compared(self) -> None:
        """An MPS ``omega`` with a CPU ``delta`` gets the MPS refusal, which names the fix."""
        with pytest.raises(TypeError, match=f"^{re.escape(mps_refusal('omega'))}$"):
            rydberg_hamiltonian(self.CHAIN, on_mps(torch.ones(3)), torch.zeros(3), c6=self.C6)

    @pytest.mark.parametrize(
        ("arguments", "shape"),
        [
            ({"omega": torch.ones(3, device="meta"), "delta": [0.5, 0.25, 0.75]}, (8, 8)),
            ({"omega": 2.0, "delta": torch.zeros(3, device="meta")}, (8, 8)),
            (
                {
                    "omega": torch.tensor(2.0),
                    "delta": torch.zeros(5, 3, device="meta"),
                    "phase": torch.tensor(0.0),
                },
                (5, 8, 8),
            ),
            (
                {
                    "omega": 2.0,
                    "delta": np.zeros((4, 3)),
                    "phase": torch.zeros(4, 1, device="meta"),
                },
                (4, 8, 8),
            ),
        ],
    )
    def test_the_matrix_is_built_on_the_chosen_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
        arguments: dict[str, Any],
        shape: tuple[int, ...],
    ) -> None:
        """
        The body builds the matrix on the device ``_pulse_device`` chose.

        The meta device holds no values, so the finiteness check, which reads
        them, is left out; the rest runs as on a GPU.  A body that kept the
        device of ``delta`` (a CPU list here) fails here on CI, which has no
        GPU.  Meta's ``matmul`` does not compare devices, so every torch call
        of the body is watched for tensors on two devices, a 0-d CPU tensor
        excepted as in torch: an interaction matrix left on the CPU fails
        here too, not only in the CUDA test below.
        """
        import hqnn_forge.rydberg.hamiltonian as hamiltonian
        from hqnn_forge.rydberg.register import _real_tensor

        def unchecked(value: Any, name: str, *, detached: bool = False) -> torch.Tensor:
            return _real_tensor(value, name, detached=detached)

        monkeypatch.setattr(hamiltonian, "_finite_tensor", unchecked)
        with OneDevicePerCall() as calls:
            h = rydberg_hamiltonian(self.CHAIN, c6=self.C6, **arguments)
        assert calls.mixed == []
        assert h.device.type == "meta"
        assert h.dtype == C128
        assert tuple(h.shape) == shape

    @pytest.mark.may_skip  # no CUDA device on the CI runners
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_on_cuda_the_matrix_equals_the_cpu_matrix_entry_by_entry(self) -> None:
        cuda = torch.device("cuda", torch.cuda.current_device())
        expected = self.expected()
        delta = torch.tensor(self.DELTA, dtype=torch.float64)
        calls: list[dict[str, Any]] = [
            {"omega": torch.tensor(2.0, device=cuda), "delta": delta.to(cuda)},
            {"omega": 2.0, "delta": delta.to(cuda)},
            # 0-d CPU tensors are numbers to torch, and to the rule.
            {"omega": torch.tensor(2.0), "delta": delta.to(cuda), "phase": torch.tensor(0.0)},
            # A list follows the tensor: a CUDA matrix, which was a CPU one before #528.
            {"omega": torch.full((3,), 2.0, device=cuda), "delta": self.DELTA},
            {"omega": 2.0, "delta": self.DELTA, "phase": torch.zeros(3, device=cuda)},
        ]
        for arguments in calls:
            h = rydberg_hamiltonian(self.CHAIN, c6=self.C6, **arguments)
            assert h.device == cuda
            assert h.dtype == C128
            assert torch.equal(h.cpu(), expected)

        # A derivative reaches a CPU omega through the move: Σ of the real entries
        # holds Ω/2 at 2 · 4 entries per atom, so its derivative is 3 · 8/2 = 12.
        omega = torch.tensor(2.0, requires_grad=True)
        h = rydberg_hamiltonian(self.CHAIN, omega, delta.to(cuda), c6=self.C6)
        (grad,) = torch.autograd.grad(h.real.sum(), omega)
        assert grad.device.type == "cpu"
        assert grad.item() == 12.0

        name = str(cuda)
        refused: list[tuple[dict[str, Any], tuple[str, str, str, str]]] = [
            (
                {"omega": torch.ones(3, device=cuda), "delta": delta},
                ("delta", "cpu", "omega", name),
            ),
            ({"omega": torch.ones(3), "delta": delta.to(cuda)}, ("delta", name, "omega", "cpu")),
            (
                {"omega": torch.tensor(2.0, device=cuda), "delta": delta},
                ("delta", "cpu", "omega", name),
            ),
        ]
        for arguments, refusal in refused:
            with pytest.raises(ValueError, match=f"^{re.escape(device_refusal(*refusal))}$"):
                rydberg_hamiltonian(self.CHAIN, c6=self.C6, **arguments)
