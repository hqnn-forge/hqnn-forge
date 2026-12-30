"""
tests/test_rydberg_feature_map.py
=================================
``PulseEncoding`` and ``RydbergFeatureMap`` (#499) against the model of
``docs/rydberg-model.md``.

Every expected value is obtained another way than the feature map obtains it:

* the closed forms of the model page, typed in: the detuned Rabi formula, the
  pulse function ``f(s) = sin²(π s / 2) / s²`` and the logistic bound;
* :func:`dephased_atom`, the page's two single-atom dephasing equations
  ``dp/dt = Ω Im c`` and ``dc/dt = −(γ/2 + iΔ) c − i (Ω/2)(2p − 1)`` solved as
  a real linear system with ``torch.linalg.matrix_exp``.  It uses neither a
  Hamiltonian matrix, nor an eigendecomposition, nor a splitting;
* :func:`reference_state`, ``exp(−iHT)`` applied to ``|g…g⟩`` with ``H``
  assembled from Kronecker products of typed-in 2 × 2 matrices, and the
  readout as traces with Kronecker-built number operators;
* for the shots, the binomial variance ``p(1 − p)/S`` of the exact features.
"""

from __future__ import annotations

import functools
import json
import math
import re
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd import forward_ad

import hqnn_forge.rydberg.feature_map as feature_map_module
import hqnn_forge.rydberg.lindblad as lindblad_module
from hqnn_forge._encoding_contract import is_circuit_layer
from hqnn_forge.rydberg import (
    DEFAULT_C6,
    MAX_ATOMS,
    AtomRegister,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    readout,
    rydberg_hamiltonian,
)

C128 = torch.complex128
F64 = torch.float64

#: The reference Rabi frequency of the model page, 2π × 2 MHz, in rad/µs.
OMEGA = 4 * math.pi
#: The spacing at which the nearest-neighbour interaction equals OMEGA (8.69 µm).
BLOCKADE_RADIUS = (DEFAULT_C6 / OMEGA) ** (1 / 6)


def chain(n_atoms: int, v_over_omega: float = 1.0) -> AtomRegister:
    """An open chain with nearest-neighbour interaction ``V = v_over_omega · Ω``."""
    return AtomRegister.chain(n_atoms, BLOCKADE_RADIUS * v_over_omega ** (-1 / 6))


def inputs(n_samples: int, n_features: int, seed: int = 0) -> torch.Tensor:
    """Standard normal inputs scaled by 1.5, so the detunings cover most of their range."""
    generator = torch.Generator().manual_seed(seed)
    return 1.5 * torch.randn(n_samples, n_features, generator=generator, dtype=F64)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rabi(omega: float, delta: float, t: float) -> float:
    """``⟨n⟩(t) = Ω²/Ω_eff² · sin²(Ω_eff t / 2)``, the detuned Rabi formula of the model page."""
    effective = math.sqrt(omega**2 + delta**2)
    return omega**2 / effective**2 * math.sin(effective * t / 2) ** 2


def pulse_function(s: float) -> float:
    """``f(s) = sin²(π s / 2) / s²`` of the model page."""
    return math.sin(math.pi * s / 2) ** 2 / s**2


def dephased_atom(omega: float, delta: float, gamma: float, t: float) -> float:
    """
    ``⟨n⟩(t)`` of one atom from the dephasing equations of the model page.

    With ``c = u + iv``, ``dp/dt = Ω Im c`` and
    ``dc/dt = −(γ/2 + iΔ) c − i (Ω/2)(2p − 1)`` read::

        dp/dt =  Ω v
        du/dt = −(γ/2) u + Δ v
        dv/dt = −Δ u − (γ/2) v − Ω p + Ω/2

    a linear system with a constant term, solved exactly by the exponential of
    the 4 × 4 matrix acting on ``(p, u, v, 1)``, from ``(0, 0, 0, 1)``.
    """
    generator = torch.tensor(
        [
            [0.0, 0.0, omega, 0.0],
            [0.0, -gamma / 2, delta, 0.0],
            [-omega, -delta, -gamma / 2, omega / 2],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=F64,
    )
    start = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=F64)
    return float((torch.linalg.matrix_exp(generator * t) @ start)[0])


def number_operator(atom: int, n_atoms: int) -> torch.Tensor:
    """``n_i`` with the projector ``|r⟩⟨r|`` at tensor factor ``atom`` from the left."""
    op = torch.ones(1, 1, dtype=C128)
    for j in range(n_atoms):
        factor = torch.tensor([[0.0, 0.0], [0.0, 1.0]]) if j == atom else torch.eye(2)
        op = torch.kron(op, factor.to(C128))
    return op


def pauli_x(atom: int, n_atoms: int) -> torch.Tensor:
    op = torch.ones(1, 1, dtype=C128)
    for j in range(n_atoms):
        factor = torch.tensor([[0.0, 1.0], [1.0, 0.0]]) if j == atom else torch.eye(2)
        op = torch.kron(op, factor.to(C128))
    return op


def reference_state(
    positions: list[float], omega: float, deltas: list[float], c6: float, t: float
) -> torch.Tensor:
    """
    ``ψ(T) = exp(−iHT) |g…g⟩`` for atoms on a line at ``positions`` (µm).

    ``H = Ω/2 · Σ_i X_i − Σ_i Δ_i n_i + Σ_{i<j} C6/|x_i − x_j|⁶ · n_i n_j`` from
    Kronecker products, exponentiated with ``torch.linalg.matrix_exp``.
    """
    n = len(positions)
    h = torch.zeros(2**n, 2**n, dtype=C128)
    for i in range(n):
        h = h + omega / 2 * pauli_x(i, n) - deltas[i] * number_operator(i, n)
        for j in range(i + 1, n):
            coupling = c6 / abs(positions[i] - positions[j]) ** 6
            h = h + coupling * number_operator(i, n) @ number_operator(j, n)
    return torch.linalg.matrix_exp(-1j * h * t)[:, 0]


class TestPulseEncoding:
    """``Δ_i = Δ_max · σ(x_i)``: the bound, the defaults and what is refused."""

    def test_defaults_are_those_of_the_model_page(self) -> None:
        """``ΩT = π`` and ``Δ_max = √3 Ω``; at the reference Ω, 0.25 µs and 21.8 rad/µs."""
        encoding = PulseEncoding(4, omega=OMEGA)
        assert encoding.n_features == 4
        assert encoding.omega == OMEGA
        assert encoding.omega * encoding.t == pytest.approx(math.pi, rel=1e-15)
        assert encoding.t == pytest.approx(0.25, rel=1e-15)
        assert encoding.delta_max / encoding.omega == pytest.approx(math.sqrt(3), rel=1e-15)
        assert encoding.delta_max == pytest.approx(21.8, abs=0.05)

    def test_detunings_are_the_logistic_function_of_each_input(self) -> None:
        """``σ(0) = 1/2`` and ``σ(±ln 3) = 3/4, 1/4``; column ``i`` belongs to input ``i``."""
        encoding = PulseEncoding(3, omega=2.0, delta_max=8.0)
        x = [[0.0, math.log(3), -math.log(3)], [-math.log(3), 0.0, math.log(3)]]
        delta = encoding.detunings(x)
        assert delta.dtype == F64
        assert delta.shape == (2, 3)
        assert delta.tolist() == [
            pytest.approx([4.0, 6.0, 2.0], rel=1e-14),
            pytest.approx([2.0, 4.0, 6.0], rel=1e-14),
        ]

    @pytest.mark.parametrize("x", [-30.0, -3.0, -0.2, 0.0, 0.7, 5.0, 30.0])
    def test_matches_the_formula_and_stays_inside_the_open_interval(self, x: float) -> None:
        encoding = PulseEncoding(1, omega=1.0, delta_max=2.5)
        delta = encoding.detunings([[x]]).item()
        assert delta == pytest.approx(2.5 * sigmoid(x), rel=1e-13)
        assert 0.0 < delta < 2.5

    def test_the_bound_is_not_a_clip(self) -> None:
        """Inputs far beyond any clipping range still map to different detunings, in order."""
        encoding = PulseEncoding(1, omega=1.0)
        x = torch.tensor([[-20.0], [-10.0], [-5.0], [5.0], [10.0], [20.0]], dtype=F64)
        delta = encoding.detunings(x)[:, 0]
        assert bool((delta[1:] > delta[:-1]).all())
        assert delta[0].item() > 0.0
        assert delta[-1].item() < encoding.delta_max
        # 1 − σ(20) = σ(−20) = 2.06e-9: the distance to the bound, not zero.
        assert (encoding.delta_max - delta[-1].item()) / encoding.delta_max == pytest.approx(
            sigmoid(-20.0), rel=1e-6
        )

    def test_where_float64_rounds_a_detuning_onto_a_bound(self) -> None:
        """
        ``σ(x)`` is 1 once ``e^(−x) < 2^(−53)``, ``x > 53 ln 2 = 36.74``.  It is
        0 at the latest once ``e^x`` is below half the smallest subnormal,
        ``x < −745.13``; a build that evaluates ``1/(1 + e^(−x))`` gives 0 from
        ``x < −ln(DBL_MAX) = −709.78`` on, which is not asserted here.
        """
        encoding = PulseEncoding(1, omega=1.0, delta_max=1.0)
        low, zero, high, one = encoding.detunings([[-709.0], [-750.0], [36.0], [38.0]])[:, 0]
        assert low.item() == pytest.approx(math.exp(-709.0), rel=1e-12)  # 1.2e-308, not 0
        assert zero.item() == 0.0
        assert 1.0 - high.item() == pytest.approx(math.exp(-36.0), rel=0.5)  # 2.3e-16, not 0
        assert one.item() == 1.0

    def test_accepts_numpy_and_float32_inputs_in_double_precision(self) -> None:
        encoding = PulseEncoding(2, omega=1.0, delta_max=1.0)
        from_numpy = encoding.detunings(np.array([[0.3, -1.2]]))
        from_float32 = encoding.detunings(torch.tensor([[0.5, -1.0]], dtype=torch.float32))
        assert from_numpy.tolist()[0] == pytest.approx([sigmoid(0.3), sigmoid(-1.2)], rel=1e-14)
        assert from_float32.dtype == F64
        assert from_float32.tolist()[0] == pytest.approx([sigmoid(0.5), sigmoid(-1.0)], rel=1e-14)

    def test_no_samples_give_no_detunings(self) -> None:
        assert PulseEncoding(3, omega=1.0).detunings(torch.zeros(0, 3)).shape == (0, 3)

    @pytest.mark.parametrize("shape", [(3,), (2, 2), (2, 4), (2, 3, 1), ()])
    def test_rejects_inputs_of_the_wrong_width(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match=r"X must have shape \(n_samples, 3\)"):
            PulseEncoding(3, omega=1.0).detunings(torch.zeros(shape))

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_inputs(self, bad: float) -> None:
        with pytest.raises(ValueError, match="X must be finite"):
            PulseEncoding(2, omega=1.0).detunings([[0.0, bad]])

    def test_rejects_complex_inputs(self) -> None:
        with pytest.raises(TypeError, match="X must hold real numbers"):
            PulseEncoding(1, omega=1.0).detunings(torch.zeros(1, 1, dtype=C128))

    @pytest.mark.parametrize(
        ("X", "what"),
        [
            (None, "NoneType"),
            ([["0.5"]], "text"),
            ([[0.5], [None]], "an element of type NoneType"),
        ],
    )
    def test_rejects_inputs_that_are_not_numbers(self, X: Any, what: str) -> None:
        """#527: these failed inside NumPy or torch, without the argument's name."""
        with pytest.raises(TypeError, match=re.escape(f"X must hold real numbers; got {what}.")):
            PulseEncoding(1, omega=1.0).detunings(X)

    def test_rejects_ragged_inputs(self) -> None:
        with pytest.raises(ValueError, match="^X must be rectangular"):
            PulseEncoding(2, omega=1.0).detunings([[0.0, 1.0], [2.0]])

    @pytest.mark.parametrize("n_features", [0, -1, 2.0, True, "3", None])
    def test_rejects_a_bad_width(self, n_features: Any) -> None:
        with pytest.raises(ValueError, match="n_features must be a positive int"):
            PulseEncoding(n_features, omega=1.0)

    @pytest.mark.parametrize(
        "omega", [0.0, -1.0, math.nan, math.inf, "1", True, pytest.param(10**400, id="1e400")]
    )
    def test_rejects_a_bad_omega(self, omega: Any) -> None:
        with pytest.raises(ValueError, match="omega must be a finite number > 0"):
            PulseEncoding(2, omega=omega)

    def test_a_tensor_omega_is_refused_naming_item(self) -> None:
        """#527 (D2), through the shared helper; ``.item()`` gives ``ΩT = π`` and ``Δ_max = √3 Ω``."""
        omega = torch.tensor(OMEGA, dtype=torch.float64)
        message = (
            f"omega must be a finite number > 0, not a tensor; got {omega!r}. Pass "
            f"omega.item() to use its value: no derivative with respect to omega is taken."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            PulseEncoding(2, omega=omega)  # type: ignore[arg-type]
        encoding = PulseEncoding(2, omega=omega.item())
        assert encoding.omega * encoding.t == pytest.approx(math.pi, rel=1e-15)
        assert encoding.delta_max / encoding.omega == pytest.approx(math.sqrt(3), rel=1e-15)

    @pytest.mark.parametrize("omega", [1e-320, 1.1e308])
    def test_rejects_an_omega_whose_default_pulse_is_not_finite(self, omega: float) -> None:
        """``π/Ω`` overflows at ``Ω = 1e-320``, ``√3 Ω`` at ``Ω = 1.1e308``."""
        with pytest.raises(ValueError, match="omega must give a finite default"):
            PulseEncoding(2, omega=omega)
        # With both values given, nothing is derived from omega and nothing overflows.
        given = PulseEncoding(2, omega=omega, t=0.25, delta_max=1.0)
        assert (given.t, given.delta_max) == (0.25, 1.0)

    @pytest.mark.parametrize("t", [-0.1, math.nan, math.inf, "1", True])
    def test_rejects_a_bad_time(self, t: Any) -> None:
        with pytest.raises(ValueError, match="t must be a finite number >= 0"):
            PulseEncoding(2, omega=1.0, t=t)

    @pytest.mark.parametrize("delta_max", [0.0, -1.0, math.nan, math.inf, "1", True])
    def test_rejects_a_bad_bound(self, delta_max: Any) -> None:
        with pytest.raises(ValueError, match="delta_max must be a finite number > 0"):
            PulseEncoding(2, omega=1.0, delta_max=delta_max)

    def test_config_holds_the_resolved_pulse_and_rebuilds_it(self) -> None:
        encoding = PulseEncoding(5, omega=2.0)
        config = encoding.get_config()
        assert config == {
            "n_features": 5,
            "omega": 2.0,
            "t": math.pi / 2.0,
            "delta_max": math.sqrt(3) * 2.0,
        }
        rebuilt = PulseEncoding(**json.loads(json.dumps(config)))
        assert rebuilt.get_config() == config
        x = inputs(4, 5)
        assert torch.equal(rebuilt.detunings(x), encoding.detunings(x))


class TestInteractionsOff:
    """The control: feature ``i`` is the single-atom value of input ``i`` and of nothing else."""

    def test_default_pulse_gives_the_pulse_function_of_the_own_input(self) -> None:
        """``F_i = f(√(1 + 3 σ(x_i)²))``, the last row of the page's closed-form limits."""
        x = inputs(6, 5, seed=1)
        feature_map = RydbergFeatureMap(
            chain(5),
            PulseEncoding(5, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            interactions=False,
        )
        features = feature_map.transform(x)
        assert features.dtype == F64
        assert features.shape == (6, 5)
        for sample in range(6):
            expected = [
                pulse_function(math.sqrt(1 + 3 * sigmoid(x[sample, i].item()) ** 2))
                for i in range(5)
            ]
            assert features[sample].tolist() == pytest.approx(expected, abs=1e-12)

    def test_the_page_quotes_0437_at_a_zero_input(self) -> None:
        feature_map = RydbergFeatureMap(
            chain(4),
            PulseEncoding(4, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            interactions=False,
        )
        assert feature_map.transform(torch.zeros(1, 4)).tolist()[0] == pytest.approx(
            [0.437] * 4, abs=5e-4
        )

    @pytest.mark.parametrize(
        ("omega", "t", "delta_max"), [(1.3, 2.9, 4.0), (OMEGA, 0.11, 30.0), (0.7, 9.0, 0.5)]
    )
    def test_any_pulse_gives_the_detuned_rabi_formula(
        self, omega: float, t: float, delta_max: float
    ) -> None:
        """Ω, ``T`` and ``Δ_max`` are settings: the reference uses the ones passed."""
        x = inputs(5, 3, seed=2)
        feature_map = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=omega, t=t, delta_max=delta_max),
            c6=DEFAULT_C6,
            gamma=0.0,
            interactions=False,
        )
        features = feature_map.transform(x)
        for sample in range(5):
            expected = [rabi(omega, delta_max * sigmoid(x[sample, i].item()), t) for i in range(3)]
            assert features[sample].tolist() == pytest.approx(expected, abs=1e-12)

    def test_the_dephasing_reference_reproduces_the_damped_oscillation(self) -> None:
        """:func:`dephased_atom` at ``Δ = 0`` against the page's underdamped closed form."""
        omega, gamma, t = 2.0, 1.0, 1.7
        lam = math.sqrt(omega**2 - gamma**2 / 16)
        bracket = math.cos(lam * t) + gamma / (4 * lam) * math.sin(lam * t)
        closed_form = 0.5 - 0.5 * math.exp(-gamma * t / 4) * bracket
        assert dephased_atom(omega, 0.0, gamma, t) == pytest.approx(closed_form, abs=1e-13)
        assert dephased_atom(omega, 1.1, 0.0, t) == pytest.approx(rabi(omega, 1.1, t), abs=1e-13)

    @pytest.mark.parametrize("gamma_over_omega", [0.1, 1.0, 4.0])
    def test_with_dephasing_gives_the_single_atom_dephasing_solution(
        self, gamma_over_omega: float
    ) -> None:
        """Each feature solves the page's two dephasing equations for its own ``Δ_i``."""
        x = inputs(4, 4, seed=3)
        encoding = PulseEncoding(4, omega=OMEGA)
        gamma = gamma_over_omega * OMEGA
        feature_map = RydbergFeatureMap(
            chain(4), encoding, c6=DEFAULT_C6, gamma=gamma, n_steps=4000, interactions=False
        )
        features = feature_map.transform(x)
        for sample in range(4):
            expected = [
                dephased_atom(
                    OMEGA, encoding.delta_max * sigmoid(x[sample, i].item()), gamma, encoding.t
                )
                for i in range(4)
            ]
            # second-order splitting at 4000 steps: the measured error is 1.5e-9,
            # 2.7e-9 and 5.9e-8 at γ/Ω = 0.1, 1 and 4
            assert features[sample].tolist() == pytest.approx(expected, abs=5e-7)

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.5 * OMEGA, 60)])
    @pytest.mark.parametrize("correlations", [False, True])
    def test_a_feature_does_not_change_with_another_atoms_input(
        self, gamma: float, n_steps: int | None, correlations: bool
    ) -> None:
        """Perturbing every input but ``x_i`` leaves ``⟨n_i⟩`` unchanged to 1e-12."""
        n = 4
        feature_map = RydbergFeatureMap(
            chain(n),
            PulseEncoding(n, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=n_steps,
            interactions=False,
            correlations=correlations,
        )
        x = inputs(3, n, seed=4)
        base = feature_map.transform(x)
        for atom in range(n):
            perturbed = x + 0.9
            perturbed[:, atom] = x[:, atom]
            changed = feature_map.transform(perturbed)
            assert torch.allclose(changed[:, atom], base[:, atom], rtol=0, atol=1e-12)
            # and its own input does move it: the control is informative
            own = x.clone()
            own[:, atom] += 0.9
            moved = (feature_map.transform(own)[:, atom] - base[:, atom]).abs()
            assert moved.min().item() > 1e-3

    def test_pair_features_are_products_without_interactions(self) -> None:
        """A product state has ``⟨n_i n_j⟩ = ⟨n_i⟩⟨n_j⟩``, in the order (0,1), (0,2), (1,2)."""
        feature_map = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            interactions=False,
            correlations=True,
        )
        x = torch.tensor([[-1.0, 0.2, 1.4]], dtype=F64)
        p = [pulse_function(math.sqrt(1 + 3 * sigmoid(v) ** 2)) for v in (-1.0, 0.2, 1.4)]
        expected = [*p, p[0] * p[1], p[0] * p[2], p[1] * p[2]]
        assert feature_map.transform(x).tolist()[0] == pytest.approx(expected, abs=1e-12)


class TestInteractionsOn:
    """With the ``n_i n_j`` term the features are those of the full Hamiltonian."""

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.5 * OMEGA, 60)])
    def test_a_feature_changes_with_another_atoms_input(
        self, gamma: float, n_steps: int | None
    ) -> None:
        """
        The perturbation that left the control unchanged to 1e-12 moves every feature.

        At ``V = Ω`` the smallest change over the 3 samples and 4 atoms is
        ``3.7e-4`` (with dephasing), 8 orders above the control's bound.
        """
        n = 4
        feature_map = RydbergFeatureMap(
            chain(n), PulseEncoding(n, omega=OMEGA), c6=DEFAULT_C6, gamma=gamma, n_steps=n_steps
        )
        x = inputs(3, n, seed=4)
        base = feature_map.transform(x)
        for atom in range(n):
            perturbed = x + 0.9
            perturbed[:, atom] = x[:, atom]
            moved = (feature_map.transform(perturbed)[:, atom] - base[:, atom]).abs()
            assert moved.min().item() > 1e-4

    def test_two_atoms_against_the_exponential_of_a_hand_built_hamiltonian(self) -> None:
        """Ω, ``T``, the detunings and ``C6/r⁶`` all reach the Hamiltonian as documented."""
        omega, t, delta_max, c6, spacing = 1.3, 2.1, 2.0, 50.0, 2.0
        x = [[0.4, -0.9], [-1.5, 2.0]]
        feature_map = RydbergFeatureMap(
            AtomRegister.chain(2, spacing),
            PulseEncoding(2, omega=omega, t=t, delta_max=delta_max),
            c6=c6,
            gamma=0.0,
            correlations=True,
        )
        features = feature_map.transform(x)
        states = feature_map.states(x)
        assert states.dtype == C128
        assert states.shape == (2, 4, 4)
        for sample, row in enumerate(x):
            deltas = [delta_max * sigmoid(v) for v in row]
            psi = reference_state([0.0, spacing], omega, deltas, c6, t)
            # |gg⟩, |gr⟩, |rg⟩, |rr⟩: atom 0 is excited in the last two
            p = (psi.abs() ** 2).tolist()
            expected = [p[2] + p[3], p[1] + p[3], p[3]]
            assert features[sample].tolist() == pytest.approx(expected, abs=1e-12)
            assert torch.allclose(
                states[sample], psi[:, None] * psi.conj()[None, :], rtol=0, atol=1e-12
            )

    def test_three_atoms_with_pairs_in_the_order_of_the_model_page(self) -> None:
        """``⟨n_0⟩, ⟨n_1⟩, ⟨n_2⟩``, then (0,1), (0,2), (1,2), as traces with ``n_i n_j``."""
        omega, t, delta_max, c6 = 2.0, 1.4, 3.0, 300.0
        positions = [0.0, 2.0, 5.0]  # unequal spacings: no two pairs are alike
        x = [[0.3, -0.7, 1.1]]
        feature_map = RydbergFeatureMap(
            AtomRegister([[p, 0.0] for p in positions]),
            PulseEncoding(3, omega=omega, t=t, delta_max=delta_max),
            c6=c6,
            gamma=0.0,
            correlations=True,
        )
        psi = reference_state(positions, omega, [delta_max * sigmoid(v) for v in x[0]], c6, t)
        n = [number_operator(i, 3) for i in range(3)]
        singles = [(psi.conj() @ n[i] @ psi).real.item() for i in range(3)]
        pairs = [(psi.conj() @ n[i] @ n[j] @ psi).real.item() for i, j in [(0, 1), (0, 2), (1, 2)]]
        assert len({round(v, 6) for v in singles + pairs}) == 6
        assert feature_map.transform(x).tolist()[0] == pytest.approx(singles + pairs, abs=1e-12)

    def test_states_are_the_density_matrices_the_features_are_read_from(self) -> None:
        feature_map = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.3 * OMEGA,
            n_steps=40,
            correlations=True,
        )
        x = inputs(5, 3, seed=5)
        states = feature_map.states(x)
        assert states.shape == (5, 8, 8)
        trace = states.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        assert torch.allclose(trace, torch.ones_like(trace), rtol=0, atol=1e-12)
        assert torch.allclose(states, states.mH, rtol=0, atol=1e-12)
        # dephasing leaves a mixed state: Tr ρ² < 1
        purity = (states @ states).diagonal(dim1=-2, dim2=-1).sum(dim=-1).real
        assert purity.max().item() < 0.99
        assert torch.equal(readout(states, pairs=True), feature_map.transform(x))


class TestWhichInputFeedsWhichAtom:
    """
    Inputs that excite chosen atoms with certainty, without interactions.

    ``x = −40`` gives ``Δ = Δ_max σ(−40) = 4e-18 Δ_max``, a resonant π pulse and
    ``⟨n⟩ = 1`` to rounding; ``x = +40`` gives ``σ = 1`` in ``float64``,
    ``Δ = Δ_max`` and ``⟨n⟩ = sin²(π)/4 = 0`` to rounding.
    """

    ON, OFF = -40.0, 40.0

    def build(self, n: int) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n),
            PulseEncoding(n, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            interactions=False,
            correlations=True,
        )

    @pytest.mark.parametrize("atom", [0, 1, 2, 3])
    def test_one_input_excites_one_atom(self, atom: int) -> None:
        x = torch.full((1, 4), self.OFF, dtype=F64)
        x[0, atom] = self.ON
        expected = [0.0] * 10
        expected[atom] = 1.0
        assert self.build(4).transform(x).tolist()[0] == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize(
        ("excited", "pair_index"),
        [((0, 1), 0), ((0, 2), 1), ((0, 3), 2), ((1, 2), 3), ((1, 3), 4), ((2, 3), 5)],
    )
    def test_two_inputs_excite_one_pair(self, excited: tuple[int, int], pair_index: int) -> None:
        """Pair columns follow (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) after the 4 atoms."""
        x = torch.full((1, 4), self.OFF, dtype=F64)
        x[0, list(excited)] = self.ON
        expected = [0.0] * 10
        for atom in excited:
            expected[atom] = 1.0
        expected[4 + pair_index] = 1.0
        feature_map = self.build(4)
        assert feature_map.transform(x).tolist()[0] == pytest.approx(expected, abs=1e-12)
        # the sampled bitstrings are read in the same order: the outcome is certain
        sampled = feature_map.transform(x, shots=50, generator=torch.Generator().manual_seed(0))
        assert sampled.tolist()[0] == expected


class TestZeroTime:
    """``T = 0``: nothing has happened, every atom is still in ``|g⟩``."""

    def test_without_dephasing_the_features_are_exactly_zero(self) -> None:
        feature_map = RydbergFeatureMap(
            chain(4),
            PulseEncoding(4, omega=OMEGA, t=0.0),
            c6=DEFAULT_C6,
            gamma=0.0,
            correlations=True,
        )
        features = feature_map.transform(inputs(5, 4))
        assert features.shape == (5, 10)
        # ψ(0) = V V† e_0 is e_0 to rounding only: the largest feature is 1.2e-30
        assert features.abs().max().item() < 1e-15
        assert feature_map.evolution_time == 0.0

    @pytest.mark.parametrize("n_steps", [1, 7])
    def test_with_dephasing_the_features_are_zero_to_rounding(self, n_steps: int) -> None:
        """
        A step count is still required; the steps are identities up to rounding.

        The largest feature is 1.3e-30 after 1 step and 6.1e-29 after 7: zero
        to rounding, not bit for bit.
        """
        feature_map = RydbergFeatureMap(
            chain(4),
            PulseEncoding(4, omega=OMEGA, t=0.0),
            c6=DEFAULT_C6,
            gamma=OMEGA,
            n_steps=n_steps,
            correlations=True,
        )
        features = feature_map.transform(inputs(5, 4))
        assert features.shape == (5, 10)
        assert features.abs().max().item() < 1e-15

    def test_the_same_map_with_a_pulse_is_not_zero(self) -> None:
        """The zeros above come from ``T = 0``, not from the map."""
        feature_map = RydbergFeatureMap(
            chain(4), PulseEncoding(4, omega=OMEGA), c6=DEFAULT_C6, gamma=OMEGA, n_steps=7
        )
        assert feature_map.transform(inputs(5, 4)).min().item() > 1e-3


class TestChunks:
    """Chunking bounds the working memory and changes the numbers by rounding only."""

    #: Largest difference between two chunkings of the same inputs.  No setting
    #: depends on the chunk, so what is left is the rounding of the solver's
    #: batched matrix products, which the BLAS may sum in another order for
    #: another batch size.  Measured (MKL, 3 to 7 atoms, ``V/Ω`` of 0.1, 1 and
    #: 10, chunk sizes 1 to 60): 0 up to 4 atoms; from 5 atoms at most 9.4e-16
    #: at ``γ = 0`` and 2e-16 per solver step with dephasing (``γ/Ω`` of 0.1,
    #: 0.5 and 1), 4.6e-15 at the 25 steps used here and 3e-13 at 2000.  1e-12
    #: is 200 times the former, and far below everything a
    #: wrong chunking produces: a step count taken per chunk moves the
    #: features by 1.8e-9 (the Decision on #506), a sample in the wrong row by
    #: more than 1e-3.
    ROUNDING = 1e-12

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (OMEGA, 25)])
    @pytest.mark.parametrize("n_atoms", [3, 4, 5, 6])
    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, 6, 7, 50, None])
    def test_chunked_and_unchunked_results_are_equal_to_rounding(
        self, n_atoms: int, gamma: float, n_steps: int | None, chunk_size: int | None
    ) -> None:
        """
        Up to 6 atoms, the largest register of the model page.

        Chunks of 3 over the 7 samples are 3, 3 and 1; of 4, 4 and 3; of 6, 6
        and 1.  A chunk as long as the register (4 samples of 4 atoms, 3 of 3,
        6 of 6) must not be read along the atoms.  Not ``torch.equal``: from
        5 atoms on two chunkings differ in the last bits (see ``ROUNDING``).
        """
        feature_map = RydbergFeatureMap(
            chain(n_atoms),
            PulseEncoding(n_atoms, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=n_steps,
            correlations=True,
        )
        x = inputs(7, n_atoms, seed=6)
        whole = feature_map.transform(x, chunk_size=7)
        chunked = feature_map.transform(x, chunk_size=chunk_size)
        assert (chunked - whole).abs().max().item() <= self.ROUNDING
        states = feature_map.states(x, chunk_size=chunk_size)
        assert (states - feature_map.states(x, chunk_size=7)).abs().max().item() <= self.ROUNDING
        # The samples differ by far more than the bound, so it is not met by accident.
        assert (whole[1:] - whole[:-1]).abs().max(dim=1).values.min().item() > 1e-3

    @pytest.mark.parametrize("n_atoms", [5, 6])
    @pytest.mark.parametrize("chunk_size", [1, 3, 4])
    def test_every_row_of_a_chunked_result_is_its_own_sample(
        self, n_atoms: int, chunk_size: int
    ) -> None:
        """
        Row ``b`` against ``exp(−iHT)|g…g⟩`` of sample ``b`` alone, with ``H``
        from Kronecker products: a reference that knows no batch and no chunk.
        """
        feature_map = RydbergFeatureMap(
            chain(n_atoms),
            PulseEncoding(n_atoms, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            correlations=True,
        )
        x = inputs(7, n_atoms, seed=6)
        positions = [BLOCKADE_RADIUS * i for i in range(n_atoms)]
        delta_max = math.sqrt(3.0) * OMEGA
        numbers = [number_operator(i, n_atoms) for i in range(n_atoms)]
        pairs = [(i, j) for i in range(n_atoms) for j in range(i + 1, n_atoms)]
        features = feature_map.transform(x, chunk_size=chunk_size)
        states = feature_map.states(x, chunk_size=chunk_size)
        for b in range(7):
            deltas = [delta_max * sigmoid(v) for v in x[b].tolist()]
            psi = reference_state(positions, OMEGA, deltas, DEFAULT_C6, math.pi / OMEGA)
            expected = [(psi.conj() @ numbers[i] @ psi).real.item() for i in range(n_atoms)]
            expected += [
                (psi.conj() @ numbers[i] @ numbers[j] @ psi).real.item() for i, j in pairs
            ]
            assert features[b].tolist() == pytest.approx(expected, abs=1e-11)
            assert (states[b] - torch.outer(psi, psi.conj())).abs().max().item() < 1e-11

    @pytest.mark.parametrize("n_atoms", [3, 5, 6])
    def test_chunked_and_unchunked_shot_estimates_come_from_the_same_bitstrings(
        self, n_atoms: int
    ) -> None:
        """
        Bitstrings are drawn sample by sample, so the chunks do not move the stream.

        ``estimate · shots`` is the number of bitstrings with the atom (or the
        pair) excited, an integer: the counts are the same in every chunking,
        and the estimates are the correctly rounded value of ``count / S``,
        the same bit for bit in every chunking.
        """
        shots = 200
        feature_map = RydbergFeatureMap(
            chain(n_atoms),
            PulseEncoding(n_atoms, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            correlations=True,
        )
        x = inputs(7, n_atoms, seed=7)
        whole = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(11), chunk_size=7
        )
        for chunk_size in (1, 3):
            chunked = feature_map.transform(
                x, shots=shots, generator=torch.Generator().manual_seed(11), chunk_size=chunk_size
            )
            assert torch.equal(chunked, whole)

    @pytest.mark.parametrize("method", ["transform", "states"])
    def test_the_solver_sees_at_most_chunk_size_samples(
        self, method: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """7 samples in chunks of 3 reach ``evolve`` as batches of 3, 3 and 1."""
        seen: list[int] = []
        solver = feature_map_module.evolve

        def spy(hamiltonian: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            seen.append(hamiltonian.shape[0])
            return solver(hamiltonian, *args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        getattr(feature_map, method)(inputs(7, 2), chunk_size=3)
        assert seen == [3, 3, 1]

    @pytest.mark.parametrize(("n_atoms", "expected"), [(1, 2**18), (4, 4096), (6, 256), (10, 1)])
    def test_the_default_chunk_holds_at_most_2_to_the_20_matrix_entries(
        self, n_atoms: int, expected: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``2^20 / 4^N`` samples, 16 MiB of ``complex128`` per matrix of the chunk."""
        seen: list[int] = []

        def spy(hamiltonian: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            seen.append(hamiltonian.shape[0])
            dim = hamiltonian.shape[-1]
            return torch.zeros(hamiltonian.shape[0], dim, dim, dtype=C128)

        # The Hamiltonians of a whole default chunk of 1 atom would be built for
        # nothing here; a stand-in keeps the test at the chunk arithmetic.
        monkeypatch.setattr(feature_map_module, "evolve", spy)
        monkeypatch.setattr(
            feature_map_module,
            "rydberg_hamiltonian",
            lambda register, omega, delta, **kwargs: torch.zeros(
                delta.shape[0], 2**register.n_atoms, 2**register.n_atoms, dtype=C128
            ),
        )
        feature_map = RydbergFeatureMap(
            chain(n_atoms), PulseEncoding(n_atoms, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        feature_map.transform(torch.zeros(expected + 1, n_atoms))
        assert seen == [expected, 1]

    @pytest.mark.parametrize("chunk_size", [0, -2, 2.0, True, "4"])
    @pytest.mark.parametrize("method", ["transform", "states"])
    def test_rejects_a_bad_chunk_size(self, method: str, chunk_size: Any) -> None:
        feature_map = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        with pytest.raises(ValueError) as excinfo:
            getattr(feature_map, method)(inputs(3, 2), chunk_size=chunk_size)
        assert str(excinfo.value) == (
            f"chunk_size must be None or a positive int; got {chunk_size!r}."
        )

    @pytest.mark.parametrize("chunk_size", [np.int64(2), np.uint8(2)], ids=repr)
    @pytest.mark.parametrize("method", ["transform", "states"])
    def test_a_numpy_chunk_size_is_the_int(self, method: str, chunk_size: Any) -> None:
        feature_map = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        x = inputs(5, 2)
        given = getattr(feature_map, method)(x, chunk_size=chunk_size)
        assert torch.equal(given, getattr(feature_map, method)(x, chunk_size=2))

    @pytest.mark.parametrize("correlations", [False, True])
    def test_no_samples_give_no_features(self, correlations: bool) -> None:
        feature_map = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            correlations=correlations,
        )
        empty = torch.zeros(0, 3)
        assert feature_map.transform(empty).shape == (0, 6 if correlations else 3)
        assert feature_map.states(empty).shape == (0, 8, 8)


class TestShots:
    """Features estimated from bitstrings sampled from the diagonal of ρ."""

    def build(self, n: int = 4, v_over_omega: float = 1.0) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n, v_over_omega),
            PulseEncoding(n, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            correlations=True,
        )

    def test_the_same_seed_repeats_the_estimates_and_another_does_not(self) -> None:
        feature_map = self.build()
        x = inputs(6, 4, seed=8)
        first = feature_map.transform(x, shots=300, generator=torch.Generator().manual_seed(5))
        again = feature_map.transform(x, shots=300, generator=torch.Generator().manual_seed(5))
        other = feature_map.transform(x, shots=300, generator=torch.Generator().manual_seed(6))
        assert first.dtype == F64
        assert first.shape == (6, 10)
        assert torch.equal(first, again)
        assert not torch.equal(first, other)

    def test_a_generator_is_advanced_not_reset(self) -> None:
        """Two calls with one generator are two independent estimates."""
        feature_map = self.build()
        x = inputs(6, 4, seed=8)
        generator = torch.Generator().manual_seed(5)
        first = feature_map.transform(x, shots=300, generator=generator)
        second = feature_map.transform(x, shots=300, generator=generator)
        assert not torch.equal(first, second)

    def test_estimates_are_multiples_of_one_over_shots_and_pairs_never_exceed_atoms(self) -> None:
        """Each estimate is a count of bitstrings divided by ``S``."""
        feature_map = self.build(3)
        shots = 40
        estimates = feature_map.transform(
            inputs(8, 3, seed=9), shots=shots, generator=torch.Generator().manual_seed(1)
        )
        counts = estimates * shots
        assert torch.equal(counts, counts.round())
        assert estimates.min().item() >= 0.0
        assert estimates.max().item() <= 1.0
        # b_i b_j <= b_i and <= b_j in every bitstring: columns (0,1), (0,2), (1,2)
        for column, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], start=3):
            assert bool((estimates[:, column] <= estimates[:, i]).all())
            assert bool((estimates[:, column] <= estimates[:, j]).all())

    @pytest.mark.parametrize("shots", [50, 800, 12800])
    def test_the_error_has_the_binomial_variance(self, shots: int) -> None:
        """
        ``Σ (F̂ − F)² / Σ F(1 − F)/S`` over all features and samples is 1 on average.

        Its expectation is exactly 1 for an unbiased estimator of variance
        ``F(1 − F)/S``, at every ``S``: the error falls as ``1/√S`` with the
        binomial constant.  Over 100 seeds per ``S`` the ratio had mean 1.00
        and standard deviation 0.03 (768 samples, 10 features each, between
        0.92 and 1.09), so the band is 5 standard deviations wide and does
        not rest on the seed.
        """
        feature_map = self.build()
        x = inputs(768, 4, seed=10)
        exact = feature_map.transform(x)
        estimates = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(shots)
        )
        ratio = ((estimates - exact) ** 2).sum() / (exact * (1 - exact) / shots).sum()
        assert ratio.item() == pytest.approx(1.0, abs=0.15)

    @pytest.mark.parametrize("shots", [1, 2, 4, 8, 16, 25, 40, 50, 64, 100, 128])
    def test_exact_shot_fractions(self, shots: int) -> None:
        """
        Each estimate is the correctly rounded value of ``count / S``.

        Multiplying the estimate by ``S``, rounding to the nearest integer count,
        and dividing by ``S`` reproduces the estimate bit for bit.
        """
        feature_map = self.build(3)
        estimates = feature_map.transform(
            inputs(6, 3, seed=15), shots=shots, generator=torch.Generator().manual_seed(shots)
        )
        counts = (estimates * shots).round()
        assert torch.equal(estimates, counts / shots)

    @pytest.mark.parametrize("n_atoms", [2, 3, 4, 5, 6])
    @pytest.mark.parametrize("shots", [10, 50, 200])
    @pytest.mark.parametrize("seed", [0, 42])
    def test_seeded_compatibility_within_1e_12_against_dense_diagonal_readout(
        self, n_atoms: int, shots: int, seed: int
    ) -> None:
        """
        The integer-count sampling path agrees within 1e-12 with the dense diagonal
        readout reference calculation for the same random seed.
        """
        feature_map = self.build(n_atoms)
        x = inputs(5, n_atoms, seed=seed)

        gen1 = torch.Generator().manual_seed(seed)
        estimates = feature_map.transform(x, shots=shots, generator=gen1)

        gen2 = torch.Generator().manual_seed(seed)
        delta = feature_map._encoding.detunings(x)
        rho = feature_map._evolve(delta)[:, 0]  # (samples, n_t = 1, 2^N, 2^N) since #804
        populations = rho.diagonal(dim1=-2, dim2=-1).real.clamp(min=0.0).to(gen2.device)
        frequencies = torch.empty_like(populations)
        for sample in range(populations.shape[0]):
            outcomes = torch.multinomial(
                populations[sample], shots, replacement=True, generator=gen2
            )
            c = torch.bincount(outcomes, minlength=populations.shape[1])
            frequencies[sample] = c.to(torch.float64) / shots
        dense_reference = readout(torch.diag_embed(frequencies), pairs=feature_map.correlations)

        assert torch.equal((estimates * shots).round(), (dense_reference * shots).round())
        assert (estimates - dense_reference).abs().max().item() <= 1e-12

    def test_the_estimates_converge_to_the_exact_features(self) -> None:
        """At ``S = 4 · 10⁵`` every estimate is within 6 standard errors (plus 5 counts)."""
        feature_map = self.build()
        x = inputs(8, 4, seed=12)
        exact = feature_map.transform(x)
        shots = 400_000
        estimates = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(2)
        )
        standard_error = (exact * (1 - exact) / shots).sqrt()
        assert bool(((estimates - exact).abs() <= 6 * standard_error + 5 / shots).all())
        # 1/(2√S) = 7.9e-4 bounds the standard error of any feature
        assert (estimates - exact).abs().max().item() < 6 * 0.5 / math.sqrt(shots)

    def test_the_mean_over_repeated_estimates_is_unbiased(self) -> None:
        """200 estimates of 20 shots each average to the exact features at ``1/√(200·20)``."""
        feature_map = self.build(3)
        x = inputs(4, 3, seed=13)
        exact = feature_map.transform(x)
        generator = torch.Generator().manual_seed(3)
        mean = torch.stack(
            [feature_map.transform(x, shots=20, generator=generator) for _ in range(200)]
        ).mean(dim=0)
        standard_error = (exact * (1 - exact) / (200 * 20)).sqrt()
        assert bool(((mean - exact).abs() <= 6 * standard_error + 5 / 4000).all())

    def test_with_dephasing_the_estimates_converge_to_the_exact_features(self) -> None:
        """The same bound as without dephasing, on the mixed states of the splitting."""
        feature_map = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=OMEGA,
            n_steps=25,
            correlations=True,
        )
        x = inputs(6, 3, seed=14)
        exact = feature_map.transform(x)
        shots = 100_000
        estimates = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(4)
        )
        standard_error = (exact * (1 - exact) / shots).sqrt()
        assert bool(((estimates - exact).abs() <= 6 * standard_error + 5 / shots).all())

    def test_a_population_rounded_below_zero_is_sampled_as_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        A state whose diagonal holds ``−1e-17`` gives the estimates of the same
        state with 0 there, from the same draws; ``torch.multinomial`` refuses
        a negative probability, so without the clamp the call raises.
        """
        populations = torch.tensor([0.25, 0.0, 0.75, 0.0], dtype=F64)

        def state(second: float) -> Callable[..., torch.Tensor]:
            def fake_evolve(hamiltonian: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                diagonal = populations.clone()
                diagonal[1] = second
                return torch.diag_embed(diagonal).to(C128).expand(hamiltonian.shape[0], 4, 4)

            return fake_evolve

        feature_map = self.build(2)
        x = inputs(5, 2)
        monkeypatch.setattr(feature_map_module, "evolve", state(0.0))
        clean = feature_map.transform(x, shots=200, generator=torch.Generator().manual_seed(9))
        monkeypatch.setattr(feature_map_module, "evolve", state(-1e-17))
        rounded = feature_map.transform(x, shots=200, generator=torch.Generator().manual_seed(9))
        assert torch.equal(rounded, clean)
        # States 0 and 2 hold all the weight: one atom is excited in about 3/4 of
        # the shots, the other and the pair never.
        atoms = clean[:, :2].sort(dim=1).values
        assert bool((atoms[:, 0] == 0).all()) and bool((clean[:, 2] == 0).all())
        assert bool(((atoms[:, 1] - 0.75).abs() < 0.2).all())

    def test_shots_none_is_exact_and_ignores_the_generator(self) -> None:
        feature_map = self.build(3)
        x = inputs(3, 3)
        generator = torch.Generator().manual_seed(0)
        state = generator.get_state()
        assert torch.equal(
            feature_map.transform(x, shots=None, generator=generator), feature_map.transform(x)
        )
        assert torch.equal(generator.get_state(), state)

    @pytest.mark.parametrize("shots", [0, -5, 10.0, True, "100"])
    def test_rejects_a_bad_shot_count(self, shots: Any) -> None:
        with pytest.raises(ValueError) as excinfo:
            self.build(2).transform(
                inputs(2, 2), shots=shots, generator=torch.Generator().manual_seed(0)
            )
        assert str(excinfo.value) == f"shots must be None or a positive int; got {shots!r}."

    @pytest.mark.parametrize("shots", [np.int64(50), np.uint16(50)], ids=repr)
    def test_a_numpy_shot_count_draws_as_the_int(self, shots: Any) -> None:
        feature_map, x = self.build(2), inputs(2, 2)
        given = feature_map.transform(x, shots=shots, generator=torch.Generator().manual_seed(0))
        plain = feature_map.transform(x, shots=50, generator=torch.Generator().manual_seed(0))
        # Sampled: each feature is a count over 50 shots.
        torch.testing.assert_close(given * 50, (given * 50).round(), rtol=0, atol=1e-9)
        assert torch.equal(given, plain)

    def test_shots_need_a_generator(self) -> None:
        with pytest.raises(ValueError, match="generator is required when shots is given"):
            self.build(2).transform(inputs(2, 2), shots=10)

    @pytest.mark.parametrize("generator", [0, np.random.default_rng(0), "seed"])
    def test_rejects_another_kind_of_generator(self, generator: Any) -> None:
        with pytest.raises(TypeError, match=r"generator must be a torch\.Generator"):
            self.build(2).transform(inputs(2, 2), shots=10, generator=generator)


class TestConfig:
    """``get_config()`` holds every setting and rebuilds the map."""

    def test_holds_every_setting_as_plain_data(self) -> None:
        feature_map = RydbergFeatureMap(
            AtomRegister.chain(3, 6.0),
            PulseEncoding(3, omega=2.0, t=1.5, delta_max=3.0),
            c6=1000.0,
            gamma=0.25,
            n_steps=30,
            interactions=False,
            correlations=True,
        )
        assert feature_map.get_config() == {
            "register": [[0.0, 0.0], [6.0, 0.0], [12.0, 0.0]],
            "encoding": {"n_features": 3, "omega": 2.0, "t": 1.5, "delta_max": 3.0},
            "c6": 1000.0,
            "gamma": 0.25,
            "n_steps": 30,
            "interactions": False,
            "correlations": True,
            "readout_error": None,
            "position_jitter": 0.0,
            "jitter_samples": None,
            "jitter_seed": None,
        }

    @pytest.mark.parametrize(("gamma", "n_steps"), [(0.0, None), (0.7 * OMEGA, 35)])
    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize("correlations", [True, False])
    def test_a_map_rebuilt_from_its_config_through_json_reproduces_the_features(
        self, gamma: float, n_steps: int | None, interactions: bool, correlations: bool
    ) -> None:
        feature_map = RydbergFeatureMap(
            AtomRegister.ring(4, 0.93 * BLOCKADE_RADIUS),
            PulseEncoding(4, omega=OMEGA, t=0.31, delta_max=17.0),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=n_steps,
            interactions=interactions,
            correlations=correlations,
        )
        config = json.loads(json.dumps(feature_map.get_config()))
        rebuilt = type(feature_map)(**config)
        assert rebuilt.get_config() == feature_map.get_config()
        x = inputs(5, 4, seed=14)
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))

    def test_a_changed_setting_changes_the_features(self) -> None:
        """Each recorded setting matters: a config that dropped one could not round-trip."""
        base: dict[str, Any] = RydbergFeatureMap(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.5 * OMEGA,
            n_steps=6,
            correlations=True,
        ).get_config()
        x = inputs(3, 3, seed=15)
        reference = RydbergFeatureMap(**base).transform(x)
        encoding = base["encoding"]
        changes: list[dict[str, Any]] = [
            {"register": [[0.0, 0.0], [9.5, 0.0], [17.4, 0.0]]},
            {"encoding": {**encoding, "omega": 1.1 * OMEGA}},
            {"encoding": {**encoding, "t": 1.1 * encoding["t"]}},
            {"encoding": {**encoding, "delta_max": 1.1 * encoding["delta_max"]}},
            {"c6": 1.5 * DEFAULT_C6},
            {"gamma": OMEGA},
            {"n_steps": 3},
            {"interactions": False},
            {"readout_error": [0.01, 0.08]},
            {"position_jitter": 0.5, "jitter_samples": 2, "jitter_seed": 0},
        ]
        for change in changes:
            changed = RydbergFeatureMap(**{**base, **change}).transform(x)
            assert (changed - reference).abs().max().item() > 1e-5, change
        without_pairs = RydbergFeatureMap(**{**base, "correlations": False}).transform(x)
        assert torch.equal(without_pairs, reference[:, :3])

    def test_attributes(self) -> None:
        register = AtomRegister.chain(5, 7.0)
        encoding = PulseEncoding(5, omega=OMEGA)
        feature_map = RydbergFeatureMap(register, encoding, c6=DEFAULT_C6, gamma=0.0)
        assert feature_map.n_features_in == 5
        assert feature_map.n_features_out == 5
        assert feature_map.evolution_time == pytest.approx(0.25, rel=1e-15)
        assert feature_map.register is register
        assert feature_map.encoding is encoding
        assert feature_map.c6 == DEFAULT_C6
        assert feature_map.gamma == 0.0
        assert feature_map.n_steps is None
        assert feature_map.interactions is True
        assert feature_map.correlations is False
        with_pairs = RydbergFeatureMap(
            register, encoding, c6=DEFAULT_C6, gamma=0.0, correlations=True
        )
        assert with_pairs.n_features_out == 5 + 10

    def test_one_atom_has_no_pair_feature(self) -> None:
        feature_map = RydbergFeatureMap(
            AtomRegister([[0.0, 0.0]]),
            PulseEncoding(1, omega=2.0, t=1.0, delta_max=1.0),
            c6=1.0,
            gamma=0.0,
            correlations=True,
        )
        assert feature_map.n_features_out == 1
        assert feature_map.transform([[0.0]]).tolist() == [
            pytest.approx([rabi(2.0, 0.5, 1.0)], abs=1e-13)
        ]


class TestNotAnEncodingLayer:
    def test_it_is_a_preprocessing_step_without_parameters_or_gradients(self) -> None:
        feature_map = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        assert not is_circuit_layer(feature_map)
        assert not isinstance(feature_map, torch.nn.Module)
        x = inputs(2, 2).requires_grad_()
        assert not feature_map.transform(x).requires_grad
        assert not feature_map.states(x).requires_grad


#: ``X`` of :class:`TestListsOfTensorsAsX`, by hand: ``σ(0) = 1/2``, ``σ(ln 3) = 3/4``.
LN3 = math.log(3.0)


def x_encodings() -> list[Any]:
    """Both encodings with the detunings ``2 σ(x)``: ``Δ_max = 2`` and ``Δ_local = 2``."""
    return [
        pytest.param(PulseEncoding(2, omega=1.0, delta_max=2.0), id="PulseEncoding"),
        pytest.param(
            GlobalDrivePulseEncoding(2, omega=1.0, levels=None, t_ramp=0.0, delta_local=2.0),
            id="GlobalDrivePulseEncoding",
        ),
    ]


class TestListsOfTensorsAsX:
    """
    #527 (decision on ``X``): a list or tuple of tensors is read as its values, as one tensor is.

    ``detunings`` detaches ``X`` whatever its form ("without a gradient"), so
    the refusal ``rydberg_hamiltonian`` gives such a list for ``omega`` and
    ``delta``, naming ``torch.stack(...)`` to keep a derivative, does not
    apply: the stacked call keeps none either.  Expected values by hand:
    ``Δ = 2 σ(x) = (1, 3/2)`` for ``x = (0, ln 3)``.
    """

    TORCH_FUNC_REFUSAL = (
        "X must be one tensor, such as torch.stack(...) of its elements, inside a torch.func "
        "transform; got a list of the transform's tensors, which NumPy cannot read. The result "
        "carries no derivative with respect to X either way."
    )

    @pytest.mark.parametrize("encoding", x_encodings())
    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda p, q: [[p, q]], id="list"),
            pytest.param(lambda p, q: ((p, q),), id="tuple"),
            pytest.param(lambda p, q: [[0.0, LN3], [p, q]], id="one row of tensors"),
        ],
    )
    def test_tensors_that_require_grad_give_the_values_without_a_gradient(
        self, encoding: Any, build: Callable[[torch.Tensor, torch.Tensor], Any]
    ) -> None:
        """On the parent of #527 torch raised "Can't call numpy() on Tensor that requires grad"."""
        p = torch.tensor(0.0, dtype=F64, requires_grad=True)
        q = torch.tensor(LN3, dtype=F64, requires_grad=True)
        assert torch.is_grad_enabled()
        delta = encoding.detunings(build(p, q))
        assert not delta.requires_grad
        assert delta[-1].tolist() == [1.0, pytest.approx(1.5, rel=1e-15)]
        assert torch.equal(delta[-1], encoding.detunings(torch.stack([p, q])[None])[0])

    @pytest.mark.parametrize("encoding", x_encodings())
    def test_dual_tensors_give_the_values_without_a_tangent_as_on_main(
        self, encoding: Any
    ) -> None:
        """A list of ``make_dual`` tensors was accepted before #527, and the stacked one is."""
        q = torch.tensor(LN3, dtype=F64)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(torch.tensor(0.0, dtype=F64), torch.tensor(1.0, dtype=F64))
            delta = encoding.detunings([[dual, q]])
            stacked = encoding.detunings(torch.stack([dual, q])[None])
            assert forward_ad.unpack_dual(delta).tangent is None
            assert forward_ad.unpack_dual(stacked).tangent is None
        assert delta[0].tolist() == [1.0, pytest.approx(1.5, rel=1e-15)]
        assert torch.equal(delta, stacked)

    @pytest.mark.parametrize("encoding", x_encodings())
    @pytest.mark.parametrize("transform", ["grad", "jvp"])
    def test_a_list_of_torch_func_tensors_is_refused_naming_torch_stack(
        self, encoding: Any, transform: str
    ) -> None:
        """
        NumPy cannot read the tensors of a ``torch.func`` transform.

        Before #527 that was torch's "Cannot access data pointer of Tensor that
        doesn't have storage" (``jvp``) or "Can't call numpy() on Tensor that
        requires grad" (``grad``).  The ``torch.stack`` the message names runs
        inside the transform, and its derivative is 0, as the message says.
        """
        q = torch.tensor(LN3, dtype=F64)
        zero = torch.tensor(0.0, dtype=F64)

        def listed(x: torch.Tensor) -> torch.Tensor:
            return encoding.detunings([[x, q]]).sum()

        def stacked(x: torch.Tensor) -> torch.Tensor:
            return encoding.detunings(torch.stack([x, q])[None]).sum()

        def run(function: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
            if transform == "grad":
                return torch.func.grad(function)(zero)
            return torch.func.jvp(function, (zero,), (torch.tensor(1.0, dtype=F64),))[1]

        with pytest.raises(TypeError, match=f"^{re.escape(self.TORCH_FUNC_REFUSAL)}$"):
            run(listed)
        assert run(stacked).item() == 0.0

    def test_transform_reads_a_list_of_tensors_as_its_values(self) -> None:
        """The map passes ``X`` to ``detunings``: the features of the floats, without a gradient."""
        feature_map = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        expected = feature_map.transform([[0.0, LN3]])
        p = torch.tensor(0.0, dtype=F64, requires_grad=True)
        q = torch.tensor(LN3, dtype=F64)
        assert torch.equal(feature_map.transform([[p, q]]), expected)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(torch.tensor(0.0, dtype=F64), torch.tensor(1.0, dtype=F64))
            features = feature_map.transform([[dual, q]])
            assert forward_ad.unpack_dual(features).tangent is None
        assert torch.equal(features, expected)

    def test_omega_and_delta_of_rydberg_hamiltonian_still_refuse_such_a_list(self) -> None:
        """The exemption is ``X``'s alone: D1 of #527 holds for the pulse arguments."""
        p = torch.tensor(0.5, dtype=F64, requires_grad=True)
        with pytest.raises(TypeError, match=r"^delta must be one tensor to keep a derivative"):
            rydberg_hamiltonian(chain(2), 1.0, [p, p], c6=DEFAULT_C6)


class TestValidation:
    def test_rejects_an_encoding_of_another_width_than_the_register(self) -> None:
        with pytest.raises(ValueError, match="one input per atom"):
            RydbergFeatureMap(chain(3), PulseEncoding(4, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0)

    def test_rejects_a_register_above_the_cap(self) -> None:
        n = MAX_ATOMS + 1
        with pytest.raises(ValueError, match=f"at most {MAX_ATOMS} atoms"):
            RydbergFeatureMap(chain(n), PulseEncoding(n, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0)

    def test_dephasing_needs_a_step_count_at_construction(self) -> None:
        with pytest.raises(ValueError, match="n_steps is required when gamma > 0"):
            RydbergFeatureMap(chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.1)

    @pytest.mark.parametrize("n_steps", [0, -3, 2.0, True, "10"])
    @pytest.mark.parametrize("gamma", [0.0, 0.5])
    def test_rejects_a_bad_step_count(self, gamma: float, n_steps: Any) -> None:
        with pytest.raises(ValueError, match="n_steps must be a positive int"):
            RydbergFeatureMap(
                chain(2),
                PulseEncoding(2, omega=OMEGA),
                c6=DEFAULT_C6,
                gamma=gamma,
                n_steps=n_steps,
            )

    def test_the_step_count_reaches_the_solver_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every chunk is evolved with the ``t``, ``gamma`` and ``n_steps`` of the map."""
        seen: list[tuple[float, dict[str, Any]]] = []
        solver = feature_map_module.evolve

        def spy(hamiltonian: torch.Tensor, t: float, **kwargs: Any) -> torch.Tensor:
            seen.append((t, kwargs))
            return solver(hamiltonian, t, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map = RydbergFeatureMap(
            chain(2),
            PulseEncoding(2, omega=OMEGA, t=0.2),
            c6=DEFAULT_C6,
            gamma=0.5,
            n_steps=13,
        )
        feature_map.transform(inputs(5, 2), chunk_size=2)
        assert seen == [(0.2, {"gamma": 0.5, "n_steps": 13})] * 3

    @pytest.mark.parametrize("gamma", [-0.1, math.nan, math.inf, None, "0"])
    def test_rejects_a_bad_gamma(self, gamma: Any) -> None:
        with pytest.raises(ValueError, match="gamma must be a finite number >= 0"):
            RydbergFeatureMap(
                chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=gamma, n_steps=5
            )

    @pytest.mark.parametrize("name", ["gamma", "t"])
    def test_a_tensor_gamma_or_t_is_refused_as_evolve_refuses_it(self, name: str) -> None:
        """
        ``gamma``, and ``t`` through the encoding, are numbers as ``evolve``'s
        are (#530): a 0-d tensor gets the message naming ``.item()``.
        """
        value = torch.tensor(0.5, dtype=torch.float64)
        message = (
            f"{name} must be a finite number >= 0, not a tensor; got {value!r}. "
            f"Pass {name}.item() to use its value: no derivative with respect to "
            f"{name} is taken."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            RydbergFeatureMap(
                chain(2),
                {"n_features": 2, "omega": OMEGA, "t": value if name == "t" else 0.5},
                c6=DEFAULT_C6,
                gamma=value if name == "gamma" else 0.5,  # type: ignore[arg-type]
                n_steps=5,
            )

    @pytest.mark.parametrize("c6", [math.nan, math.inf, None, "1"])
    def test_rejects_a_bad_c6(self, c6: Any) -> None:
        with pytest.raises(ValueError, match="c6 must be a finite number"):
            RydbergFeatureMap(chain(2), PulseEncoding(2, omega=OMEGA), c6=c6, gamma=0.0)

    @pytest.mark.parametrize("name", ["interactions", "correlations"])
    @pytest.mark.parametrize("value", [1, 0, None, "yes"])
    def test_rejects_a_flag_that_is_not_a_bool(self, name: str, value: Any) -> None:
        with pytest.raises(TypeError, match=f"{name} must be a bool"):
            RydbergFeatureMap(
                chain(2), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0, **{name: value}
            )

    @pytest.mark.parametrize("name", ["interactions", "correlations"])
    @pytest.mark.parametrize("value", [np.True_, np.False_, np.array([True, False])[0]])
    def test_a_numpy_bool_is_refused_naming_bool(self, name: str, value: Any) -> None:
        """
        #527 (D3): a Python ``bool`` only, as ``ccz`` of the encoding layers.

        The message names ``bool(...)``, and the map built with it records
        the plain ``bool`` that a map built with the literal records.
        """
        message = f"{name} must be a bool; got {value!r}. Pass bool({name}) for a NumPy bool."
        arguments: dict[str, Any] = {"c6": DEFAULT_C6, "gamma": 0.0}
        with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
            RydbergFeatureMap(
                chain(2), PulseEncoding(2, omega=OMEGA), **{**arguments, name: value}
            )
        built = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), **{**arguments, name: bool(value)}
        )
        literal = RydbergFeatureMap(
            chain(2), PulseEncoding(2, omega=OMEGA), **{**arguments, name: value.item()}
        )
        assert type(built.get_config()[name]) is bool
        assert json.dumps(built.get_config()) == json.dumps(literal.get_config())

    @pytest.mark.parametrize("encoding", [None, 4, "logistic", [2, 1.0]])
    def test_rejects_another_kind_of_encoding(self, encoding: Any) -> None:
        with pytest.raises(TypeError, match="encoding must be a PulseEncoding"):
            RydbergFeatureMap(chain(2), encoding, c6=DEFAULT_C6, gamma=0.0)

    @pytest.mark.parametrize(
        ("encoding", "message"),
        [
            (
                {"n_features": 2, "omega": OMEGA, "scale": 2.0},
                (
                    "encoding has the key 'scale', which PulseEncoding does not take; its keys "
                    "are n_features, omega, t, delta_max."
                ),
            ),
            (
                {"n_features": 2, "omega": OMEGA, "levels": 4},
                (
                    "encoding has the key 'levels', which PulseEncoding does not take; its keys "
                    "are n_features, omega, t, delta_max."
                ),
            ),
            (
                {"n_features": 2, "omega": OMEGA, "levels": None, "t_ramp": 0.1, "dt": 1},
                (
                    "encoding has the key 'dt', which GlobalDrivePulseEncoding does not take; its "
                    "keys are n_features, omega, levels, t_ramp, n_ramp_segments, t, delta_local."
                ),
            ),
            (
                {"n_features": 2},
                "encoding lacks the key 'omega', which PulseEncoding requires.",
            ),
            (
                {"omega": OMEGA},
                "encoding lacks the key 'n_features', which PulseEncoding requires.",
            ),
            (
                {"n_features": 2, "omega": OMEGA, "t_ramp": 0.1},
                "encoding lacks the key 'levels', which GlobalDrivePulseEncoding requires.",
            ),
        ],
    )
    def test_an_encoding_dict_with_a_wrong_key_is_a_type_error(
        self, encoding: dict[str, Any], message: str
    ) -> None:
        """#527: the message names the ``encoding`` argument, not ``__init__``."""
        with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
            RydbergFeatureMap(chain(2), encoding, c6=DEFAULT_C6, gamma=0.0)

    def test_positions_in_place_of_a_register_are_validated_as_a_register(self) -> None:
        with pytest.raises(ValueError, match="positions must not repeat"):
            RydbergFeatureMap(
                [[0.0, 0.0], [0.0, 0.0]], PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
            )

    @pytest.mark.parametrize("method", ["transform", "states"])
    def test_rejects_inputs_of_the_wrong_width_or_not_finite(self, method: str) -> None:
        feature_map = RydbergFeatureMap(
            chain(3), PulseEncoding(3, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        call = getattr(feature_map, method)
        for shape in [(3,), (2, 2), (2, 4)]:
            with pytest.raises(ValueError, match=r"X must have shape \(n_samples, 3\)"):
                call(torch.zeros(shape))
        with pytest.raises(ValueError, match="X must be finite"):
            call([[0.0, math.nan, 0.0]])


def confusion_reference(
    feature_map: RydbergFeatureMap, x: torch.Tensor, p01: float, p10: float
) -> torch.Tensor:
    """
    The features read through the detection error, by brute force over bitstrings.

    From the exact diagonal of ``ρ`` (``feature_map.states``): the probability
    of reading ``m`` when the atoms are in ``k`` is the product over the atoms
    of the confusion matrix ``[[1 − p01, p01], [p10, 1 − p10]]`` (row the true
    bit, column the read bit), and each read feature is
    ``Σ_k Σ_m ρ_kk P(m | k) b_i(m)`` (and ``b_i(m) b_j(m)``), with the bit
    ``b_i(k) = (k >> (N − 1 − i)) & 1`` of the model page.  No formula of the
    feature map is used.
    """
    confusion = [[1.0 - p01, p01], [p10, 1.0 - p10]]
    n = feature_map.n_features_in
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if feature_map.correlations else []

    def bit(k: int, i: int) -> int:
        return (k >> (n - 1 - i)) & 1

    rows = []
    for rho in feature_map.states(x):
        populations = rho.diagonal().real.tolist()
        read = [0.0] * 2**n
        for k, population in enumerate(populations):
            for m in range(2**n):
                probability = 1.0
                for i in range(n):
                    probability *= confusion[bit(k, i)][bit(m, i)]
                read[m] += population * probability
        singles = [sum(read[m] for m in range(2**n) if bit(m, i)) for i in range(n)]
        both = [sum(read[m] for m in range(2**n) if bit(m, i) and bit(m, j)) for i, j in pairs]
        rows.append(singles + both)
    return torch.tensor(rows, dtype=F64)


def flipped_shots_reference(
    feature_map: RydbergFeatureMap,
    x: torch.Tensor,
    shots: int,
    seed: int,
    readout_error: tuple[float, float] | None,
) -> torch.Tensor:
    """
    Shot estimates drawn by hand in the order the feature map documents.

    First the bitstrings of every sample, in order, as ``torch.multinomial``
    over the diagonal of ρ; then, sample by sample, one ``torch.rand((S, N))``
    from the same generator, row ``s`` the ``s``-th shot in ascending basis
    index, column ``i`` atom ``i``: a 0 reads 1 when ``u < p01``, a 1 reads 0
    when ``u < p10``.  The features are counted from the read bits directly.
    """
    generator = torch.Generator().manual_seed(seed)
    n = feature_map.n_features_in
    populations = feature_map.states(x).diagonal(dim1=-2, dim2=-1).real.clamp(min=0.0)
    drawn = [
        torch.multinomial(row, shots, replacement=True, generator=generator) for row in populations
    ]
    rows = []
    for outcomes in drawn:
        true_index = outcomes.sort().values
        bits = torch.stack([(true_index >> (n - 1 - i)) & 1 for i in range(n)], dim=1)
        if readout_error is None:
            read = bits.bool()
        else:
            p01, p10 = readout_error
            u = torch.rand((shots, n), generator=generator, dtype=F64)
            read = torch.where(bits == 1, u >= p10, u < p01)
        counts = [int(read[:, i].sum()) for i in range(n)]
        if feature_map.correlations:
            counts += [
                int((read[:, i] & read[:, j]).sum()) for i in range(n) for j in range(i + 1, n)
            ]
        rows.append([count / shots for count in counts])
    return torch.tensor(rows, dtype=F64)


class TestReadoutError:
    """
    ``readout_error=(p01, p10)``: each atom read through a confusion matrix (#730).

    ``p01`` = P(read 1 | atom in ``|g⟩``), ``p10`` = P(read 0 | atom in ``|r⟩``).
    The exact features are checked against closed forms and against a brute
    force over bitstrings; the shot estimates against those exact features,
    and against draws made by hand in the documented order.
    """

    #: Aquila's detection error, an asymmetric pair, and one with ``p01 + p10 > 1``.
    ERRORS = [(0.01, 0.08), (0.2, 0.05), (0.7, 0.6)]

    def build(
        self,
        n: int = 3,
        readout_error: Any = None,
        *,
        gamma: float = 0.0,
        correlations: bool = True,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n),
            PulseEncoding(n, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            correlations=correlations,
            readout_error=readout_error,
        )

    @pytest.mark.parametrize(("p01", "p10"), ERRORS)
    def test_one_resonant_atom_after_a_pi_pulse_reads_1_minus_p10(
        self, p01: float, p10: float
    ) -> None:
        """``Δ ≈ 0`` (``x = −40``), ``ΩT = π``: ``⟨n⟩ = 1``, so the feature is ``1 − p10``."""
        feature_map = RydbergFeatureMap(
            AtomRegister([[0.0, 0.0]]),
            PulseEncoding(1, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            readout_error=(p01, p10),
        )
        assert feature_map.transform([[-40.0]]).item() == pytest.approx(1 - p10, abs=1e-12)

    @pytest.mark.parametrize(("p01", "p10"), ERRORS)
    def test_one_resonant_atom_after_a_2pi_pulse_reads_p01(self, p01: float, p10: float) -> None:
        """``Δ ≈ 0``, ``ΩT = 2π``: ``⟨n⟩ = 0``, so the feature is ``p01``."""
        feature_map = RydbergFeatureMap(
            AtomRegister([[0.0, 0.0]]),
            PulseEncoding(1, omega=OMEGA, t=2 * math.pi / OMEGA),
            c6=DEFAULT_C6,
            gamma=0.0,
            readout_error=(p01, p10),
        )
        assert feature_map.transform([[-40.0]]).item() == pytest.approx(p01, abs=1e-12)

    @pytest.mark.parametrize(("p01", "p10"), ERRORS)
    @pytest.mark.parametrize("n", [2, 3])
    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_exact_features_equal_the_brute_force_over_read_bitstrings(
        self, p01: float, p10: float, n: int, gamma: float
    ) -> None:
        """
        Atoms and pairs, in the documented order, against the confusion matrix
        summed over the ``2^N`` true and ``2^N`` read bitstrings.

        The brute force weights every term by ``ρ_kk``, the formulas take
        ``Σ_k ρ_kk = 1``: they differ by at most ``|1 − Tr ρ|`` (times ``p01``
        or ``p01²``), which the splitting leaves at about ``2e-14``.
        """
        feature_map = self.build(n, (p01, p10), gamma=gamma)
        x = inputs(5, n, seed=20)
        expected = confusion_reference(feature_map, x, p01, p10)
        trace = feature_map.states(x).diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
        tolerance = 1e-14 + (1 - trace).abs().max().item()
        assert torch.allclose(feature_map.transform(x), expected, rtol=0, atol=tolerance)

    @pytest.mark.parametrize(("p01", "p10"), ERRORS)
    def test_exact_features_are_the_formulas_of_the_issue(self, p01: float, p10: float) -> None:
        """``p01 + c ⟨n_i⟩`` and ``p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩``."""
        x = inputs(4, 3, seed=21)
        clean = self.build(3).transform(x)
        noisy = self.build(3, (p01, p10)).transform(x)
        c = 1 - p01 - p10
        assert torch.allclose(noisy[:, :3], p01 + c * clean[:, :3], rtol=0, atol=1e-15)
        for column, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], start=3):
            expected = p01**2 + p01 * c * (clean[:, i] + clean[:, j]) + c**2 * clean[:, column]
            assert torch.allclose(noisy[:, column], expected, rtol=0, atol=1e-15)

    @pytest.mark.parametrize("readout_error", [(0.2, 0.05), (0.05, 0.3)])
    def test_the_mean_of_shot_estimates_is_the_exact_noisy_feature(
        self, readout_error: tuple[float, float]
    ) -> None:
        """
        400 estimates of 25 shots each average to the exact noisy features
        within 6 standard errors ``√(F′(1 − F′)/(400 · 25))``, atoms and pairs.

        Every read bit is a Bernoulli variable of mean ``F′``, the exact noisy
        feature, so this holds for an unbiased estimator; the clean features
        lie further off than that for these errors.
        """
        feature_map = self.build(3, readout_error)
        x = inputs(4, 3, seed=22)
        exact = feature_map.transform(x)
        generator = torch.Generator().manual_seed(7)
        repeats, shots = 400, 25
        mean = torch.stack(
            [feature_map.transform(x, shots=shots, generator=generator) for _ in range(repeats)]
        ).mean(dim=0)
        standard_error = (exact * (1 - exact) / (repeats * shots)).sqrt()
        assert bool(((mean - exact).abs() <= 6 * standard_error).all())
        clean = self.build(3).transform(x)
        assert bool(((mean - clean).abs() > 6 * standard_error).any())

    @pytest.mark.parametrize("shots", [50, 800])
    def test_the_error_of_flipped_shots_has_the_binomial_variance_of_the_noisy_feature(
        self, shots: int
    ) -> None:
        """
        ``Σ (F̂ − F′)² / Σ F′(1 − F′)/S`` is 1 on average: the read bits of
        each shot are flipped, so the spread is that of a device with this
        error, not the clean spread scaled by ``1 − p01 − p10`` (as #486
        describes for the layers).  The band is the one of
        ``TestShots.test_the_error_has_the_binomial_variance``.
        """
        feature_map = self.build(4, (0.2, 0.25))
        x = inputs(768, 4, seed=23)
        exact = feature_map.transform(x)
        estimates = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(shots)
        )
        ratio = ((estimates - exact) ** 2).sum() / (exact * (1 - exact) / shots).sum()
        assert ratio.item() == pytest.approx(1.0, abs=0.15)

    def test_the_same_seed_repeats_the_estimates_and_another_does_not(self) -> None:
        feature_map = self.build(3, (0.01, 0.08))
        x = inputs(6, 3, seed=24)
        first = feature_map.transform(x, shots=200, generator=torch.Generator().manual_seed(5))
        again = feature_map.transform(x, shots=200, generator=torch.Generator().manual_seed(5))
        other = feature_map.transform(x, shots=200, generator=torch.Generator().manual_seed(6))
        assert torch.equal(first, again)
        assert not torch.equal(first, other)

    @pytest.mark.parametrize("readout_error", [(0.01, 0.08), (0.7, 0.6), None])
    @pytest.mark.parametrize("chunk_size", [None, 1, 3])
    def test_shots_are_drawn_in_the_documented_order(
        self, readout_error: tuple[float, float] | None, chunk_size: int | None
    ) -> None:
        """
        Bit for bit the hand-drawn estimates of :func:`flipped_shots_reference`:
        every bitstring first, then the flips sample by sample, whatever the
        chunking.
        """
        feature_map = self.build(3, readout_error)
        x = inputs(5, 3, seed=25)
        estimates = feature_map.transform(
            x, shots=60, generator=torch.Generator().manual_seed(11), chunk_size=chunk_size
        )
        expected = flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        assert torch.equal(estimates, expected)

    @pytest.mark.parametrize(("readout_error", "direction"), [((0.3, 0.0), 1), ((0.0, 0.3), -1)])
    def test_the_error_flips_the_bitstrings_drawn_without_it(
        self, readout_error: tuple[float, float], direction: int
    ) -> None:
        """
        From one seed, an error that only turns 0 into 1 lowers no count (and
        the reverse raises none): the bitstrings are those drawn without the
        error, and only flipped.  Over 2 chunks of 3 samples.
        """
        x = inputs(6, 3, seed=26)
        clean = self.build(3).transform(
            x, shots=100, generator=torch.Generator().manual_seed(3), chunk_size=3
        )
        noisy = self.build(3, readout_error).transform(
            x, shots=100, generator=torch.Generator().manual_seed(3), chunk_size=3
        )
        assert bool((direction * (noisy - clean) >= 0).all())
        assert bool((noisy != clean).any())

    @pytest.mark.parametrize("readout_error", [None, (0, 0), (0.0, 0.0), [0, 0.0]])
    @pytest.mark.parametrize("correlations", [False, True])
    def test_none_and_no_error_give_the_features_without_it_bit_for_bit(
        self, readout_error: Any, correlations: bool
    ) -> None:
        """
        Exact: ``readout`` of the states.  Shots: the hand-drawn estimates
        without flips, and the generator is left where the map without the
        option leaves it (no flips are drawn).
        """
        feature_map = self.build(3, readout_error, correlations=correlations)
        without = self.build(3, correlations=correlations)
        x = inputs(5, 3, seed=27)
        assert torch.equal(
            feature_map.transform(x), readout(without.states(x), pairs=correlations)
        )
        generator = torch.Generator().manual_seed(4)
        estimates = feature_map.transform(x, shots=70, generator=generator)
        reference_generator = torch.Generator().manual_seed(4)
        assert torch.equal(
            estimates, without.transform(x, shots=70, generator=reference_generator)
        )
        assert torch.equal(estimates, flipped_shots_reference(without, x, 70, 4, None))
        assert torch.equal(generator.get_state(), reference_generator.get_state())

    @pytest.mark.parametrize("readout_error", [None, *ERRORS])
    def test_transform_is_the_error_applied_to_the_readout_of_the_states(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        """
        What the docstring of ``states`` states.  Without the error,
        ``readout(states(X))`` is ``transform(X)`` bit for bit.  With it, each
        pair of atoms' joint distribution is rebuilt from ``readout(states(X))``
        alone (``P(1,1) = ⟨n_i n_j⟩``, ``P(1,0) = ⟨n_i⟩ − ⟨n_i n_j⟩``, …) and
        pushed through ``C ⊗ C`` by hand, with
        ``C = [[1 − p01, p01], [p10, 1 − p10]]`` (row the true bit, column the
        read bit); one atom's marginal through ``C``.  No formula of the
        feature map is used.
        """
        feature_map = self.build(3, readout_error, gamma=0.4 * OMEGA)
        x = inputs(4, 3, seed=29)
        read = readout(feature_map.states(x), pairs=True)
        features = feature_map.transform(x)
        if readout_error is None:
            assert torch.equal(read, features)
            return
        p01, p10 = readout_error
        confusion = torch.tensor([[1 - p01, p01], [p10, 1 - p10]], dtype=F64)
        n = 3
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        rows = []
        for row in read.tolist():
            singles = []
            for i in range(n):
                marginal = torch.tensor([1 - row[i], row[i]], dtype=F64)
                singles.append((marginal @ confusion)[1].item())
            both = []
            for column, (i, j) in enumerate(pairs, start=n):
                ni, nj, nij = row[i], row[j], row[column]
                # joint[a, b] = P(atom i true bit a, atom j true bit b)
                joint = torch.tensor([[1 - ni - nj + nij, nj - nij], [ni - nij, nij]], dtype=F64)
                read_joint = confusion.T @ joint @ confusion
                both.append(read_joint[1, 1].item())
            rows.append(singles + both)
        expected = torch.tensor(rows, dtype=F64)
        assert not torch.allclose(read, features, rtol=0, atol=1e-3)
        assert torch.allclose(features, expected, rtol=0, atol=1e-12)

    def test_config_records_the_pair_and_rebuilds_the_map_through_json(self) -> None:
        feature_map = self.build(3, np.array([0.01, 0.08]), gamma=0.5 * OMEGA)
        assert feature_map.readout_error == (0.01, 0.08)
        assert feature_map.readout_error is not None
        assert all(type(p) is float for p in feature_map.readout_error)
        config = feature_map.get_config()
        assert config["readout_error"] == [0.01, 0.08]
        assert json.loads(json.dumps(config)) == config
        rebuilt = RydbergFeatureMap(**json.loads(json.dumps(config)))
        assert rebuilt.get_config() == config
        x = inputs(4, 3, seed=28)
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert "readout_error=(0.01, 0.08)" in repr(feature_map)
        assert self.build(3).readout_error is None

    @pytest.mark.parametrize(
        "readout_error",
        [
            (1.5, 0.0),
            (0.0, -0.1),
            (math.nan, 0.0),
            (0.1,),
            (0.1, 0.2, 0.3),
            0.1,
            "ab",
            (True, 0.0),
        ],
    )
    def test_rejects_a_bad_pair_naming_the_argument(self, readout_error: Any) -> None:
        with pytest.raises(ValueError, match="readout_error"):
            self.build(2, readout_error)


def jittered_registers(
    register: AtomRegister, sigma: float, samples: int, seed: int
) -> list[AtomRegister]:
    """
    The displaced registers in the order the feature map documents, drawn by hand.

    One ``torch.randn((K, N, 2), float64)`` from a CPU generator seeded with
    ``seed``: entry ``[k, i, c]`` displaces coordinate ``c`` (0 = x, 1 = y) of
    atom ``i`` in realisation ``k`` by ``σ`` times it.
    """
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn((samples, register.n_atoms, 2), generator=generator, dtype=F64)
    return [AtomRegister(register.positions + sigma * z[k]) for k in range(samples)]


class TestPositionJitter:
    """
    ``position_jitter=σ``: ``K`` displaced registers, drawn once, mixed (#731).

    The features are checked against the mean of maps built by hand on the
    displaced registers, the spread of the drawn couplings against its
    linearisation, and the shot estimates against the exact features.
    """

    def build(
        self,
        n: int = 3,
        sigma: Any = 0.4,
        samples: Any = 5,
        seed: Any = 3,
        *,
        register: AtomRegister | None = None,
        gamma: float = 0.0,
        interactions: bool = True,
        correlations: bool = True,
        readout_error: Any = None,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n) if register is None else register,
            PulseEncoding(n, omega=OMEGA),
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            interactions=interactions,
            correlations=correlations,
            readout_error=readout_error,
            position_jitter=sigma,
            jitter_samples=samples,
            jitter_seed=seed,
        )

    def by_hand(self, feature_map: RydbergFeatureMap, register: AtomRegister) -> RydbergFeatureMap:
        """The same map without jitter, on ``register``."""
        config = feature_map.get_config()
        config.update(
            register=register.positions.tolist(),
            position_jitter=0.0,
            jitter_samples=None,
            jitter_seed=None,
        )
        return RydbergFeatureMap(**config)

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    @pytest.mark.parametrize("correlations", [False, True])
    def test_without_interactions_the_jitter_changes_nothing_bit_for_bit(
        self, gamma: float, correlations: bool
    ) -> None:
        """Positions enter only through ``V_ij``: exact, states and shots, and the generator."""
        jittered = self.build(
            3, 1.5, 3, gamma=gamma, interactions=False, correlations=correlations
        )
        plain = self.build(
            3, 0.0, None, None, gamma=gamma, interactions=False, correlations=correlations
        )
        x = inputs(6, 3, seed=30)
        assert torch.equal(jittered.transform(x), plain.transform(x))
        assert torch.equal(jittered.states(x), plain.states(x))
        generator = torch.Generator().manual_seed(2)
        reference_generator = torch.Generator().manual_seed(2)
        assert torch.equal(
            jittered.transform(x, shots=50, generator=generator),
            plain.transform(x, shots=50, generator=reference_generator),
        )
        assert torch.equal(generator.get_state(), reference_generator.get_state())

    @pytest.mark.parametrize("n", [2, 3])
    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_features_are_the_mean_of_maps_on_the_displaced_registers(
        self, n: int, gamma: float
    ) -> None:
        """
        The mean over the same ``K`` draws of maps built by hand on each
        displaced :class:`AtomRegister`, atoms and pairs, to rounding; and far
        from the map without jitter, so the agreement is not trivial.
        """
        feature_map = self.build(n, 0.6, 5, 3, gamma=gamma)
        x = inputs(4, n, seed=31)
        registers = jittered_registers(chain(n), 0.6, 5, 3)
        expected = torch.stack(
            [self.by_hand(feature_map, register).transform(x) for register in registers]
        ).mean(dim=0)
        features = feature_map.transform(x)
        assert torch.allclose(features, expected, rtol=0, atol=1e-14)
        plain = self.build(n, 0.0, None, None, gamma=gamma).transform(x)
        assert (features - plain).abs().max().item() > 1e-3

    def test_states_are_the_mixture_of_the_displaced_states(self) -> None:
        """``states`` returns ``ρ̄ = (1/K) Σ_k ρ_k``, and the features are read from it."""
        feature_map = self.build(3, 0.6, 4, 9, gamma=0.5 * OMEGA)
        x = inputs(3, 3, seed=32)
        registers = jittered_registers(chain(3), 0.6, 4, 9)
        expected = torch.stack(
            [self.by_hand(feature_map, register).states(x) for register in registers]
        ).mean(dim=0)
        states = feature_map.states(x)
        assert (states - expected).abs().max().item() < 1e-14
        assert torch.equal(feature_map.transform(x), readout(states, pairs=True))

    def test_one_realisation_is_the_map_on_its_register_bit_for_bit(self) -> None:
        """``K = 1``: ``ρ̄ = ρ_0``, with no division."""
        feature_map = self.build(3, 0.6, 1, 5)
        (register,) = jittered_registers(chain(3), 0.6, 1, 5)
        x = inputs(4, 3, seed=33)
        expected = self.by_hand(feature_map, register).transform(x)
        assert torch.equal(feature_map.transform(x), expected)

    @pytest.mark.parametrize("v_over_omega", [1.0, 100.0])
    def test_the_spread_of_the_nearest_neighbour_coupling_is_the_linearised_one(
        self, v_over_omega: float
    ) -> None:
        """
        ``sd(V) = 6 √2 σ V / a`` to first order in ``σ/a``.

        At ``σ = 0.01 µm`` (``σ/a`` of 1.2e-3 at ``a = R_b`` and 2.5e-3 at
        4.03 µm) the second-order terms are below 1e-2 relative.  The sample
        standard deviation of ``K = 4000`` draws has a relative standard error
        of ``1/√(2(K − 1)) = 1.1 %``; the band is 5 of them.  The draws are
        those the map itself drew, so a map that scaled or dropped a
        displacement fails here.
        """
        sigma, samples = 0.01, 4000
        register = chain(2, v_over_omega)
        drawn = self.build(2, sigma, samples, 12, register=register)._jitter_registers
        assert len(drawn) == samples
        a = float(register.positions[1, 0])
        v = DEFAULT_C6 / a**6
        couplings = torch.tensor(
            [float(r.interaction_matrix(DEFAULT_C6)[0, 1]) for r in drawn], dtype=F64
        )
        expected = 6 * math.sqrt(2) * sigma * v / a
        tolerance = 5 / math.sqrt(2 * (samples - 1))
        assert couplings.std().item() / expected == pytest.approx(1.0, abs=tolerance)

    def test_the_same_seed_repeats_the_features_and_another_does_not(self) -> None:
        x = inputs(4, 3, seed=34)
        first = self.build(3, 0.6, 3, 21).transform(x)
        again = self.build(3, 0.6, 3, 21).transform(x)
        other = self.build(3, 0.6, 3, 22).transform(x)
        assert torch.equal(first, again)
        assert (first - other).abs().max().item() > 1e-4

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_the_config_alone_fixes_the_draws_whatever_torchs_global_seed(
        self, gamma: float
    ) -> None:
        """
        Two maps built from one config under different global seeds are equal.

        The draws come from ``jitter_seed`` alone, which is why it is required
        with ``σ > 0`` (#731 Decision): a cache keyed on ``get_config()``, like
        the benchmark's, can then never hold one map's features under another's
        settings.  Building the map leaves torch's global generator as it was.
        """
        config = json.loads(json.dumps(self.build(3, 0.6, 4, 21, gamma=gamma).get_config()))
        x = inputs(5, 3, seed=40)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            state = torch.random.get_rng_state()
            first = RydbergFeatureMap(**config)
            assert torch.equal(torch.random.get_rng_state(), state)
            torch.manual_seed(2)
            second = RydbergFeatureMap(**config)
        assert first.get_config() == second.get_config() == config
        assert torch.equal(first.transform(x), second.transform(x))
        assert torch.equal(first.states(x), second.states(x))
        # Features that differ come with configs that differ.
        other = RydbergFeatureMap(**{**config, "jitter_seed": 22})
        assert other.get_config() != config
        assert (other.transform(x) - first.transform(x)).abs().max().item() > 1e-4

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, None])
    def test_chunk_sizes_change_the_features_by_rounding_only(
        self, chunk_size: int | None
    ) -> None:
        """
        The draws are made at construction and shared by every sample, so the
        chunk changes the rounding only (``TestChunks.ROUNDING``), and the
        shot estimates not at all.
        """
        feature_map = self.build(3, 0.6, 3, 8, gamma=OMEGA)
        x = inputs(7, 3, seed=35)
        whole = feature_map.transform(x, chunk_size=7)
        chunked = feature_map.transform(x, chunk_size=chunk_size)
        assert (chunked - whole).abs().max().item() <= TestChunks.ROUNDING
        shots_whole = feature_map.transform(
            x, shots=80, generator=torch.Generator().manual_seed(6), chunk_size=7
        )
        shots_chunked = feature_map.transform(
            x, shots=80, generator=torch.Generator().manual_seed(6), chunk_size=chunk_size
        )
        assert torch.equal(shots_chunked, shots_whole)

    def test_the_mean_of_shot_estimates_is_the_exact_jittered_feature(self) -> None:
        """
        400 estimates of 25 shots of each of 4 inputs average to the exact
        jittered features within 6 standard errors ``√(F(1 − F)/(400 · 25))``,
        atoms and pairs.  The features without jitter lie further off than
        that, so the test can tell the two apart.
        """
        register = chain(3, 10.0)
        feature_map = self.build(3, 0.5, 8, 4, register=register)
        x = inputs(4, 3, seed=36)
        exact = feature_map.transform(x)
        repeats, shots = 400, 25
        estimates = feature_map.transform(
            x.repeat(repeats, 1), shots=shots, generator=torch.Generator().manual_seed(13)
        )
        mean = estimates.reshape(repeats, 4, -1).mean(dim=0)
        standard_error = (exact * (1 - exact) / (repeats * shots)).sqrt()
        assert bool(((mean - exact).abs() <= 6 * standard_error).all())
        plain = self.build(3, 0.0, None, None, register=register).transform(x)
        assert bool(((mean - plain).abs() > 6 * standard_error).any())

    @pytest.mark.parametrize("readout_error", [None, (0.01, 0.08)])
    def test_shots_are_drawn_from_the_mixture_in_the_documented_order(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        """Bit for bit the bitstrings drawn by hand from the diagonal of ``ρ̄``, then the flips."""
        feature_map = self.build(3, 0.6, 3, 2, readout_error=readout_error)
        x = inputs(5, 3, seed=37)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(11))
        expected = flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        assert torch.equal(estimates, expected)

    def test_the_detection_error_acts_after_the_mixture(self) -> None:
        """The formulas of #730 applied to the jittered features."""
        p01, p10 = 0.2, 0.05
        x = inputs(4, 3, seed=38)
        clean = self.build(3, 0.6, 4, 6).transform(x)
        noisy = self.build(3, 0.6, 4, 6, readout_error=(p01, p10)).transform(x)
        c = 1 - p01 - p10
        assert torch.allclose(noisy[:, :3], p01 + c * clean[:, :3], rtol=0, atol=1e-15)
        for column, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], start=3):
            expected = p01**2 + p01 * c * (clean[:, i] + clean[:, j]) + c**2 * clean[:, column]
            assert torch.allclose(noisy[:, column], expected, rtol=0, atol=1e-15)

    def test_a_displacement_that_breaks_the_coupling_names_its_realisation(self) -> None:
        """
        ``C6 = 1.7e308`` at 1 µm is finite; a realisation that brings the two
        atoms closer than ``(1.7e308 / 1.798e308)^(1/6) = 0.9907`` µm is not.
        The seed is one for which realisation 0 is fine and a later one is not.
        """
        c6 = 1.7e308
        register = AtomRegister.chain(2, 1.0)
        failing = []
        for k, displaced in enumerate(jittered_registers(register, 0.05, 6, 11)):
            try:
                displaced.interaction_matrix(c6)
            except ValueError:
                failing.append(k)
        assert failing
        assert failing[0] > 0
        with pytest.raises(
            ValueError, match=rf"realisation {failing[0]} .*not finite for atoms 0 and 1"
        ):
            RydbergFeatureMap(
                register,
                PulseEncoding(2, omega=OMEGA),
                c6=c6,
                gamma=0.0,
                position_jitter=0.05,
                jitter_samples=6,
                jitter_seed=11,
            )
        # Without interactions the positions do not matter, and nothing is
        # refused, not even displacements that overflow to infinity.
        for sigma in (0.05, 1e308):
            RydbergFeatureMap(
                register,
                PulseEncoding(2, omega=OMEGA),
                c6=c6,
                gamma=0.0,
                interactions=False,
                position_jitter=sigma,
                jitter_samples=6,
                jitter_seed=11,
            )

    def test_config_records_the_jitter_and_rebuilds_the_map_through_json(self) -> None:
        feature_map = self.build(3, 0.25, np.int64(3), np.int64(17), gamma=0.5 * OMEGA)
        assert feature_map.position_jitter == 0.25
        assert type(feature_map.jitter_samples) is int
        assert type(feature_map.jitter_seed) is int
        config = feature_map.get_config()
        assert config["position_jitter"] == 0.25
        assert config["jitter_samples"] == 3
        assert config["jitter_seed"] == 17
        assert json.loads(json.dumps(config)) == config
        rebuilt = RydbergFeatureMap(**json.loads(json.dumps(config)))
        assert rebuilt.get_config() == config
        x = inputs(4, 3, seed=39)
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert "position_jitter=0.25, jitter_samples=3, jitter_seed=17" in repr(feature_map)
        plain = self.build(3, 0.0, None, None)
        assert plain.position_jitter == 0.0
        assert plain.jitter_samples is None
        assert plain.jitter_seed is None

    @pytest.mark.parametrize("sigma", [-0.1, math.nan, math.inf, "0.1", True, None])
    def test_rejects_a_bad_jitter_naming_the_argument(self, sigma: Any) -> None:
        with pytest.raises(ValueError, match="position_jitter must be a finite number >= 0"):
            self.build(2, sigma, 3, 0)

    @pytest.mark.parametrize("samples", [0, -2, 1.5, True])
    def test_rejects_a_bad_number_of_realisations(self, samples: Any) -> None:
        with pytest.raises(ValueError, match="jitter_samples must be a positive int"):
            self.build(2, 0.2, samples, 0)

    def test_realisations_need_a_jitter(self) -> None:
        with pytest.raises(ValueError, match=r"jitter_samples .*position_jitter > 0"):
            self.build(2, 0.0, 3, None)

    def test_a_jitter_needs_realisations(self) -> None:
        with pytest.raises(ValueError, match="jitter_samples is required when position_jitter"):
            self.build(2, 0.2, None, 0)

    def test_a_jitter_needs_a_seed(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"jitter_seed is required when position_jitter > 0: .*get_config\(\) fixes them.*jitter_seed=0",
        ):
            self.build(2, 0.2, 3, None)

    def test_a_seed_needs_a_jitter(self) -> None:
        with pytest.raises(ValueError, match=r"jitter_seed .*position_jitter > 0"):
            self.build(2, 0.0, None, 3)

    @pytest.mark.parametrize("seed", [-1, 2**64, 1.0, True, "1"])
    def test_rejects_a_bad_seed(self, seed: Any) -> None:
        with pytest.raises(ValueError, match="jitter_seed must be an integer in"):
            self.build(2, 0.2, 3, seed)


def drawn_noise(
    n_atoms: int,
    seed: int,
    *,
    samples: int | None = None,
    position_jitter: float = 0.0,
    detuning_jitter: float = 0.0,
    rabi_spread: float = 0.0,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """
    ``(u, z, w)`` drawn by hand in the order the feature map documents (#889).

    One CPU generator seeded with ``seed``; each block is drawn only when its
    option is on, in this order: ``u = randn((N,))`` (the Rabi-frequency
    pattern), ``z = randn((K, N, 2))`` (the displacements), ``w = randn((K, N))``
    (the detuning offsets), all ``float64``.
    """
    generator = torch.Generator().manual_seed(seed)
    u = torch.randn((n_atoms,), generator=generator, dtype=F64) if rabi_spread > 0 else None
    z = (
        torch.randn((samples or 0, n_atoms, 2), generator=generator, dtype=F64)
        if position_jitter > 0
        else None
    )
    w = (
        torch.randn((samples or 0, n_atoms), generator=generator, dtype=F64)
        if detuning_jitter > 0
        else None
    )
    return u, z, w


def gaussian_mean(function: Callable[[float], float]) -> tuple[float, float]:
    """
    ``E[g(W)]`` and ``sd[g(W)]`` for a standard normal ``W``, by ``scipy.integrate.quad``.

    Over ``[−12, 12]``, where the density's tails beyond hold less than
    ``1e-32``; neither the map nor its solver is involved.
    """
    from scipy.integrate import quad

    def density(w: float) -> float:
        return math.exp(-0.5 * w * w) / math.sqrt(2 * math.pi)

    first, _ = quad(lambda w: function(w) * density(w), -12, 12, epsabs=1e-13, limit=400)
    second, _ = quad(lambda w: function(w) ** 2 * density(w), -12, 12, epsabs=1e-13, limit=400)
    return first, math.sqrt(max(second - first**2, 0.0))


class TestDetuningJitterAndRabiSpread:
    """
    ``detuning_jitter=σ_Δ`` and ``rabi_spread=s`` (#889).

    ``σ_Δ`` adds ``σ_Δ w_ki`` (rad/µs) to the detuning of atom ``i`` in
    realisation ``k``, a shot-to-shot offset averaged over the same ``K``
    realisations as the position jitter; ``s`` scales the Rabi frequency of
    atom ``i`` by ``1 + s u_i``, one static pattern for every shot and
    realisation.  The expected values come from the detuned Rabi formula at
    the drawn values, from a quadrature over the Gaussian (independent of the
    map), and from ``rydberg_hamiltonian`` and ``evolve`` chained by hand.
    """

    T = math.pi / OMEGA

    def build(
        self,
        n: int = 3,
        *,
        register: AtomRegister | None = None,
        encoding: PulseEncoding | GlobalDrivePulseEncoding | None = None,
        gamma: float = 0.0,
        interactions: bool = True,
        correlations: bool = True,
        readout_error: Any = None,
        position_jitter: Any = 0.0,
        **noise: Any,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n) if register is None else register,
            PulseEncoding(n, omega=OMEGA) if encoding is None else encoding,
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            interactions=interactions,
            correlations=correlations,
            readout_error=readout_error,
            position_jitter=position_jitter,
            **noise,
        )

    @staticmethod
    def by_hand(feature_map: RydbergFeatureMap, x: torch.Tensor) -> torch.Tensor:
        """
        ``⟨n_i⟩``, ``⟨n_i n_j⟩`` averaged over the realisations, chained by hand.

        The draws of :func:`drawn_noise`; realisation ``k`` evolves the
        register displaced by ``σ z_k`` (the nominal one without interactions
        or position jitter) under ``H(Ω_seg (1 + s u), Δ(x) + σ_Δ w_k)`` for
        each ``(Ω_seg, τ)`` of the drive in turn, by :func:`evolve` from the
        state the segment before left, with the map's step count per segment.
        """
        from hqnn_forge.rydberg import evolve

        config = feature_map.get_config()
        n = feature_map.n_features_in
        samples = config["jitter_samples"]
        sigma = config["position_jitter"]
        delta_sigma = config.get("detuning_jitter", 0.0)
        spread = config.get("rabi_spread", 0.0)
        u, z, w = drawn_noise(
            n,
            config["jitter_seed"],
            samples=samples,
            position_jitter=sigma,
            detuning_jitter=delta_sigma,
            rabi_spread=spread,
        )
        encoding = feature_map.encoding
        delta = encoding.detunings(x)
        drive = (
            encoding.segments()
            if isinstance(encoding, GlobalDrivePulseEncoding)
            else ((encoding.omega, encoding.t),)
        )
        steps = feature_map.segment_steps or (None,) * len(drive)
        count = samples if (z is not None and feature_map.interactions) or w is not None else 1
        per_realisation = []
        for k in range(count):
            register = feature_map.register
            if z is not None and feature_map.interactions:
                register = AtomRegister(register.positions + sigma * z[k])
            detunings = delta if w is None else delta + delta_sigma * w[k]
            rho: torch.Tensor | None = None
            for (omega, tau), n_steps in zip(drive, steps, strict=True):
                omegas: Any = omega if u is None else omega * (1 + spread * u)
                h = rydberg_hamiltonian(
                    register,
                    omegas,
                    detunings,
                    c6=DEFAULT_C6,
                    interactions=feature_map.interactions,
                )
                if rho is None:
                    rho = evolve(h, tau, gamma=feature_map.gamma, n_steps=n_steps)
                else:
                    rho = evolve(h, tau, gamma=feature_map.gamma, n_steps=n_steps, rho0=rho)
            assert rho is not None
            per_realisation.append(readout(rho, pairs=True))
        return torch.stack(per_realisation).mean(dim=0)

    # -- the limit: both options off ------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    @pytest.mark.parametrize(
        "base",
        [
            {},
            {"position_jitter": 0.4, "jitter_samples": 3, "jitter_seed": 5},
            {"readout_error": (0.01, 0.08)},
        ],
    )
    def test_both_options_at_zero_are_the_map_without_them_bit_for_bit(
        self, gamma: float, base: dict[str, Any]
    ) -> None:
        """
        ``σ_Δ = 0`` and ``s = 0``: features, states, shot estimates, the shot
        generator's state after the call, torch's global generator over the
        build and the config are those of the map built without the options,
        with and without position jitter (whose displacements stay those
        drawn first from ``jitter_seed``, as before the options existed).
        """
        x = inputs(5, 3, seed=50)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            state = torch.random.get_rng_state()
            off = self.build(gamma=gamma, detuning_jitter=0.0, rabi_spread=0.0, **base)
            assert torch.equal(torch.random.get_rng_state(), state)
        plain = self.build(gamma=gamma, **base)
        assert off.get_config() == plain.get_config()
        assert "detuning_jitter" not in plain.get_config()
        assert "rabi_spread" not in plain.get_config()
        assert torch.equal(off.transform(x), plain.transform(x))
        assert torch.equal(off.states(x), plain.states(x))
        generator = torch.Generator().manual_seed(9)
        reference = torch.Generator().manual_seed(9)
        assert torch.equal(
            off.transform(x, shots=40, generator=generator),
            plain.transform(x, shots=40, generator=reference),
        )
        assert torch.equal(generator.get_state(), reference.get_state())
        if "position_jitter" in base:
            expected = jittered_registers(chain(3), 0.4, 3, 5)
            assert all(
                torch.equal(a.positions, b.positions)
                for a, b in zip(off._jitter_registers, expected, strict=True)
            )

    def test_a_config_from_before_the_options_builds_the_same_map(self) -> None:
        """A config without the two keys, as written before #889, rebuilds the map."""
        jittered = self.build(position_jitter=0.4, jitter_samples=3, jitter_seed=5, gamma=OMEGA)
        config = json.loads(json.dumps(jittered.get_config()))
        assert "detuning_jitter" not in config and "rabi_spread" not in config
        rebuilt = RydbergFeatureMap(**config)
        assert rebuilt.detuning_jitter == 0.0
        assert rebuilt.rabi_spread == 0.0
        x = inputs(4, 3, seed=51)
        assert torch.equal(rebuilt.transform(x), jittered.transform(x))

    # -- the detuning offsets --------------------------------------------------------------

    def test_detuning_offsets_are_the_mean_of_the_rabi_formula_at_the_drawn_offsets(
        self,
    ) -> None:
        """
        Three atoms without interactions, ``γ = 0``: feature ``i`` is
        ``(1/K) Σ_k f(Δ_i + σ_Δ w_ki)`` with ``f`` the detuned Rabi formula and
        ``w`` drawn by hand as ``randn((K, N))``, entry ``[k, i]`` for
        realisation ``k`` and atom ``i``.  A transposed or reused ``w`` fails.
        """
        samples, sigma = 7, 0.4 * OMEGA
        feature_map = self.build(
            interactions=False,
            correlations=False,
            detuning_jitter=sigma,
            jitter_samples=samples,
            jitter_seed=13,
        )
        x = inputs(4, 3, seed=52)
        _, _, w = drawn_noise(3, 13, samples=samples, detuning_jitter=sigma)
        assert w is not None
        delta = feature_map.encoding.detunings(x)
        expected = torch.tensor(
            [
                [
                    sum(
                        rabi(OMEGA, float(delta[b, i] + sigma * w[k, i]), self.T)
                        for k in range(samples)
                    )
                    / samples
                    for i in range(3)
                ]
                for b in range(4)
            ],
            dtype=F64,
        )
        features = feature_map.transform(x)
        torch.testing.assert_close(features, expected, rtol=0, atol=1e-13)
        plain = self.build(interactions=False, correlations=False).transform(x)
        assert (features - plain).abs().max().item() > 1e-2

    @pytest.mark.slow
    def test_one_atom_matches_the_gaussian_average_by_quadrature(self) -> None:
        """
        The issue's check: one atom, ``γ = 0``, ``σ_Δ = Ω/2``, ``K = 4000``.

        The expected value is ``E[f(Δ + σ_Δ W)]``, ``f`` the detuned Rabi
        formula and ``W`` standard normal, by ``scipy.integrate.quad``.  The
        map's feature is a mean of ``K`` independent draws of ``f``, so its
        Monte Carlo standard error is ``sd[f(Δ + σ_Δ W)] / √K`` (the sd by the
        same quadrature): 0.0028 to 0.0045 here.  The tolerance is 4 of them.
        Without the average, ``f(Δ)`` itself is more than 10 of them away at
        every input (21 to 47), so the check tells the two apart.
        """
        samples, sigma = 4000, 0.5 * OMEGA
        feature_map = self.build(
            1, correlations=False, detuning_jitter=sigma, jitter_samples=samples, jitter_seed=7
        )
        # Away from the inflections of f, where the average moves f(Δ) by little.
        x = torch.tensor([[-2.0], [-1.2], [0.7], [1.5], [2.5]], dtype=F64)
        features = feature_map.transform(x)[:, 0]
        for b, delta in enumerate(feature_map.encoding.detunings(x)[:, 0].tolist()):

            def offset(w: float, delta: float = delta) -> float:
                return rabi(OMEGA, delta + sigma * w, self.T)

            mean, sd = gaussian_mean(offset)
            error = sd / math.sqrt(samples)
            assert abs(features[b].item() - mean) <= 4 * error
            assert abs(rabi(OMEGA, delta, self.T) - mean) > 10 * error

    def test_the_global_drive_adds_the_offset_to_its_pattern(self) -> None:
        """
        ``Δ_local h_i + σ_Δ w_ki``: under a ramped drive with levels and
        position jitter, the mean over the realisations chained by hand; and
        in the square-pulse limit (``levels=None``, ``t_ramp = 0``) the map
        with a :class:`PulseEncoding` bit for bit.
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.3,
            "detuning_jitter": 0.3 * OMEGA,
            "rabi_spread": 0.1,
            "jitter_samples": 3,
            "jitter_seed": 17,
        }
        ramped = self.build(
            encoding=GlobalDrivePulseEncoding(
                3, omega=OMEGA, levels=4, t_ramp=0.2 * self.T, n_ramp_segments=2
            ),
            gamma=0.5 * OMEGA,
            **noise,
        )
        x = inputs(4, 3, seed=53)
        torch.testing.assert_close(
            ramped.transform(x), self.by_hand(ramped, x), rtol=0, atol=1e-13
        )
        square = self.build(
            encoding=GlobalDrivePulseEncoding(3, omega=OMEGA, levels=None, t_ramp=0.0),
            gamma=0.5 * OMEGA,
            **noise,
        )
        pulse = self.build(gamma=0.5 * OMEGA, **noise)
        assert torch.equal(square.transform(x), pulse.transform(x))

    # -- the Rabi-frequency spread ---------------------------------------------------------

    def test_the_rabi_spread_is_one_static_pattern(self) -> None:
        """
        Three atoms without interactions, ``γ = 0``: feature ``i`` is
        ``f`` at ``Ω (1 + s u_i)``, ``u = randn((N,))`` drawn by hand, with no
        average: the same factors in every shot, and no ``jitter_samples``.
        """
        spread = 0.3
        feature_map = self.build(
            interactions=False, correlations=False, rabi_spread=spread, jitter_seed=21
        )
        assert feature_map.jitter_samples is None
        x = inputs(4, 3, seed=54)
        u, _, _ = drawn_noise(3, 21, rabi_spread=spread)
        assert u is not None
        delta = feature_map.encoding.detunings(x)
        expected = torch.tensor(
            [
                [
                    rabi(OMEGA * (1 + spread * float(u[i])), float(delta[b, i]), self.T)
                    for i in range(3)
                ]
                for b in range(4)
            ],
            dtype=F64,
        )
        torch.testing.assert_close(feature_map.transform(x), expected, rtol=0, atol=1e-13)

    def test_over_seeds_one_atom_matches_the_gaussian_average_by_quadrature(self) -> None:
        """
        The issue's check for an Ω offset.  The spread is a static pattern,
        so one map is one device and averages nothing: the average over the
        Gaussian is the average over devices, ``M = 1000`` maps of one atom
        with seeds ``0, …, M − 1``.  ``E[f(Ω (1 + s W), Δ)]`` by quadrature,
        at ``s = 0.2``; the standard error ``sd / √M`` (0.0036 to 0.0047)
        by the same quadrature, the tolerance 4 of them, and ``f(Ω, Δ)``
        more than 10 of them away.
        """
        devices, spread = 1000, 0.2
        x = torch.tensor([[-3.0], [0.0], [1.0]], dtype=F64)
        total = torch.zeros(3, dtype=F64)
        for seed in range(devices):
            total += self.build(
                1, correlations=False, rabi_spread=spread, jitter_seed=seed
            ).transform(x)[:, 0]
        features = total / devices
        delta = PulseEncoding(1, omega=OMEGA).detunings(x)[:, 0].tolist()
        for b, d in enumerate(delta):

            def factor(w: float, d: float = d) -> float:
                return rabi(OMEGA * (1 + spread * w), d, self.T)

            mean, sd = gaussian_mean(factor)
            error = sd / math.sqrt(devices)
            assert abs(features[b].item() - mean) <= 4 * error
            assert abs(rabi(OMEGA, d, self.T) - mean) > 10 * error

    def test_a_factor_that_is_not_positive_is_refused_naming_the_atom(self) -> None:
        """``1 + s u_i <= 0`` would flip or stop the drive of atom ``i``."""
        u, _, _ = drawn_noise(3, 0, rabi_spread=1.0)
        assert u is not None
        atom = int(u.argmin())
        spread = 1.0 / -float(u.min()) * 1.01  # just past the factor 0 of that atom
        assert float(u.min()) < 0
        with pytest.raises(
            ValueError,
            match=rf"rabi_spread={spread!r} with jitter_seed=0 draws a factor 1 \+ s u_i = "
            rf".* <= 0 for atom {atom}",
        ):
            self.build(rabi_spread=spread, jitter_seed=0)

    # -- one set of realisations -----------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_all_options_share_one_set_of_realisations_in_the_documented_order(
        self, gamma: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Positions, offsets and the Ω pattern together: the mean over ``K``
        realisations chained by hand from ``u``, ``z``, ``w`` drawn in that
        order, and ``K`` solver runs per chunk (one segment each), not
        ``K²``.  The states are the mixture the features are read from.
        """
        samples = 4
        feature_map = self.build(
            gamma=gamma,
            position_jitter=0.4,
            detuning_jitter=0.3 * OMEGA,
            rabi_spread=0.1,
            jitter_samples=samples,
            jitter_seed=23,
        )
        x = inputs(5, 3, seed=55)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        assert torch.equal(feature_map.transform(x), readout(feature_map.states(x), pairs=True))
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2] * samples + [2] * samples + [1] * samples

    def test_without_interactions_the_features_do_not_depend_on_the_register(self) -> None:
        """
        Arm B of the benchmark: with offsets and the Ω pattern but no
        interactions, two registers of other shapes and spacings give the same
        features bit for bit (the draws do not depend on the positions, and
        the displacements are drawn but not used, so the offsets are those of
        the map with interactions), and they differ from the map without the
        offsets.
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.2,
            "detuning_jitter": 0.3 * OMEGA,
            "rabi_spread": 0.05,
            "jitter_samples": 3,
            "jitter_seed": 29,
        }
        x = inputs(4, 4, seed=56)
        on_chain = self.build(4, register=chain(4), interactions=False, **noise)
        on_ring = self.build(4, register=AtomRegister.ring(4, 7.0), interactions=False, **noise)
        assert torch.equal(on_chain.transform(x), on_ring.transform(x))
        # The offsets are those drawn after the displacements, as with interactions,
        # although no displaced register is built: arm A's and arm B's agree.
        torch.testing.assert_close(
            on_chain.transform(x), self.by_hand(on_chain, x), rtol=0, atol=1e-13
        )
        plain = self.build(4, interactions=False)
        assert (on_chain.transform(x) - plain.transform(x)).abs().max().item() > 1e-2

    @pytest.mark.parametrize("readout_error", [None, (0.01, 0.08)])
    def test_shots_are_drawn_from_the_mixture_in_the_documented_order(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        feature_map = self.build(
            readout_error=readout_error,
            detuning_jitter=0.3 * OMEGA,
            rabi_spread=0.1,
            jitter_samples=3,
            jitter_seed=2,
        )
        x = inputs(5, 3, seed=57)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(11))
        assert torch.equal(
            estimates, flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        )

    # -- the config ------------------------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_the_config_round_trip_reproduces_the_draws(self, gamma: float) -> None:
        """
        Through JSON and under other global seeds: the same features and
        states bit for bit, the options recorded, and another seed other
        features.  Building leaves torch's global generator as it was.
        """
        feature_map = self.build(
            gamma=gamma,
            position_jitter=0.3,
            detuning_jitter=np.float64(0.25 * OMEGA),
            rabi_spread=0.08,
            jitter_samples=np.int64(3),
            jitter_seed=31,
        )
        config = json.loads(json.dumps(feature_map.get_config()))
        assert config["detuning_jitter"] == 0.25 * OMEGA
        assert config["rabi_spread"] == 0.08
        assert config["jitter_samples"] == 3 and config["jitter_seed"] == 31
        x = inputs(4, 3, seed=58)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            state = torch.random.get_rng_state()
            rebuilt = RydbergFeatureMap(**config)
            assert torch.equal(torch.random.get_rng_state(), state)
        assert rebuilt.get_config() == config
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))
        other = RydbergFeatureMap(**{**config, "jitter_seed": 32})
        assert (other.transform(x) - feature_map.transform(x)).abs().max().item() > 1e-4
        assert type(feature_map.detuning_jitter) is float
        assert feature_map.rabi_spread == 0.08
        assert f"detuning_jitter={0.25 * OMEGA!r}, rabi_spread=0.08" in repr(feature_map)
        # The spread alone: recorded with its seed and no K.
        static = self.build(rabi_spread=0.08, jitter_seed=31).get_config()
        assert static["rabi_spread"] == 0.08 and static["jitter_seed"] == 31
        assert static["jitter_samples"] is None and "detuning_jitter" not in static

    # -- refusals --------------------------------------------------------------------------

    def test_a_detuning_jitter_without_a_seed_is_refused(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(detuning_jitter=1.0, jitter_samples=3)
        assert str(error.value) == (
            "jitter_seed is required when detuning_jitter > 0: the jitter_samples realisations "
            "are drawn once, at construction, from jitter_seed, so that get_config() fixes "
            "them; pass integers, e.g. jitter_samples=16, jitter_seed=0."
        )

    def test_a_rabi_spread_without_a_seed_is_refused(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(rabi_spread=0.02)
        assert str(error.value) == (
            "jitter_seed is required when rabi_spread > 0: the pattern of the atoms' Rabi "
            "frequencies is drawn once, at construction, from jitter_seed, so that "
            "get_config() fixes it; pass an integer, e.g. jitter_seed=0."
        )

    def test_a_detuning_jitter_needs_realisations(self) -> None:
        with pytest.raises(
            ValueError, match="jitter_samples is required when detuning_jitter > 0"
        ):
            self.build(detuning_jitter=1.0, jitter_seed=0)

    def test_a_rabi_spread_alone_takes_no_realisations(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(rabi_spread=0.02, jitter_samples=4, jitter_seed=0)
        assert str(error.value) == (
            "jitter_samples is used only with position_jitter > 0, detuning_jitter > 0, "
            "global_rabi_jitter > 0 or global_detuning_jitter > 0, the options averaged over "
            "realisations; got jitter_samples=4 with position_jitter=0.0, detuning_jitter=0.0, "
            "global_rabi_jitter=0.0 and global_detuning_jitter=0.0.  rabi_spread is one static "
            "pattern, the same in every realisation, and is not averaged."
        )

    def test_a_seed_needs_an_option(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(jitter_seed=3)
        assert str(error.value) == (
            "jitter_seed is used only with position_jitter > 0, detuning_jitter > 0, "
            "rabi_spread > 0, global_rabi_jitter > 0, global_detuning_jitter > 0 or "
            "detuning_spread > 0; got jitter_seed=3 with position_jitter=0.0, "
            "detuning_jitter=0.0, rabi_spread=0.0, global_rabi_jitter=0.0, "
            "global_detuning_jitter=0.0 and detuning_spread=0.0."
        )

    @pytest.mark.parametrize("name", ["detuning_jitter", "rabi_spread"])
    @pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, "0.1", True, None])
    def test_rejects_a_bad_value_naming_the_argument(self, name: str, value: Any) -> None:
        with pytest.raises(ValueError, match=f"{name} must be a finite number >= 0"):
            self.build(**{name: value}, jitter_samples=3, jitter_seed=0)


#: A value of 0.1 for an option given by name, typed for ``**{name: ON}``.
ON: Any = 0.1


def drawn_global_noise(
    n_atoms: int,
    seed: int,
    *,
    samples: int | None = None,
    position_jitter: float = 0.0,
    detuning_jitter: float = 0.0,
    rabi_spread: float = 0.0,
    global_rabi_jitter: float = 0.0,
    global_detuning_jitter: float = 0.0,
    detuning_spread: float = 0.0,
) -> dict[str, torch.Tensor | None]:
    """
    ``u, v, z, w, g, c`` drawn by hand in the order the feature map documents (#889, #896, #907).

    One CPU generator seeded with ``seed``; each block is drawn only when its
    option is on, in this order, all ``float64``: ``u = randn((N,))`` (the
    Rabi-frequency pattern, drawn also with ``detuning_spread`` alone and then
    returned as ``None``), ``v = randn((N,))`` (the static detuning pattern),
    ``z = randn((K, N, 2))`` (the displacements), ``w = randn((K, N))`` (the
    per-atom detuning offsets), ``g = randn((K,))`` (the global Rabi-frequency
    fluctuations), ``c = randn((K,))`` (the global detuning offsets).
    """
    generator = torch.Generator().manual_seed(seed)
    k = samples or 0

    def draw(on: float, size: tuple[int, ...]) -> torch.Tensor | None:
        return torch.randn(size, generator=generator, dtype=F64) if on > 0 else None

    u = draw(rabi_spread + detuning_spread, (n_atoms,))
    v = draw(detuning_spread, (n_atoms,))
    z = draw(position_jitter, (k, n_atoms, 2))
    w = draw(detuning_jitter, (k, n_atoms))
    g = draw(global_rabi_jitter, (k,))
    c = draw(global_detuning_jitter, (k,))
    return {"u": u if rabi_spread > 0 else None, "z": z, "w": w, "g": g, "c": c, "v": v}


class TestGlobalShotToShotFluctuations:
    """
    ``global_rabi_jitter=s_g`` and ``global_detuning_jitter=σ_c`` (#896).

    In realisation ``k`` every atom is driven at ``Ω (1 + s u_i)(1 + s_g g_k)``
    and detuned by ``Δ_i + σ_Δ w_ki + σ_c c_k``, with one ``g_k`` and one
    ``c_k`` for the whole array, averaged over the same ``K`` realisations as
    the position jitter and the per-atom offsets.  The expected values come
    from the detuned Rabi formula at the drawn values, from a quadrature over
    the Gaussian (independent of the map), from the closed form of a resonant
    atom, and from ``rydberg_hamiltonian`` and ``evolve`` chained by hand.
    """

    T = math.pi / OMEGA

    def build(
        self,
        n: int = 3,
        *,
        register: AtomRegister | None = None,
        encoding: PulseEncoding | GlobalDrivePulseEncoding | None = None,
        gamma: float = 0.0,
        interactions: bool = True,
        correlations: bool = True,
        readout_error: Any = None,
        **noise: Any,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n) if register is None else register,
            PulseEncoding(n, omega=OMEGA) if encoding is None else encoding,
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            interactions=interactions,
            correlations=correlations,
            readout_error=readout_error,
            **noise,
        )

    @staticmethod
    def by_hand(feature_map: RydbergFeatureMap, x: torch.Tensor) -> torch.Tensor:
        """
        ``⟨n_i⟩``, ``⟨n_i n_j⟩`` averaged over the realisations, chained by hand.

        The draws of :func:`drawn_global_noise`; realisation ``k`` evolves the
        register displaced by ``σ z_k`` (the nominal one without interactions
        or position jitter) under
        ``H(Ω_seg (1 + s_g g_k)(1 + s u), Δ(x) + σ_Δ w_k + σ_c c_k + σ_s v + δ)``
        for each ``(Ω_seg, τ)`` of the drive in turn, by :func:`evolve` from
        the state the segment before left, with the map's step count per
        segment, ``δ`` the ``global_detuning_offset`` of the config (#906).
        Without a ``K`` (only static options or none) there is one
        realisation.
        """
        from hqnn_forge.rydberg import evolve

        config = feature_map.get_config()
        n = feature_map.n_features_in
        samples = config["jitter_samples"]
        sigma = config["position_jitter"]
        options = {
            name: config.get(name, 0.0)
            for name in (
                "detuning_jitter",
                "rabi_spread",
                "global_rabi_jitter",
                "global_detuning_jitter",
                "detuning_spread",
            )
        }
        # Without a seed (no option, or the offset of #906 alone) nothing is drawn.
        seed = 0 if config["jitter_seed"] is None else config["jitter_seed"]
        drawn = drawn_global_noise(n, seed, samples=samples, position_jitter=sigma, **options)
        u, z, w, g, c, v = (drawn[key] for key in "uzwgcv")
        encoding = feature_map.encoding
        delta = encoding.detunings(x)
        drive = (
            encoding.segments()
            if isinstance(encoding, GlobalDrivePulseEncoding)
            else ((encoding.omega, encoding.t),)
        )
        steps = feature_map.segment_steps or (None,) * len(drive)
        per_realisation = []
        for k in range(samples or 1):
            register = feature_map.register
            if z is not None and feature_map.interactions:
                register = AtomRegister(register.positions + sigma * z[k])
            detunings = delta
            if w is not None:
                detunings = detunings + options["detuning_jitter"] * w[k]
            if c is not None:
                detunings = detunings + options["global_detuning_jitter"] * float(c[k])
            if v is not None:
                detunings = detunings + options["detuning_spread"] * v
            detunings = detunings + config.get("global_detuning_offset", 0.0)
            rho: torch.Tensor | None = None
            for (omega, tau), n_steps in zip(drive, steps, strict=True):
                omegas: Any = omega
                if g is not None:
                    omegas = omegas * (1 + options["global_rabi_jitter"] * float(g[k]))
                if u is not None:
                    omegas = omegas * (1 + options["rabi_spread"] * u)
                h = rydberg_hamiltonian(
                    register,
                    omegas,
                    detunings,
                    c6=DEFAULT_C6,
                    interactions=feature_map.interactions,
                )
                if rho is None:
                    rho = evolve(h, tau, gamma=feature_map.gamma, n_steps=n_steps)
                else:
                    rho = evolve(h, tau, gamma=feature_map.gamma, n_steps=n_steps, rho0=rho)
            assert rho is not None
            per_realisation.append(readout(rho, pairs=True))
        return torch.stack(per_realisation).mean(dim=0)

    # -- the limit: both options off ------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    @pytest.mark.parametrize(
        "base",
        [
            {},
            {"position_jitter": 0.4, "jitter_samples": 3, "jitter_seed": 5},
            {
                "position_jitter": 0.4,
                "detuning_jitter": 0.3 * OMEGA,
                "rabi_spread": 0.1,
                "jitter_samples": 3,
                "jitter_seed": 5,
                "readout_error": (0.01, 0.08),
            },
        ],
    )
    def test_both_options_at_zero_are_the_map_without_them_bit_for_bit(
        self, gamma: float, base: dict[str, Any]
    ) -> None:
        """
        ``s_g = 0`` and ``σ_c = 0``: features, states, shot estimates, the
        shot generator's state after the call, torch's global generator over
        the build, the config and the draws of #889 are those of the map built
        without the options, with and without the options of #731 and #889.
        """
        x = inputs(5, 3, seed=60)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            state = torch.random.get_rng_state()
            off = self.build(
                gamma=gamma, global_rabi_jitter=0.0, global_detuning_jitter=0.0, **base
            )
            assert torch.equal(torch.random.get_rng_state(), state)
        plain = self.build(gamma=gamma, **base)
        assert off.get_config() == plain.get_config()
        assert "global_rabi_jitter" not in plain.get_config()
        assert "global_detuning_jitter" not in plain.get_config()
        assert torch.equal(off.transform(x), plain.transform(x))
        assert torch.equal(off.states(x), plain.states(x))
        generator = torch.Generator().manual_seed(9)
        reference = torch.Generator().manual_seed(9)
        assert torch.equal(
            off.transform(x, shots=40, generator=generator),
            plain.transform(x, shots=40, generator=reference),
        )
        assert torch.equal(generator.get_state(), reference.get_state())
        if base:
            drawn = drawn_global_noise(
                3,
                5,
                samples=3,
                position_jitter=0.4,
                detuning_jitter=base.get("detuning_jitter", 0.0),
                rabi_spread=base.get("rabi_spread", 0.0),
            )
            z = drawn["z"]
            assert z is not None
            assert all(
                torch.equal(r.positions, chain(3).positions + 0.4 * z[k])
                for k, r in enumerate(off._jitter_registers)
            )
            if "detuning_jitter" in base:
                w, u = drawn["w"], drawn["u"]
                assert w is not None and u is not None
                offsets, factors = off._detuning_offsets, off._rabi_factors
                assert offsets is not None and factors is not None
                assert torch.equal(offsets, 0.3 * OMEGA * w)
                assert torch.equal(factors, 1 + 0.1 * u)

    def test_a_config_from_before_the_options_builds_the_same_map(self) -> None:
        """A config of #889's options without the two keys, as before #896, rebuilds the map."""
        jittered = self.build(
            position_jitter=0.4,
            detuning_jitter=0.3 * OMEGA,
            rabi_spread=0.1,
            jitter_samples=3,
            jitter_seed=5,
            gamma=OMEGA,
        )
        config = json.loads(json.dumps(jittered.get_config()))
        assert "global_rabi_jitter" not in config and "global_detuning_jitter" not in config
        rebuilt = RydbergFeatureMap(**config)
        assert rebuilt.global_rabi_jitter == 0.0
        assert rebuilt.global_detuning_jitter == 0.0
        x = inputs(4, 3, seed=61)
        assert torch.equal(rebuilt.transform(x), jittered.transform(x))

    # -- the global Rabi frequency ---------------------------------------------------------

    def test_the_global_rabi_frequency_is_the_mean_of_the_rabi_formula_at_the_drawn_factors(
        self,
    ) -> None:
        """
        Three atoms without interactions, ``γ = 0``, with the static pattern
        too: feature ``i`` is ``(1/K) Σ_k f(Ω (1 + s_g g_k)(1 + s u_i), Δ_i)``
        and pair ``(i, j)`` is ``(1/K) Σ_k f_ik f_jk``, each realisation a
        product state, with ``u`` and ``g`` drawn by hand in that order.  One
        ``g_k`` for every atom: a factor per atom (``g`` of shape ``(K, N)``)
        or a reused ``g_0`` fails, and so do the pairs if the atoms of a
        realisation do not share it.
        """
        samples, spread, fluctuation = 6, 0.1, 0.3
        feature_map = self.build(
            interactions=False,
            rabi_spread=spread,
            global_rabi_jitter=fluctuation,
            jitter_samples=samples,
            jitter_seed=13,
        )
        x = inputs(4, 3, seed=62)
        drawn = drawn_global_noise(
            3, 13, samples=samples, rabi_spread=spread, global_rabi_jitter=fluctuation
        )
        u, g = drawn["u"], drawn["g"]
        assert u is not None and g is not None
        delta = feature_map.encoding.detunings(x)
        pairs = [(0, 1), (0, 2), (1, 2)]
        expected = []
        for b in range(4):
            f = [
                [
                    rabi(
                        OMEGA * (1 + fluctuation * float(g[k])) * (1 + spread * float(u[i])),
                        float(delta[b, i]),
                        self.T,
                    )
                    for i in range(3)
                ]
                for k in range(samples)
            ]
            row = [sum(f[k][i] for k in range(samples)) / samples for i in range(3)]
            row += [sum(f[k][i] * f[k][j] for k in range(samples)) / samples for i, j in pairs]
            expected.append(row)
        features = feature_map.transform(x)
        torch.testing.assert_close(features, torch.tensor(expected, dtype=F64), rtol=0, atol=1e-13)
        static = self.build(interactions=False, rabi_spread=spread, jitter_seed=13)
        assert (features - static.transform(x)).abs().max().item() > 1e-2

    @pytest.mark.slow
    def test_one_atom_matches_the_gaussian_average_by_quadrature(self) -> None:
        """
        The issue's check for the global Ω: one atom, ``γ = 0``, ``s_g = 0.2``,
        ``K = 4000``.  ``E[f(Ω (1 + s_g W), Δ)]`` by quadrature; the map's
        feature is the mean of ``K`` independent draws, with standard error
        ``sd / √K`` (0.0006 to 0.0018 here, by the same quadrature), and the
        tolerance is 4 of them.  ``f(Ω, Δ)`` without the average is more than
        25 of them away at every input.
        """
        samples, fluctuation = 4000, 0.2
        feature_map = self.build(
            1,
            correlations=False,
            global_rabi_jitter=fluctuation,
            jitter_samples=samples,
            jitter_seed=7,
        )
        x = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]], dtype=F64)
        features = feature_map.transform(x)[:, 0]
        for b, delta in enumerate(feature_map.encoding.detunings(x)[:, 0].tolist()):

            def factor(w: float, delta: float = delta) -> float:
                return rabi(OMEGA * (1 + fluctuation * w), delta, self.T)

            mean, sd = gaussian_mean(factor)
            error = sd / math.sqrt(samples)
            assert abs(features[b].item() - mean) <= 4 * error
            assert abs(rabi(OMEGA, delta, self.T) - mean) > 25 * error

    @pytest.mark.slow
    def test_a_resonant_atom_has_the_gaussian_decay_of_its_rabi_oscillation(self) -> None:
        """
        One atom at ``Δ = 0`` (two levels, ``x < 0``), read at several times:
        ``E[sin²(Ω (1 + s_g W) t / 2)] = ½ (1 − cos(Ωt) e^(−(s_g Ω t)²/2))``,
        the closed form of the module docstring, within 4 standard errors of
        the ``K = 2000`` realisations (the standard error ``sd / √K`` by
        quadrature).  At ``Ωt = 7π`` the undamped value, 1, is more than 10
        standard errors away.
        """
        samples, fluctuation = 2000, 0.05
        times = tuple(m * math.pi / OMEGA for m in (1, 3, 5, 7))
        feature_map = self.build(
            1,
            encoding=GlobalDrivePulseEncoding(1, omega=OMEGA, t=times[-1], levels=2, t_ramp=0.0),
            correlations=False,
            global_rabi_jitter=fluctuation,
            jitter_samples=samples,
            jitter_seed=3,
            readout_times=times,
        )
        features = feature_map.transform(torch.tensor([[-1.0]], dtype=F64))[0]
        for m, t in enumerate(times):
            closed = 0.5 * (
                1 - math.cos(OMEGA * t) * math.exp(-((fluctuation * OMEGA * t) ** 2) / 2)
            )

            def resonant(w: float, t: float = t) -> float:
                return math.sin(OMEGA * (1 + fluctuation * w) * t / 2) ** 2

            mean, sd = gaussian_mean(resonant)
            error = sd / math.sqrt(samples)
            assert mean == pytest.approx(closed, abs=1e-12)
            assert abs(features[m].item() - closed) <= 4 * error
        # Undamped, every odd multiple of π is a full transfer, ⟨n⟩ = 1.
        assert abs(features[-1].item() - 1.0) > 10 * error

    def test_a_factor_that_is_not_positive_is_refused_naming_the_realisation(self) -> None:
        """``1 + s_g g_k <= 0`` would flip or stop the drive of realisation ``k``."""
        g = drawn_global_noise(1, 0, samples=5, global_rabi_jitter=1.0)["g"]
        assert g is not None and float(g.min()) < 0
        realisation = int(g.argmin())
        fluctuation = 1.0 / -float(g.min()) * 1.01  # just past the factor 0 of that one
        with pytest.raises(
            ValueError,
            match=rf"global_rabi_jitter={fluctuation!r} with jitter_seed=0 draws a factor "
            rf"1 \+ s_g g_k = .* <= 0 for realisation {realisation} of 5",
        ):
            self.build(1, global_rabi_jitter=fluctuation, jitter_samples=5, jitter_seed=0)

    # -- the global detuning offset --------------------------------------------------------

    def test_the_global_offset_is_the_same_for_every_atom_of_a_realisation(self) -> None:
        """
        Three atoms without interactions, ``γ = 0``, with per-atom offsets too:
        feature ``i`` is ``(1/K) Σ_k f(Ω, Δ_i + σ_Δ w_ki + σ_c c_k)`` and pair
        ``(i, j)`` the mean of the products, ``w`` and ``c`` drawn by hand in
        that order.  An offset per atom in place of ``c_k`` fails.
        """
        samples, sigma, common = 6, 0.2 * OMEGA, 0.4 * OMEGA
        feature_map = self.build(
            interactions=False,
            detuning_jitter=sigma,
            global_detuning_jitter=common,
            jitter_samples=samples,
            jitter_seed=19,
        )
        x = inputs(4, 3, seed=63)
        drawn = drawn_global_noise(
            3, 19, samples=samples, detuning_jitter=sigma, global_detuning_jitter=common
        )
        w, c = drawn["w"], drawn["c"]
        assert w is not None and c is not None
        delta = feature_map.encoding.detunings(x)
        pairs = [(0, 1), (0, 2), (1, 2)]
        expected = []
        for b in range(4):
            f = [
                [
                    rabi(
                        OMEGA,
                        float(delta[b, i] + sigma * w[k, i]) + common * float(c[k]),
                        self.T,
                    )
                    for i in range(3)
                ]
                for k in range(samples)
            ]
            row = [sum(f[k][i] for k in range(samples)) / samples for i in range(3)]
            row += [sum(f[k][i] * f[k][j] for k in range(samples)) / samples for i, j in pairs]
            expected.append(row)
        features = feature_map.transform(x)
        torch.testing.assert_close(features, torch.tensor(expected, dtype=F64), rtol=0, atol=1e-13)

    @pytest.mark.slow
    def test_two_atoms_match_the_gaussian_average_of_a_shared_offset_by_quadrature(
        self,
    ) -> None:
        """
        The issue's check for a common offset, where it differs from the
        per-atom one: two atoms without interactions, ``γ = 0``,
        ``σ_c = Ω/2``, ``K = 4000``.  Each ``⟨n_i⟩`` matches
        ``E[f(Ω, Δ_i + σ_c W)]`` (the one-atom check, which a per-atom offset
        passes as well), and ``⟨n_0 n_1⟩`` matches
        ``E[f(Ω, Δ_0 + σ_c W) f(Ω, Δ_1 + σ_c W)]``, one ``W`` for both, by
        quadrature, each within 4 Monte Carlo standard errors.  The product of
        the means, which independent offsets of the same size give, is more
        than 10 of them away from the pair at every input.
        """
        samples, common = 4000, 0.5 * OMEGA
        feature_map = self.build(
            2,
            interactions=False,
            global_detuning_jitter=common,
            jitter_samples=samples,
            jitter_seed=11,
        )
        x = torch.tensor([[-2.0, -1.2], [-1.2, 0.7], [0.7, 1.5], [1.5, 2.5]], dtype=F64)
        features = feature_map.transform(x)
        delta = feature_map.encoding.detunings(x).tolist()
        for b, (d0, d1) in enumerate(delta):

            def atom(w: float, d: float) -> float:
                return rabi(OMEGA, d + common * w, self.T)

            def both(w: float, d0: float = d0, d1: float = d1) -> float:
                return atom(w, d0) * atom(w, d1)

            means = []
            for i, d in enumerate((d0, d1)):
                mean, sd = gaussian_mean(functools.partial(atom, d=d))
                assert abs(features[b, i].item() - mean) <= 4 * sd / math.sqrt(samples)
                means.append(mean)
            pair, sd = gaussian_mean(both)
            error = sd / math.sqrt(samples)
            assert abs(features[b, 2].item() - pair) <= 4 * error
            assert abs(means[0] * means[1] - pair) > 10 * error

    # -- one set of realisations -----------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_all_options_share_one_set_of_realisations_in_the_documented_order(
        self, gamma: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        All five options together: the mean over ``K`` realisations chained by
        hand from ``u``, ``z``, ``w``, ``g``, ``c`` drawn in that order, and
        ``K`` solver runs per chunk, not ``K²`` or more.  The states are the
        mixture the features are read from.
        """
        samples = 4
        feature_map = self.build(
            gamma=gamma,
            position_jitter=0.4,
            detuning_jitter=0.3 * OMEGA,
            rabi_spread=0.1,
            global_rabi_jitter=0.2,
            global_detuning_jitter=0.25 * OMEGA,
            jitter_samples=samples,
            jitter_seed=23,
        )
        x = inputs(5, 3, seed=64)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        assert torch.equal(feature_map.transform(x), readout(feature_map.states(x), pairs=True))
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2] * samples + [2] * samples + [1] * samples

    @pytest.mark.parametrize(
        "option", [{"global_rabi_jitter": 0.2}, {"global_detuning_jitter": 0.3 * OMEGA}]
    )
    def test_either_option_alone_averages_over_k_realisations(
        self, option: dict[str, Any]
    ) -> None:
        """Without any other option, ``K`` realisations of the one draw, chained by hand."""
        feature_map = self.build(gamma=0.5 * OMEGA, **option, jitter_samples=3, jitter_seed=37)
        x = inputs(3, 3, seed=65)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )

    def test_the_global_drive_scales_every_segment_and_offsets_its_pattern(self) -> None:
        """
        ``Ω_seg (1 + s_g g_k)`` for every segment of a ramp and
        ``Δ_local h_i + σ_c c_k``: the mean chained by hand, with levels and
        position jitter; and the square-pulse limit (``levels=None``,
        ``t_ramp = 0``) is the map with a :class:`PulseEncoding` bit for bit.
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.3,
            "global_rabi_jitter": 0.15,
            "global_detuning_jitter": 0.3 * OMEGA,
            "jitter_samples": 3,
            "jitter_seed": 17,
        }
        ramped = self.build(
            encoding=GlobalDrivePulseEncoding(
                3, omega=OMEGA, levels=4, t_ramp=0.2 * self.T, n_ramp_segments=2
            ),
            gamma=0.5 * OMEGA,
            **noise,
        )
        x = inputs(4, 3, seed=66)
        torch.testing.assert_close(
            ramped.transform(x), self.by_hand(ramped, x), rtol=0, atol=1e-13
        )
        square = self.build(
            encoding=GlobalDrivePulseEncoding(3, omega=OMEGA, levels=None, t_ramp=0.0),
            gamma=0.5 * OMEGA,
            **noise,
        )
        pulse = self.build(gamma=0.5 * OMEGA, **noise)
        assert torch.equal(square.transform(x), pulse.transform(x))

    def test_without_interactions_the_features_do_not_depend_on_the_register(self) -> None:
        """
        Arm B of the benchmark: with every option but no interactions, two
        registers of other shapes and spacings give the same features bit for
        bit, equal to the realisations chained by hand (``g`` and ``c`` drawn
        after the displacements, which are drawn but not used, so they are
        those of the map with interactions).
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.2,
            "detuning_jitter": 0.3 * OMEGA,
            "rabi_spread": 0.05,
            "global_rabi_jitter": 0.1,
            "global_detuning_jitter": 0.2 * OMEGA,
            "jitter_samples": 3,
            "jitter_seed": 29,
        }
        x = inputs(4, 4, seed=67)
        on_chain = self.build(4, register=chain(4), interactions=False, **noise)
        on_ring = self.build(4, register=AtomRegister.ring(4, 7.0), interactions=False, **noise)
        assert torch.equal(on_chain.transform(x), on_ring.transform(x))
        torch.testing.assert_close(
            on_chain.transform(x), self.by_hand(on_chain, x), rtol=0, atol=1e-13
        )

    @pytest.mark.parametrize("readout_error", [None, (0.01, 0.08)])
    def test_shots_are_drawn_from_the_mixture_in_the_documented_order(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        feature_map = self.build(
            readout_error=readout_error,
            global_rabi_jitter=0.2,
            global_detuning_jitter=0.3 * OMEGA,
            jitter_samples=3,
            jitter_seed=2,
        )
        x = inputs(5, 3, seed=68)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(11))
        assert torch.equal(
            estimates, flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        )

    # -- the config ------------------------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_the_config_round_trip_reproduces_the_draws(self, gamma: float) -> None:
        """
        Through JSON and under other global seeds: the same features and
        states bit for bit, the options recorded, and another seed other
        features.  Building leaves torch's global generator as it was.
        """
        feature_map = self.build(
            gamma=gamma,
            position_jitter=0.3,
            detuning_jitter=0.25 * OMEGA,
            global_rabi_jitter=np.float64(0.05),
            global_detuning_jitter=0.2 * OMEGA,
            jitter_samples=np.int64(3),
            jitter_seed=31,
        )
        config = json.loads(json.dumps(feature_map.get_config()))
        assert config["global_rabi_jitter"] == 0.05
        assert config["global_detuning_jitter"] == 0.2 * OMEGA
        assert config["jitter_samples"] == 3 and config["jitter_seed"] == 31
        x = inputs(4, 3, seed=69)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            state = torch.random.get_rng_state()
            rebuilt = RydbergFeatureMap(**config)
            assert torch.equal(torch.random.get_rng_state(), state)
        assert rebuilt.get_config() == config
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))
        other = RydbergFeatureMap(**{**config, "jitter_seed": 32})
        assert (other.transform(x) - feature_map.transform(x)).abs().max().item() > 1e-4
        assert type(feature_map.global_rabi_jitter) is float
        assert feature_map.global_detuning_jitter == 0.2 * OMEGA
        assert (
            f"global_rabi_jitter=0.05, global_detuning_jitter={0.2 * OMEGA!r}, "
            "detuning_spread=0.0, global_detuning_offset=0.0, readout_times" in repr(feature_map)
        )
        alone = self.build(global_rabi_jitter=0.05, jitter_samples=2, jitter_seed=31)
        assert "global_detuning_jitter" not in alone.get_config()
        assert "detuning_jitter" not in alone.get_config()

    # -- refusals --------------------------------------------------------------------------

    @pytest.mark.parametrize("name", ["global_rabi_jitter", "global_detuning_jitter"])
    def test_an_option_without_a_seed_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError) as error:
            self.build(**{name: ON}, jitter_samples=3)
        assert str(error.value) == (
            f"jitter_seed is required when {name} > 0: the jitter_samples realisations "
            "are drawn once, at construction, from jitter_seed, so that get_config() fixes "
            "them; pass integers, e.g. jitter_samples=16, jitter_seed=0."
        )

    @pytest.mark.parametrize("name", ["global_rabi_jitter", "global_detuning_jitter"])
    def test_an_option_needs_realisations(self, name: str) -> None:
        with pytest.raises(ValueError, match=f"jitter_samples is required when {name} > 0"):
            self.build(**{name: ON}, jitter_seed=0)

    @pytest.mark.parametrize("name", ["global_rabi_jitter", "global_detuning_jitter"])
    @pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, "0.1", True, None])
    def test_rejects_a_bad_value_naming_the_argument(self, name: str, value: Any) -> None:
        with pytest.raises(ValueError, match=f"{name} must be a finite number >= 0"):
            self.build(**{name: value}, jitter_samples=3, jitter_seed=0)


class TestDetuningSpread:
    """
    ``detuning_spread=σ_s`` (#897): a static pattern of detuning offsets.

    Atom ``i`` is detuned by ``Δ_i + σ_s v_i`` in every shot and realisation,
    ``v = randn((N,))`` drawn once from ``jitter_seed`` right after ``u``
    (#907), and not averaged.  The expected values come from the
    detuned Rabi formula at the offsets drawn by hand
    (:func:`drawn_global_noise`), from a quadrature over the Gaussian across
    seeds (independent of the map), and from ``rydberg_hamiltonian`` and
    ``evolve`` chained by hand (:meth:`TestGlobalShotToShotFluctuations.by_hand`).
    """

    T = math.pi / OMEGA

    def build(
        self,
        n: int = 3,
        *,
        register: AtomRegister | None = None,
        encoding: PulseEncoding | GlobalDrivePulseEncoding | None = None,
        gamma: float = 0.0,
        interactions: bool = True,
        correlations: bool = True,
        readout_error: Any = None,
        **noise: Any,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n) if register is None else register,
            PulseEncoding(n, omega=OMEGA) if encoding is None else encoding,
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            interactions=interactions,
            correlations=correlations,
            readout_error=readout_error,
            **noise,
        )

    by_hand = staticmethod(TestGlobalShotToShotFluctuations.by_hand)

    #: Every option of #731, #889 and #896, with ``K = 3`` and a seed.
    EVERY: dict[str, Any] = {
        "position_jitter": 0.4,
        "detuning_jitter": 0.3 * OMEGA,
        "rabi_spread": 0.1,
        "global_rabi_jitter": 0.2,
        "global_detuning_jitter": 0.25 * OMEGA,
        "jitter_samples": 3,
        "jitter_seed": 5,
    }

    # -- the limit: the option off ---------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    @pytest.mark.parametrize(
        "base",
        [
            {},
            {"rabi_spread": 0.1, "jitter_seed": 5},
            {**EVERY, "readout_error": (0.01, 0.08)},
        ],
        ids=["plain", "rabi_spread", "every"],
    )
    def test_the_option_at_zero_is_the_map_without_it_bit_for_bit(
        self, gamma: float, base: dict[str, Any]
    ) -> None:
        """
        ``σ_s = 0``: features, states, shot estimates, the shot generator's
        state after the call, torch's global generator over the build and the
        config are those of the map built without the option, with and without
        the options of #731, #889 and #896.
        """
        x = inputs(5, 3, seed=70)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            state = torch.random.get_rng_state()
            off = self.build(gamma=gamma, detuning_spread=0.0, **base)
            assert torch.equal(torch.random.get_rng_state(), state)
        plain = self.build(gamma=gamma, **base)
        assert off.get_config() == plain.get_config()
        assert "detuning_spread" not in plain.get_config()
        assert torch.equal(off.transform(x), plain.transform(x))
        assert torch.equal(off.states(x), plain.states(x))
        generator = torch.Generator().manual_seed(9)
        reference = torch.Generator().manual_seed(9)
        assert torch.equal(
            off.transform(x, shots=40, generator=generator),
            plain.transform(x, shots=40, generator=reference),
        )
        assert torch.equal(generator.get_state(), reference.get_state())

    def test_a_config_from_before_the_option_builds_the_same_map(self) -> None:
        """A config of every earlier option without the key, as before #897, rebuilds the map."""
        jittered = self.build(gamma=OMEGA, **self.EVERY)
        config = json.loads(json.dumps(jittered.get_config()))
        assert "detuning_spread" not in config
        rebuilt = RydbergFeatureMap(**config)
        assert rebuilt.detuning_spread == 0.0
        x = inputs(4, 3, seed=71)
        assert torch.equal(rebuilt.transform(x), jittered.transform(x))

    def test_turning_it_on_keeps_the_rabi_pattern_and_draws_the_rest_after_v(self) -> None:
        """
        ``v`` is block 2 (#907): with every earlier option on, the pattern
        ``1 + s u`` is that of the map without the option, bit for bit, the
        static offsets are ``σ_s v`` with ``v`` the second ``N`` normals of
        the seed, and the displaced registers, ``σ_Δ w``, ``1 + s_g g`` and
        ``σ_c c`` are drawn after it by hand, so they differ from the map's
        without the option.
        """
        spread = 0.3 * OMEGA
        on = self.build(**self.EVERY, detuning_spread=spread)
        off = self.build(**self.EVERY)
        assert on._rabi_factors is not None and off._rabi_factors is not None
        assert torch.equal(on._rabi_factors, off._rabi_factors)
        options = {
            k: v for k, v in self.EVERY.items() if k not in ("jitter_samples", "jitter_seed")
        }
        drawn = drawn_global_noise(3, 5, samples=3, detuning_spread=spread, **options)
        v, z, w, g, c = (drawn[key] for key in "vzwgc")
        assert v is not None and z is not None and w is not None and g is not None
        assert c is not None
        assert torch.equal(v, self.second_block(5, 3))
        assert on._detuning_pattern is not None and off._detuning_pattern is None
        assert torch.equal(on._detuning_pattern, spread * v)
        positions = on.register.positions
        assert all(
            torch.equal(r.positions, AtomRegister(positions + 0.4 * z[k]).positions)
            for k, r in enumerate(on._jitter_registers)
        )
        for name, expected in (
            ("_detuning_offsets", 0.3 * OMEGA * w),
            ("_global_rabi_factors", 1 + 0.2 * g),
            ("_global_offsets", 0.25 * OMEGA * c),
        ):
            drawn_on, drawn_off = getattr(on, name), getattr(off, name)
            assert torch.equal(drawn_on, expected)
            assert not torch.equal(drawn_on, drawn_off)

    @staticmethod
    def second_block(seed: int, n: int) -> torch.Tensor:
        """The second of two ``randn((n,))`` calls on one generator seeded with ``seed``."""
        generator = torch.Generator().manual_seed(seed)
        torch.randn((n,), generator=generator, dtype=F64)
        return torch.randn((n,), generator=generator, dtype=F64)

    @pytest.mark.parametrize("samples", [1, 2, 4, 5, 64])
    @pytest.mark.parametrize(
        "drop",
        [
            None,
            "position_jitter",
            "detuning_jitter",
            "rabi_spread",
            "global_rabi_jitter",
            "global_detuning_jitter",
            "all",
        ],
    )
    def test_the_pattern_depends_on_the_seed_and_n_alone(
        self, samples: int, drop: str | None
    ) -> None:
        """
        One map is one device (#907): ``σ_s v`` is the same for every ``K``
        and every set of the other options, bit for bit, and equals
        ``σ_s`` times the second ``randn((N,))`` of the seed, also without
        ``rabi_spread`` (whose ``u`` is then drawn and not used).  The seed
        and the numbers: seed 5, ``N = 3``.
        """
        spread = 0.3 * OMEGA
        options = {
            k: v for k, v in self.EVERY.items() if k not in ("jitter_samples", "jitter_seed")
        }
        if drop == "all":
            options = {}
        elif drop is not None:
            del options[drop]
        averaged = any(
            options.get(name, 0) > 0
            for name in (
                "position_jitter",
                "detuning_jitter",
                "global_rabi_jitter",
                "global_detuning_jitter",
            )
        )
        if averaged:
            options["jitter_samples"] = samples
        feature_map = self.build(**options, detuning_spread=spread, jitter_seed=5)
        assert feature_map._detuning_pattern is not None
        v = self.second_block(5, 3)
        assert torch.equal(feature_map._detuning_pattern, spread * v)
        torch.testing.assert_close(
            v,
            torch.tensor(
                [0.6675243015344896, -0.19741509323400558, 1.9427835329161933], dtype=F64
            ),
            rtol=0,
            atol=1e-15,
        )
        if "rabi_spread" in options:
            assert feature_map._rabi_factors is not None
            u = torch.randn((3,), generator=torch.Generator().manual_seed(5), dtype=F64)
            assert torch.equal(feature_map._rabi_factors, 1 + 0.1 * u)

    # -- the static offsets ----------------------------------------------------------------

    def test_one_atom_is_the_detuned_rabi_formula_at_the_drawn_offset(self) -> None:
        """
        The issue's check: one atom, ``γ = 0``, the option alone.  The feature
        is ``f(Ω, Δ + σ_s v_0)`` exactly, ``f`` the detuned Rabi formula and
        ``v_0`` the second draw from the seed (the first is ``u``'s, #907), at
        every input: one offset for every sample, with no average.  The
        nominal ``f(Ω, Δ)`` is more than 0.01 away at some input.
        """
        spread = 0.4 * OMEGA
        feature_map = self.build(1, correlations=False, detuning_spread=spread, jitter_seed=41)
        assert feature_map.jitter_samples is None
        x = torch.tensor([[-3.0], [-1.0], [0.0], [0.5], [1.0], [3.0]], dtype=F64)
        v = self.second_block(41, 1)
        delta = feature_map.encoding.detunings(x)[:, 0].tolist()
        expected = [rabi(OMEGA, d + spread * float(v[0]), self.T) for d in delta]
        features = feature_map.transform(x)[:, 0]
        torch.testing.assert_close(features, torch.tensor(expected, dtype=F64), rtol=0, atol=1e-13)
        nominal = torch.tensor([rabi(OMEGA, d, self.T) for d in delta], dtype=F64)
        assert (features - nominal).abs().max().item() > 1e-2

    def test_one_atom_draws_its_offset_right_after_the_rabi_pattern(self) -> None:
        """
        One atom with every option of #731, #889 and #896 on, ``K = 6``,
        ``γ = 0``: the feature is
        ``(1/K) Σ_k f(Ω (1 + s u)(1 + s_g g_k), Δ + σ_Δ w_k + σ_c c_k + σ_s v)``
        with ``u, v, z, w, g, c`` drawn by hand in that order from one
        generator (#907).  An offset drawn last, after ``c``, in place of
        ``v``, gives features more than 0.01 away.
        """
        samples, spread = 6, 0.4 * OMEGA
        sigma, s, s_g, common = 0.2 * OMEGA, 0.1, 0.2, 0.25 * OMEGA
        options: dict[str, Any] = {
            "position_jitter": 0.3,
            "detuning_jitter": sigma,
            "rabi_spread": s,
            "global_rabi_jitter": s_g,
            "global_detuning_jitter": common,
        }
        feature_map = self.build(
            1,
            correlations=False,
            **options,
            detuning_spread=spread,
            jitter_samples=samples,
            jitter_seed=43,
        )
        drawn = drawn_global_noise(1, 43, samples=samples, detuning_spread=spread, **options)
        u, w, g, c, v = (drawn[key] for key in "uwgcv")
        assert u is not None and w is not None and g is not None and c is not None
        assert v is not None
        generator = torch.Generator().manual_seed(43)
        for size in ((1,), (samples, 1, 2), (samples, 1), (samples,), (samples,)):
            torch.randn(size, generator=generator, dtype=F64)
        last = torch.randn((1,), generator=generator, dtype=F64)
        x = torch.tensor([[-2.0], [0.0], [0.7], [2.0]], dtype=F64)
        delta = feature_map.encoding.detunings(x)[:, 0].tolist()

        def mean(offset: float, d: float) -> float:
            return (
                sum(
                    rabi(
                        OMEGA * (1 + s * float(u[0])) * (1 + s_g * float(g[k])),
                        d + sigma * float(w[k, 0]) + common * float(c[k]) + spread * offset,
                        self.T,
                    )
                    for k in range(samples)
                )
                / samples
            )

        features = feature_map.transform(x)[:, 0]
        expected = torch.tensor([mean(float(v[0]), d) for d in delta], dtype=F64)
        torch.testing.assert_close(features, expected, rtol=0, atol=1e-13)
        drawn_last = torch.tensor([mean(float(last[0]), d) for d in delta], dtype=F64)
        assert (features - drawn_last).abs().max().item() > 1e-2

    def test_three_atoms_have_one_static_pattern(self) -> None:
        """
        Three atoms without interactions, ``γ = 0``: feature ``i`` is
        ``f(Ω, Δ_i + σ_s v_i)`` and pair ``(i, j)`` the product ``f_i f_j``,
        one product state for every shot, ``v = randn((N,))`` drawn by hand,
        entry ``i`` for atom ``i``.  A reversed ``v`` fails.
        """
        spread = 0.3 * OMEGA
        feature_map = self.build(interactions=False, detuning_spread=spread, jitter_seed=47)
        x = inputs(4, 3, seed=72)
        v = drawn_global_noise(3, 47, detuning_spread=spread)["v"]
        assert v is not None
        delta = feature_map.encoding.detunings(x)

        def expected(pattern: torch.Tensor) -> torch.Tensor:
            rows = []
            for b in range(4):
                f = [
                    rabi(OMEGA, float(delta[b, i]) + spread * float(pattern[i]), self.T)
                    for i in range(3)
                ]
                rows.append(f + [f[0] * f[1], f[0] * f[2], f[1] * f[2]])
            return torch.tensor(rows, dtype=F64)

        features = feature_map.transform(x)
        torch.testing.assert_close(features, expected(v), rtol=0, atol=1e-13)
        assert (features - expected(v.flip(0))).abs().max().item() > 1e-2

    def test_over_seeds_one_atom_matches_the_gaussian_average_by_quadrature(self) -> None:
        """
        The pattern is static, so one map is one device and averages nothing:
        the average over the Gaussian is the average over devices, ``M = 1000``
        maps of one atom with seeds ``0, …, M − 1``.  ``E[f(Ω, Δ + σ_s W)]``
        by quadrature at ``σ_s = Ω/2``; the standard error ``sd / √M`` (0.007
        to 0.010 here) by the same quadrature, the tolerance 4 of them, and
        ``f(Ω, Δ)`` more than 10 of them away (12 to 27 at these inputs).
        """
        devices, spread = 1000, 0.5 * OMEGA
        x = torch.tensor([[-3.0], [-1.0], [1.0], [2.0]], dtype=F64)
        total = torch.zeros(4, dtype=F64)
        for seed in range(devices):
            total += self.build(
                1, correlations=False, detuning_spread=spread, jitter_seed=seed
            ).transform(x)[:, 0]
        features = total / devices
        delta = PulseEncoding(1, omega=OMEGA).detunings(x)[:, 0].tolist()
        for b, d in enumerate(delta):

            def offset(w: float, d: float = d) -> float:
                return rabi(OMEGA, d + spread * w, self.T)

            mean, sd = gaussian_mean(offset)
            error = sd / math.sqrt(devices)
            assert abs(features[b].item() - mean) <= 4 * error
            assert abs(rabi(OMEGA, d, self.T) - mean) > 10 * error

    # -- with the other options ------------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_every_option_in_the_documented_order_with_k_solver_runs(
        self, gamma: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        All six options with interactions: the mean over ``K`` realisations
        chained by hand from ``u, v, z, w, g, c`` drawn in that order, the
        static offsets the same in each, and still ``K`` solver runs per
        chunk.  The states are the mixture the features are read from.
        """
        samples = 4
        feature_map = self.build(
            gamma=gamma,
            **{**self.EVERY, "jitter_samples": samples, "jitter_seed": 23},
            detuning_spread=0.3 * OMEGA,
        )
        x = inputs(5, 3, seed=73)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        assert torch.equal(feature_map.transform(x), readout(feature_map.states(x), pairs=True))
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2] * samples + [2] * samples + [1] * samples

    def test_alone_it_evolves_one_register_per_chunk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        With interactions and dephasing, the option alone: one Hamiltonian
        with the offset detunings, chained by hand, and one solver run per
        chunk, as without any option.
        """
        feature_map = self.build(gamma=0.5 * OMEGA, detuning_spread=0.3 * OMEGA, jitter_seed=37)
        x = inputs(5, 3, seed=74)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2, 2, 1]

    def test_the_global_drive_offsets_its_pattern_in_every_segment(self) -> None:
        """
        ``Δ_local h_i + σ_s v_i`` over every segment of a ramp, with levels:
        the mean chained by hand, with position jitter and per-atom offsets;
        and the square-pulse limit (``levels=None``, ``t_ramp = 0``) is the map
        with a :class:`PulseEncoding` bit for bit.
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.3,
            "detuning_jitter": 0.2 * OMEGA,
            "detuning_spread": 0.3 * OMEGA,
            "jitter_samples": 3,
            "jitter_seed": 17,
        }
        ramped = self.build(
            encoding=GlobalDrivePulseEncoding(
                3, omega=OMEGA, levels=4, t_ramp=0.2 * self.T, n_ramp_segments=2
            ),
            gamma=0.5 * OMEGA,
            **noise,
        )
        x = inputs(4, 3, seed=75)
        torch.testing.assert_close(
            ramped.transform(x), self.by_hand(ramped, x), rtol=0, atol=1e-13
        )
        square = self.build(
            encoding=GlobalDrivePulseEncoding(3, omega=OMEGA, levels=None, t_ramp=0.0),
            gamma=0.5 * OMEGA,
            **noise,
        )
        pulse = self.build(gamma=0.5 * OMEGA, **noise)
        assert torch.equal(square.transform(x), pulse.transform(x))

    def test_without_interactions_the_features_do_not_depend_on_the_register(self) -> None:
        """
        Arm B of the benchmark: with every option but no interactions, two
        registers of other shapes and spacings give the same features bit for
        bit, equal to the realisations chained by hand (``v`` drawn before the
        displacements, which are drawn but not used, so the pattern is that of
        the map with interactions).
        """
        noise = {**self.EVERY, "position_jitter": 0.2, "detuning_spread": 0.3 * OMEGA}
        x = inputs(4, 4, seed=76)
        on_chain = self.build(4, register=chain(4), interactions=False, **noise)
        on_ring = self.build(4, register=AtomRegister.ring(4, 7.0), interactions=False, **noise)
        assert torch.equal(on_chain.transform(x), on_ring.transform(x))
        torch.testing.assert_close(
            on_chain.transform(x), self.by_hand(on_chain, x), rtol=0, atol=1e-13
        )
        pattern = self.build(4, register=chain(4), **noise)._detuning_pattern
        assert pattern is not None and on_chain._detuning_pattern is not None
        assert torch.equal(pattern, on_chain._detuning_pattern)

    @pytest.mark.parametrize("readout_error", [None, (0.01, 0.08)])
    def test_shots_are_drawn_from_the_state(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        feature_map = self.build(
            readout_error=readout_error, detuning_spread=0.3 * OMEGA, jitter_seed=2
        )
        x = inputs(5, 3, seed=77)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(11))
        assert torch.equal(
            estimates, flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        )

    # -- the config ------------------------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_the_config_round_trip_reproduces_the_draws(self, gamma: float) -> None:
        """
        Through JSON and under other global seeds: the same features and
        states bit for bit, the option recorded, and another seed other
        features.  Building leaves torch's global generator as it was.
        """
        feature_map = self.build(
            gamma=gamma,
            position_jitter=0.3,
            detuning_jitter=0.25 * OMEGA,
            detuning_spread=np.float64(0.37),
            jitter_samples=3,
            jitter_seed=31,
        )
        config = json.loads(json.dumps(feature_map.get_config()))
        assert config["detuning_spread"] == 0.37
        assert config["jitter_samples"] == 3 and config["jitter_seed"] == 31
        x = inputs(4, 3, seed=78)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            state = torch.random.get_rng_state()
            rebuilt = RydbergFeatureMap(**config)
            assert torch.equal(torch.random.get_rng_state(), state)
        assert rebuilt.get_config() == config
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))
        other = RydbergFeatureMap(**{**config, "jitter_seed": 32})
        assert (other.transform(x) - feature_map.transform(x)).abs().max().item() > 1e-4
        assert type(feature_map.detuning_spread) is float
        assert feature_map.detuning_spread == 0.37
        assert "detuning_spread=0.37, global_detuning_offset=0.0, readout_times" in repr(
            feature_map
        )
        # The option alone: recorded with its seed and no K.
        static = self.build(detuning_spread=0.37, jitter_seed=31)
        config = json.loads(json.dumps(static.get_config()))
        assert config["detuning_spread"] == 0.37 and config["jitter_seed"] == 31
        assert config["jitter_samples"] is None and "rabi_spread" not in config
        assert torch.equal(RydbergFeatureMap(**config).transform(x), static.transform(x))

    # -- refusals --------------------------------------------------------------------------

    def test_the_option_without_a_seed_is_refused(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(detuning_spread=0.37)
        assert str(error.value) == (
            "jitter_seed is required when detuning_spread > 0: the pattern of the atoms' "
            "detuning offsets is drawn once, at construction, from jitter_seed, so that "
            "get_config() fixes it; pass an integer, e.g. jitter_seed=0."
        )

    def test_the_option_alone_takes_no_realisations(self) -> None:
        with pytest.raises(ValueError) as error:
            self.build(detuning_spread=0.37, jitter_samples=4, jitter_seed=0)
        assert str(error.value) == (
            "jitter_samples is used only with position_jitter > 0, detuning_jitter > 0, "
            "global_rabi_jitter > 0 or global_detuning_jitter > 0, the options averaged over "
            "realisations; got jitter_samples=4 with position_jitter=0.0, detuning_jitter=0.0, "
            "global_rabi_jitter=0.0 and global_detuning_jitter=0.0.  detuning_spread is one "
            "static pattern, the same in every realisation, and is not averaged."
        )

    def test_both_static_patterns_take_no_realisations(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"global_detuning_jitter=0\.0\.  rabi_spread and "
            r"detuning_spread are static patterns, the same in every "
            r"realisation, and are not averaged\.$",
        ):
            self.build(rabi_spread=0.02, detuning_spread=0.37, jitter_samples=4, jitter_seed=0)

    @pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, "0.1", True, None])
    def test_rejects_a_bad_value_naming_the_argument(self, value: Any) -> None:
        with pytest.raises(ValueError, match="detuning_spread must be a finite number >= 0"):
            self.build(detuning_spread=value, jitter_seed=0)


class TestGlobalDetuningOffset:
    """
    ``global_detuning_offset=δ`` (#906): one fixed offset of every atom's detuning.

    Every atom is detuned by ``Δ_i + δ`` in every shot, realisation, segment
    and readout time, with ``H`` holding ``−(Δ_i + δ) n_i``; nothing is drawn.
    The expected values come from the detuned Rabi formula at ``Δ + δ``, from
    the resonant Rabi oscillation at ``δ = −Δ``, from ``exp(−iHT)`` of a
    Hamiltonian built from Kronecker products (:func:`reference_state`), and
    from ``rydberg_hamiltonian`` and ``evolve`` chained by hand
    (:meth:`TestGlobalShotToShotFluctuations.by_hand`).
    """

    T = math.pi / OMEGA
    #: The datasheet's systematic error of the global detuning, rad/µs (Wurtz et al. 2023, §1.5).
    DATASHEET = 0.63

    def build(
        self,
        n: int = 3,
        *,
        register: AtomRegister | None = None,
        encoding: PulseEncoding | GlobalDrivePulseEncoding | None = None,
        gamma: float = 0.0,
        interactions: bool = True,
        correlations: bool = True,
        readout_error: Any = None,
        **noise: Any,
    ) -> RydbergFeatureMap:
        return RydbergFeatureMap(
            chain(n) if register is None else register,
            PulseEncoding(n, omega=OMEGA) if encoding is None else encoding,
            c6=DEFAULT_C6,
            gamma=gamma,
            n_steps=None if gamma == 0 else 20,
            interactions=interactions,
            correlations=correlations,
            readout_error=readout_error,
            **noise,
        )

    by_hand = staticmethod(TestGlobalShotToShotFluctuations.by_hand)

    #: Every option of #731, #889, #896 and #897, with ``K = 3`` and a seed.
    EVERY: dict[str, Any] = {**TestDetuningSpread.EVERY, "detuning_spread": 0.3 * OMEGA}

    # -- the limit: the option at 0 --------------------------------------------------------

    @pytest.mark.parametrize("zero", [0.0, -0.0, 0])
    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    @pytest.mark.parametrize(
        "base",
        [{}, {**EVERY, "readout_error": (0.01, 0.08)}],
        ids=["plain", "every"],
    )
    def test_the_option_at_zero_is_the_map_without_it_bit_for_bit(
        self, zero: float, gamma: float, base: dict[str, Any]
    ) -> None:
        """
        ``δ = 0`` (also ``−0.0`` and the ``int`` 0): features, states, shot
        estimates, the shot generator's state after the call, torch's global
        generator over the build and the config are those of the map built
        without the option, with and without every other option, and the
        config leaves the key out.
        """
        x = inputs(5, 3, seed=80)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            state = torch.random.get_rng_state()
            off = self.build(gamma=gamma, global_detuning_offset=zero, **base)
            assert torch.equal(torch.random.get_rng_state(), state)
        plain = self.build(gamma=gamma, **base)
        assert off.get_config() == plain.get_config()
        assert "global_detuning_offset" not in plain.get_config()
        assert torch.equal(off.transform(x), plain.transform(x))
        assert torch.equal(off.states(x), plain.states(x))
        generator = torch.Generator().manual_seed(9)
        reference = torch.Generator().manual_seed(9)
        assert torch.equal(
            off.transform(x, shots=40, generator=generator),
            plain.transform(x, shots=40, generator=reference),
        )
        assert torch.equal(generator.get_state(), reference.get_state())

    # -- one atom: the detuned Rabi formula at Δ + δ ---------------------------------------

    @pytest.mark.parametrize("offset", [DATASHEET, -DATASHEET])
    def test_one_atom_is_the_detuned_rabi_formula_at_the_offset_detuning(
        self, offset: float
    ) -> None:
        """
        The issue's check, at the datasheet's ``δ = ±0.63`` rad/µs: one atom,
        ``γ = 0``, the feature is ``f(Ω, Δ + δ)`` at every input, ``f`` the
        detuned Rabi formula.  ``f`` is even in its detuning, so the sign of
        ``δ`` relative to ``Δ`` shows: ``f(Ω, Δ − δ)`` and the nominal
        ``f(Ω, Δ)`` are each more than 0.01 away at some input.
        """
        feature_map = self.build(1, correlations=False, global_detuning_offset=offset)
        x = torch.tensor([[-3.0], [-1.0], [0.0], [0.5], [1.0], [3.0]], dtype=F64)
        delta = feature_map.encoding.detunings(x)[:, 0].tolist()
        features = feature_map.transform(x)[:, 0]

        def formula(shift: float) -> torch.Tensor:
            return torch.tensor([rabi(OMEGA, d + shift, self.T) for d in delta], dtype=F64)

        torch.testing.assert_close(features, formula(offset), rtol=0, atol=1e-13)
        assert (features - formula(-offset)).abs().max().item() > 1e-2
        assert (features - formula(0.0)).abs().max().item() > 1e-2

    def test_the_resonant_offset_gives_the_full_rabi_oscillation(self) -> None:
        """
        ``δ = −Δ``: the atom's detuning is ``Δ + δ = 0``, so it oscillates
        fully, ``⟨n⟩(t) = sin²(Ωt/2)``, 0.5, 1, 0.5 and 0 at a quarter, half,
        three quarters and the whole of a ``2π`` pulse.  ``δ = +Δ`` doubles
        the detuning instead, and the oscillation stays below
        ``Ω²/(Ω² + 4Δ²) < 0.2``.
        """
        encoding = PulseEncoding(1, omega=OMEGA, t=2 * self.T)
        x = torch.tensor([[0.4]], dtype=F64)
        delta = float(encoding.detunings(x)[0, 0])
        times = (0.5 * self.T, self.T, 1.5 * self.T, 2 * self.T)
        resonant = self.build(
            1,
            encoding=encoding,
            correlations=False,
            global_detuning_offset=-delta,
            readout_times=times,
        )
        torch.testing.assert_close(
            resonant.transform(x)[0],
            torch.tensor([math.sin(OMEGA * t / 2) ** 2 for t in times], dtype=F64),
            rtol=0,
            atol=1e-13,
        )
        doubled = self.build(
            1,
            encoding=encoding,
            correlations=False,
            global_detuning_offset=delta,
            readout_times=times,
        )
        assert OMEGA**2 / (OMEGA**2 + 4 * delta**2) < 0.2
        assert doubled.transform(x).max().item() < 0.2

    def test_the_global_drive_is_resonant_at_minus_its_level(self) -> None:
        """
        :class:`GlobalDrivePulseEncoding` with levels and a ramp: ``δ`` is added
        to the quantised ``Δ_local h``.  At ``δ = −Δ_local h`` the atom is
        resonant in every segment, whose Hamiltonians ``Ω_k/2 X`` commute, so
        the feature is ``sin²(Σ_k Ω_k τ_k / 2) = sin²(ΩT/2) = 1`` (the ramp
        keeps the pulse area ``ΩT = π``).
        """
        encoding = GlobalDrivePulseEncoding(
            1, omega=OMEGA, levels=4, t_ramp=0.2 * self.T, n_ramp_segments=3
        )
        x = torch.tensor([[0.3]], dtype=F64)
        level = float(encoding.detunings(x)[0, 0])
        assert level == pytest.approx(encoding.delta_local * 2 / 3, rel=1e-15)
        resonant = self.build(
            1, encoding=encoding, correlations=False, global_detuning_offset=-level
        )
        assert resonant.transform(x)[0, 0].item() == pytest.approx(1.0, abs=1e-13)
        nominal = self.build(1, encoding=encoding, correlations=False)
        assert nominal.transform(x)[0, 0].item() < 0.9

    # -- the sign in the Hamiltonian -------------------------------------------------------

    @pytest.mark.parametrize("offset", [DATASHEET, -DATASHEET])
    def test_the_hamiltonian_holds_minus_the_offset_detuning(self, offset: float) -> None:
        """
        Two interacting atoms, ``γ = 0``: the state is
        ``|ψ⟩⟨ψ|`` with ``ψ = exp(−iHT)|gg⟩`` and
        ``H = Ω/2 Σ X_i − Σ (Δ_i + δ) n_i + V n_0 n_1`` built from Kronecker
        products (:func:`reference_state`), which fixes the sign with which
        ``δ`` enters ``H``: the state at ``Δ_i − δ`` is more than 0.01 away.
        """
        feature_map = self.build(2, global_detuning_offset=offset)
        x = inputs(3, 2, seed=81)
        delta = feature_map.encoding.detunings(x)
        positions = feature_map.register.positions[:, 0].tolist()
        states = feature_map.states(x)

        def expected(shift: float) -> torch.Tensor:
            rows = []
            for b in range(3):
                deltas = [float(delta[b, i]) + shift for i in range(2)]
                psi = reference_state(positions, OMEGA, deltas, DEFAULT_C6, self.T)
                rows.append(torch.outer(psi, psi.conj()))
            return torch.stack(rows)

        torch.testing.assert_close(states, expected(offset), rtol=0, atol=1e-12)
        assert (states - expected(-offset)).abs().max().item() > 1e-2

    # -- nothing is drawn ------------------------------------------------------------------

    def test_the_draws_are_unchanged_by_the_offset(self) -> None:
        """
        With every drawing option on, ``δ = 0.63`` draws what ``δ = 0`` draws,
        bit for bit: the Rabi-frequency factors, the static offsets, the
        displaced registers, the per-atom offsets, the global factors and the
        global offsets; and building it leaves torch's global generator as it
        was.  The config is that of the map without it plus the one key.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            state = torch.random.get_rng_state()
            on = self.build(**self.EVERY, global_detuning_offset=self.DATASHEET)
            assert torch.equal(torch.random.get_rng_state(), state)
        off = self.build(**self.EVERY)
        for name in (
            "_rabi_factors",
            "_detuning_pattern",
            "_detuning_offsets",
            "_global_rabi_factors",
            "_global_offsets",
        ):
            drawn_on, drawn_off = getattr(on, name), getattr(off, name)
            assert drawn_on is not None and drawn_off is not None
            assert torch.equal(drawn_on, drawn_off)
        assert len(on._jitter_registers) == len(off._jitter_registers) == 3
        assert all(
            torch.equal(a.positions, b.positions)
            for a, b in zip(on._jitter_registers, off._jitter_registers, strict=True)
        )
        assert on.get_config() == {
            **off.get_config(),
            "global_detuning_offset": self.DATASHEET,
        }

    # -- with the other options ------------------------------------------------------------

    @pytest.mark.parametrize("gamma", [0.0, 0.5 * OMEGA])
    def test_every_option_chained_by_hand_with_k_solver_runs(
        self, gamma: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        All seven options with interactions: the mean over ``K`` realisations
        chained by hand at ``Δ + σ_Δ w_k + σ_c c_k + σ_s v + δ``, and still
        ``K`` solver runs per chunk.  The states are the mixture the features
        are read from.
        """
        samples = 4
        feature_map = self.build(
            gamma=gamma,
            **{**self.EVERY, "jitter_samples": samples, "jitter_seed": 23},
            global_detuning_offset=-self.DATASHEET,
        )
        x = inputs(5, 3, seed=82)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        assert torch.equal(feature_map.transform(x), readout(feature_map.states(x), pairs=True))
        without = self.build(
            gamma=gamma, **{**self.EVERY, "jitter_samples": samples, "jitter_seed": 23}
        )
        assert (feature_map.transform(x) - without.transform(x)).abs().max().item() > 1e-3
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2] * samples + [2] * samples + [1] * samples

    def test_alone_it_takes_no_seed_and_evolves_one_register_per_chunk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        With interactions and dephasing, the option alone: no ``jitter_seed``
        and no ``jitter_samples``, one Hamiltonian at the offset detunings,
        chained by hand, and one solver run per chunk, as without any option.
        """
        feature_map = self.build(gamma=0.5 * OMEGA, global_detuning_offset=self.DATASHEET)
        config = feature_map.get_config()
        assert config["jitter_seed"] is None and config["jitter_samples"] is None
        x = inputs(5, 3, seed=83)
        torch.testing.assert_close(
            feature_map.transform(x), self.by_hand(feature_map, x), rtol=0, atol=1e-13
        )
        calls = []
        solver = feature_map_module.evolve

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls.append(args[0].shape[0])
            return solver(*args, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        feature_map.transform(x, chunk_size=2)
        assert calls == [2, 2, 1]

    def test_the_global_drive_offsets_every_segment(self) -> None:
        """
        ``Δ_local h_i + δ`` over every segment of a ramp, with levels, position
        jitter and per-atom offsets: the mean chained by hand; and the
        square-pulse limit (``levels=None``, ``t_ramp = 0``) is the map with a
        :class:`PulseEncoding` bit for bit.
        """
        noise: dict[str, Any] = {
            "position_jitter": 0.3,
            "detuning_jitter": 0.2 * OMEGA,
            "global_detuning_offset": -self.DATASHEET,
            "jitter_samples": 3,
            "jitter_seed": 17,
        }
        ramped = self.build(
            encoding=GlobalDrivePulseEncoding(
                3, omega=OMEGA, levels=4, t_ramp=0.2 * self.T, n_ramp_segments=2
            ),
            gamma=0.5 * OMEGA,
            **noise,
        )
        x = inputs(4, 3, seed=84)
        torch.testing.assert_close(
            ramped.transform(x), self.by_hand(ramped, x), rtol=0, atol=1e-13
        )
        square = self.build(
            encoding=GlobalDrivePulseEncoding(3, omega=OMEGA, levels=None, t_ramp=0.0),
            gamma=0.5 * OMEGA,
            **noise,
        )
        pulse = self.build(gamma=0.5 * OMEGA, **noise)
        assert torch.equal(square.transform(x), pulse.transform(x))

    def test_without_interactions_the_features_do_not_depend_on_the_register(self) -> None:
        """
        Arm B of the benchmark: with every option and the offset but no
        interactions, two registers of other shapes and spacings give the same
        features bit for bit, equal to the realisations chained by hand.
        """
        noise = {**self.EVERY, "global_detuning_offset": self.DATASHEET}
        x = inputs(4, 4, seed=85)
        on_chain = self.build(4, register=chain(4), interactions=False, **noise)
        on_ring = self.build(4, register=AtomRegister.ring(4, 7.0), interactions=False, **noise)
        assert torch.equal(on_chain.transform(x), on_ring.transform(x))
        torch.testing.assert_close(
            on_chain.transform(x), self.by_hand(on_chain, x), rtol=0, atol=1e-13
        )

    @pytest.mark.parametrize("readout_error", [None, (0.01, 0.08)])
    def test_shots_are_drawn_from_the_state(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        feature_map = self.build(
            readout_error=readout_error, global_detuning_offset=-self.DATASHEET
        )
        x = inputs(5, 3, seed=86)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(11))
        assert torch.equal(
            estimates, flipped_shots_reference(feature_map, x, 60, 11, readout_error)
        )

    # -- the config ------------------------------------------------------------------------

    @pytest.mark.parametrize("offset", [DATASHEET, -DATASHEET])
    def test_the_config_records_it_and_rebuilds_the_map(self, offset: float) -> None:
        """
        ``δ ≠ 0`` is recorded, of either sign; through JSON the map is rebuilt
        with the same features and states bit for bit.  The property is a
        ``float`` also for a NumPy input, and ``repr`` shows it.
        """
        feature_map = self.build(
            gamma=0.5 * OMEGA, **self.EVERY, global_detuning_offset=np.float64(offset)
        )
        config = json.loads(json.dumps(feature_map.get_config()))
        assert config["global_detuning_offset"] == offset
        rebuilt = RydbergFeatureMap(**config)
        assert rebuilt.get_config() == config
        x = inputs(4, 3, seed=87)
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))
        assert type(feature_map.global_detuning_offset) is float
        assert feature_map.global_detuning_offset == offset
        assert f"global_detuning_offset={offset!r}, readout_times" in repr(feature_map)
        assert self.build(global_detuning_offset=0.0).global_detuning_offset == 0.0

    # -- refusals --------------------------------------------------------------------------

    def test_a_seed_or_realisations_with_the_offset_alone_are_refused(self) -> None:
        """It draws nothing, so it takes neither ``jitter_seed`` nor ``jitter_samples``."""
        with pytest.raises(ValueError) as error:
            self.build(global_detuning_offset=0.63, jitter_seed=0)
        assert str(error.value) == (
            "jitter_seed is used only with position_jitter > 0, detuning_jitter > 0, "
            "rabi_spread > 0, global_rabi_jitter > 0, global_detuning_jitter > 0 or "
            "detuning_spread > 0; got jitter_seed=0 with position_jitter=0.0, "
            "detuning_jitter=0.0, rabi_spread=0.0, global_rabi_jitter=0.0, "
            "global_detuning_jitter=0.0 and detuning_spread=0.0.  global_detuning_offset is "
            "one fixed offset and draws nothing."
        )
        with pytest.raises(ValueError) as error:
            self.build(global_detuning_offset=0.63, jitter_samples=4, jitter_seed=0)
        assert str(error.value).endswith(
            "global_rabi_jitter=0.0 and global_detuning_jitter=0.0.  global_detuning_offset "
            "is one fixed offset and draws nothing."
        )

    @pytest.mark.parametrize(
        "value",
        [math.nan, math.inf, -math.inf, "0.63", True, None, 2**1024, torch.tensor(0.63)],
        ids=["nan", "inf", "-inf", "str", "bool", "None", "2^1024", "tensor"],
    )
    def test_rejects_a_value_that_is_not_a_finite_number(self, value: Any) -> None:
        with pytest.raises(ValueError, match="^global_detuning_offset must be a finite number"):
            self.build(global_detuning_offset=value)


#: The largest byte count of a tensor torch holds: it counts a tensor's bytes in
#: ``int64`` and refuses a size whose count overflows (#868, #884).
MOST_BYTES = 2**63 - 1

#: Counts torch cannot take, one per way it failed before #884: ``2^62`` and
#: ``2^63 − 1`` overflow its size calculation, ``2^64`` and ``10^30`` its
#: conversion to ``int64`` (``np.uint64(2^64 − 1)`` passes as an integer).
BEYOND_INT64_SIZES = [
    pytest.param(2**62, id="2^62"),
    pytest.param(2**63 - 1, id="2^63-1"),
    pytest.param(np.uint64(2**64 - 1), id="np.uint64(2^64-1)"),
    pytest.param(2**64, id="2^64"),
    pytest.param(10**30, id="10^30"),
]

#: The smallest ``int`` ``float()`` refuses, ``2^1024 − 2^970``: see
#: ``tests/test_rydberg_lindblad.py``, which checks it.
FLOAT_OVERFLOW = 2**1024 - 2**970


class _Drawn(Exception):
    """Raised by a stand-in for a torch sampler, holding the size it was asked for."""


class TestCountsBeyondWhatTorchOrFloatHolds:
    """
    #884: ``jitter_samples``, ``shots`` and ``n_steps`` are refused naming them where they are used.

    Each bound is checked against torch or ``float64`` first, on the meta
    device where torch would allocate, then at the boundary: the largest
    count accepted reaches the sampler (or the solver's first step) with
    exactly that size, and the smallest refused one, and every count torch
    failed on before, raises the message in full.
    """

    @staticmethod
    def build(n: int = 2, **options: Any) -> RydbergFeatureMap:
        return RydbergFeatureMap(chain(n), PulseEncoding(n, omega=OMEGA), c6=DEFAULT_C6, **options)

    @staticmethod
    def jittered(
        n: int,
        samples: Any,
        *,
        interactions: bool = True,
        position_jitter: float = 0.1,
        detuning_jitter: float = 0.0,
    ) -> RydbergFeatureMap:
        return TestCountsBeyondWhatTorchOrFloatHolds.build(
            n,
            gamma=0.0,
            interactions=interactions,
            position_jitter=position_jitter,
            detuning_jitter=detuning_jitter,
            jitter_samples=samples,
            jitter_seed=0,
        )

    # -- jitter_samples: with position jitter one (K, N, 2) float64 draw, 16 N
    #    bytes per realisation, with or without interactions (#889 draws the
    #    displacements without them too, so that the detuning offsets stay the
    #    same); with detuning jitter alone one (K, N) float64 draw, 8 N bytes

    #: (interactions, detuning_jitter) with position jitter: the displacements
    #: are drawn first in each, and are the largest draw.
    WITH_POSITION_JITTER = [
        pytest.param(True, 0.0, id="interactions"),
        pytest.param(False, 0.0, id="no-interactions"),
        pytest.param(True, 0.1, id="detuning-jitter"),
    ]

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_torch_holds_the_most_realisations_and_not_one_more(self, n: int) -> None:
        most = MOST_BYTES // (16 * n)
        assert 16 * n * most <= MOST_BYTES < 16 * n * (most + 1)
        assert torch.empty((most, n, 2), dtype=F64, device="meta").numel() == 2 * n * most
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((most + 1, n, 2), dtype=F64, device="meta")

    @pytest.mark.parametrize(("interactions", "detuning_jitter"), WITH_POSITION_JITTER)
    @pytest.mark.parametrize(("n", "most"), [(2, 288230376151711743), (3, 192153584101141162)])
    def test_the_most_realisations_are_drawn_in_full(
        self,
        n: int,
        most: int,
        interactions: bool,
        detuning_jitter: float,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert most == MOST_BYTES // (16 * n)

        def randn(size: tuple[int, ...], **kwargs: Any) -> torch.Tensor:
            raise _Drawn(size, kwargs["dtype"])

        monkeypatch.setattr(torch, "randn", randn)
        with pytest.raises(_Drawn) as drawn:
            self.jittered(n, most, interactions=interactions, detuning_jitter=detuning_jitter)
        assert drawn.value.args == ((most, n, 2), F64)

    @pytest.mark.parametrize(("interactions", "detuning_jitter"), WITH_POSITION_JITTER)
    @pytest.mark.parametrize(("n", "most"), [(2, 288230376151711743), (3, 192153584101141162)])
    @pytest.mark.parametrize("samples", [None, *BEYOND_INT64_SIZES])
    def test_more_realisations_are_refused_naming_jitter_samples(
        self, n: int, most: int, samples: Any, interactions: bool, detuning_jitter: float
    ) -> None:
        samples = most + 1 if samples is None else samples
        message = (
            f"jitter_samples must be at most (2^63 - 1) // {16 * n} = {most}, the most "
            f"realisations whose (jitter_samples, {n}, 2) float64 displacements torch holds; "
            f"got {samples!r}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            self.jittered(n, samples, interactions=interactions, detuning_jitter=detuning_jitter)

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_torch_holds_the_most_offsets_and_not_one_more(self, n: int) -> None:
        most = MOST_BYTES // (8 * n)
        assert 8 * n * most <= MOST_BYTES < 8 * n * (most + 1)
        assert torch.empty((most, n), dtype=F64, device="meta").numel() == n * most
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((most + 1, n), dtype=F64, device="meta")

    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize(("n", "most"), [(2, 2**59 - 1), (3, 384307168202282325)])
    def test_the_most_offsets_are_drawn_in_full(
        self, n: int, most: int, interactions: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert most == MOST_BYTES // (8 * n)

        def randn(size: tuple[int, ...], **kwargs: Any) -> torch.Tensor:
            raise _Drawn(size, kwargs["dtype"])

        monkeypatch.setattr(torch, "randn", randn)
        with pytest.raises(_Drawn) as drawn:
            self.jittered(
                n, most, interactions=interactions, position_jitter=0.0, detuning_jitter=0.1
            )
        assert drawn.value.args == ((most, n), F64)

    @pytest.mark.parametrize("interactions", [True, False])
    @pytest.mark.parametrize(("n", "most"), [(2, 2**59 - 1), (3, 384307168202282325)])
    @pytest.mark.parametrize("samples", [None, *BEYOND_INT64_SIZES])
    def test_more_offsets_are_refused_naming_jitter_samples(
        self, n: int, most: int, samples: Any, interactions: bool
    ) -> None:
        samples = most + 1 if samples is None else samples
        message = (
            f"jitter_samples must be at most (2^63 - 1) // {8 * n} = {most}, the most "
            f"realisations whose (jitter_samples, {n}) float64 detuning offsets torch holds; "
            f"got {samples!r}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            self.jittered(
                n, samples, interactions=interactions, position_jitter=0.0, detuning_jitter=0.1
            )

    # -- jitter_samples with a global option alone (#896): one (K,) float64
    #    draw each, 8 bytes per realisation

    #: The global options alone, and the words the refusal uses for their draw.
    GLOBAL_ALONE = [
        pytest.param("global_rabi_jitter", "Rabi-frequency fluctuations", id="rabi"),
        pytest.param("global_detuning_jitter", "detuning offsets", id="detuning"),
    ]

    def test_torch_holds_the_most_global_draws_and_not_one_more(self) -> None:
        most = MOST_BYTES // 8
        assert most == 2**60 - 1
        assert torch.empty((most,), dtype=F64, device="meta").numel() == most
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((most + 1,), dtype=F64, device="meta")

    @pytest.mark.parametrize(("name", "what"), GLOBAL_ALONE)
    def test_the_most_global_draws_are_drawn_in_full(
        self, name: str, what: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def randn(size: tuple[int, ...], **kwargs: Any) -> torch.Tensor:
            raise _Drawn(size, kwargs["dtype"])

        monkeypatch.setattr(torch, "randn", randn)
        with pytest.raises(_Drawn) as drawn:
            self.build(gamma=0.0, **{name: ON}, jitter_samples=2**60 - 1, jitter_seed=0)
        assert drawn.value.args == ((2**60 - 1,), F64)

    @pytest.mark.parametrize(("name", "what"), GLOBAL_ALONE)
    @pytest.mark.parametrize("samples", [None, *BEYOND_INT64_SIZES])
    def test_more_global_draws_are_refused_naming_jitter_samples(
        self, name: str, what: str, samples: Any
    ) -> None:
        samples = 2**60 if samples is None else samples
        message = (
            f"jitter_samples must be at most (2^63 - 1) // 8 = {2**60 - 1}, the most "
            f"realisations whose (jitter_samples,) float64 global {what} torch holds; "
            f"got {samples!r}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            self.build(gamma=0.0, **{name: ON}, jitter_samples=samples, jitter_seed=0)

    # -- shots: an (S,) int64 draw, and with a readout error (S, N) float64 flips

    def test_torch_draws_the_most_bitstrings_and_not_one_more(self) -> None:
        most = MOST_BYTES // 8
        assert most == 2**60 - 1
        probabilities = torch.tensor([0.25, 0.75], dtype=F64, device="meta")
        drawn = torch.multinomial(probabilities, most, replacement=True)
        assert drawn.shape == (most,) and drawn.dtype == torch.int64
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.multinomial(probabilities, most + 1, replacement=True)

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_torch_holds_the_most_flips_and_not_one_more(self, n: int) -> None:
        most = MOST_BYTES // (8 * n)
        assert torch.empty((most, n), dtype=F64, device="meta").numel() == n * most
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((most + 1, n), dtype=F64, device="meta")

    @pytest.mark.parametrize("readout_error", [None, (0.0, 0.0)])
    def test_the_most_bitstrings_are_drawn_in_full(
        self, readout_error: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def multinomial(probabilities: torch.Tensor, shots: int, **kwargs: Any) -> torch.Tensor:
            raise _Drawn(shots)

        monkeypatch.setattr(torch, "multinomial", multinomial)
        feature_map = self.build(2, gamma=0.0, readout_error=readout_error)
        with pytest.raises(_Drawn) as drawn:
            feature_map.transform(
                inputs(1, 2), shots=2**60 - 1, generator=torch.Generator().manual_seed(0)
            )
        assert drawn.value.args == (2**60 - 1,)

    @pytest.mark.parametrize(("n", "most"), [(2, 2**59 - 1), (3, 384307168202282325)])
    def test_the_most_shots_are_flipped_in_full(
        self, n: int, most: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert most == MOST_BYTES // (8 * n)

        def multinomial(probabilities: torch.Tensor, shots: int, **kwargs: Any) -> torch.Tensor:
            return torch.zeros(1, dtype=torch.int64)  # one bitstring, |g…g⟩, in place of S

        def rand(size: tuple[int, ...], **kwargs: Any) -> torch.Tensor:
            raise _Drawn(size, kwargs["dtype"])

        monkeypatch.setattr(torch, "multinomial", multinomial)
        monkeypatch.setattr(torch, "rand", rand)
        feature_map = self.build(n, gamma=0.0, readout_error=(0.01, 0.02))
        with pytest.raises(_Drawn) as drawn:
            feature_map.transform(
                inputs(1, n), shots=most, generator=torch.Generator().manual_seed(0)
            )
        assert drawn.value.args == ((most, n), F64)

    @pytest.mark.parametrize("readout_error", [None, (0.0, 0.0)])
    @pytest.mark.parametrize("shots", [None, *BEYOND_INT64_SIZES])
    def test_more_bitstrings_are_refused_naming_shots(
        self, readout_error: Any, shots: Any
    ) -> None:
        shots = 2**60 if shots is None else shots
        message = (
            "shots must be at most (2^63 - 1) // 8 = 1152921504606846975, the most bitstrings "
            f"whose (shots,) int64 draw torch holds; got {shots!r}."
        )
        feature_map = self.build(2, gamma=0.0, readout_error=readout_error)
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            feature_map.transform(inputs(1, 2), shots=shots, generator=torch.Generator())

    @pytest.mark.parametrize(("n", "most"), [(2, 2**59 - 1), (3, 384307168202282325)])
    @pytest.mark.parametrize("shots", [None, *BEYOND_INT64_SIZES])
    def test_more_flipped_shots_are_refused_naming_shots(
        self, n: int, most: int, shots: Any
    ) -> None:
        shots = most + 1 if shots is None else shots
        message = (
            f"shots must be at most (2^63 - 1) // {8 * n} = {most}, the most shots whose "
            f"(shots, {n}) float64 readout-error flips torch holds; got {shots!r}."
        )
        feature_map = self.build(n, gamma=0.0, readout_error=(0.01, 0.02))
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            feature_map.transform(inputs(1, n), shots=shots, generator=torch.Generator())

    # -- n_steps: the step T / n_steps with dephasing, nothing without

    def test_the_largest_step_count_takes_its_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def first_step(h: torch.Tensor, tau: float) -> torch.Tensor:
            raise _Drawn(tau)

        monkeypatch.setattr(lindblad_module, "_propagator", first_step)
        feature_map = self.build(2, gamma=0.5, n_steps=FLOAT_OVERFLOW - 1)
        assert feature_map.n_steps == FLOAT_OVERFLOW - 1
        assert feature_map.segment_steps == (FLOAT_OVERFLOW - 1,)
        with pytest.raises(_Drawn) as stepped:
            feature_map.transform(inputs(1, 2))
        t = feature_map.encoding.t
        assert stepped.value.args == (t / sys.float_info.max,)
        assert 0 < stepped.value.args[0] < math.inf

    @pytest.mark.parametrize(
        "n_steps",
        [
            pytest.param(FLOAT_OVERFLOW, id="2^1024-2^970"),
            pytest.param(2**1024, id="2^1024"),
            pytest.param(10**400, id="10^400"),
        ],
    )
    def test_more_steps_are_refused_naming_n_steps_at_construction(self, n_steps: int) -> None:
        message = (
            "n_steps must be less than 2^1024 - 2^970 when gamma > 0, the counts that convert "
            f"to a finite float64 for the step t / n_steps; got {n_steps!r}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            self.build(2, gamma=0.5, n_steps=n_steps)

    @pytest.mark.parametrize(
        "n_steps", [pytest.param(10**400, id="10^400"), pytest.param(10**5000, id="10^5000")]
    )
    def test_without_dephasing_any_step_count_gives_the_exact_features(self, n_steps: int) -> None:
        x = inputs(3, 2)
        exact = self.build(2, gamma=0.0).transform(x)
        assert torch.equal(self.build(2, gamma=0.0, n_steps=n_steps).transform(x), exact)
