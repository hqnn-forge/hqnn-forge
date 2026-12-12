"""
tests/test_rydberg_readout_times.py
===================================
``readout_times`` of ``RydbergFeatureMap`` (#804): the features read at several
times of the evolution, against the model of ``docs/rydberg-model.md``.

Every expected value is obtained another way than the feature map obtains it:

* the detuned Rabi formula ``Ω²/Ω_eff² · sin²(Ω_eff t/2)`` and the resonant
  ``sin²(A/2)`` of a drive of area ``A``, typed in;
* the Lindblad generator of a few atoms as a matrix built from typed-in
  Kronecker products, and its ``scipy.linalg.expm`` per segment of a program;
* maps built without ``readout_times`` on the program of one readout time,
  ``PulseEncoding(..., t=t_k)`` or ``GlobalDrivePulseEncoding(..., t=t_k − t_ramp)``,
  typed in from the issue;
* for the default, today's chain of :func:`evolve` calls, made by hand;
* for the shots, the bitstrings drawn by hand in the documented order, and the
  binomial variance ``p(1 − p)/S``.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import numpy as np
import pytest
import scipy.linalg
import torch

import hqnn_forge.rydberg.feature_map as feature_map_module
from hqnn_forge.rydberg import (
    AQUILA_LIMITS,
    DEFAULT_C6,
    AtomRegister,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    evolve,
    readout,
    rydberg_hamiltonian,
)

F64 = torch.float64

#: The reference Rabi frequency of the model page, 2π × 2 MHz, in rad/µs.
OMEGA = 4 * math.pi
#: ``T = π/Ω``, the default pulse, in µs.
T = math.pi / OMEGA
#: The spacing at which the nearest-neighbour interaction equals OMEGA (8.69 µm).
BLOCKADE_RADIUS = (DEFAULT_C6 / OMEGA) ** (1 / 6)
#: The benchmark preset's edge at the reference Ω before #838, ``Ω/250`` rounded up; it keeps
#: both of Aquila's bounds on an edge, 400 rad/µs² and 0.05 µs.
T_RAMP = 0.0503


def chain(n_atoms: int, v_over_omega: float = 1.0) -> AtomRegister:
    """An open chain with nearest-neighbour interaction ``V = v_over_omega · Ω``."""
    return AtomRegister.chain(n_atoms, BLOCKADE_RADIUS * v_over_omega ** (-1 / 6))


def inputs(n_samples: int, n_features: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 1.5 * torch.randn(n_samples, n_features, generator=generator, dtype=F64)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rabi(omega: float, delta: float, t: float) -> float:
    """``⟨n⟩(t) = Ω²/Ω_eff² · sin²(Ω_eff t / 2)``, the detuned Rabi formula of the model page."""
    effective = math.sqrt(omega**2 + delta**2)
    return omega**2 / effective**2 * math.sin(effective * t / 2) ** 2


def ramp(n_features: int, **kwargs: Any) -> GlobalDrivePulseEncoding:
    """
    The preset's edge before #838 at the reference Ω, 4 segments per edge, continuous pattern
    by default.
    """
    settings: dict[str, Any] = {
        "omega": OMEGA,
        "levels": None,
        "t_ramp": T_RAMP,
        "n_ramp_segments": 4,
    }
    settings.update(kwargs)
    return GlobalDrivePulseEncoding(n_features, **settings)


def build(
    register: AtomRegister,
    encoding: PulseEncoding | GlobalDrivePulseEncoding,
    **kwargs: Any,
) -> RydbergFeatureMap:
    settings: dict[str, Any] = {"c6": DEFAULT_C6, "gamma": 0.0}
    settings.update(kwargs)
    return RydbergFeatureMap(register, encoding, **settings)


def operator(atom: int, n_atoms: int, single: np.ndarray) -> np.ndarray:
    """``single`` at tensor factor ``atom`` from the left (atom 0 the most significant bit)."""
    op = np.ones((1, 1))
    for j in range(n_atoms):
        op = np.kron(op, single if j == atom else np.eye(2))
    return op


def hamiltonian_by_hand(positions: np.ndarray, omega: float, deltas: np.ndarray) -> np.ndarray:
    """``H = Ω/2 Σ_i X_i − Σ_i Δ_i n_i + Σ_{i<j} C6/|r_i − r_j|⁶ n_i n_j`` from Kronecker products."""
    n_atoms = len(deltas)
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    excited = np.diag([0.0, 1.0])
    numbers = [operator(i, n_atoms, excited) for i in range(n_atoms)]
    h = np.zeros((2**n_atoms, 2**n_atoms))
    for i in range(n_atoms):
        h = h + omega / 2 * operator(i, n_atoms, x) - deltas[i] * numbers[i]
        for j in range(i + 1, n_atoms):
            distance = float(np.linalg.norm(positions[i] - positions[j]))
            h = h + DEFAULT_C6 / distance**6 * numbers[i] @ numbers[j]
    return h


def lindblad_generator(
    positions: np.ndarray, omega: float, deltas: np.ndarray, gamma: float
) -> np.ndarray:
    """
    The Lindblad generator acting on ``ρ.reshape(-1)`` (row-major), from Kronecker products.

    :func:`hamiltonian_by_hand` and ``L_i = √γ n_i``;
    ``vec(A ρ B) = (A ⊗ Bᵀ) vec(ρ)``, so ``−i[H, ρ]`` is
    ``−i (H ⊗ 1 − 1 ⊗ Hᵀ)`` and ``γ (n ρ n − ½{n, ρ})`` is
    ``γ (n ⊗ n − ½ n ⊗ 1 − ½ 1 ⊗ n)`` for a real diagonal ``n``.
    """
    n_atoms = len(deltas)
    dim = 2**n_atoms
    excited = np.diag([0.0, 1.0])
    numbers = [operator(i, n_atoms, excited) for i in range(n_atoms)]
    h = hamiltonian_by_hand(positions, omega, deltas)
    eye = np.eye(dim)
    generator = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for number in numbers:
        generator = generator + gamma * (
            np.kron(number, number) - 0.5 * np.kron(number, eye) - 0.5 * np.kron(eye, number)
        )
    return generator


def exact_state(
    register: AtomRegister,
    segments: tuple[tuple[float, float], ...],
    deltas: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    ``ρ`` at the end of the drive ``segments``, ``expm`` of the generator per segment.

    Without dephasing the state stays pure: ``ψ ← expm(−iHτ) ψ`` per segment,
    ``ρ = ψψ†``, the same exponential at a quarter of the matrix size.
    """
    dim = 2 ** len(deltas)
    positions = register.positions.numpy()
    if gamma == 0:
        psi = np.zeros(dim, dtype=complex)
        psi[0] = 1.0
        for omega, tau in segments:
            psi = (
                scipy.linalg.expm(-1j * hamiltonian_by_hand(positions, omega, deltas) * tau) @ psi
            )
        return np.outer(psi, psi.conj())
    rho = np.zeros(dim * dim, dtype=complex)
    rho[0] = 1.0  # |g…g⟩⟨g…g|
    for omega, tau in segments:
        rho = scipy.linalg.expm(lindblad_generator(positions, omega, deltas, gamma) * tau) @ rho
    return rho.reshape(dim, dim)


def features_by_hand(rho: np.ndarray, n_atoms: int) -> list[float]:
    """``⟨n_i⟩`` then ``⟨n_i n_j⟩``, ``i < j`` row-major, as traces with Kronecker-built ``n_i``."""
    excited = np.diag([0.0, 1.0])
    numbers = [operator(i, n_atoms, excited) for i in range(n_atoms)]
    singles = [float(np.trace(rho @ numbers[i]).real) for i in range(n_atoms)]
    pairs = [
        float(np.trace(rho @ numbers[i] @ numbers[j]).real)
        for i in range(n_atoms)
        for j in range(i + 1, n_atoms)
    ]
    return singles + pairs


def square_program(t: float) -> tuple[tuple[float, float], ...]:
    """The square pulse of ``t`` µs at the reference Ω, as one segment."""
    return ((OMEGA, t),)


def drive(program: PulseEncoding | GlobalDrivePulseEncoding) -> tuple[tuple[float, float], ...]:
    """The segments of a ramped program, as its encoding lists them."""
    assert isinstance(program, GlobalDrivePulseEncoding)
    return program.segments()


class TestTodaysFeatures:
    """``readout_times=None`` and ``(evolution_time,)`` read what the map read before #804."""

    ENCODINGS = (
        pytest.param(PulseEncoding(3, omega=OMEGA), id="square"),
        pytest.param(ramp(3), id="ramp"),
        pytest.param(ramp(3, levels=5, t_ramp=0.1, n_ramp_segments=3, t=0.3), id="levels"),
        pytest.param(ramp(3, t_ramp=T, n_ramp_segments=2), id="triangle"),
    )
    SETTINGS = (
        pytest.param({}, id="exact"),
        pytest.param({"gamma": 0.6 * OMEGA, "n_steps": 24}, id="dephased"),
    )

    @pytest.mark.parametrize("encoding", ENCODINGS)
    @pytest.mark.parametrize("settings", SETTINGS)
    def test_the_chain_of_today_bit_for_bit(
        self, encoding: PulseEncoding | GlobalDrivePulseEncoding, settings: dict[str, Any]
    ) -> None:
        """
        Before #804 the map made one :func:`evolve` per segment of the drive, in
        time order, with :attr:`segment_steps`, and read the end: made by hand here.
        """
        register = chain(3)
        default = build(register, encoding, correlations=True, **settings)
        timed = build(
            register,
            encoding,
            correlations=True,
            readout_times=(default.evolution_time,),
            **settings,
        )
        segments = (
            encoding.segments()
            if isinstance(encoding, GlobalDrivePulseEncoding)
            else ((encoding.omega, encoding.t),)
        )
        counts = default.segment_steps or (None,) * len(segments)
        x = inputs(5, 3, seed=1)
        delta = encoding.detunings(x)
        rho: torch.Tensor | None = None
        for (omega, tau), n_k in zip(segments, counts, strict=True):
            h = rydberg_hamiltonian(register, omega, delta, c6=DEFAULT_C6)
            gamma = settings.get("gamma", 0.0)
            if rho is None:
                rho = evolve(h, tau, gamma=gamma, n_steps=n_k)
            else:
                rho = evolve(h, tau, gamma=gamma, n_steps=n_k, rho0=rho)
        assert rho is not None
        assert torch.equal(default.states(x), rho)
        assert torch.equal(default.transform(x), readout(rho, pairs=True))
        assert torch.equal(timed.states(x)[:, 0], rho)
        assert torch.equal(timed.transform(x), readout(rho, pairs=True))

    @pytest.mark.parametrize("encoding", ENCODINGS)
    @pytest.mark.parametrize(
        "settings",
        [
            pytest.param({"gamma": 0.6 * OMEGA, "n_steps": 24}, id="dephased"),
            pytest.param(
                {"position_jitter": 0.3, "jitter_samples": 2, "jitter_seed": 1}, id="jitter"
            ),
            pytest.param({"readout_error": (0.02, 0.07)}, id="detection"),
        ],
    )
    def test_the_evolution_time_alone_is_the_default_bit_for_bit(
        self, encoding: PulseEncoding | GlobalDrivePulseEncoding, settings: dict[str, Any]
    ) -> None:
        """Features, shots (with their generator's stream) and step counts."""
        default = build(chain(3), encoding, correlations=True, **settings)
        timed = build(
            chain(3),
            encoding,
            correlations=True,
            readout_times=(default.evolution_time,),
            **settings,
        )
        x = inputs(5, 3, seed=2)
        assert torch.equal(timed.transform(x), default.transform(x))
        first, second = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
        assert torch.equal(
            timed.transform(x, shots=40, generator=first),
            default.transform(x, shots=40, generator=second),
        )
        assert torch.equal(first.get_state(), second.get_state())
        if "gamma" in settings:
            assert timed.step_count(x, tol=1e-4) == default.step_count(x, tol=1e-4)

    def test_the_default_states_keep_their_shape(self) -> None:
        default = build(chain(2), PulseEncoding(2, omega=OMEGA))
        timed = build(chain(2), PulseEncoding(2, omega=OMEGA), readout_times=(0.1, T))
        x = inputs(3, 2)
        assert default.states(x).shape == (3, 4, 4)
        assert timed.states(x).shape == (3, 2, 4, 4)
        assert default.readout_times is None
        assert timed.readout_times == (0.1, T)


class TestOneAtomSquarePulse:
    """One atom, ``γ = 0``: block ``k`` is ``Ω²/Ω_eff² · sin²(Ω_eff t_k/2)``."""

    @pytest.mark.parametrize("t", [None, 0.4])
    def test_every_block_is_the_detuned_rabi_formula_at_its_time(self, t: float | None) -> None:
        encoding = PulseEncoding(1, omega=OMEGA, t=t)
        end = encoding.t
        times = (0.0, 0.2 * end, 0.45 * end, 0.7 * end, end)
        feature_map = build(AtomRegister([[0.0, 0.0]]), encoding, readout_times=times)
        x = torch.linspace(-3.0, 3.0, 7, dtype=F64)[:, None]
        features = feature_map.transform(x)
        assert features.shape == (7, len(times))
        for b, value in enumerate(x[:, 0].tolist()):
            delta = math.sqrt(3.0) * OMEGA * sigmoid(value)
            expected = [rabi(OMEGA, delta, t_k) for t_k in times]
            assert features[b].tolist() == pytest.approx(expected, abs=1e-13)

    def test_the_closed_form_is_not_the_same_at_every_time(self) -> None:
        """The blocks differ by far more than the tolerance above, so it is not met by accident."""
        feature_map = build(
            AtomRegister([[0.0, 0.0]]), PulseEncoding(1, omega=OMEGA), readout_times=(0.5 * T, T)
        )
        features = feature_map.transform([[-40.0]])  # Δ ≈ 0: sin²(π/4) and sin²(π/2)
        assert features[0].tolist() == pytest.approx([0.5, 1.0], abs=1e-13)


class TestReadingAfterTheDefaultPulse:
    """
    No time after ``evolution_time``; a later one is read from a longer pulse (decided on #807).

    Program ``k`` does not depend on the encoding's ``T``, so lengthening the
    pulse to the last time reads the same programs as a shorter pulse would.
    """

    def test_five_pi_pulses_from_a_pulse_of_five(self) -> None:
        """One atom, ``γ = 0``, ``Ω = 2π``: ``ΩΔt = π`` per step, five steps of 0.5 µs."""
        omega = 2 * math.pi
        times = (0.5, 1.0, 1.5, 2.0, 2.5)
        long_map = build(
            AtomRegister([[0.0, 0.0]]),
            PulseEncoding(1, omega=omega, t=times[-1]),
            readout_times=times,
        )
        x = torch.linspace(-3.0, 3.0, 13, dtype=F64)[:, None]
        features = long_map.transform(x)
        for b, value in enumerate(x[:, 0].tolist()):
            delta = math.sqrt(3.0) * omega * sigmoid(value)
            expected = [rabi(omega, delta, t_k) for t_k in times]
            assert features[b].tolist() == pytest.approx(expected, abs=1e-13)
        # The first block is the π pulse of the default encoding, the same evolve call.
        default = build(AtomRegister([[0.0, 0.0]]), PulseEncoding(1, omega=omega))
        assert default.evolution_time == times[0]
        assert torch.equal(features[:, :1], default.transform(x))

    @pytest.mark.parametrize("ramped", [False, True])
    def test_a_longer_pulse_reads_the_same_programs(self, ramped: bool) -> None:
        """
        Interactions on: the times both maps read give the same programs and features.

        Both maps cut their drive at 0.15 and 0.2 µs into the same pieces, so
        their first two blocks come from the same :func:`evolve` calls.
        """

        def encoding(t: float) -> PulseEncoding | GlobalDrivePulseEncoding:
            return ramp(3, t=t) if ramped else PulseEncoding(3, omega=OMEGA, t=t)

        short, longer = encoding(T), encoding(3 * T)
        times, later = (0.15, 0.2), (0.15, 0.2, 0.7)
        x = inputs(4, 3)
        short_map = build(chain(3), short, readout_times=times)
        long_map = build(chain(3), longer, readout_times=later)
        assert short_map.evolution_time < 0.7 < long_map.evolution_time
        assert [p.get_config() for p in long_map.programs()[:2]] == [
            p.get_config() for p in short_map.programs()
        ]
        assert torch.equal(long_map.transform(x)[:, :6], short_map.transform(x))
        # Against the exact evolution of each program, so the agreement is not a shared error.
        for b, row in enumerate(short.detunings(x).numpy()):
            for k, program in enumerate(long_map.programs()):
                segments = drive(program) if ramped else square_program(program.t)
                expected = features_by_hand(exact_state(chain(3), segments, row, 0.0), 3)[:3]
                block = long_map.transform(x[b : b + 1])[0, 3 * k : 3 * k + 3]
                assert block.tolist() == pytest.approx(expected, abs=1e-12)
        with pytest.raises(ValueError, match="To read later, lengthen the encoding's pulse"):
            build(chain(3), short, readout_times=later)


def dephased_reference(
    register: AtomRegister,
    encoding: PulseEncoding,
    x: torch.Tensor,
    times: tuple[float, ...],
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The exact states and features at each time, square pulse: ``expm`` of ``𝓛 t_k``."""
    n = encoding.n_features
    states, features = [], []
    for row in encoding.detunings(x).numpy():
        per_time = [exact_state(register, square_program(t), row, gamma) for t in times]
        states.append(per_time)
        features.append([features_by_hand(rho, n) for rho in per_time])
    return np.array(states), np.array(features)


class TestSquarePulseWithDephasing:
    """
    Interactions on, ``γ > 0``: block ``k`` is the map of ``PulseEncoding(..., t=t_k)``.

    Both against the exact ``expm(𝓛 t_k)`` of the Lindblad generator, to the
    solver's tolerance, at the count :meth:`step_count` returns.
    """

    TOL = 1e-6
    TIMES = (0.3 * T, 0.7 * T, T)

    def test_every_block_meets_tol_and_is_the_map_of_its_program(self) -> None:
        register, gamma = chain(3), 0.5 * OMEGA
        encoding = PulseEncoding(3, omega=OMEGA)
        probe = build(
            register, encoding, gamma=gamma, n_steps=1, correlations=True, readout_times=self.TIMES
        )
        x = inputs(3, 3, seed=5)
        n = probe.step_count(x, tol=self.TOL)
        feature_map = build(
            register, encoding, gamma=gamma, n_steps=n, correlations=True, readout_times=self.TIMES
        )
        _, exact = dephased_reference(register, encoding, x, self.TIMES, gamma)
        blocks = feature_map.transform(x).reshape(3, len(self.TIMES), 6).numpy()
        assert np.abs(blocks - exact).max() <= self.TOL
        for k, t_k in enumerate(self.TIMES):
            single = build(
                register,
                PulseEncoding(3, omega=OMEGA, t=t_k),
                gamma=gamma,
                n_steps=1,
                correlations=True,
            )
            own = build(
                register,
                PulseEncoding(3, omega=OMEGA, t=t_k),
                gamma=gamma,
                n_steps=single.step_count(x, tol=self.TOL),
                correlations=True,
            )
            assert np.abs(blocks[:, k] - own.transform(x).numpy()).max() <= 2 * self.TOL
        # The blocks are far apart, so the tolerance does not hide a wrong time.
        assert np.abs(blocks[:, 0] - blocks[:, 1]).max() > 1e-2

    def test_the_state_target_meets_tol_on_every_time(self) -> None:
        register, gamma = chain(3), 0.5 * OMEGA
        encoding = PulseEncoding(3, omega=OMEGA)
        probe = build(register, encoding, gamma=gamma, n_steps=1, readout_times=self.TIMES)
        x = inputs(3, 3, seed=5)
        n = probe.step_count(x, tol=self.TOL, target="state")
        feature_map = build(register, encoding, gamma=gamma, n_steps=n, readout_times=self.TIMES)
        exact, _ = dephased_reference(register, encoding, x, self.TIMES, gamma)
        states = feature_map.states(x).numpy()
        for b in range(3):
            for k in range(len(self.TIMES)):
                difference = states[b, k] - exact[b, k]
                distance = 0.5 * np.abs(np.linalg.eigvalsh((difference + difference.conj().T) / 2))
                assert distance.sum() <= self.TOL

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize(
        ("gamma_over_omega", "fractions"),
        [
            pytest.param(2.0, (0.3, 0.65, 1.0), id="early-time-sets-it"),
            pytest.param(0.05, (0.3, 1.0), id="last-time-sets-it"),
        ],
    )
    def test_the_time_that_needs_the_most_steps_sets_the_count(
        self,
        gamma_over_omega: float,
        fractions: tuple[float, ...],
        target: Literal["features", "state"],
    ) -> None:
        """
        One atom, a pulse of ``6π/Ω`` read at ``fractions`` of it.

        At ``γ = 2Ω``, read at 30 %, 65 % and the end, the dephasing damps the
        early pieces' splitting error by the end, so the last time alone would be
        met at an eighth of the count the first needs (a sixteenth for the state),
        and the middle time alone at a quarter (an eighth): a count taken from
        either fails ``tol`` on the first block (by 60 and by 15 times).  At
        ``γ = Ω/20``, read at 30 % and the end, the error grows with the time
        instead, and a count taken from the first time only is half the last one's
        and fails ``tol`` on the last block (by 3 times: one doubling short, which
        costs at most 4).
        """
        register, gamma = AtomRegister([[0.0, 0.0]]), gamma_over_omega * OMEGA
        encoding = PulseEncoding(1, omega=OMEGA, t=6 * T)
        times = tuple(f * encoding.t for f in fractions)
        x = inputs(3, 1, seed=5)
        probe = build(register, encoding, gamma=gamma, n_steps=1, readout_times=times)
        n = probe.step_count(x, tol=self.TOL, target=target)
        feature_map = build(register, encoding, gamma=gamma, n_steps=n, readout_times=times)
        exact_states, exact = dephased_reference(register, encoding, x, times, gamma)
        if target == "features":
            blocks = feature_map.transform(x).reshape(3, len(times), 1).numpy()
            assert np.abs(blocks - exact).max() <= self.TOL
            return
        states = feature_map.states(x).numpy()
        for b in range(3):
            for k in range(len(times)):
                difference = states[b, k] - exact_states[b, k]
                distance = 0.5 * np.abs(np.linalg.eigvalsh((difference + difference.conj().T) / 2))
                assert distance.sum() <= self.TOL

    @pytest.mark.parametrize("target", ["features", "state"])
    @pytest.mark.parametrize("planted", [0, 1, 2, 3])
    def test_an_error_at_any_one_time_sets_the_count(
        self,
        planted: int,
        target: Literal["features", "state"],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        An error of the solver's form planted on one time's states alone sets the count.

        Whichever time carries it, so a count that reads a subset of the times
        fails for a time outside the subset, whatever the physics.  At ``n``
        steps the states of time ``planted`` gain ``c M / n²``, with
        ``M = |11⟩⟨11| − |00⟩⟨00|``: the form ``ρ_n = ρ + B/n²`` that
        ``step_count`` derives for the chain.  ``M`` moves ``⟨n_0⟩``,
        ``⟨n_1⟩`` and ``⟨n_0 n_1⟩`` by ``c/n²`` each, and ``½‖M‖₁ = 1``, so with
        either target the planted part of the estimate at ``R = 2n`` is a third
        of ``c/n² − c/(4n²)``, that is ``c/R²``.  ``n_u`` is the count without
        the plant, and ``c = 8 tol n_u²`` puts the plant at ``8 tol`` at
        ``n_u``, ``2 tol`` at ``2 n_u`` and ``tol/2`` at ``4 n_u``.  The
        solver's own estimate is at most ``tol`` at ``n_u`` and falls as
        ``1/n²``, so the estimate is at least ``8 tol − tol`` at ``n_u`` (and
        four times that at each halving below it, so no earlier count is
        returned), between ``2 tol − tol/4`` and ``2 tol + tol/4`` at
        ``2 n_u`` and at most ``tol/2 + tol/16`` at ``4 n_u`` (triangle
        inequality): the count is ``4 n_u``.  Each doubling divides the
        estimate by more than 3, so the doubling's guard (a fall of at least
        half) does not fire.
        """
        times = (0.3 * T, 0.55 * T, 0.8 * T, T)
        probe = build(
            chain(2),
            PulseEncoding(2, omega=OMEGA),
            gamma=0.5 * OMEGA,
            n_steps=1,
            readout_times=times,
        )
        x = inputs(3, 2, seed=5)
        unplanted = probe.step_count(x, tol=self.TOL, target=target)
        c = 8 * self.TOL * unplanted**2
        marker = torch.diag(torch.tensor([-1.0, 0.0, 0.0, 1.0], dtype=torch.complex128))
        solver = probe._evolve_with

        def with_planted_error(delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
            assert n_steps is not None
            rho = solver(delta, n_steps).clone()
            rho[:, planted] += c / n_steps**2 * marker
            return rho

        monkeypatch.setattr(probe, "_evolve_with", with_planted_error)
        assert probe.step_count(x, tol=self.TOL, target=target) == 4 * unplanted


class TestRampedPrograms:
    """
    ``GlobalDrivePulseEncoding``: one program per readout time.

    The program of ``t_k`` keeps both edges and shortens the plateau: it is
    ``GlobalDrivePulseEncoding(..., t=t_k − t_ramp)``, which lasts ``t_k`` and
    has the area ``Ω (t_k − t_ramp)``.
    """

    TIMES = (2 * T_RAMP, 0.17, 0.24, T + T_RAMP)

    def test_the_programs(self) -> None:
        encoding = ramp(2, levels=4)
        feature_map = build(chain(2), encoding, readout_times=self.TIMES)
        programs = feature_map.programs()
        assert len(programs) == len(self.TIMES)
        for program, t_k in zip(programs, self.TIMES, strict=True):
            assert isinstance(program, GlobalDrivePulseEncoding)
            assert program.t == t_k - T_RAMP
            assert program.duration == pytest.approx(t_k, rel=1e-15)
            assert program.t_ramp == T_RAMP
            assert program.n_ramp_segments == 4
            assert program.levels == 4
            assert program.omega == OMEGA
            assert program.delta_local == encoding.delta_local
        # The first is two edges without plateau; the last is the encoding's own pulse.
        assert len(drive(programs[0])) == 8
        assert programs[-1] is encoding
        assert build(chain(2), encoding).programs() == (encoding,)

    def test_a_square_pulse_program_is_the_pulse_of_that_length(self) -> None:
        encoding = PulseEncoding(2, omega=OMEGA, delta_max=20.0)
        programs = build(chain(2), encoding, readout_times=(0.1, T)).programs()
        assert isinstance(programs[0], PulseEncoding)
        assert programs[0].get_config() == {**encoding.get_config(), "t": 0.1}
        assert programs[1] is encoding

    def test_a_resonant_atom_ends_at_the_area_of_its_program(self) -> None:
        """
        ``Δ = 0`` exactly (level 0 of ``L = 2``): every ``H(t)`` commutes, ``⟨n⟩ = sin²(A/2)``.

        ``A = Ω (t_k − t_ramp)``, the area of the program of ``t_k``.  A snapshot
        of the long pulse at ``t_k`` (on its plateau) would have the area
        ``Ω (t_k − t_ramp/2)`` instead.
        """
        feature_map = build(
            AtomRegister([[0.0, 0.0]]), ramp(1, levels=2), readout_times=self.TIMES
        )
        features = feature_map.transform([[-1.0]])[0].tolist()
        expected = [math.sin(OMEGA * (t_k - T_RAMP) / 2) ** 2 for t_k in self.TIMES]
        assert features == pytest.approx(expected, abs=1e-12)
        snapshots = [math.sin(OMEGA * (t_k - T_RAMP / 2) / 2) ** 2 for t_k in self.TIMES[1:3]]
        assert min(abs(a - b) for a, b in zip(features[1:3], snapshots, strict=True)) > 0.05

    @pytest.mark.parametrize("levels", [None, 3])
    def test_every_block_is_the_map_of_its_program(self, levels: int | None) -> None:
        """
        Interactions on, ``γ = 0``.  The first block is its program bit for bit (the same
        calls); the others share the plateau, evolved in pieces: equal to rounding.
        """
        register, encoding = chain(3, 3.0), ramp(3, levels=levels)
        feature_map = build(register, encoding, correlations=True, readout_times=self.TIMES)
        x = inputs(4, 3, seed=7)
        blocks = feature_map.transform(x).reshape(4, len(self.TIMES), 6)
        states = feature_map.states(x)
        for k, program in enumerate(feature_map.programs()):
            alone = build(register, program, correlations=True)
            assert (blocks[:, k] - alone.transform(x)).abs().max().item() < 1e-12
            assert (states[:, k] - alone.states(x)).abs().max().item() < 1e-12
            if k == 0:
                assert torch.equal(blocks[:, 0], alone.transform(x))
        # Against the Lindblad generator of each program, segment by segment.
        for b, row in enumerate(encoding.detunings(x).numpy()):
            for k, program in enumerate(feature_map.programs()):
                rho = exact_state(register, drive(program), row, 0.0)
                expected = features_by_hand(rho, 3)
                assert blocks[b, k].tolist() == pytest.approx(expected, abs=1e-11)

    def test_dephased_blocks_meet_tol_against_the_generator_of_their_program(self) -> None:
        register, encoding, gamma, tol = chain(2), ramp(2), 0.5 * OMEGA, 1e-6
        x = inputs(3, 2, seed=8)
        probe = build(
            register, encoding, gamma=gamma, n_steps=1, correlations=True, readout_times=self.TIMES
        )
        n = probe.step_count(x, tol=tol)
        feature_map = build(
            register, encoding, gamma=gamma, n_steps=n, correlations=True, readout_times=self.TIMES
        )
        blocks = feature_map.transform(x).reshape(3, len(self.TIMES), 3)
        for b, row in enumerate(encoding.detunings(x).numpy()):
            for k, program in enumerate(feature_map.programs()):
                rho = exact_state(register, drive(program), row, gamma)
                expected = np.array(features_by_hand(rho, 2))
                assert np.abs(blocks[b, k].numpy() - expected).max() <= tol

    def test_refuses_a_time_shorter_than_both_edges(self) -> None:
        with pytest.raises(ValueError, match=r"readout_times\[0\] must be at least 2 \* t_ramp"):
            build(chain(2), ramp(2), readout_times=(1.9 * T_RAMP, 0.2))
        build(chain(2), ramp(2), readout_times=(2 * T_RAMP,))  # no plateau: accepted


class TestLayout:
    """Time-major blocks, each in the order of ``readout``."""

    @pytest.mark.parametrize("correlations", [False, True])
    def test_the_width(self, correlations: bool) -> None:
        feature_map = build(
            chain(4),
            PulseEncoding(4, omega=OMEGA),
            correlations=correlations,
            readout_times=(0.1, 0.2, T),
        )
        assert feature_map.n_features_out == 3 * (10 if correlations else 4)
        assert feature_map.transform(inputs(2, 4)).shape == (2, feature_map.n_features_out)

    def test_the_blocks_are_time_major_with_the_pairs_in_each(self) -> None:
        """
        Block ``k`` is ``⟨n_0⟩, ⟨n_1⟩, ⟨n_2⟩, ⟨n_0 n_1⟩, ⟨n_0 n_2⟩, ⟨n_1 n_2⟩`` at ``t_k``.

        Against ``exp(𝓛 t_k)`` of the generator and traces with Kronecker-built
        number operators; the times are given out of the blocks' natural spread,
        so a block in the wrong place or with its pairs swapped fails.
        """
        register, times = chain(3, 4.0), (0.35 * T, 0.6 * T, T)
        feature_map = build(
            register, PulseEncoding(3, omega=OMEGA), correlations=True, readout_times=times
        )
        x = inputs(2, 3, seed=9)
        features = feature_map.transform(x)
        for b, row in enumerate(PulseEncoding(3, omega=OMEGA).detunings(x).numpy()):
            expected: list[float] = []
            for t_k in times:
                expected += features_by_hand(
                    exact_state(register, square_program(t_k), row, 0.0), 3
                )
            assert features[b].tolist() == pytest.approx(expected, abs=1e-11)
        # readout of the states, flattened behind the sample axis, is transform.
        states = feature_map.states(x)
        assert torch.equal(readout(states, pairs=True).flatten(start_dim=1), features)

    def test_the_exact_detection_error_reads_every_block(self) -> None:
        """
        Without shots, ``(p01, p10)`` acts on each time's block as on a single readout:
        ``p01 + c ⟨n_i⟩`` and ``p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩``.
        """
        p01, p10 = 0.03, 0.09
        c = 1 - p01 - p10
        register, times = chain(3, 4.0), (0.35 * T, 0.6 * T, T)
        settings: dict[str, Any] = {"correlations": True, "readout_times": times}
        clean = build(register, PulseEncoding(3, omega=OMEGA), **settings)
        noisy = build(
            register, PulseEncoding(3, omega=OMEGA), readout_error=(p01, p10), **settings
        )
        x = inputs(2, 3, seed=16)
        exact = clean.transform(x).reshape(2, len(times), 6)
        read = noisy.transform(x).reshape(2, len(times), 6)
        for b in range(2):
            for k in range(len(times)):
                n = exact[b, k].tolist()
                expected = [p01 + c * n[i] for i in range(3)]
                for column, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], start=3):
                    expected.append(p01**2 + p01 * c * (n[i] + n[j]) + c**2 * n[column])
                assert read[b, k].tolist() == pytest.approx(expected, abs=1e-15)


class TestSolverSteps:
    """No step is longer than ``T/n_steps`` at any readout time, as without them."""

    @pytest.mark.parametrize(
        "encoding",
        [
            pytest.param(PulseEncoding(2, omega=OMEGA), id="square"),
            pytest.param(ramp(2), id="ramp"),
        ],
    )
    @pytest.mark.parametrize("n_steps", [7, 40])
    def test_every_step(
        self,
        encoding: PulseEncoding | GlobalDrivePulseEncoding,
        n_steps: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[tuple[float, int]] = []
        solver = feature_map_module.evolve

        def spy(hamiltonian: torch.Tensor, t: float, **kwargs: Any) -> torch.Tensor:
            calls.append((t, kwargs["n_steps"]))
            return solver(hamiltonian, t, **kwargs)

        monkeypatch.setattr(feature_map_module, "evolve", spy)
        times = (
            (0.11, 0.16, 0.17, 0.2)
            if isinstance(encoding, GlobalDrivePulseEncoding)
            else (
                0.01,
                0.1,
                0.13,
                T,
            )
        )
        feature_map = build(
            chain(2), encoding, gamma=0.3 * OMEGA, n_steps=n_steps, readout_times=times
        )
        feature_map.transform(inputs(2, 2))
        assert calls
        for t, steps in calls:
            assert t / steps <= encoding.t / n_steps * (1 + 1e-15), (t, steps)
        # The square pulse is evolved once, cut at the readout times.
        if isinstance(encoding, PulseEncoding):
            assert sum(t for t, _ in calls) == pytest.approx(T, rel=1e-15)


class TestShots:
    """``S`` bitstrings per time and sample, independent between the times."""

    TIMES = (0.3 * T, 0.6 * T, T)

    def by_hand(
        self,
        feature_map: RydbergFeatureMap,
        x: torch.Tensor,
        shots: int,
        seed: int,
        readout_error: tuple[float, float] | None,
    ) -> torch.Tensor:
        """
        The documented order: the bitstrings of every sample, time by time within it,
        then (with a detection error) one ``torch.rand((S, N))`` per sample and time.
        """
        generator = torch.Generator().manual_seed(seed)
        n = feature_map.n_features_in
        populations = feature_map.states(x).diagonal(dim1=-2, dim2=-1).real.clamp(min=0.0)
        drawn = [
            [torch.multinomial(p, shots, replacement=True, generator=generator) for p in row]
            for row in populations
        ]
        rows = []
        for per_time in drawn:
            row: list[float] = []
            for outcomes in per_time:
                index = outcomes.sort().values
                bits = torch.stack([(index >> (n - 1 - i)) & 1 for i in range(n)], dim=1)
                if readout_error is None:
                    read = bits.bool()
                else:
                    p01, p10 = readout_error
                    u = torch.rand((shots, n), generator=generator, dtype=F64)
                    read = torch.where(bits == 1, u >= p10, u < p01)
                counts = [int(read[:, i].sum()) for i in range(n)]
                counts += [
                    int((read[:, i] & read[:, j]).sum()) for i in range(n) for j in range(i + 1, n)
                ]
                row += [count / shots for count in counts]
            rows.append(row)
        return torch.tensor(rows, dtype=F64)

    @pytest.mark.parametrize("readout_error", [None, (0.03, 0.09)])
    def test_the_draws_in_the_documented_order(
        self, readout_error: tuple[float, float] | None
    ) -> None:
        feature_map = build(
            chain(3),
            PulseEncoding(3, omega=OMEGA),
            correlations=True,
            readout_error=readout_error,
            readout_times=self.TIMES,
        )
        x = inputs(4, 3, seed=10)
        estimates = feature_map.transform(x, shots=60, generator=torch.Generator().manual_seed(3))
        assert torch.equal(estimates, self.by_hand(feature_map, x, 60, 3, readout_error))

    def test_the_times_are_drawn_independently_with_the_binomial_spread(self) -> None:
        """
        2000 copies of one input: per time, mean ``p_k`` and variance ``p_k (1 − p_k)/S``;
        between two times, no correlation (snapshots of one bitstring would give 1).
        """
        shots, n_samples = 25, 2000
        feature_map = build(
            AtomRegister([[0.0, 0.0]]), PulseEncoding(1, omega=OMEGA), readout_times=(0.4 * T, T)
        )
        x = torch.full((n_samples, 1), -0.5, dtype=F64)
        exact = feature_map.transform(x[:1])[0]
        estimates = feature_map.transform(
            x, shots=shots, generator=torch.Generator().manual_seed(12)
        )
        for k in range(2):
            p = exact[k].item()
            spread = p * (1 - p) / shots
            assert abs(estimates[:, k].mean().item() - p) < 4 * math.sqrt(spread / n_samples)
            assert estimates[:, k].var().item() == pytest.approx(spread, rel=0.15)
        correlation = np.corrcoef(estimates[:, 0].numpy(), estimates[:, 1].numpy())[0, 1]
        assert abs(correlation) < 4 / math.sqrt(n_samples)

    def test_chunking(self) -> None:
        """Shots the same bit for bit in every chunking, exact features to rounding."""
        feature_map = build(
            chain(3),
            ramp(3),
            gamma=0.4 * OMEGA,
            n_steps=16,
            correlations=True,
            readout_times=(0.12, 0.2, T + T_RAMP),
        )
        x = inputs(7, 3, seed=11)
        whole = feature_map.transform(x, chunk_size=7)
        states = feature_map.states(x, chunk_size=7)
        shots = feature_map.transform(
            x, shots=50, generator=torch.Generator().manual_seed(2), chunk_size=7
        )
        for chunk_size in (1, 3, None):
            chunked = feature_map.transform(x, chunk_size=chunk_size)
            assert (chunked - whole).abs().max().item() <= 1e-12
            assert (feature_map.states(x, chunk_size=chunk_size) - states).abs().max() <= 1e-12
            again = feature_map.transform(
                x, shots=50, generator=torch.Generator().manual_seed(2), chunk_size=chunk_size
            )
            assert torch.equal(again, shots)

    def test_the_jitter_realisations_are_shared_by_every_time(self) -> None:
        """Block ``k`` is the mean over the drawn registers of the maps without jitter."""
        settings: dict[str, Any] = {"correlations": True, "readout_times": self.TIMES}
        jitter = {"position_jitter": 0.5, "jitter_samples": 3, "jitter_seed": 4}
        jittered = build(chain(2), PulseEncoding(2, omega=OMEGA), **settings, **jitter)
        single = build(chain(2), PulseEncoding(2, omega=OMEGA), correlations=True, **jitter)
        drawn = jittered._jitter_registers
        assert [r.positions.tolist() for r in drawn] == [
            r.positions.tolist() for r in single._jitter_registers
        ]
        x = inputs(3, 2, seed=13)
        maps = [build(r, PulseEncoding(2, omega=OMEGA), **settings) for r in drawn]
        expected = sum(m.transform(x) for m in maps) / 3
        assert (jittered.transform(x) - expected).abs().max().item() < 1e-14


class TestConfig:
    TIMES = (0.12, 0.2, T + T_RAMP)

    def test_records_the_times_and_rebuilds_the_map_through_json(self) -> None:
        feature_map = build(
            chain(2),
            ramp(2),
            gamma=0.5 * OMEGA,
            n_steps=12,
            correlations=True,
            readout_times=list(self.TIMES),
        )
        config = feature_map.get_config()
        assert config["readout_times"] == list(self.TIMES)
        rebuilt = RydbergFeatureMap(**json.loads(json.dumps(config)))
        assert rebuilt.get_config() == config
        x = inputs(3, 2, seed=14)
        assert torch.equal(rebuilt.transform(x), feature_map.transform(x))
        assert torch.equal(rebuilt.states(x), feature_map.states(x))
        assert "readout_times=(0.12, 0.2, 0.3003)" in repr(feature_map)

    def test_a_map_without_times_records_todays_config(self) -> None:
        """No key at ``None``: today's config, and with it the records built from it."""
        config = build(chain(2), PulseEncoding(2, omega=OMEGA)).get_config()
        assert "readout_times" not in config
        assert RydbergFeatureMap(**config).readout_times is None

    def test_another_time_gives_other_features(self) -> None:
        x = inputs(3, 2, seed=15)
        first = build(chain(2), PulseEncoding(2, omega=OMEGA), readout_times=(0.1, T))
        second = build(chain(2), PulseEncoding(2, omega=OMEGA), readout_times=(0.11, T))
        assert (first.transform(x) - second.transform(x))[:, :2].abs().max().item() > 1e-3
        # The pulse is cut elsewhere, which moves the block of T by rounding only.
        assert (first.transform(x) - second.transform(x))[:, 2:].abs().max().item() < 1e-14


class TestDeviceLimits:
    """Every program is checked as the encoding is: its ``device_violations``."""

    def test_each_program_against_aquila(self) -> None:
        # 4.03 µs in all: the encoding breaks Aquila's 4 µs, a program of 3.9 µs does not.
        encoding = ramp(2, t=3.98)
        feature_map = build(chain(2), encoding, readout_times=(3.9, encoding.duration))
        first, last = feature_map.programs()
        assert isinstance(first, GlobalDrivePulseEncoding)
        assert isinstance(last, GlobalDrivePulseEncoding)
        assert first.device_violations(AQUILA_LIMITS) == []
        assert [v.split(":")[0] for v in last.device_violations(AQUILA_LIMITS)] == ["duration_max"]

    def test_a_shorter_program_breaks_no_limit_its_encoding_keeps_but_the_step(self) -> None:
        """
        Ω, ``Δ_local`` and the edges are the encoding's; only the plateau is shorter.

        The edges of 0.03 µs at Ω = 15 rad/µs break the slew (500 rad/µs²) and the step
        bound (0.05 µs) in every program.  The plateaus ``t_k − 2 t_ramp`` are 0.08, 0.24
        and 0.47 µs, and add nothing; at ``t_k = 0.1`` µs it is 0.04 µs, which breaks the
        step bound too (#836), where the encoding's plateau does not.
        """
        encoding = ramp(2, t_ramp=0.03, n_ramp_segments=2, omega=15.0, t=0.5)
        feature_map = build(chain(2), encoding, readout_times=(0.14, 0.3, encoding.duration))
        expected = encoding.device_violations(AQUILA_LIMITS)
        assert expected == [
            "omega_slew_max: Ω / t_ramp = 500 rad/µs² exceeds 400 rad/µs²",
            "min_time_step: t_ramp = 0.03 µs is below 0.05 µs",
        ]
        for program in feature_map.programs():
            assert isinstance(program, GlobalDrivePulseEncoding)
            assert program.device_violations(AQUILA_LIMITS) == expected
        first = build(chain(2), encoding, readout_times=(0.1, encoding.duration)).programs()[0]
        assert isinstance(first, GlobalDrivePulseEncoding)
        assert first.device_violations(AQUILA_LIMITS) == [
            *expected,
            "min_time_step: T − t_ramp = 0.04 µs is below 0.05 µs",
        ]

    def test_a_plateau_of_the_bound_on_paper_passes_through_float_rounding(self) -> None:
        """
        ``t_k = 0.15`` µs at ``t_ramp = 0.05`` µs: a plateau of 0.05 µs on paper (#849).

        The program's ``T = 0.15 − 0.05`` rounds to ``0.09999999999999999`` and its plateau
        to ``0.04999999999999999``, two ulps below the bound, while the device runs its
        points 0, 50, 100 and 150 ns apart.  It passes, within the allowance of ``10⁻¹²``;
        ``t_k = 0.1499`` µs, a plateau of 0.0499 µs, does not.
        """
        encoding = ramp(2, omega=10.0, t_ramp=0.05, n_ramp_segments=2, t=0.15)

        def programs(times: tuple[float, ...]) -> list[GlobalDrivePulseEncoding]:
            found = build(chain(2), encoding, readout_times=times).programs()
            assert all(isinstance(program, GlobalDrivePulseEncoding) for program in found)
            return [p for p in found if isinstance(p, GlobalDrivePulseEncoding)]

        on_paper = programs((0.1, 0.15, 0.2))
        assert on_paper[1].t - on_paper[1].t_ramp == 0.05 - 2 * math.ulp(0.04)
        assert [program.device_violations(AQUILA_LIMITS) for program in on_paper] == [[], [], []]
        short = programs((0.1, 0.1499, 0.2))
        assert [program.device_violations(AQUILA_LIMITS) for program in short] == [
            [],
            ["min_time_step: T − t_ramp = 0.0499 µs is below 0.05 µs"],
            [],
        ]


class TestValidation:
    @pytest.mark.parametrize(
        ("times", "message"),
        [
            ((), r"readout_times must hold at least one time"),
            ((0.1, 0.1), r"readout_times must be strictly increasing"),
            ((0.2, 0.1), r"readout_times must be strictly increasing"),
            ((-0.1, 0.1), r"readout_times\[0\] must be a finite number >= 0"),
            ((0.1, math.nan), r"readout_times\[1\] must be a finite number >= 0"),
            ((0.1, math.inf), r"readout_times\[1\] must be a finite number >= 0"),
            ((True,), r"readout_times\[0\] must be a finite number >= 0"),
            (("0.1",), r"readout_times\[0\] must be a finite number >= 0"),
            ((torch.tensor(0.1),), r"readout_times\[0\] must be a finite number >= 0"),
            ((0.1, 1.01 * T), r"readout_times\[1\] must be at most the evolution time"),
        ],
    )
    def test_rejects(self, times: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            build(chain(2), PulseEncoding(2, omega=OMEGA), readout_times=times)

    @pytest.mark.parametrize("times", [0.1, "0.1", torch.tensor([0.1]), {0.1}])
    def test_rejects_anything_but_a_tuple_or_list(self, times: Any) -> None:
        with pytest.raises(TypeError, match="readout_times must be None, a tuple or a list"):
            build(chain(2), PulseEncoding(2, omega=OMEGA), readout_times=times)

    def test_a_ramped_evolution_time_is_its_whole_pulse(self) -> None:
        encoding = ramp(2)
        build(chain(2), encoding, readout_times=(encoding.duration,))
        with pytest.raises(ValueError, match="must be at most the evolution time"):
            build(chain(2), encoding, readout_times=(math.nextafter(encoding.duration, 1.0),))
