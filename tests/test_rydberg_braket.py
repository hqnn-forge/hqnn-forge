"""
tests/test_rydberg_braket.py
============================
``to_braket_ahs`` and ``features_from_braket_ahs`` (#822): the feature map's
programs in the Braket SDK's format, and the solver cross-checked against the
SDK's local simulator ``braket_ahs``, which reads the device's own program
format and shares no code with ``hqnn_forge``.

What each expected value comes from
-----------------------------------
* **The program** (``TestProgram``): SI values typed in or computed here
  from the encoding's settings, the pattern from the level formula
  ``round(σ(x)(L − 1))/(L − 1)`` with ``math.exp``, and the positions from the
  SDK's own ``AtomArrangement.discretize``.
* **The measurement convention** (``TestConvention``): the closed form of a
  resonant atom, ``⟨n⟩ = sin²(A/2)`` for the pulse area ``A = ΩT`` of any
  ramp, so a π pulse leaves it in ``|r⟩`` and a 2π pulse in ``|g⟩``.  The raw
  ``post_sequence`` bits of the local simulator are asserted, before any
  reading of ours: 0 after the π pulse, 1 after the 2π pulse.
* **Reading back** (``TestReadBack``): shots written by hand, with the
  features counted by hand.
* **The cross-check** (``TestCrossCheck``): the features of the local
  simulator's shots against :meth:`RydbergFeatureMap.transform`, for 1 to 4
  atoms on the chain and on the ``2 × 2`` grid, with and without
  interactions, at ``γ = 0``.

The bound of the cross-check
----------------------------
A feature ``F̂`` of ``S`` shots is a mean of ``S`` Bernoulli variables of mean
``F``, the simulator's exact feature, with standard error
``√(F(1 − F)/S)``.  It is compared with the map's feature ``F_map``::

    |F̂ − F_map| <= Z · √(F_map (1 − F_map) / S) + SYSTEMATIC

with ``Z = 5`` and ``S = SHOTS = 10⁴``, so the statistical part is at most
``5 / (2 · 100) = 0.025``.  ``SYSTEMATIC`` is the allowance for ``F − F_map``,
the two programs' exact features against each other:

* **The map's segments.**  The map evolves each edge as ``N_RAMP_SEGMENTS``
  constant segments, the simulator the linear ramp; the error is of second
  order in ``1/n`` (``GlobalDrivePulseEncoding``).  Each case estimates it as
  ``|F(n) − F(2n)| · 4/3`` and asserts it below ``SEGMENT_CAP = 1e-4``.
* **The simulator's integrator.**  An implicit Runge–Kutta method on 1000
  time points with the Hamiltonian of each step's start.  Its state was
  compared, outside this suite (its solver is private API), with the map at
  256 segments per edge for 1, 2 and 4 atoms on the chain at 6 µm: the
  features differ by at most ``1.8e-6``.
* **Interactions off.**  The simulator always interacts (it refuses a
  coefficient of 0), so a map with ``interactions=False`` is compared on a
  register ``WIDE`` = 30 µm apart, where ``V/Ω = 5.9e-4``.  Each such case
  asserts ``|F_map(interactions=True) − F_map(interactions=False)|`` below
  ``RESIDUAL_CAP = 2e-3`` on that register.

``SYSTEMATIC = SEGMENT_CAP + 1e-5 + RESIDUAL_CAP`` (the middle term five
times the integrator's measured difference) is ``2.11e-3``, a twelfth of the
statistical part at ``F = ½``.  The simulator's shots come from NumPy's
global generator, seeded per run (``simulate``), so the comparison is
repeatable.

**The test has power.**  A single atom sees ``Δ`` only through ``Δ²``, so the
sign of the local detuning shows only with interactions:
``test_a_flipped_detuning_sign_is_rejected`` builds the map's states with
``−Δ_i`` and asserts that the simulator's features are ten bounds away from
them, and ``TestConvention`` would fail with the bits read the other way.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from hqnn_forge.rydberg import (
    DEFAULT_C6,
    AtomRegister,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    evolve,
    features_from_braket_ahs,
    readout,
    rydberg_hamiltonian,
    to_braket_ahs,
)

# The braket extra; every CI job installs it (the lowest-floors job at its
# floor), and the SDK is pure Python with no interpreter-specific wheels, so
# no may_skip: a skip in CI means the cross-check stopped running.
pytest.importorskip("braket.ahs")
from braket.ahs import AtomArrangement
from braket.ahs.atom_arrangement import SiteType
from braket.devices import LocalSimulator
from braket.tasks.analog_hamiltonian_simulation_quantum_task_result import (
    AnalogHamiltonianSimulationShotStatus,
    ShotResult,
)

#: The reference Rabi frequency of the model page, 2π × 2 MHz, in rad/µs.
OMEGA = 4 * math.pi
#: Aquila's shortest edge at OMEGA, ``Ω/250`` rounded up, in µs.
T_RAMP = 0.0503
N_RAMP_SEGMENTS = 32
SHOTS = 10_000
Z = 5.0
SEGMENT_CAP = 1e-4
RESIDUAL_CAP = 2e-3
SYSTEMATIC = SEGMENT_CAP + 1e-5 + RESIDUAL_CAP
#: A spacing on the 0.01 µm grid, so the export moves no atom; ``V/Ω = 9.2``.
NEAR = 6.0
#: The ``2 × 2`` grid's spacing, ``V/Ω = 3.6`` and ``V/8`` on the diagonal.
GRID = 7.0
#: Atoms this far apart interact with ``V/Ω = 5.9e-4``.
WIDE = 30.0
#: rad/µs · µm⁶ to rad/s · m⁶.
C6_TO_SI = 1e-30


def encoding(
    n: int, *, levels: int | None = None, n_ramp_segments: int = N_RAMP_SEGMENTS, **kwargs: Any
) -> GlobalDrivePulseEncoding:
    return GlobalDrivePulseEncoding(
        n,
        omega=OMEGA,
        levels=levels,
        t_ramp=T_RAMP,
        n_ramp_segments=n_ramp_segments,
        **kwargs,
    )


def feature_map(register: AtomRegister, **kwargs: Any) -> RydbergFeatureMap:
    kwargs.setdefault("encoding", encoding(register.n_atoms))
    kwargs.setdefault("gamma", 0.0)
    kwargs.setdefault("c6", DEFAULT_C6)
    return RydbergFeatureMap(register, **kwargs)


def export(fm: RydbergFeatureMap, X: Any) -> list[list[Any]]:
    """``to_braket_ahs`` with its warning about Aquila's local detuning silenced."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the exported programs break")
        return to_braket_ahs(fm, X)


def simulate(program: Any, c6: float, seed: int, shots: int = SHOTS) -> Any:
    """The local simulator's result, its shots drawn from NumPy's global generator at ``seed``."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return (
            LocalSimulator("braket_ahs")
            .run(program, shots=shots, rydberg_interaction_coef=c6 * C6_TO_SI)
            .result()
        )
    finally:
        np.random.set_state(state)


def ir(program: Any) -> dict[str, Any]:
    """The program's IR as plain JSON data, for comparing two programs."""
    return json.loads(program.to_ir().json())


def logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class TestProgram:
    """The exported program against values computed here from the settings."""

    X = [[-1.3, 0.2, 2.5]]

    def test_the_drive_is_the_trapezoid_in_si_units(self) -> None:
        fm = feature_map(AtomRegister.chain(3, NEAR))
        (program,) = export(fm, self.X)[0]
        drive, local = program.hamiltonian.terms
        t = math.pi / OMEGA  # T = π/Ω = 0.25 µs
        amplitude = drive.amplitude.time_series
        assert amplitude.times() == pytest.approx(
            [0.0, T_RAMP * 1e-6, t * 1e-6, (t + T_RAMP) * 1e-6], rel=1e-15, abs=0
        )
        assert amplitude.values() == pytest.approx(
            [0.0, OMEGA * 1e6, OMEGA * 1e6, 0.0], rel=1e-15, abs=0
        )
        # ∫Ω dt of the piecewise-linear series is the pulse area ΩT = π.
        times, values = amplitude.times(), amplitude.values()
        area = sum(
            (times[k + 1] - times[k]) * (values[k + 1] + values[k]) / 2
            for k in range(len(times) - 1)
        )
        assert area == pytest.approx(math.pi, rel=1e-14)
        for flat in (drive.phase.time_series, drive.detuning.time_series):
            assert flat.times() == pytest.approx([0.0, (t + T_RAMP) * 1e-6], rel=1e-15, abs=0)
            assert flat.values() == [0.0, 0.0]
        detuning = local.magnitude.time_series
        delta_local = math.sqrt(3) * OMEGA * 1e6  # the default √3 Ω, in rad/s
        assert detuning.times() == pytest.approx([0.0, (t + T_RAMP) * 1e-6], rel=1e-15, abs=0)
        assert detuning.values() == pytest.approx([delta_local, delta_local], rel=1e-15)

    def test_a_triangle_has_no_plateau(self) -> None:
        fm = feature_map(AtomRegister.chain(1, NEAR), encoding=encoding(1, t=T_RAMP))
        (program,) = export(fm, [[0.0]])[0]
        amplitude = program.hamiltonian.terms[0].amplitude.time_series
        assert amplitude.times() == pytest.approx(
            [0.0, T_RAMP * 1e-6, 2 * T_RAMP * 1e-6], rel=1e-15, abs=0
        )
        assert amplitude.values() == pytest.approx([0.0, OMEGA * 1e6, 0.0], rel=1e-15, abs=0)

    @pytest.mark.parametrize("levels", [None, 2, 5])
    def test_the_pattern_is_the_maps(self, levels: int | None) -> None:
        fm = feature_map(AtomRegister.chain(3, NEAR), encoding=encoding(3, levels=levels))
        X = [[-1.3, 0.2, 2.5], [0.0, -0.1, 40.0]]
        programs = export(fm, X)
        for row, x in zip(programs, X, strict=True):
            expected = [logistic(v) for v in x]
            if levels is not None:
                expected = [round(h * (levels - 1)) / (levels - 1) for h in expected]
            pattern = row[0].hamiltonian.terms[1].magnitude.pattern.series
            assert [float(h) for h in pattern] == pytest.approx(expected, rel=1e-15, abs=1e-16)
            assert all(0 <= h <= 1 for h in pattern)

    def test_positions_are_rounded_as_the_sdk_discretizes(self) -> None:
        positions = [[0.0, 0.0], [5.923456, 0.0], [11.846911, 4.0037], [0.004999, -3.141592]]
        fm = feature_map(AtomRegister(positions), encoding=encoding(4))
        (program,) = export(fm, [[0.0] * 4])[0]
        sites = [site.coordinate for site in program.register]
        # Typed in: each coordinate to the nearest 0.01 µm, in m.
        assert sites == [
            (Decimal("0E-8"), Decimal("0E-8")),
            (Decimal("592E-8"), Decimal("0E-8")),
            (Decimal("1185E-8"), Decimal("400E-8")),
            (Decimal("0E-8"), Decimal("-314E-8")),
        ]
        # The SDK's own discretize, on the unrounded positions in m, agrees and
        # leaves the exported ones unchanged.
        properties = SimpleNamespace(
            lattice=SimpleNamespace(geometry=SimpleNamespace(positionResolution=Decimal("1E-8")))
        )
        raw = AtomArrangement()
        for x, y in positions:
            raw.add((x * 1e-6, y * 1e-6))
        discretized = [site.coordinate for site in raw.discretize(properties)]
        assert discretized == sites
        assert [site.coordinate for site in program.register.discretize(properties)] == sites
        assert all(site.site_type == SiteType.FILLED for site in program.register)

    def test_one_program_per_sample_and_readout_time(self) -> None:
        times = (2 * T_RAMP, 0.2, 0.25 + T_RAMP)
        fm = feature_map(AtomRegister.chain(2, NEAR), readout_times=times)
        programs = export(fm, [[0.0, 1.0], [2.0, -1.0], [0.5, 0.5]])
        assert [len(row) for row in programs] == [3, 3, 3]
        for row in programs:
            for program, t_k in zip(row, times, strict=True):
                drive, local = program.hamiltonian.terms
                amplitude = drive.amplitude.time_series
                # Both edges kept, the plateau shortened: the program lasts t_k.
                assert amplitude.times()[-1] == pytest.approx(t_k * 1e-6, rel=1e-14)
                assert amplitude.times()[1] == pytest.approx(T_RAMP * 1e-6, rel=1e-15)
                assert amplitude.times()[-2] == pytest.approx((t_k - T_RAMP) * 1e-6, rel=1e-14)
                assert local.magnitude.time_series.times()[-1] == amplitude.times()[-1]
        # The first time is the two edges alone: a triangle.
        assert len(programs[0][0].hamiltonian.terms[0].amplitude.time_series.times()) == 3

    def test_device_settings_do_not_enter_the_program(self) -> None:
        register = AtomRegister.chain(3, NEAR)
        X = [[-1.3, 0.2, 2.5]]
        plain = ir(export(feature_map(register), X)[0][0])
        modelled = feature_map(
            register,
            gamma=0.3,
            n_steps=50,
            interactions=False,
            correlations=True,
            readout_error=(0.01, 0.08),
            position_jitter=0.2,
            jitter_samples=4,
            jitter_seed=7,
        )
        assert ir(export(modelled, X)[0][0]) == plain
        assert ir(export(feature_map(register, c6=DEFAULT_C6 / 2), X)[0][0]) == plain

    def test_the_ir_holds_every_site_and_the_pattern(self) -> None:
        fm = feature_map(AtomRegister.grid(2, 2, GRID), encoding=encoding(4, levels=3))
        data = ir(export(fm, [[-3.0, 0.0, 3.0, 0.5]])[0][0])
        assert data["setup"]["ahs_register"]["filling"] == [1, 1, 1, 1]
        assert len(data["hamiltonian"]["drivingFields"]) == 1
        (local,) = data["hamiltonian"]["localDetuning"]
        assert [float(h) for h in local["magnitude"]["pattern"]] == [0.0, 0.5, 1.0, 0.5]

    def test_the_c6_conversion(self) -> None:
        # 2π · 862 690 rad/µs · µm⁶ in rad/s · m⁶, and its distance from the SDK's 5.42e-24.
        assert DEFAULT_C6 * C6_TO_SI == pytest.approx(2 * math.pi * 862_690e-30, rel=1e-15)
        assert DEFAULT_C6 * C6_TO_SI / 5.42e-24 - 1 == pytest.approx(8.1e-5, abs=0.05e-5)


class TestRefusalsAndWarnings:
    def test_a_square_pulse_is_refused(self) -> None:
        fm = RydbergFeatureMap(
            AtomRegister.chain(2, NEAR), PulseEncoding(2, omega=OMEGA), c6=DEFAULT_C6, gamma=0.0
        )
        with pytest.raises(TypeError, match="GlobalDrivePulseEncoding with t_ramp > 0"):
            to_braket_ahs(fm, [[0.0, 0.0]])

    def test_a_drive_without_ramp_is_refused(self) -> None:
        unramped = GlobalDrivePulseEncoding(2, omega=OMEGA, levels=None, t_ramp=0.0)
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=unramped)
        with pytest.raises(ValueError, match="t_ramp > 0"):
            to_braket_ahs(fm, [[0.0, 0.0]])

    def test_not_a_feature_map(self) -> None:
        with pytest.raises(TypeError, match="RydbergFeatureMap"):
            to_braket_ahs("map", [[0.0]])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="RydbergFeatureMap"):
            features_from_braket_ahs("map", [[]])  # type: ignore[arg-type]

    def test_the_inputs_are_validated(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR))
        with pytest.raises(ValueError, match=r"shape \(n_samples, 2\)"):
            to_braket_ahs(fm, [[0.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="NaN"):
            to_braket_ahs(fm, [[0.0, math.nan]])

    def test_every_broken_rule_of_the_local_detuning_is_named(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR))
        with pytest.warns(UserWarning, match="the exported programs break") as record:
            to_braket_ahs(fm, [[0.0, 0.0]])
        (warning,) = record
        message = str(warning.message)
        assert "start and end at 0" in message
        assert "values <= 0" in message
        assert "magnitude" not in message  # √3 Ω = 21.8 rad/µs is within 125
        assert warning.filename == __file__  # attributed to the caller
        large = feature_map(AtomRegister.chain(2, NEAR), encoding=encoding(2, delta_local=130.0))
        with pytest.warns(UserWarning, match=r"magnitude <= 125 rad/µs: \|Δ_local\| = 130"):
            to_braket_ahs(large, [[0.0, 0.0]])

    def test_without_the_sdk_the_error_names_the_extra(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "braket.ahs", None)
        fm = feature_map(AtomRegister.chain(1, NEAR))
        with pytest.raises(ImportError, match=r"\.\[braket\]"):
            to_braket_ahs(fm, [[0.0]])


def shot(pre: list[int], post: list[int], status: str = "Success") -> ShotResult:
    return ShotResult(AnalogHamiltonianSimulationShotStatus(status), np.array(pre), np.array(post))


def result(*shots: ShotResult) -> SimpleNamespace:
    return SimpleNamespace(measurements=list(shots))


class TestReadBack:
    """Shots written by hand; every expected feature counted by hand."""

    def test_post_zero_is_rydberg(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR), correlations=True)
        shots = [shot([1, 1], [0, 1])] * 3 + [shot([1, 1], [0, 0])] + [shot([1, 1], [1, 1])] * 4
        features = features_from_braket_ahs(fm, [[result(*shots)]])
        # atom 0 in |r⟩ in 4 of 8 shots, atom 1 in 1, both in 1.
        assert features.dtype == torch.float64
        assert features.tolist() == [[0.5, 0.125, 0.125]]

    def test_pairs_in_the_maps_order(self) -> None:
        fm = feature_map(AtomRegister.chain(3, NEAR), correlations=True)
        # b = 1 − post: (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)
        posts = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 0]]
        features = features_from_braket_ahs(fm, [[result(*(shot([1] * 3, p) for p in posts))]])
        # ⟨n_0⟩, ⟨n_1⟩, ⟨n_2⟩, then (0,1), (0,2), (1,2)
        assert features.tolist() == [[0.75, 0.75, 0.75, 0.5, 0.5, 0.5]]
        posts = [[0, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 1]]
        features = features_from_braket_ahs(fm, [[result(*(shot([1] * 3, p) for p in posts))]])
        assert features.tolist() == [[0.75, 0.5, 0.25, 0.5, 0.25, 0.0]]

    def test_erasures_and_failed_shots_are_dropped(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR))
        shots = [
            shot([1, 1], [0, 1]),
            shot([1, 1], [1, 1]),
            shot([1, 0], [0, 0]),  # site 1 empty: its 0 is not |r⟩
            shot([0, 1], [0, 1]),
            shot([1, 1], [0, 0], status="Partial Success"),
            shot([1, 1], [0, 0], status="Failure"),
            ShotResult(AnalogHamiltonianSimulationShotStatus.SUCCESS, None, None),
        ]
        assert features_from_braket_ahs(fm, [[result(*shots)]]).tolist() == [[0.5, 0.0]]

    def test_a_program_with_no_shot_left_is_an_error(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR))
        good = result(shot([1, 1], [1, 1]))
        empty = result(shot([1, 0], [0, 0]), shot([1, 1], [0, 0], status="Failure"))
        with pytest.raises(ValueError, match=r"results\[1\]\[0\] has no shot left"):
            features_from_braket_ahs(fm, [[good], [empty]])

    def test_readout_times_are_time_major(self) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR), readout_times=(0.2, 0.25 + T_RAMP))
        early = result(shot([1, 1], [0, 1]), shot([1, 1], [1, 1]))
        late = result(shot([1, 1], [1, 0]))
        features = features_from_braket_ahs(fm, [[early, late], [late, early]])
        assert features.tolist() == [[0.5, 0.0, 0.0, 1.0], [0.0, 1.0, 0.5, 0.0]]

    @pytest.mark.parametrize(
        ("results", "match"),
        [
            ([], "at least one sample"),
            ([[]], "one sequence of 1 results"),
            ([[result(), result()]], "one sequence of 1 results"),
            ([[result(shot([1, 1, 1], [1, 1, 1]))]], r"one bit, 0 or 1, per atom \(2\)"),
            ([[result(shot([1, 1], [1, 2]))]], r"one bit, 0 or 1, per atom \(2\)"),
        ],
    )
    def test_malformed_results_are_refused(self, results: Any, match: str) -> None:
        fm = feature_map(AtomRegister.chain(2, NEAR))
        with pytest.raises(ValueError, match=match):
            features_from_braket_ahs(fm, results)


class TestConvention:
    """The local simulator's bits on two closed forms, before any reading of ours."""

    @pytest.mark.parametrize(("area", "rydberg"), [(math.pi, True), (2 * math.pi, False)])
    def test_a_resonant_atom(self, area: float, rydberg: bool) -> None:
        # ⟨n⟩ = sin²(A/2) for any ramp: 1 after a π pulse, 0 after a 2π pulse.
        enc = encoding(1, levels=2, t=area / OMEGA)
        fm = feature_map(AtomRegister.chain(1, NEAR), encoding=enc)
        X = [[-3.0]]  # level 0: h = 0, Δ = 0
        (program,) = export(fm, X)[0]
        res = simulate(program, fm.c6, seed=0, shots=200)
        posts = {int(s.post_sequence[0]) for s in res.measurements}
        assert {int(s.pre_sequence[0]) for s in res.measurements} == {1}
        assert posts == ({0} if rydberg else {1})  # post 0 is |r⟩
        expected = 1.0 if rydberg else 0.0
        assert features_from_braket_ahs(fm, [[res]]).tolist() == [[expected]]
        assert fm.transform(X)[0, 0].item() == pytest.approx(expected, abs=1e-12)


def bound(map_features: torch.Tensor, shots: int = SHOTS) -> torch.Tensor:
    return Z * torch.sqrt(map_features * (1 - map_features) / shots) + SYSTEMATIC


def segment_error(fm: RydbergFeatureMap, X: torch.Tensor) -> float:
    """``|F(n) − F(2n)| · 4/3``, the second-order estimate of the map's segment error at ``n``."""
    config = fm.get_config()
    config["encoding"]["n_ramp_segments"] *= 2
    finer = RydbergFeatureMap(**config)
    return float((fm.transform(X) - finer.transform(X)).abs().max()) * 4 / 3


def braket_features(fm: RydbergFeatureMap, X: torch.Tensor, seed: int) -> torch.Tensor:
    programs = export(fm, X)
    results = [
        [simulate(p, fm.c6, seed=seed + 100 * b + k) for k, p in enumerate(row)]
        for b, row in enumerate(programs)
    ]
    return features_from_braket_ahs(fm, results)


CASES = [
    # (id, register, interactions)
    ("chain-2", AtomRegister.chain(2, NEAR), True),
    ("chain-3", AtomRegister.chain(3, NEAR), True),
    ("chain-4", AtomRegister.chain(4, NEAR), True),
    ("grid-2x2", AtomRegister.grid(2, 2, GRID), True),
    ("chain-1-off", AtomRegister.chain(1, WIDE), False),
    ("chain-2-off", AtomRegister.chain(2, WIDE), False),
    ("chain-3-off", AtomRegister.chain(3, WIDE), False),
    ("chain-4-off", AtomRegister.chain(4, WIDE), False),
    ("grid-2x2-off", AtomRegister.grid(2, 2, WIDE), False),
]


def inputs(n: int, seed: int) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).normal(scale=1.5, size=(2, n)))


@pytest.mark.slow
class TestCrossCheck:
    """The map against the SDK's local simulator, within the bound of the module docstring."""

    @pytest.mark.parametrize(
        ("register", "interactions"),
        [case[1:] for case in CASES],
        ids=[case[0] for case in CASES],
    )
    def test_features_agree(self, register: AtomRegister, interactions: bool) -> None:
        n = register.n_atoms
        fm = feature_map(register, interactions=interactions, correlations=True)
        X = inputs(n, seed=n)
        expected = fm.transform(X)
        assert segment_error(fm, X) <= SEGMENT_CAP
        if not interactions:
            on = feature_map(register, correlations=True)
            assert float((on.transform(X) - expected).abs().max()) <= RESIDUAL_CAP
        measured = braket_features(fm, X, seed=10 * n + interactions)
        assert torch.all((measured - expected).abs() <= bound(expected)), (measured, expected)

    def test_quantised_pattern_and_readout_times(self) -> None:
        register = AtomRegister.chain(3, NEAR)
        fm = feature_map(
            register,
            encoding=encoding(3, levels=4),
            correlations=True,
            readout_times=(2 * T_RAMP, 0.2, 0.25 + T_RAMP),
        )
        X = inputs(3, seed=11)
        expected = fm.transform(X)
        assert segment_error(fm, X) <= SEGMENT_CAP
        measured = braket_features(fm, X, seed=500)
        assert measured.shape == (2, 3 * 6)
        assert torch.all((measured - expected).abs() <= bound(expected)), (measured, expected)

    def test_a_flipped_detuning_sign_is_rejected(self) -> None:
        """With interactions, the features of ``−Δ_i`` lie far outside the bound: the test can tell.

        At 8 µm (``V/Ω = 1.6``) the interaction and the detunings are of one
        scale, and the sign of ``Δ_i`` relative to ``V`` moves the features by
        up to 0.43, 80 times the bound.
        """
        fm = feature_map(AtomRegister.chain(2, 8.0), correlations=True)
        X = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
        expected = fm.transform(X)
        # The segment chain below with +Δ is the map itself, so -Δ is the only change.
        assert torch.allclose(
            readout(final_state(fm, X, sign=1.0), pairs=True), expected, rtol=0, atol=1e-12
        )
        wrong = readout(final_state(fm, X, sign=-1.0), pairs=True)
        assert float((wrong - expected).abs().max()) > 0.4
        measured = braket_features(fm, X, seed=900)
        assert torch.all((measured - expected).abs() <= bound(expected)), (measured, expected)
        assert torch.any((measured - wrong).abs() > 10 * bound(wrong)), (measured, wrong)


def final_state(fm: RydbergFeatureMap, X: torch.Tensor, *, sign: float) -> torch.Tensor:
    """The state after the map's segments, evolved here with ``sign · Δ_i`` as detunings."""
    enc = fm.encoding
    assert isinstance(enc, GlobalDrivePulseEncoding)
    delta = sign * enc.detunings(X)
    rho: torch.Tensor | None = None
    for omega, tau in enc.segments():
        h = rydberg_hamiltonian(fm.register, omega, delta, c6=fm.c6)
        rho = evolve(h, tau, gamma=0.0) if rho is None else evolve(h, tau, gamma=0.0, rho0=rho)
    assert rho is not None
    return rho
