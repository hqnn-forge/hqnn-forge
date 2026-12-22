"""
tests/test_rydberg_braket.py
============================
``to_braket_ahs`` and ``features_from_braket_ahs`` (#822): the feature map's
programs in the Braket SDK's format, and the solver cross-checked against the
SDK's local simulator ``braket_ahs``, which reads the device's own program
format and shares no code with ``hqnn_forge``.  The programs carry a local
detuning Aquila accepts (#823): every test exports with the export's warning
turned into an error (``export``), so none of them breaks a rule the export
checks.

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
* **The device-valid local detuning** (``TestDeviceValidLocalDetuning``):
  the waveforms typed in from the settings, Aquila's ``timeDeltaMin`` and its
  ``timeResolution``; the identity ``Δ_global + Δ′ h′_k = Δ_local h_k``
  evaluated on the program's own series wherever its Ω is not 0; Aquila's
  rules checked on the IR, apart from the export's own check, as exported and
  after the SDK's ``discretize`` (edges of 50 to 52 ns, each end moved by at
  most half of 1 ns); and the program propagated from its IR with
  SciPy's ``expm``, whose features are the map's, and unchanged by the two
  edges where Ω is 0.
* **The drive on Aquila's grid** (``TestTheDriveOnAquilasGrid``, #842): the
  programs rounded by the SDK's own ``discretize`` at Aquila's 1 ns, and every
  step and slope of Ω checked against ``timeDeltaMin`` (50 ns) and
  ``rabiFrequencySlewRateMax`` (400 rad/µs²) typed in from the device
  properties, on both sides of each bound; the export's warning must name
  the programs that rounding breaks, and only those, and a second warning
  the programs whose two points of Ω with different values ``discretize``
  merges into another pulse.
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

import itertools
import json
import math
import re
import sys
import warnings
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.linalg
import torch

from hqnn_forge.rydberg import (
    AQUILA_LIMITS,
    DEFAULT_C6,
    AtomRegister,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    evolve,
    features_from_braket_ahs,
    readout,
    rydberg_hamiltonian,
    shortest_drive_step,
    to_braket_ahs,
)

# The braket extra; every CI job installs it (the lowest-floors job at its
# floor), and the SDK is pure Python with no interpreter-specific wheels, so
# no may_skip: a skip in CI means the cross-check stopped running.
pytest.importorskip("braket.ahs")
from braket.ahs import AnalogHamiltonianSimulation, AtomArrangement
from braket.ahs.atom_arrangement import SiteType
from braket.devices import LocalSimulator
from braket.tasks.analog_hamiltonian_simulation_quantum_task_result import (
    AnalogHamiltonianSimulationShotStatus,
    ShotResult,
)

#: The reference Rabi frequency of the model page, 2π × 2 MHz, in rad/µs.
OMEGA = 4 * math.pi
#: The benchmark preset's edge at OMEGA before #838, ``Ω/250`` rounded up, in µs; it keeps
#: both of Aquila's bounds on an edge, 400 rad/µs² and 0.05 µs.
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
#: Each detuning edge, in µs: Aquila's ``timeDeltaMin`` of ``5E-8`` s and one ``timeResolution``
#: of ``1E-9`` s, the margin ``discretize`` can take off it.
EDGE = 0.051
#: The program as a device runs it, ``program.discretize(device)``: Aquila's ``timeResolution``
#: of ``1E-9`` s in ``rydbergGlobal`` and ``rydbergLocal``, positions to ``1E-8`` m, values as
#: they are (only times decide the steps and the local detuning's values are not rounded).
AQUILA_RESOLUTIONS = SimpleNamespace(
    lattice=SimpleNamespace(geometry=SimpleNamespace(positionResolution=Decimal("1E-8"))),
    rydberg=SimpleNamespace(
        rydbergGlobal=SimpleNamespace(
            timeResolution=Decimal("1E-9"),
            rabiFrequencyResolution=None,
            phaseResolution=None,
            detuningResolution=None,
        ),
        rydbergLocal=SimpleNamespace(timeResolution=Decimal("1E-9")),
    ),
)
#: rad/µs · µm⁶ to rad/s · m⁶.
C6_TO_SI = 1e-30


def encoding(
    n: int,
    *,
    levels: int | None = None,
    t_ramp: float = T_RAMP,
    n_ramp_segments: int = N_RAMP_SEGMENTS,
    **kwargs: Any,
) -> GlobalDrivePulseEncoding:
    return GlobalDrivePulseEncoding(
        n,
        omega=OMEGA,
        levels=levels,
        t_ramp=t_ramp,
        n_ramp_segments=n_ramp_segments,
        **kwargs,
    )


def feature_map(register: AtomRegister, **kwargs: Any) -> RydbergFeatureMap:
    kwargs.setdefault("encoding", encoding(register.n_atoms))
    kwargs.setdefault("gamma", 0.0)
    kwargs.setdefault("c6", DEFAULT_C6)
    return RydbergFeatureMap(register, **kwargs)


def export(fm: RydbergFeatureMap, X: Any) -> list[list[Any]]:
    """
    ``to_braket_ahs`` with its warnings an error: the programs must break no rule it checks.

    Nor may ``discretize`` turn their drive into a pulse other than the map's
    (the warning that starts "the exported programs differ").
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="the exported programs (break|differ)", category=UserWarning
        )
        return to_braket_ahs(fm, X)


def export_quietly(fm: RydbergFeatureMap, X: Any) -> list[list[Any]]:
    """``to_braket_ahs`` with its warnings silenced, for a map whose programs break a rule."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the exported programs (break|differ)")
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
        end = t + T_RAMP + 2 * EDGE  # the trapezoid between two detuning edges
        amplitude = drive.amplitude.time_series
        # Ω is 0 on both edges, and the trapezoid of the encoding between them.
        assert amplitude.times() == pytest.approx(
            [x * 1e-6 for x in (0.0, EDGE, EDGE + T_RAMP, EDGE + t, EDGE + t + T_RAMP, end)],
            rel=1e-15,
            abs=0,
        )
        assert amplitude.values() == pytest.approx(
            [0.0, 0.0, OMEGA * 1e6, OMEGA * 1e6, 0.0, 0.0], rel=1e-15, abs=0
        )
        # ∫Ω dt of the piecewise-linear series is the pulse area ΩT = π.
        times, values = amplitude.times(), amplitude.values()
        area = sum(
            (times[k + 1] - times[k]) * (values[k + 1] + values[k]) / 2
            for k in range(len(times) - 1)
        )
        assert area == pytest.approx(math.pi, rel=1e-14)
        assert drive.phase.time_series.times() == pytest.approx([0.0, end * 1e-6], rel=1e-15)
        assert drive.phase.time_series.values() == [0.0, 0.0]
        delta_local = math.sqrt(3) * OMEGA * 1e6  # the default √3 Ω, in rad/s
        # Δ_global = +Δ_local throughout, Δ′ = −Δ_local between its two edges.
        detuning = drive.detuning.time_series
        assert detuning.times() == pytest.approx([0.0, end * 1e-6], rel=1e-15, abs=0)
        assert detuning.values() == pytest.approx([delta_local, delta_local], rel=1e-15)
        magnitude = local.magnitude.time_series
        assert magnitude.times() == pytest.approx(
            [x * 1e-6 for x in (0.0, EDGE, end - EDGE, end)], rel=1e-15, abs=0
        )
        assert magnitude.values() == pytest.approx(
            [0.0, -delta_local, -delta_local, 0.0], rel=1e-15, abs=0
        )

    def test_a_triangle_has_no_plateau(self) -> None:
        fm = feature_map(AtomRegister.chain(1, NEAR), encoding=encoding(1, t=T_RAMP))
        (program,) = export(fm, [[0.0]])[0]
        amplitude = program.hamiltonian.terms[0].amplitude.time_series
        assert amplitude.times() == pytest.approx(
            [
                x * 1e-6
                for x in (0.0, EDGE, EDGE + T_RAMP, EDGE + 2 * T_RAMP, 2 * EDGE + 2 * T_RAMP)
            ],
            rel=1e-15,
            abs=0,
        )
        assert amplitude.values() == pytest.approx(
            [0.0, 0.0, OMEGA * 1e6, 0.0, 0.0], rel=1e-15, abs=0
        )

    @pytest.mark.parametrize("levels", [None, 2, 4, 5])
    def test_the_pattern_is_the_maps_mirrored(self, levels: int | None) -> None:
        # h′ = 1 − h; level m of L is exported as level L − 1 − m, exactly.
        fm = feature_map(AtomRegister.chain(3, NEAR), encoding=encoding(3, levels=levels))
        X = [[-1.3, 0.2, 2.5], [0.0, -0.1, 40.0]]
        programs = export(fm, X)
        for row, x in zip(programs, X, strict=True):
            pattern = [float(h) for h in row[0].hamiltonian.terms[1].magnitude.pattern.series]
            if levels is None:
                expected = [1 - logistic(v) for v in x]
                assert pattern == pytest.approx(expected, rel=1e-15, abs=1e-16)
            else:
                top = levels - 1
                expected = [(top - round(logistic(v) * top)) / top for v in x]
                assert pattern == expected  # bit for bit on the grid m/(L − 1)
                assert set(pattern) <= {m / top for m in range(levels)}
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
                # Both edges kept, the plateau shortened: the drive lasts t_k, and
                # the program t_k and the two detuning edges.
                assert amplitude.times()[-1] == pytest.approx((t_k + 2 * EDGE) * 1e-6, rel=1e-14)
                assert amplitude.times()[2] == pytest.approx((EDGE + T_RAMP) * 1e-6, rel=1e-15)
                assert amplitude.times()[-3] == pytest.approx(
                    (EDGE + t_k - T_RAMP) * 1e-6, rel=1e-14
                )
                assert amplitude.times()[-2] == pytest.approx((EDGE + t_k) * 1e-6, rel=1e-14)
                assert local.magnitude.time_series.times()[-1] == amplitude.times()[-1]
                assert drive.detuning.time_series.times()[-1] == amplitude.times()[-1]
        # The first time is the two edges alone: a triangle between the detuning edges.
        assert len(programs[0][0].hamiltonian.terms[0].amplitude.time_series.times()) == 5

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
            detuning_jitter=0.18,
            rabi_spread=0.02,
            global_rabi_jitter=0.008,
            global_detuning_jitter=0.1,
            detuning_spread=0.37,
            global_detuning_offset=-0.63,
        )
        assert ir(export(modelled, X)[0][0]) == plain
        assert ir(export(feature_map(register, c6=DEFAULT_C6 / 2), X)[0][0]) == plain

    def test_the_ir_holds_every_site_and_the_pattern(self) -> None:
        fm = feature_map(AtomRegister.grid(2, 2, GRID), encoding=encoding(4, levels=3))
        data = ir(export(fm, [[-3.0, 0.0, 3.0, 0.5]])[0][0])
        assert data["setup"]["ahs_register"]["filling"] == [1, 1, 1, 1]
        assert len(data["hamiltonian"]["drivingFields"]) == 1
        (local,) = data["hamiltonian"]["localDetuning"]
        # h = (0, ½, 1, ½), exported as h′ = 1 − h.
        assert [float(h) for h in local["magnitude"]["pattern"]] == [1.0, 0.5, 0.0, 0.5]

    def test_the_c6_conversion(self) -> None:
        # 2π · 862 690 rad/µs · µm⁶ in rad/s · m⁶, and its distance from the SDK's 5.42e-24.
        assert DEFAULT_C6 * C6_TO_SI == pytest.approx(2 * math.pi * 862_690e-30, rel=1e-15)
        assert DEFAULT_C6 * C6_TO_SI / 5.42e-24 - 1 == pytest.approx(8.1e-5, abs=0.05e-5)


def waveforms(program: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The program's four series from its IR, as ``(times in µs, values in rad/µs)``."""
    data = ir(program)
    (drive,) = data["hamiltonian"]["drivingFields"]
    (local,) = data["hamiltonian"]["localDetuning"]
    fields = {
        "omega": drive["amplitude"],
        "phase": drive["phase"],
        "global": drive["detuning"],
        "local": local["magnitude"],
    }
    return {
        name: (
            np.array([float(t) * 1e6 for t in field["time_series"]["times"]]),
            np.array([float(v) * 1e-6 for v in field["time_series"]["values"]]),
        )
        for name, field in fields.items()
    }


def pattern_of(program: Any) -> np.ndarray:
    (local,) = ir(program)["hamiltonian"]["localDetuning"]
    return np.array([float(h) for h in local["magnitude"]["pattern"]])


def sites_of(program: Any) -> np.ndarray:
    """The sites in µm, from the IR."""
    sites = ir(program)["setup"]["ahs_register"]["sites"]
    return np.array([[float(c) * 1e6 for c in site] for site in sites])


def aquila_rules_broken(program: Any) -> list[str]:
    """
    Aquila's rules of a program with a local detuning, read off its IR here.

    Written apart from ``to_braket_ahs``'s own check, from the AWS guide
    ("must start and end at zero with all values being less than or equal to
    zero") and Aquila's device properties as printed by
    ``01_Introduction_to_Aquila.ipynb``: ``rydbergLocal`` ``detuningRange``
    ``[−1.25e8, 0]`` rad/s, ``detuningSlewRateMax`` ``2.5e15`` rad/s²,
    ``timeDeltaMin`` ``5E-8`` s; ``rydbergGlobal`` ``detuningRange``
    ``±1.25e8`` rad/s, ``timeMax`` ``4E-6`` s, ``timeDeltaMin`` ``5E-8`` s
    for each of its series; Ω starts and ends at 0; and every
    series ends at one time.  In SI units, as the device reads them.
    """
    data = ir(program)
    (drive,) = data["hamiltonian"]["drivingFields"]
    (local,) = data["hamiltonian"]["localDetuning"]

    def series(field: dict[str, Any]) -> tuple[list[float], list[float]]:
        ts = field["time_series"]
        return [float(t) for t in ts["times"]], [float(v) for v in ts["values"]]

    broken = []
    times, values = series(local["magnitude"])
    if values[0] != 0 or values[-1] != 0:
        broken.append("local: start and end at 0")
    if max(values) > 0 or min(values) < -1.25e8:
        broken.append("local: range")
    steps = np.diff(times)
    if np.any(np.abs(np.diff(values)) / steps > 2.5e15 * (1 + 1e-12)):
        broken.append("local: slew")
    if np.any(steps < 5e-8 * (1 - 1e-12)):
        broken.append("local: time step")
    if any(
        np.any(np.diff(series(drive[name])[0]) < 5e-8 * (1 - 1e-12))
        for name in ("amplitude", "phase", "detuning")
    ):
        broken.append("global: time step")
    if not all(0 <= float(h) <= 1 for h in local["magnitude"]["pattern"]):
        broken.append("local: pattern")
    _, global_values = series(drive["detuning"])
    if max(abs(v) for v in global_values) > 1.25e8:
        broken.append("global: range")
    _, omega = series(drive["amplitude"])
    if omega[0] != 0 or omega[-1] != 0:
        broken.append("omega: start and end at 0")
    ends = {series(drive[name])[0][-1] for name in ("amplitude", "phase", "detuning")}
    ends.add(times[-1])
    if len(ends) != 1:
        broken.append("one end time")
    if times[-1] > 4e-6:
        broken.append("duration")
    return broken


def propagate(program: Any, c6: float, substeps: int) -> list[tuple[float, np.ndarray]]:
    """
    ``ψ(t)`` of a program from its IR, at each time point of its series, with SciPy's ``expm``.

    The SDK's Hamiltonian at φ = 0, in rad/µs, µs and µm (module docstring of
    ``braket_ahs``), read only from the IR::

        H(t) = Ω(t)/2 Σ_k X_k − Σ_k (Δ_global(t) + Δ′(t) h′_k) n_k + Σ_{k<l} c6/d_kl⁶ n_k n_l

    Every series is linear between its points, so between two consecutive
    points of all of them ``H`` is linear in ``t``; each such piece is cut
    into ``substeps`` steps, each evolved by ``expm(−i H(t_mid) dt)``
    (midpoint rule, error ``O(dt²)``).  Basis state ``z`` holds atom ``i``
    in bit ``n − 1 − i`` (atom 0 the most significant), ``1`` for ``|r⟩``.
    """
    series = waveforms(program)
    assert np.all(series["phase"][1] == 0)
    h_prime = pattern_of(program)
    sites = sites_of(program)
    n = len(sites)
    dim = 2**n
    bits = np.array([[(z >> (n - 1 - i)) & 1 for i in range(n)] for z in range(dim)], dtype=float)
    interaction = np.zeros(dim)
    for k in range(n):
        for m in range(k + 1, n):
            interaction += c6 / np.linalg.norm(sites[k] - sites[m]) ** 6 * bits[:, k] * bits[:, m]
    x_sum = np.zeros((dim, dim))
    for z in range(dim):
        for i in range(n):
            x_sum[z ^ (1 << (n - 1 - i)), z] = 1.0

    def at(name: str, t: float) -> float:
        times, values = series[name]
        return float(np.interp(t, times, values))

    def hamiltonian(t: float) -> np.ndarray:
        detunings = at("global", t) + at("local", t) * h_prime
        diagonal = -(bits @ detunings) + interaction
        return at("omega", t) / 2 * x_sum + np.diag(diagonal)

    points = sorted({float(t) for times, _ in series.values() for t in times})
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    states = [(points[0], psi.copy())]
    for a, b in itertools.pairwise(points):
        dt = (b - a) / substeps
        for s in range(substeps):
            psi = scipy.linalg.expm(-1j * hamiltonian(a + (s + 0.5) * dt) * dt) @ psi
        states.append((b, psi.copy()))
    return states


def features_of(psi: np.ndarray, n: int) -> np.ndarray:
    """``⟨n_i⟩``, then ``⟨n_i n_j⟩`` for ``i < j`` in the map's order, from ``|ψ_z|²``."""
    populations = np.abs(psi) ** 2
    bits = np.array([[(z >> (n - 1 - i)) & 1 for i in range(n)] for z in range(2**n)], dtype=float)
    singles = populations @ bits
    pairs = [populations @ (bits[:, i] * bits[:, j]) for i in range(n) for j in range(i + 1, n)]
    return np.concatenate([singles, pairs])


class TestDeviceValidLocalDetuning:
    """The rewritten local detuning (#823): Aquila's rules kept, the map's Hamiltonian unchanged."""

    MAPS = [
        ("continuous", {"encoding": encoding(3)}),
        ("levels-4", {"encoding": encoding(3, levels=4)}),
        ("readout-times", {"readout_times": (2 * T_RAMP, 0.2, 0.25 + T_RAMP)}),
    ]
    X = [[-1.3, 0.2, 2.5], [0.0, -0.1, 40.0]]

    @pytest.mark.parametrize("kwargs", [m[1] for m in MAPS], ids=[m[0] for m in MAPS])
    def test_each_atoms_detuning_is_the_maps_while_omega_is_on(
        self, kwargs: dict[str, Any]
    ) -> None:
        """``Δ_global(t) + Δ′(t) h′_k = Δ_local h_k`` wherever ``Ω(t) ≠ 0``, from the series."""
        fm = feature_map(AtomRegister.chain(3, NEAR), **kwargs)
        enc = fm.encoding
        assert isinstance(enc, GlobalDrivePulseEncoding)
        expected = enc.detunings(self.X).numpy()  # Δ_local h_k, rad/µs
        for row, delta in zip(export(fm, self.X), expected, strict=True):
            for program in row:
                series = waveforms(program)
                h_prime = pattern_of(program)
                points = sorted({float(t) for times, _ in series.values() for t in times})
                # The points of every series and the midpoints between them: the series are
                # linear in between, so these decide every t.
                grid = np.union1d(points, np.convolve(points, [0.5, 0.5], mode="valid"))
                omega = np.interp(grid, *series["omega"])
                on = grid[omega > 0]
                assert on.min() > EDGE * (1 - 1e-12)  # Ω is 0 on the first edge
                assert on.max() < series["omega"][0][-1] - EDGE * (1 - 1e-12)  # and the last
                for t in on:
                    device = np.interp(t, *series["global"]) + np.interp(t, *series["local"]) * (
                        h_prime
                    )
                    assert device == pytest.approx(delta, rel=0, abs=1e-14 * enc.delta_local)

    @pytest.mark.parametrize("kwargs", [m[1] for m in MAPS], ids=[m[0] for m in MAPS])
    def test_aquilas_rules_read_off_the_ir(self, kwargs: dict[str, Any]) -> None:
        fm = feature_map(AtomRegister.chain(3, NEAR), **kwargs)
        for row in export(fm, self.X):
            for program in row:
                assert aquila_rules_broken(program) == []
        # The check here can fail: it names what a constant positive Δ_local broke in #822.
        (program,) = export(feature_map(AtomRegister.chain(3, NEAR)), self.X)[0]
        constant = ir(program)
        magnitude = constant["hamiltonian"]["localDetuning"][0]["magnitude"]
        end = magnitude["time_series"]["times"][-1]
        magnitude["time_series"] = {"times": ["0.0", end], "values": ["2.1e7", "2.1e7"]}
        bad = SimpleNamespace(to_ir=lambda: SimpleNamespace(json=lambda: json.dumps(constant)))
        assert aquila_rules_broken(bad) == ["local: start and end at 0", "local: range"]

    @pytest.mark.parametrize("delta_local", [math.sqrt(3) * OMEGA, 125.0], ids=["ref", "125"])
    def test_aquilas_rules_hold_after_the_sdks_discretize(self, delta_local: float) -> None:
        """
        Every program keeps Aquila's rules once ``discretize`` has put it on the 1 ns grid (#841).

        A device runs ``program.discretize(device)``, which rounds each time
        to Aquila's ``timeResolution`` of 1 ns on its own.  The 200 readout
        times from 0.2005 to 0.3 µs put every other program's later points
        half way between two ns.  With an edge of exactly 0.05 µs, the
        ``float64`` ends of the closing edge then rounded apart at eight of
        them, 0.2045 µs the first: an edge of 49 ns in the local series and
        in Ω, a local slope of 125/0.049 = 2551 rad/µs² at 125 rad/µs.  With
        ``EDGE`` = 51 ns, each end moved by at most 0.5 ns, every edge lasts
        50, 51 or 52 ns, so the slope is at most ``Δ_local``/50 ns, 2500
        rad/µs² at 125.
        """
        readout_times = tuple(round(0.2005 + 0.0005 * k, 4) for k in range(200))
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, delta_local=delta_local),
            readout_times=readout_times,
        )
        (row,) = export(fm, [[0.0, 0.0]])
        edges_ns = set()
        for program in row:
            device = AnalogHamiltonianSimulation(
                register=program.register.discretize(AQUILA_RESOLUTIONS),
                hamiltonian=program.hamiltonian.discretize(AQUILA_RESOLUTIONS),
            )
            assert aquila_rules_broken(device) == []
            drive, local = program.hamiltonian.terms
            device_drive, device_local = device.hamiltonian.terms
            for written, rounded in (
                (local.magnitude.time_series, device_local.magnitude.time_series),
                (drive.amplitude.time_series, device_drive.amplitude.time_series),
            ):
                times = rounded.times()
                # Each time a whole number of ns, at most half a ns from the written one.
                assert all(t % Decimal("1E-9") == 0 for t in times)
                for t, w in zip(times, written.times(), strict=True):
                    assert abs(float(t) - w) <= 0.5e-9 * (1 + 1e-9)
                edges_ns |= {(times[1] - times[0]) * 10**9, (times[-1] - times[-2]) * 10**9}
            values = device_local.magnitude.time_series.values()
            assert values == pytest.approx([0.0, -delta_local * 1e6, -delta_local * 1e6, 0.0])
        assert edges_ns <= {50, 51, 52}
        assert 50 in edges_ns  # the rounding did take a ns off some edge

    @pytest.mark.parametrize("levels", [None, 3])
    def test_an_independent_propagation_of_the_program_gives_the_maps_features(
        self, levels: int | None
    ) -> None:
        """
        The program, propagated from its IR with SciPy's ``expm``, against ``transform``.

        At 8 µm (``V/Ω = 1.6``) the interaction and the detunings are of one
        scale, so a wrong sign or a wrong pattern moves the features by up to
        0.4 (``test_a_flipped_detuning_sign_is_rejected``).  The two runs differ
        by their discretisations only: the map's segments, below
        ``SEGMENT_CAP`` (asserted), and the midpoint rule here, 64 steps per
        piece.  On the edges where Ω is 0 the Hamiltonian is diagonal, so the
        populations at the end of the drive and at the end of the program
        agree to rounding, and after the first edge the state is still
        ``|g…g⟩``.
        """
        register = AtomRegister.chain(3, 8.0)
        fm = feature_map(register, encoding=encoding(3, levels=levels), correlations=True)
        X = torch.tensor([[1.0, -0.4, 2.0]], dtype=torch.float64)
        expected = fm.transform(X)[0].numpy()
        assert segment_error(fm, X) <= SEGMENT_CAP
        (program,) = export(fm, X)[0]
        states = propagate(program, fm.c6, substeps=64)
        times = [t for t, _ in states]
        end = times[-1]
        lead_in = next(psi for t, psi in states if t == pytest.approx(EDGE, rel=1e-12))
        assert abs(lead_in[0]) == pytest.approx(1.0, abs=1e-14)  # still |ggg⟩
        drive_end = next(psi for t, psi in states if t == pytest.approx(end - EDGE, rel=1e-12))
        assert features_of(states[-1][1], 3) == pytest.approx(
            features_of(drive_end, 3), rel=0, abs=1e-13
        )
        assert features_of(states[-1][1], 3) == pytest.approx(expected, rel=0, abs=SEGMENT_CAP)


def omega_on_aquilas_grid(program: Any) -> tuple[list[int], list[float]]:
    """
    Ω's times in ns and values in rad/µs, as the SDK's ``discretize`` rounds them for Aquila.

    The SDK's own ``Hamiltonian.discretize`` at Aquila's ``timeResolution`` of
    ``1E-9`` s (``AQUILA_RESOLUTIONS``), so the rounding is the device's and not
    the export's; every time it returns is a whole number of ns (asserted).
    """
    rounded = program.hamiltonian.discretize(AQUILA_RESOLUTIONS)
    series = rounded.terms[0].amplitude.time_series
    ns = [t / Decimal("1E-9") for t in series.times()]
    assert all(n == n.to_integral_value() for n in ns)
    return [int(n) for n in ns], [float(v) * 1e-6 for v in series.values()]


def drive_rules_broken_on_aquilas_grid(program: Any) -> dict[str, float]:
    """
    Aquila's rules for Ω that a program breaks once ``discretize`` has rounded it, with the worst value.

    Typed in from Aquila's ``rydbergGlobal`` device properties, apart from the
    export's constants: ``timeDeltaMin`` ``5E-8`` s (50 ns) between two points
    of Ω, and ``rabiFrequencySlewRateMax`` ``4E14`` rad/s² (400 rad/µs²) on
    every slope ``|ΔΩ|/Δt``.  ``{"time step": shortest ns}`` and
    ``{"slew": steepest rad/µs²}`` for each rule broken; empty if none.
    """
    ns, omega = omega_on_aquilas_grid(program)
    steps = [b - a for a, b in itertools.pairwise(ns)]
    slopes = [
        abs(w1 - w0) / (step * 1e-3) if step else (math.inf if w1 != w0 else 0.0)
        for step, w0, w1 in zip(steps, omega[:-1], omega[1:], strict=True)
    ]
    broken: dict[str, float] = {}
    if min(steps) < 50:
        broken["time step"] = min(steps)
    if max(slopes) > 400 * (1 + 1e-12):
        broken["slew"] = max(slopes)
    return broken


def drive_warning(record: Any) -> str | None:
    """The text of the export's warning about the drive on Aquila's grid, or ``None``."""
    found = [str(w.message) for w in record if "Aquila's global drive" in str(w.message)]
    assert len(found) <= 1
    return found[0] if found else None


def pulse_warning(record: Any) -> str | None:
    """The text of the export's warning about a drive ``discretize`` makes another pulse, or ``None``."""
    found = [str(w.message) for w in record if "differ from the map's pulse" in str(w.message)]
    assert len(found) <= 1
    return found[0] if found else None


class TestTheDriveOnAquilasGrid:
    """
    The drive's own points after the SDK's ``discretize`` (#842).

    A device rounds every time of the drive to 1 ns, each on its own, merging
    points that round to one ns, and ``to_braket_ahs`` warns when Ω then
    breaks Aquila's ``timeDeltaMin`` or its slew bound, and, separately, when
    a merge of two different values makes it a pulse other than the map's.
    Each case rounds the exported programs with the SDK's own
    ``discretize`` and checks every step and slope of Ω against the device's
    numbers, typed in (``drive_rules_broken_on_aquilas_grid``), on both sides
    of each bound, and the warning against what that rounding finds.
    """

    def test_a_ramp_of_time_delta_min_read_at_half_nanoseconds(self) -> None:
        """
        A 0.05 µs ramp, the Aquila preset's (#836, #838), read at ``0.15 + 0.0005 k`` µs.

        Every plateau is at least 0.05 µs and every program passes
        ``device_violations``, which checks the times before the rounding.
        The rising edge ``(ε, ε + τ)`` is on the grid and stays 50 ns.  The
        falling edge ``(ε + T_k, ε + t_k)`` has both ends half way between two
        ns at every other time, and its ``float64`` ends round apart at 28 of
        the 400: 49 ns, below the 50 ns, at a slope of ``4π/0.049 = 256.5``
        rad/µs², within 400.  The warning names the 28 and the first,
        0.1505 µs; the other 372 lose nothing.
        """
        readout_times = tuple(round(0.15 + 0.0005 * k, 4) for k in range(400))
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.05, t=1.0),
            readout_times=readout_times,
        )
        for program in fm.programs():
            assert isinstance(program, GlobalDrivePulseEncoding)
            assert program.device_violations() == []
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            (row,) = to_braket_ahs(fm, [[0.0, 0.0]])
        rises, falls, refused = set(), set(), []
        for t_k, program in zip(readout_times, row, strict=True):
            ns, _ = omega_on_aquilas_grid(program)
            steps = [b - a for a, b in itertools.pairwise(ns)]
            assert min(steps[2:-2]) >= 50  # the plateau keeps the bound
            rises.add(steps[1])
            falls.add(steps[-2])
            broken = drive_rules_broken_on_aquilas_grid(program)
            if broken:
                assert broken == {"time step": 49}
                refused.append(t_k)
        assert rises == {50}
        assert falls == {49, 50, 51}
        assert len(refused) == 28
        assert refused[0] == 0.1505
        message = drive_warning(record)
        assert message is not None
        assert (
            "time step: two points of Ω are 49 ns apart in 28 of 400 programs, the first read "
            "at 0.1505 µs, less than rydbergGlobal.timeDeltaMin 50 ns" in message
        )
        assert "slew" not in message
        assert all("local detuning" not in str(w.message) for w in record)  # its edges keep it

    def test_the_issues_readout_times(self) -> None:
        """
        #842's own case: the same ramp read at ``0.1 + 0.0005 k`` µs, 400 times.

        31 falling edges become 49 ns, as the issue found on #841's head with
        the SDK's ``discretize``.  Below ``t_k = 0.15`` µs the plateau is
        under 0.05 µs before any rounding (``device_violations`` names it),
        so more programs break the bound than those 31; the warning counts
        every program the rounding leaves with a short step, as the SDK's
        rounding does.
        """
        readout_times = tuple(round(0.1 + 0.0005 * k, 4) for k in range(400))
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.05, t=1.0),
            readout_times=readout_times,
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            (row,) = to_braket_ahs(fm, [[0.0, 0.0]])
        falls = [omega_on_aquilas_grid(program)[0][-3:-1] for program in row]
        assert sum(end - start == 49 for start, end in falls) == 31
        refused = [
            t_k
            for t_k, program in zip(readout_times, row, strict=True)
            if drive_rules_broken_on_aquilas_grid(program)
        ]
        message = drive_warning(record)
        assert message is not None
        assert f"in {len(refused)} of 400 programs, the first read at {refused[0]:g} µs" in message

    def test_the_slew_bound_on_both_sides(self) -> None:
        """
        A 62.5 ns ramp at Ω = 25 rad/µs: 400 rad/µs² before the rounding, 403.2 or 396.8 after.

        Ω = 25 is above Aquila's 15.8, which the export does not check, so that
        the slope can pass 400 while every step keeps 50 ns: within 15.8 an
        edge the step bound passes after the rounding, at least 49 ns, is at
        most ``15.8/0.049 = 322`` rad/µs².  The ramp's ends lie half way
        between two ns, so each edge becomes 62 ns (``25/0.062 = 403.2``) or
        63 ns (``25/0.063 = 396.8``); 20 of the 40 programs get a 62 ns edge.
        """
        readout_times = tuple(round(0.3 + 0.0005 * k, 4) for k in range(40))
        steep = GlobalDrivePulseEncoding(
            2, omega=25.0, levels=None, t_ramp=0.0625, n_ramp_segments=4, t=1.0
        )
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=steep, readout_times=readout_times)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            (row,) = to_braket_ahs(fm, [[0.0, 0.0]])
        edges, refused = set(), []
        for t_k, program in zip(readout_times, row, strict=True):
            ns, _ = omega_on_aquilas_grid(program)
            steps = [b - a for a, b in itertools.pairwise(ns)]
            edges |= {steps[1], steps[-2]}
            broken = drive_rules_broken_on_aquilas_grid(program)
            if broken:
                assert broken == {"slew": pytest.approx(25 / 0.062, rel=1e-12)}
                assert min(steps[1], steps[-2]) == 62
                refused.append(t_k)
            else:
                assert min(steps[1], steps[-2]) == 63
        assert edges == {62, 63}
        assert len(refused) == 20
        message = drive_warning(record)
        assert message is not None
        assert (
            f"slew: Ω changes by 403.226 rad/µs² in 20 of 40 programs, the first read at "
            f"{refused[0]:g} µs, more than rydbergGlobal.rabiFrequencySlewRateMax 400 rad/µs²"
            in message
        )
        assert "time step" not in message

    def test_the_presets_programs_are_on_the_grid(self) -> None:
        """
        The Aquila preset's drive at the reference Ω, read at whole ns: nothing to round.

        The preset's edge is ``max(Ω/400, 0.05) = 0.05`` µs (#836, #838), ``T =
        π/Ω = 0.25`` µs, and readout times in whole ns put every point of Ω on
        the grid: ``discretize`` moves none, each edge stays 50 ns at 251.3
        rad/µs², and the export does not warn.  The times are the triangle,
        0.1 µs, and every ns from a plateau of 0.05 µs to the end, 0.3 µs.
        """
        t_ramp = max(OMEGA / AQUILA_LIMITS.omega_slew_max, AQUILA_LIMITS.min_time_step)
        assert t_ramp == 0.05
        readout_times = (0.1, *(round(0.15 + 0.001 * k, 3) for k in range(151)))
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=t_ramp),
            readout_times=readout_times,
        )
        programs = export(fm, [[0.0, 0.0]])[0]  # no warning
        for t_k, program in zip(readout_times, programs, strict=True):
            ns, _ = omega_on_aquilas_grid(program)
            written = program.hamiltonian.terms[0].amplitude.time_series.times()
            assert [n * 1e-9 for n in ns] == pytest.approx(written, rel=0, abs=1e-20)
            steps = [b - a for a, b in itertools.pairwise(ns)]
            assert steps[1] == steps[-2] == 50
            assert drive_rules_broken_on_aquilas_grid(program) == {}
            assert round(t_k * 1000) == ns[-2] - ns[1]  # the drive lasts t_k on the grid

    def test_a_plateau_on_one_ns_is_merged_as_discretize_does(self) -> None:
        """
        A plateau of 0.3 ns, read at 0.1003 µs: both its ends round to 101 ns.

        The SDK's ``discretize`` merges them into one point, leaving a triangle
        of two 50 ns edges at 251.3 rad/µs² that keeps both rules: the map's
        trapezoid rounded, its area moved by ``Ω · 0.3`` ns, within the ``Ω r/2``
        any rounding moves it by.  The export follows the merge and does not
        warn (module docstring, *The drive on the device's grid*).
        """
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.05, t=1.0),
            readout_times=(0.1003,),
        )
        (written,) = fm.programs()
        assert isinstance(written, GlobalDrivePulseEncoding)
        assert written.device_violations() != []  # the 0.3 ns plateau, before any rounding
        ((program,),) = export(fm, [[0.0, 0.0]])  # no warning
        ns, omega = omega_on_aquilas_grid(program)
        assert ns == [0, 51, 101, 151, 202]
        assert omega == pytest.approx([0.0, 0.0, OMEGA, 0.0, 0.0], rel=1e-15, abs=0)
        assert drive_rules_broken_on_aquilas_grid(program) == {}
        area = OMEGA * (ns[3] - ns[1]) * 1e-3 / 2
        assert OMEGA * written.t - area == pytest.approx(OMEGA * 0.0003, rel=1e-9)

    def test_an_edge_on_one_ns_is_another_pulse(self) -> None:
        """
        An edge of 0.3 ns, read at 0.2003 µs: each edge's two ends round to one ns.

        The SDK's ``discretize`` keeps the later point of each, so Ω ramps up
        over the 51 ns detuning edge and down over the 200 ns plateau: both
        rules kept, at most ``4π/0.051 = 246.4`` rad/µs², so Aquila would run
        it, but a pulse area of 1.58 rad for the map's ``Ω T = 2.51``.  The
        export names it as another pulse, and not as a broken rule.
        """
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.0003, t=1.0),
            readout_times=(0.2003,),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            ((program,),) = to_braket_ahs(fm, [[0.0, 0.0]])
        written = program.hamiltonian.terms[0].amplitude.time_series.times()
        assert len(written) == 6
        ns, omega = omega_on_aquilas_grid(program)
        assert ns == [0, 51, 251, 302]
        assert omega == pytest.approx([0.0, OMEGA, 0.0, 0.0], rel=1e-15, abs=0)
        assert drive_rules_broken_on_aquilas_grid(program) == {}
        assert OMEGA * (ns[2] - ns[0]) * 1e-3 / 2 == pytest.approx(1.5771, abs=1e-4)
        assert OMEGA * 0.2 == pytest.approx(2.5133, abs=1e-4)
        assert drive_warning(record) is None  # Aquila accepts it: no rule is broken
        message = pulse_warning(record)
        assert message is not None
        assert len(record) == 1
        assert message.startswith("the exported programs differ from the map's pulse")
        assert "where Aquila accepts them it would run another pulse" in message
        assert (
            "in 1 of 1 programs, the first read at 0.2003 µs, two points of Ω with different "
            "values round to one ns" in message
        )

    def test_an_edge_on_one_ns_that_breaks_a_rule(self) -> None:
        """
        The same 0.3 ns edge read at 0.0403 µs: the merged series breaks ``timeDeltaMin``.

        ``discretize`` gives Ω on ``0, 51, 91, 142`` ns, a step of 40 ns at
        ``4π/0.040 = 314.2`` rad/µs², within 400: the rule warning names the
        device's 40 ns and no slope, as the SDK's series has them, and the
        pulse warning names the merge.  The readout time, under 0.05 µs, also
        breaks the local detuning's ``timeDeltaMin``.
        """
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.0003, t=1.0),
            readout_times=(0.0403,),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            ((program,),) = to_braket_ahs(fm, [[0.0, 0.0]])
        ns, _ = omega_on_aquilas_grid(program)
        assert ns == [0, 51, 91, 142]
        assert drive_rules_broken_on_aquilas_grid(program) == {"time step": 40}
        rules = drive_warning(record)
        assert rules is not None
        assert "so Aquila would refuse them" in rules
        assert (
            "time step: two points of Ω are 40 ns apart in 1 of 1 programs, the first read at "
            "0.0403 µs" in rules
        )
        assert "slew" not in rules
        message = pulse_warning(record)
        assert message is not None
        assert "in 1 of 1 programs, the first read at 0.0403 µs" in message
        assert len(record) == 3  # the local detuning's, the drive's rules, the pulse

    def test_an_edge_of_one_ns_can_be_merged(self) -> None:
        """
        An edge of exactly 1 ns, read at 0.1075 µs: its falling edge's ends round to one ns.

        They lie at 157.5 and 158.5 ns, as ``float64`` in s at
        ``157.5 + 8·10⁻¹⁶`` and ``158.5 − 3.5·10⁻¹⁵`` ns, and both round to
        158, so a merge of two different values needs an edge of at most
        1 ns, not under it.  The SDK's ``discretize`` keeps the later point,
        Ω = 0, and the pulse warning names the program; the 1 ns rising edge
        breaks both rules as well.
        """
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.001, t=1.0),
            readout_times=(0.1075,),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            ((program,),) = to_braket_ahs(fm, [[0.0, 0.0]])
        written = program.hamiltonian.terms[0].amplitude.time_series.times()
        assert len(written) == 6
        ns, omega = omega_on_aquilas_grid(program)
        assert ns == [0, 51, 52, 158, 210]
        assert omega == pytest.approx([0.0, 0.0, OMEGA, 0.0, 0.0], rel=1e-15, abs=0)
        assert drive_rules_broken_on_aquilas_grid(program).keys() == {"time step", "slew"}
        assert drive_warning(record) is not None
        message = pulse_warning(record)
        assert message is not None
        assert "the ends of an edge t_ramp of at most 1 ns" in message
        assert len(record) == 2  # the drive's rules, the pulse

    def test_a_merge_keeps_the_later_value(self) -> None:
        """
        A triangle of two 0.4 ns edges, read at 0.0008 µs: which value a merge keeps.

        Its points at 51, 51.4 and 51.8 ns round to 51, 51 and 52.  The SDK's
        ``discretize`` keeps the later of the two on 51 ns, Ω, so Ω falls from
        Ω to 0 in 1 ns: ``4π/0.001 = 12566.4`` rad/µs².  Keeping the earlier,
        0, would leave Ω at 0 throughout and no slope at all, so the rule
        warning's slew item holds only for the later value.
        """
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.0004, t=1.0),
            readout_times=(0.0008,),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            ((program,),) = to_braket_ahs(fm, [[0.0, 0.0]])
        ns, omega = omega_on_aquilas_grid(program)
        assert ns == [0, 51, 52, 103]
        assert omega == pytest.approx([0.0, OMEGA, 0.0, 0.0], rel=1e-15, abs=0)
        broken = drive_rules_broken_on_aquilas_grid(program)
        assert broken == {"time step": 1, "slew": pytest.approx(12566.37, abs=0.01)}
        rules = drive_warning(record)
        assert rules is not None
        assert "two points of Ω are 1 ns apart in 1 of 1 programs" in rules
        assert "slew: Ω changes by 12566.4 rad/µs² in 1 of 1 programs" in rules
        assert pulse_warning(record) is not None
        assert len(record) == 3  # the local detuning's, the drive's rules, the pulse


class TestShortestDriveStep:
    """
    ``shortest_drive_step`` (#853) against the SDK's own ``discretize`` of the exported
    program: the shortest step of Ω in µs, from the whole ns ``omega_on_aquilas_grid`` reads,
    converted as a ``Decimal`` (not by ``n / 1000``, the function's own conversion).
    """

    @staticmethod
    def _sdk(program: Any) -> float:
        ns, _ = omega_on_aquilas_grid(program)
        return float(min(b - a for a, b in itertools.pairwise(ns)) * Decimal("0.001"))

    def test_the_presets_edge_read_at_half_nanoseconds(self) -> None:
        """
        The preset's 0.05 µs edge read at ``0.15 + 0.0005 k`` µs, ``k < 400``: for every
        program the step is the SDK's, 0.049 µs at the 28 programs of
        ``test_a_ramp_of_time_delta_min_read_at_half_nanoseconds`` and 0.05 at the others,
        whose rising edge stays 50 ns.  0.1505 µs (index 1) gives 0.049, 0.151 µs (index 2)
        0.05.  Each compares with ``AQUILA_LIMITS.min_time_step`` as the decimals do, with
        no allowance: 0.049 below it, 0.05 equal to it.
        """
        readout_times = tuple(round(0.15 + 0.0005 * k, 4) for k in range(400))
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=0.05, t=1.0),
            readout_times=readout_times,
        )
        (row,) = export_quietly(fm, [[0.0, 0.0]])
        programs = [p for p in fm.programs() if isinstance(p, GlobalDrivePulseEncoding)]
        assert len(programs) == 400
        steps = [shortest_drive_step(program) for program in programs]
        assert steps == [self._sdk(program) for program in row]
        assert all(isinstance(step, float) for step in steps)
        assert (readout_times[1], steps[1]) == (0.1505, 0.049)
        assert (readout_times[2], steps[2]) == (0.151, 0.05)
        assert steps.count(0.049) == 28
        assert set(steps) == {0.049, 0.05}
        assert steps[1] < AQUILA_LIMITS.min_time_step
        assert not steps[2] < AQUILA_LIMITS.min_time_step
        assert f"{steps[1]:g}" == "0.049"

    @pytest.mark.parametrize(
        ("t_ramp", "readout_time", "expected"),
        [
            # Two points of different Ω merged on one ns: 0, 51, 91, 142 ns.
            (0.0003, 0.0403, 0.04),
            # The triangle without a plateau, on the grid: 0, 51, 101, 151, 202 ns.
            (0.05, 0.1, 0.05),
            # A plateau of 0.3 ns, its two points merged: 0, 51, 101, 151, 202 ns.
            (0.05, 0.1003, 0.05),
            # The pulse itself, 0.3 µs: 0, 51, 101, 301, 351, 402 ns.
            (0.05, None, 0.05),
        ],
    )
    def test_merged_points_and_the_triangle(
        self, t_ramp: float, readout_time: float | None, expected: float
    ) -> None:
        times = None if readout_time is None else (readout_time,)
        fm = feature_map(
            AtomRegister.chain(2, NEAR),
            encoding=encoding(2, t_ramp=t_ramp, t=0.3 - t_ramp if times is None else 1.0),
            readout_times=times,
        )
        ((exported,),) = export_quietly(fm, [[0.0, 0.0]])
        (program,) = fm.programs()
        assert isinstance(program, GlobalDrivePulseEncoding)
        assert shortest_drive_step(program) == self._sdk(exported) == expected

    def test_a_program_it_does_not_take(self) -> None:
        """As ``to_braket_ahs``: a square pulse, or a drive without ramps, is refused."""
        with pytest.raises(TypeError, match="program must be a GlobalDrivePulseEncoding; got "):
            shortest_drive_step(PulseEncoding(2, omega=OMEGA))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="program must have t_ramp > 0"):
            shortest_drive_step(GlobalDrivePulseEncoding(2, omega=OMEGA, levels=None, t_ramp=0))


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

    def test_the_suggested_ramp_keeps_both_of_aquilas_edge_bounds(self) -> None:
        """
        The refusal of ``t_ramp = 0`` suggests ``t_ramp >= 0.05`` (#838): the
        0.05 µs step, which at Aquila's largest Ω of 15.8 rad/µs is a slope of
        316 rad/µs², within its 400 (``Ω/250`` before #838, which the step bound
        refuses below Ω = 12.5).
        """
        unramped = GlobalDrivePulseEncoding(2, omega=OMEGA, levels=None, t_ramp=0.0)
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=unramped)
        with pytest.raises(ValueError, match="t_ramp > 0") as refusal:
            to_braket_ahs(fm, [[0.0, 0.0]])
        suggested = re.search(r"t_ramp >= ([0-9.]+) for Aquila's", str(refusal.value))
        assert suggested is not None, str(refusal.value)
        edge = float(suggested.group(1))
        assert edge == AQUILA_LIMITS.min_time_step == 0.05
        assert AQUILA_LIMITS.omega_max / edge == pytest.approx(316.0, rel=1e-12)
        assert AQUILA_LIMITS.omega_max / edge <= AQUILA_LIMITS.omega_slew_max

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

    def test_the_reference_programs_break_no_rule(self) -> None:
        # The programs of #822 broke "start and end at 0" and "values <= 0"; these break none.
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=encoding(2, levels=3))
        export(fm, [[0.0, 0.0]])
        # Δ_local = 125 rad/µs is the edge of the range: 2451 rad/µs² over 0.051 µs, and at
        # most the slew bound over the 0.05 µs that discretize can leave of it.
        edge = feature_map(AtomRegister.chain(2, NEAR), encoding=encoding(2, delta_local=125.0))
        export(edge, [[0.0, 0.0]])

    def test_a_detuning_outside_the_range_is_named(self) -> None:
        # 130 rad/µs: an edge of 130/2500 + 0.001 = 0.053 µs keeps the slew, not the range.
        large = feature_map(AtomRegister.chain(2, NEAR), encoding=encoding(2, delta_local=130.0))
        with pytest.warns(UserWarning, match="the exported programs break") as record:
            to_braket_ahs(large, [[0.0, 0.0]])
        (warning,) = record
        message = str(warning.message)
        assert "detuning range: the local detuning reaches -130 rad/µs" in message
        assert "slew" not in message
        assert "start and end at 0" not in message
        assert "values <= 0" not in message
        assert warning.filename == __file__  # attributed to the caller
        (program,) = export_quietly(large, [[0.0, 0.0]])[0]
        magnitude = program.hamiltonian.terms[1].magnitude.time_series
        assert magnitude.times()[1] == pytest.approx(0.053e-6, rel=1e-15)

    def test_a_short_step_is_named(self) -> None:
        # A drive read 0.02 µs in holds the local detuning at -Δ_local for 0.02 µs < 0.05 µs.
        fast = GlobalDrivePulseEncoding(
            2, omega=OMEGA, levels=None, t_ramp=0.01, n_ramp_segments=4
        )
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=fast, readout_times=(0.02, 0.26))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            to_braket_ahs(fm, [[0.0, 0.0]])
        assert all(w.category is UserWarning for w in record)
        local, drive = (str(w.message) for w in record)
        assert "local detuning" in local
        assert re.search(r"time step: .* 0\.02 µs .* 0\.05 µs", local)
        assert "duration" not in local
        # Its 0.01 µs edges are on the grid and break the drive's rules too (#842): 10 ns
        # against 50, and 4π/0.01 = 1256.64 rad/µs² against 400, in both programs.
        assert drive == drive_warning(record)
        assert (
            "two points of Ω are 10 ns apart in 2 of 2 programs, the first read at 0.02" in drive
        )
        assert "Ω changes by 1256.64 rad/µs² in 2 of 2 programs" in drive

    def test_a_program_longer_than_aquilas_is_named(self) -> None:
        # The encoding lasts 3.95 µs, within 4; its program with both edges 4.052 µs.
        slow = GlobalDrivePulseEncoding(
            2, omega=1.0, t=3.9, levels=None, t_ramp=0.05, n_ramp_segments=4
        )
        assert slow.device_violations() == []
        fm = feature_map(AtomRegister.chain(2, NEAR), encoding=slow)
        with pytest.warns(UserWarning, match=r"duration: .* 4\.052 µs .* 4 µs"):
            to_braket_ahs(fm, [[0.0, 0.0]])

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
