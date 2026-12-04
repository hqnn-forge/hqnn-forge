"""
hqnn_forge.rydberg.braket_ahs
=============================
The feature map's programs as Amazon Braket analog Hamiltonian simulations,
and the measurements of such a program read back as the map's features.

:class:`~hqnn_forge.rydberg.RydbergFeatureMap` simulates, for each sample
and readout time, one program a device runs (*Readout times* in
:mod:`hqnn_forge.rydberg.feature_map`).  :func:`to_braket_ahs` writes those
programs in the format of the Braket SDK, an ``AnalogHamiltonianSimulation``
of an ``AtomArrangement``, a global ``DrivingField`` and a ``LocalDetuning``
(the Hamiltonian of QuEra's Aquila), and :func:`features_from_braket_ahs`
turns the shots a device or the SDK's local simulator returns for them into
the features :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform` would
estimate from as many shots.  The SDK is the optional extra ``braket``
(``pip install -e ".[braket]"``), imported inside :func:`to_braket_ahs` only;
:func:`features_from_braket_ahs` reads the result objects without it.  No
AWS account is needed for the local simulator, ``LocalSimulator("braket_ahs")``.

The Hamiltonian, term by term
-----------------------------
The Braket SDK and the Aquila documentation (AWS, *Submit an analog program
using QuEra Aquila*) write the Hamiltonian of atoms ``k`` as::

    H_drive(t) = Ω(t)/2 · Σ_k ( e^(iφ(t)) |g_k⟩⟨r_k| + e^(−iφ(t)) |r_k⟩⟨g_k| ) − Δ_global(t) Σ_k n_k
    H_local(t) = −Δ_local(t) Σ_k h_k n_k
    H_vdW      = Σ_{k<l} C6 / d_kl⁶ · n_k n_l

with ``n_k = |r_k⟩⟨r_k|``, ``0 ≤ h_k ≤ 1``, Ω, φ, Δ in rad/s and ``d`` in m.
The map's Hamiltonian (``docs/rydberg-model.md``, *Hamiltonian*) is::

    H = Ω/2 · Σ_i X_i − Σ_i Δ_i n_i + Σ_{i<j} V_ij n_i n_j,     Δ_i = Δ_local · h_i

so the program sets, for each sample and readout time:

* **φ(t) = 0**: then ``e^(±iφ) = 1`` and the drive is
  ``Ω/2 (|g⟩⟨r| + |r⟩⟨g|) = Ω/2 X``, the map's first term.  (The SDK's
  local simulator writes the phase on the other operator,
  ``Ω e^(iφ) |r⟩⟨g|/2 + h.c.``; at ``φ = 0`` the two conventions agree.)
* **Δ_global(t) = 0**: the map has no global detuning.
* **Δ_local(t) = +Δ_local and h_k = h_k of the sample**: then
  ``−Δ_local h_k n_k = −Δ_k n_k``, the map's second term with the map's
  sign; both write a positive detuning as lowering the energy of ``|r⟩``.
* **The interaction** is the device's own, ``C6 / d_kl⁶`` with the device's
  ``C6`` at the program's positions: the map's third term when the device's
  ``C6`` is the map's (below).

**Atom order.**  Site ``k`` of the ``AtomArrangement`` is atom ``k`` of the
map, the row ``k`` of ``feature_map.register.positions``, fed by input column
``k``; entry ``k`` of the pattern is its ``h_k``, and entry ``k`` of a shot's
``pre_sequence`` and ``post_sequence`` is its measurement.  Every site is
filled.

Units
-----
The map works in rad/µs, µs and µm (ħ = 1), the SDK in SI units:

* **Ω and Δ_local**: rad/µs to rad/s, times ``10⁶``.
* **Times**: µs to s, times ``10⁻⁶``.
* **Positions**: µm to m, times ``10⁻⁶``, then **rounded to Aquila's
  position resolution** ``δ = 0.01`` µm (``AQUILA_LIMITS.position_resolution``,
  ``1E-8`` m in Aquila's ``lattice.geometry.positionResolution``) exactly as
  the SDK's ``AtomArrangement.discretize`` rounds a coordinate ``c``:
  ``round(Decimal(c) / δ) · δ``, with ``Decimal`` arithmetic and Python's
  ``round`` (half to even).  The coordinates are ``Decimal`` multiples of
  ``1E-8``, so ``discretize`` leaves them unchanged.  The rounding moves an
  atom by at most ``δ/2 = 0.005`` µm per coordinate; a register built on the
  grid of ``δ`` (a spacing of ``6.0`` µm, say) is not moved at all.
* **C6**: rad/µs · µm⁶ to rad/s · m⁶, times ``10⁶ · 10⁻³⁶ = 10⁻³⁰``.
  :data:`~hqnn_forge.rydberg.DEFAULT_C6` ``= 2π · 862 690`` rad/µs · µm⁶
  is ``5.420441e-24`` rad/s · m⁶.  ``C6`` is not part of a program: Aquila
  uses its own (``rydberg.c6Coefficient``, ``5.42E-24``, ``8.1e-5`` below
  the map's), and the local simulator takes it as
  ``run(..., rydberg_interaction_coef=feature_map.c6 * 1e-30)`` (its default
  is ``5.42e-24``).

The drive
---------
Only a :class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding` with
``t_ramp > 0`` is exported: a device's Ω starts and ends at 0.  Program ``k``
(:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`, ``T_k`` its ``t``,
``τ = t_ramp``) is the trapezoid of the encoding's docstring, as the four
points of a piecewise-linear time series, which the SDK interpolates
linearly between its points::

    times   0,   τ,   T_k,   T_k + τ         (µs; the last one is t_k)
    Ω       0,   Ω,   Ω,     0               (rad/µs)

or, without a plateau (``T_k = τ``), the triangle ``(0, 0), (τ, Ω),
(2τ, 0)``.  This is the drive ``Ω(t)`` itself, not the map's
``n_ramp_segments`` constant segments of it: the map approximates the
program, with the second-order error the encoding's docstring derives
(``t_ramp² ΔΩ / (24 n²)`` per edge, in the operator norm, for one atom), and
the local simulator integrates the program.  The phase and the global
detuning are the two points ``(0, 0), (t_k, 0)``; the local detuning is
``(0, Δ_local), (t_k, Δ_local)``, constant over the whole program, ramps
included, as the map holds it.

What is exported, what is refused, what is ignored
--------------------------------------------------
A program is a register, a drive and a pattern.  Everything else in the map
describes the device that runs the program, or how its output is estimated,
and does not enter it:

* **Refused:** a :class:`~hqnn_forge.rydberg.PulseEncoding` (a square pulse,
  whose Ω jumps at both ends, and one free detuning per atom), and a
  :class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding` with ``t_ramp = 0``
  (the same jumps), with a ``TypeError`` and a ``ValueError`` naming the
  ramped encoding.
* **Ignored, by one rule:** ``c6``, ``interactions``, ``gamma``,
  ``n_steps``, ``readout_error``, ``position_jitter`` (with
  ``jitter_samples``, ``jitter_seed``) and ``correlations``, and the
  ``shots`` of :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform`.
  They are how the map models a device running the program: its interaction
  coefficient (``interactions=False`` is ``C6 = 0``), its decoherence, its
  detection error, its shot-to-shot positions, and how many shots it is given
  and what is computed from them.  A device brings its own, and the program is
  the same with or without them: the programs of two maps that differ only in
  these settings are equal.  The positions exported are the nominal register,
  :attr:`~hqnn_forge.rydberg.RydbergFeatureMap.register`, not a displaced one.
  ``correlations`` and the readout error enter the reading of the results,
  :func:`features_from_braket_ahs`, as described there.

Aquila's local detuning
-----------------------
The local detuning is an experimental capability of Aquila, available on
request (AWS, *Explore Experimental Capabilities*), whose rules a program of
this map breaks.  The developer guide states that "the time series of the
local detuning field must start and end at zero with all values being less
than or equal to zero", and Aquila's device properties
(``rydberg.rydbergLocal``, as printed by the Braket examples'
``01_Introduction_to_Aquila.ipynb``) give ``detuningRange`` ``[−1.25e8, 0]``
rad/s, ``detuningSlewRateMax`` ``2.5e15`` rad/s² (2500 rad/µs²),
``siteCoefficientRange`` ``[0, 1]``, ``spacingRadialMin`` 4 µm between sites
with a nonzero ``h_k``, at most 256 such sites, and ``timeDeltaMin``
``5e-8`` s.  The map holds ``Δ_local > 0`` constant from the start of the
drive to its end, so:

* the waveform starts and ends at ``Δ_local``, not at 0;
* its values are positive, outside ``[−125, 0]`` rad/µs;
* and, if ``Δ_local > 125`` rad/µs, its magnitude exceeds the range as well.

The slew of a constant waveform is 0, within the bound.  **These programs
are exported as they are, and every call of** :func:`to_braket_ahs`
**reports the violations in one** ``UserWarning`` **naming each rule**: they
are the map's programs, the ones its features describe and the local
simulator runs (it checks none of these rules), and a waveform changed to
meet them (ramped to 0 at both ends, or the sign moved into a global
detuning) would be another program with other features.  Aquila itself would
refuse them.  The register and the drive are checked against Aquila by the
existing checks, on request, as before:
``feature_map.register.device_violations(AQUILA_LIMITS)`` and
``program.device_violations()`` for each of
:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`.

Reading the results back
------------------------
A shot of an AHS program returns two bit sequences, one bit per site
(AWS, *Submit an analog program using QuEra Aquila*, task result schema):

* ``pre_sequence``: "0 if site is empty, 1 if site is filled, measured
  before the sequences of pulses that run the quantum evolution";
* ``post_sequence``: "0 if atom is in Rydberg state or site is empty, 1 if
  atom is in ground state, measured at the end".

So atom ``i`` of a shot with every site filled was found in ``|r⟩`` when its
post bit is 0, and the map's bit is ``b_i = 1 − post_i`` (``b_i = 1`` for
``|r⟩``, as in *Shots* of :mod:`hqnn_forge.rydberg.feature_map`).  The SDK's
local simulator writes the same: ``post_sequence`` 1 for ``"g"``, 0 for
``"r"``.

**Which shots are used.**  A shot whose status is not ``"Success"``, or whose
sequences are missing, is dropped, as the SDK's ``get_counts`` drops it.  A
shot with an empty site in ``pre_sequence`` is dropped as an **erasure**, as
``"erasure"`` in #419 discards a flagged sample: the site had no atom during
the drive, so the shot ran the program on another register, and its post bit
0 there would read as ``|r⟩``.  The pre-sequence image is taken before the
drive, so whether a site is filled does not depend on the evolution, and the
shots kept, those with every site filled, have the bitstring distribution of
the full register: dropping them biases nothing, it only leaves ``S′ ≤ S``
shots.  An atom lost *during* the drive is not flagged (its post bit is 0,
read as ``|r⟩``); that is part of the device's detection error, not
something the results show.  A program with no shot left is an error.

**The estimate.**  With the ``S′`` bitstrings ``b^(s)`` kept for a program::

    F̂_i = (1/S′) Σ_s b_i^(s),        F̂_ij = (1/S′) Σ_s b_i^(s) b_j^(s)

in the order of *Readout and its order* (``⟨n_i⟩``, then the pairs
``(0,1), (0,2), …`` with ``correlations``), and the blocks of the readout
times side by side, time-major, as
:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform` orders them.  This is
the map's shot estimator, unbiased with standard error
``√(F(1 − F)/S′)``, where ``F`` is the device's feature, its detection error
included: the map's ``readout_error`` is not applied again, since a device's
bits already carry its own.  On the local simulator, which has no detection
error, ``F`` is the map's feature without one.

The local simulator
-------------------
``LocalSimulator("braket_ahs").run(program, shots=S,
rydberg_interaction_coef=feature_map.c6 * 1e-30).result()`` evolves a state
vector from every atom in ``|g⟩`` (no dephasing) and draws the ``S`` shots
with ``numpy.random.multinomial`` from NumPy's global generator, which it
does not seed: ``numpy.random.seed`` before a run repeats its shots.  It
requires a positive coefficient, so a map with ``interactions=False``
has no exact counterpart there; atoms far apart approach it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import torch

from hqnn_forge._warnings import external_stacklevel
from hqnn_forge.rydberg.feature_map import (
    AQUILA_LIMITS,
    GlobalDrivePulseEncoding,
    RydbergFeatureMap,
)
from hqnn_forge.rydberg.lindblad import _populations_to_features

if TYPE_CHECKING:
    from braket.ahs import AnalogHamiltonianSimulation

__all__ = ["features_from_braket_ahs", "to_braket_ahs"]

#: µs and µm to s and m; rad/µs to rad/s is the inverse.
_MICRO = 1e-6

#: Aquila's ``rydberg.rydbergLocal.detuningRange`` in rad/µs (``[−1.25e8, 0]`` rad/s).
_LOCAL_DETUNING_RANGE = (-125.0, 0.0)


def _position_resolution() -> Decimal:
    """Aquila's position resolution in m as a ``Decimal``: ``0.01`` µm is ``1E-8`` m."""
    return Decimal(repr(AQUILA_LIMITS.position_resolution)) * Decimal("1E-6")


def _discretized(coordinate_um: float, resolution: Decimal) -> Decimal:
    """
    A coordinate in µm as m, rounded as ``AtomArrangement.discretize`` rounds it.

    ``round(Decimal(c) / δ) · δ`` for the coordinate ``c = x · 10⁻⁶`` in m
    (a ``float``, converted to ``Decimal`` exactly), ``round`` half to even.
    """
    metres = coordinate_um * _MICRO
    return round(Decimal(metres) / resolution) * resolution


def _local_detuning_violations(delta_local: float) -> list[str]:
    """
    The rules of Aquila's local detuning that ``Δ_local(t) = Δ_local``, constant, breaks.

    ``delta_local`` in rad/µs; module docstring, *Aquila's local detuning*.
    """
    low, high = _LOCAL_DETUNING_RANGE
    violations = []
    if delta_local != 0:
        violations.append(
            f"start and end at 0: the local detuning is Δ_local = {delta_local:.6g} rad/µs "
            "over the whole drive, ramps included, so it starts and ends there"
        )
    if delta_local > high:
        violations.append(
            f"values <= 0: Δ_local = {delta_local:.6g} rad/µs is positive, and Aquila's "
            f"rydbergLocal.detuningRange is [{low:.6g}, {high:.6g}] rad/µs"
        )
    if abs(delta_local) > -low:
        violations.append(
            f"magnitude <= {-low:.6g} rad/µs: |Δ_local| = {abs(delta_local):.6g} rad/µs "
            "exceeds rydbergLocal.detuningRange"
        )
    return violations


def _exportable(feature_map: Any) -> GlobalDrivePulseEncoding:
    """The encoding of a map a device can run; a ``TypeError`` or ``ValueError`` otherwise."""
    if not isinstance(feature_map, RydbergFeatureMap):
        raise TypeError(
            f"feature_map must be a RydbergFeatureMap; got {type(feature_map).__name__}."
        )
    encoding = feature_map.encoding
    if not isinstance(encoding, GlobalDrivePulseEncoding):
        raise TypeError(
            "to_braket_ahs exports a GlobalDrivePulseEncoding with t_ramp > 0 only: a "
            "device's Rabi frequency starts and ends at 0, and the square pulse of a "
            "PulseEncoding jumps at both ends. Build the map with GlobalDrivePulseEncoding("
            "..., t_ramp=..., n_ramp_segments=...) to export it."
        )
    if encoding.t_ramp == 0:
        raise ValueError(
            "to_braket_ahs exports a GlobalDrivePulseEncoding with t_ramp > 0 only: with "
            "t_ramp = 0 its Rabi frequency jumps at both ends, where a device's starts and "
            "ends at 0. Give the encoding a ramp, e.g. t_ramp >= omega / 250 for Aquila's "
            "slew bound."
        )
    return encoding


def to_braket_ahs(
    feature_map: RydbergFeatureMap, X: Any
) -> list[list[AnalogHamiltonianSimulation]]:
    """
    The map's programs for a batch of inputs, as Braket ``AnalogHamiltonianSimulation`` objects.

    One program per sample and readout time: entry ``[b][k]`` is the program
    of sample ``b`` read at the ``k``-th time of
    :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs` (a single time,
    the end of the drive, without ``readout_times``; the list of a sample
    then has one program).  Each is the register, the trapezoidal drive and
    the local detuning ``Δ_local`` with the sample's pattern ``h_k``, in SI
    units, the positions rounded to Aquila's 0.01 µm, as derived in the
    module docstring, which also states which settings of the map are refused
    and which are ignored.

    The SDK objects are returned rather than their IR: they are what
    ``LocalSimulator.run`` and ``AwsDevice.run`` take, and what the SDK's
    ``discretize(device)`` acts on, and ``program.to_ir()`` gives the IR.

    Parameters
    ----------
    feature_map:
        A :class:`~hqnn_forge.rydberg.RydbergFeatureMap` whose encoding is a
        :class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding` with
        ``t_ramp > 0``.
    X:
        Inputs of shape ``(n_samples, n_features_in)``, as for
        :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform`; column ``i``
        sets ``h_i`` of atom ``i``.

    Returns
    -------
    list of list of braket.ahs.AnalogHamiltonianSimulation
        ``n_samples`` lists of ``n_t`` programs each.

    Raises
    ------
    ImportError
        If the Braket SDK (the ``braket`` extra) is not installed.
    TypeError
        If ``feature_map`` is not a ``RydbergFeatureMap``, its encoding is a
        ``PulseEncoding``, or ``X`` is complex or boolean.
    ValueError
        If the encoding has ``t_ramp = 0``, or ``X`` has the wrong shape or a
        non-finite entry.

    Warns
    -----
    UserWarning
        On every call: the rules of Aquila's local detuning the programs
        break (start and end at 0, values at most 0, and the magnitude if
        ``Δ_local > 125`` rad/µs), each named.  The programs are exported as
        they are; the local simulator runs them.

    Examples
    --------
    A resonant atom under a ramped π pulse ends in ``|r⟩`` (``⟨n⟩ =
    sin²(ΩT/2) = 1`` for any ramp), so every shot reads it as excited:

    >>> import math, warnings
    >>> import numpy as np
    >>> from braket.devices import LocalSimulator
    >>> from hqnn_forge.rydberg import (
    ...     DEFAULT_C6, AtomRegister, GlobalDrivePulseEncoding, RydbergFeatureMap,
    ...     features_from_braket_ahs, to_braket_ahs,
    ... )
    >>> feature_map = RydbergFeatureMap(
    ...     AtomRegister.chain(1, 6.0),
    ...     GlobalDrivePulseEncoding(
    ...         1, omega=4 * math.pi, levels=2, t_ramp=0.0503, n_ramp_segments=8
    ...     ),
    ...     c6=DEFAULT_C6,
    ...     gamma=0.0,
    ... )
    >>> X = [[-3.0]]  # level 0: h = 0, Δ = 0
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")  # Aquila's local-detuning rules
    ...     programs = to_braket_ahs(feature_map, X)
    >>> np.random.seed(0)  # the local simulator draws its shots from NumPy's global generator
    >>> result = LocalSimulator("braket_ahs").run(
    ...     programs[0][0], shots=100, rydberg_interaction_coef=feature_map.c6 * 1e-30
    ... ).result()
    >>> features_from_braket_ahs(feature_map, [[result]]).tolist()
    [[1.0]]
    >>> feature_map.transform(X).round(decimals=12).tolist()
    [[1.0]]
    """
    encoding = _exportable(feature_map)
    pattern = encoding._pattern(X).tolist()
    try:
        from braket.ahs import (
            AnalogHamiltonianSimulation,
            AtomArrangement,
            DrivingField,
            LocalDetuning,
        )
        from braket.timings.time_series import TimeSeries
    except ImportError as error:
        raise ImportError(
            "to_braket_ahs needs the Amazon Braket SDK: install the braket extra, "
            'pip install -e ".[braket]" (amazon-braket-sdk).'
        ) from error

    violations = _local_detuning_violations(encoding.delta_local)
    if violations:
        warnings.warn(
            "the exported programs break the rules of Aquila's local detuning (an "
            "experimental capability), which would refuse them; the local simulator runs "
            "them. Broken: " + "; ".join(violations) + ".",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    resolution = _position_resolution()
    sites = [
        (_discretized(x, resolution), _discretized(y, resolution))
        for x, y in feature_map.register.positions.tolist()
    ]
    omega = encoding.omega / _MICRO
    delta_local = encoding.delta_local / _MICRO

    def series(points: Sequence[tuple[float, float]]) -> Any:
        ts = TimeSeries()
        for time, value in points:
            ts.put(time, value)
        return ts

    drives = []
    for program in feature_map.programs():
        assert isinstance(program, GlobalDrivePulseEncoding)
        ramp = program.t_ramp * _MICRO
        plateau_end = program.t * _MICRO
        end = program.duration * _MICRO
        if program.t > program.t_ramp:
            amplitude = [(0.0, 0.0), (ramp, omega), (plateau_end, omega), (end, 0.0)]
        else:  # a triangle: T = t_ramp, no plateau
            amplitude = [(0.0, 0.0), (ramp, omega), (end, 0.0)]
        flat = [(0.0, 0.0), (end, 0.0)]
        drives.append((end, amplitude, flat))

    programs: list[list[AnalogHamiltonianSimulation]] = []
    for h in pattern:
        row = []
        for end, amplitude, flat in drives:
            register = AtomArrangement()
            for site in sites:
                register.add(site)
            drive = DrivingField(
                amplitude=series(amplitude), phase=series(flat), detuning=series(flat)
            )
            local = LocalDetuning.from_lists([0.0, end], [delta_local, delta_local], h)
            row.append(AnalogHamiltonianSimulation(register=register, hamiltonian=drive + local))
        programs.append(row)
    return programs


def _shot_bits(shot: Any, n: int, where: str) -> list[int] | None:
    """
    The map's bits ``b_i = 1 − post_i`` of one shot, or ``None`` for a dropped shot.

    Dropped: a status other than ``"Success"``, a missing sequence, or an
    empty site in ``pre_sequence`` (an erasure).  A sequence of another
    length than ``n`` or with a value other than 0 and 1 is a ``ValueError``.
    """
    if getattr(shot, "status", None) != "Success":
        return None
    pre, post = getattr(shot, "pre_sequence", None), getattr(shot, "post_sequence", None)
    if pre is None or post is None:
        return None
    pre, post = [int(v) for v in pre], [int(v) for v in post]
    for name, sequence in (("pre_sequence", pre), ("post_sequence", post)):
        if len(sequence) != n or any(v not in (0, 1) for v in sequence):
            raise ValueError(
                f"{where}: every {name} must hold one bit, 0 or 1, per atom ({n}); "
                f"got {sequence!r}."
            )
    if 0 in pre:
        return None
    return [1 - v for v in post]


def features_from_braket_ahs(feature_map: RydbergFeatureMap, results: Any) -> torch.Tensor:
    """
    The map's features estimated from the shots of its Braket programs.

    ``results[b][k]`` is the result of program ``[b][k]`` of
    :func:`to_braket_ahs` (``task.result()`` of a device or of
    ``LocalSimulator("braket_ahs")``, an
    ``AnalogHamiltonianSimulationQuantumTaskResult``), so ``results`` has the
    nesting of the programs.  Atom ``i`` of a shot is in ``|r⟩`` when its
    ``post_sequence`` bit is 0; a shot that is not a success, or has an empty
    site in its ``pre_sequence``, is dropped (an erasure), and the features
    are the means of ``b_i`` and ``b_i b_j`` over the shots kept, in the
    order of :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform`.  The
    module docstring derives the convention, why dropping biases nothing, and
    why the map's ``readout_error`` is not applied.

    Parameters
    ----------
    feature_map:
        The map the programs were exported from: it gives the number of
        atoms, of readout times and ``correlations``.
    results:
        A sequence of ``n_samples`` sequences of ``n_t`` results, each with a
        ``measurements`` list of shots that have ``status``,
        ``pre_sequence`` and ``post_sequence`` (the SDK's ``ShotResult``).

    Returns
    -------
    torch.Tensor
        Shape ``(n_samples, n_features_out)``, ``float64``, on the CPU: the
        blocks of the times side by side, time-major.

    Raises
    ------
    TypeError
        If ``feature_map`` is not a ``RydbergFeatureMap``.
    ValueError
        If ``results`` is not nested ``(n_samples, n_t)`` with
        ``n_samples >= 1``, a sequence does not hold one bit (0 or 1) per
        atom, or a program has no shot left; the message names its sample and
        time.
    """
    if not isinstance(feature_map, RydbergFeatureMap):
        raise TypeError(
            f"feature_map must be a RydbergFeatureMap; got {type(feature_map).__name__}."
        )
    n = feature_map.n_features_in
    n_t = len(feature_map.programs())
    rows = list(results)
    if not rows or any(isinstance(row, (str, bytes)) or len(row) != n_t for row in rows):
        raise ValueError(
            f"results must hold one sequence of {n_t} results (one per readout time) per "
            f"sample, nested as the programs of to_braket_ahs, and at least one sample."
        )
    weights = [2 ** (n - 1 - i) for i in range(n)]  # atom 0 the most significant bit
    counts = torch.zeros(len(rows), n_t, 2**n, dtype=torch.float64)
    kept = torch.zeros(len(rows), n_t, 1, dtype=torch.float64)
    for b, row in enumerate(rows):
        for k, result in enumerate(row):
            where = f"results[{b}][{k}]"
            for shot in result.measurements or ():
                bits = _shot_bits(shot, n, where)
                if bits is None:
                    continue
                counts[b, k, sum(w * v for w, v in zip(weights, bits, strict=True))] += 1
                kept[b, k, 0] += 1
            if kept[b, k, 0] == 0:
                raise ValueError(
                    f"{where} has no shot left: every shot failed or had an empty site in "
                    "its pre_sequence, and those are dropped."
                )
    features = _populations_to_features(counts, pairs=feature_map.correlations) / kept
    return features.flatten(start_dim=1)
