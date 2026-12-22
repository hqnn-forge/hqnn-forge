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

so the program sets, for each sample and readout time, while Ω is on:

* **φ(t) = 0**: then ``e^(±iφ) = 1`` and the drive is
  ``Ω/2 (|g⟩⟨r| + |r⟩⟨g|) = Ω/2 X``, the map's first term.  (The SDK's
  local simulator writes the phase on the other operator,
  ``Ω e^(iφ) |r⟩⟨g|/2 + h.c.``; at ``φ = 0`` the two conventions agree.)
* **Δ_global(t) = +Δ_local, the local waveform −Δ_local, and the pattern
  h′_k = 1 − h_k** of the sample's ``h_k``: then atom ``k`` sees::

      −Δ_global n_k − (−Δ_local) h′_k n_k = −Δ_local n_k + Δ_local (1 − h_k) n_k
                                          = −Δ_local h_k n_k = −Δ_k n_k

  the map's second term with the map's sign; both write a positive
  detuning as lowering the energy of ``|r⟩``.  Here ``Δ_local > 0`` is the
  map's constant (``encoding.delta_local``); the SDK's local waveform
  ``Δ_local(t)`` is written ``Δ′(t)`` from here on, to keep the two apart.
  Why the sign moves into a global detuning, and what the program does
  before and after Ω is on, is derived in *Aquila's local detuning*.
* **The interaction** is the device's own, ``C6 / d_kl⁶`` with the device's
  ``C6`` at the program's positions: the map's third term when the device's
  ``C6`` is the map's (below).

**Atom order.**  Site ``k`` of the ``AtomArrangement`` is atom ``k`` of the
map, the row ``k`` of ``feature_map.register.positions``, fed by input column
``k``; entry ``k`` of the pattern is its ``h′_k = 1 − h_k``, and entry ``k`` of a shot's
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
``τ = t_ramp``, ``t_k = T_k + τ`` its duration) is the trapezoid of the
encoding's docstring, as points of a piecewise-linear time series, which the
SDK interpolates linearly between its points, between two edges of ``ε`` µs
on which Ω is 0 (*Aquila's local detuning*)::

    times   0,   ε,   ε + τ,   ε + T_k,   ε + t_k,   t_k + 2ε      (µs)
    Ω       0,   0,   Ω,       Ω,         0,         0             (rad/µs)

or, without a plateau (``T_k = τ``), the triangle ``(ε, 0), (ε + τ, Ω),
(ε + 2τ, 0)`` between the same two edges.  This is the drive ``Ω(t)``
itself, not the map's ``n_ramp_segments`` constant segments of it: the map
approximates the program, with the second-order error the encoding's
docstring derives (``t_ramp² ΔΩ / (24 n²)`` per edge, in the operator norm,
for one atom), and the local simulator integrates the program.  The phase is
the two points ``(0, 0), (t_k + 2ε, 0)``; the global detuning
``(0, Δ_local), (t_k + 2ε, Δ_local)``; the local detuning
``(0, 0), (ε, −Δ_local), (ε + t_k, −Δ_local), (t_k + 2ε, 0)``, with the
pattern ``h′_k``.  Every series ends at ``t_k + 2ε``, where the device reads
the atoms.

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
  ``n_steps``, ``readout_error``, ``position_jitter``, ``detuning_jitter``,
  ``rabi_spread``, ``global_rabi_jitter``, ``global_detuning_jitter`` and
  ``detuning_spread`` (with ``jitter_samples``, ``jitter_seed``),
  ``global_detuning_offset`` and ``correlations``, and the ``shots`` of
  :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform`.
  They are how the map models a device running the program: its interaction
  coefficient (``interactions=False`` is ``C6 = 0``), its decoherence, its
  detection error, its shot-to-shot positions, detuning offsets and global
  Rabi frequency and detuning, the
  spread of its Rabi frequency and its detuning over the array, the
  systematic error of its global detuning from the value programmed, and how
  many shots it is given and what is computed from them.  A device brings
  its own, and the program is the same with or without them: the programs
  of two maps that differ only in these settings are equal.  The positions
  exported are the nominal register,
  :attr:`~hqnn_forge.rydberg.RydbergFeatureMap.register`, not a displaced one.
  ``correlations`` and the readout error enter the reading of the results,
  :func:`features_from_braket_ahs`, as described there.

Aquila's local detuning
-----------------------
The local detuning is an experimental capability of Aquila, available on
request (AWS, *Explore Experimental Capabilities*).  The developer guide
states that "the time series of the local detuning field must start and end
at zero with all values being less than or equal to zero", and Aquila's
device properties (as printed by the Braket examples'
``01_Introduction_to_Aquila.ipynb``) give, in ``rydberg.rydbergLocal``,
``detuningRange`` ``[−1.25e8, 0]`` rad/s, ``detuningSlewRateMax``
``2.5e15`` rad/s² (2500 rad/µs²), ``siteCoefficientRange`` ``[0, 1]``,
``spacingRadialMin`` 4 µm between sites with a nonzero pattern entry, at
most 256 such sites, ``timeDeltaMin`` ``5E-8`` s (0.05 µs) between two
points of the series and ``timeResolution`` ``1E-9`` s (0.001 µs), and in
``rydberg.rydbergGlobal`` ``detuningRange`` ``[−1.25e8, 1.25e8]`` rad/s,
``timeMax`` ``4E-6`` s and the same ``timeDeltaMin`` and
``timeResolution``.  The map holds ``Δ_local > 0`` constant over the whole
drive, ramps included; written as the local waveform, that would start and
end at ``Δ_local`` and be positive (#822).  Two rewrites keep the rules, and
change nothing the map computes:

**The sign.**  Atom ``k``'s term is ``−Δ_global n_k − Δ′ h′_k n_k``.  With
``Δ_global = Δ_local``, ``Δ′ = −Δ_local`` and ``h′_k = 1 − h_k`` it is
``−Δ_local h_k n_k`` (*The Hamiltonian, term by term*): the same operator at
every time, so the same evolution, exactly, and the local waveform is
``−Δ_local ≤ 0``.  The pattern stays in ``[0, 1]``.  With ``levels = L``
the levels of ``h′`` are those of ``h`` mirrored: an atom at level ``m``,
``h = m/(L − 1)``, is exported at level ``L − 1 − m``, computed as
``(L − 1 − m)/(L − 1)``, so ``h′`` takes the same ``L`` values as ``h``, bit
for bit (``1 − m/(L − 1)`` misses some of them by one unit in the last
place, at ``L = 4`` for one).  With ``levels=None``, ``h′ = 1 − h`` in
``float64``.  Either way ``Δ_local − Δ_local h′_k`` is ``Δ_local h_k`` to a
few units of ``float64`` rounding, about ``10⁻¹⁵ Δ_local``.  The sites with
a nonzero ``h′_k`` are those with ``h_k < 1``, others than before;
``spacingRadialMin`` equals the register's ``min_spacing`` in
:data:`~hqnn_forge.rydberg.AQUILA_LIMITS`, which bounds every pair anyway.

**The ends.**  ``Δ′`` has to start and end at 0, and has to be
``−Δ_local`` while Ω is on: for two atoms with ``h_k ≠ h_l``, the two
equations ``Δ_global + Δ′ h′_k = Δ_local h_k`` and the same for ``l``
determine ``Δ′ = −Δ_local``, whatever ``Δ_global(t)`` is.  So ``Δ′`` ramps
from 0 to ``−Δ_local`` on an edge ``[0, ε]`` *before* Ω starts, and back to
0 on ``[ε + t_k, t_k + 2ε]`` *after* Ω ends, with ``Ω = 0`` on both edges.
There the Hamiltonian is diagonal in the basis of bitstrings ``|z⟩``::

    H(t) = −Σ_k Δ_k(t) n_k + Σ_{k<l} V_kl n_k n_l,      H(t) |z⟩ = E_z(t) |z⟩

for whatever ``Δ_k(t)`` the edge gives each atom, all ``H(t)`` commute, and
the edge's propagator is ``U = Σ_z e^(−i ∫E_z dt) |z⟩⟨z|``:

* **Before Ω starts** the state is ``|g…g⟩``, the ``z`` with no atom in
  ``|r⟩``, where ``E_z(t) = 0`` (``n_k |g⟩ = 0``): ``U |g…g⟩ = |g…g⟩``,
  exactly, without even a phase.
* **After Ω ends** ``U`` multiplies each amplitude ``⟨z|ψ⟩`` by a phase, so
  the populations ``|⟨z|ψ⟩|²`` are unchanged, and with them every feature
  (``⟨n_i⟩`` and ``⟨n_i n_j⟩`` are sums of populations) and the
  distribution of the shots.

So the edges change nothing the map computes, at any order in ``ε``: there
is nothing for the map to simulate or approximate on them.  They lengthen
the program by ``2ε``, and the device reads the atoms at ``t_k + 2ε`` with
the populations of the map's ``t_k``.  On a device the edges are time in
which an atom in ``|r⟩`` can decay (0.051 µs against lifetimes of tens of
µs, *No decay* under *Hardware realism* in ``docs/rydberg-model.md``), and
part of the faster decoherence AWS reports for programs with a local
detuning: those are the device's, as its other noise is.

**The edge's length** is the shortest the device allows once the program
is on the device's time grid::

    ε = max(timeDeltaMin, Δ_local / detuningSlewRateMax) + r
      = max(0.05 µs, Δ_local / (2500 rad/µs²)) + 0.001 µs

with ``r = 0.001`` µs the ``timeResolution``.  A device runs
``program.discretize(device)``, which rounds every time of every series on
its own to the nearest multiple of ``r`` (``round(Decimal(t) / r) · r``),
so each point moves by at most ``r/2`` and a step of ``g`` µs becomes a
multiple of ``r`` no shorter than ``g − r``.  An edge of ``ε`` therefore
lasts at least ``max(timeDeltaMin, Δ_local / detuningSlewRateMax)`` after
the rounding: its two points stay ``timeDeltaMin`` apart, and its slope, at
most ``Δ_local / (ε − r)``, stays within the slew bound.  An edge of
exactly ``timeDeltaMin`` has no such margin: when ``t_k`` lies half way
between two multiples of ``r``, the ``float64`` sums ``ε + t_k`` and
``t_k + 2ε`` can round in opposite directions, and the closing edge becomes
0.049 µs in the local series and in Ω's, a slope of 2551 rad/µs² at
``Δ_local = 125`` rad/µs (#841).  For every ``Δ_local`` within the range,
``≤ 125`` rad/µs, ``ε = 0.051`` µs, itself a multiple of ``r``; the
reference ``Δ_local = √3 · 4π = 21.8`` rad/µs ramps at 427 rad/µs².
``Δ_global = Δ_local`` is constant over the whole program, without edges of
its own: the guide's example program has a global detuning that starts and
ends away from 0 (AWS, *Submit an analog program using QuEra Aquila*), and no
rule asks for more.

**What is still checked.**  :func:`to_braket_ahs` reads the local waveform
it wrote, in rad/µs and µs, and names in one ``UserWarning`` each rule it
breaks; the map's programs at ``Δ_local ≤ 125`` rad/µs, with readout times
at least 0.05 µs and lasting at most 4 µs with the edges, break none, and
give no warning.  The check reads the times before ``discretize`` rounds
them, and what it passes keeps the rules after the rounding too: the edges
by the margin ``r`` of ``ε``; the hold at ``−Δ_local``, from ``ε`` (a
multiple of ``r``, so not moved) to ``ε + t_k`` (moved by at most
``r/2``), by lasting a multiple of ``r`` no shorter than ``t_k − r/2``,
hence at least ``timeDeltaMin = 50 r`` whenever ``t_k ≥ timeDeltaMin``; and
a program within 4 µs, a multiple of ``r``, by not rounding past it.  The
rules:

* *start and end at 0* and *values <= 0*: kept by construction, and
  checked all the same;
* *detuning range*: a value below ``−125`` rad/µs, i.e. ``Δ_local > 125``,
  which also puts ``Δ_global`` outside ``rydbergGlobal.detuningRange``;
* *slew*: ``|ΔΔ′/Δt| > 2500`` rad/µs² between two points, kept by ``ε``;
* *time step*: two points less than 0.05 µs apart: a program whose
  ``t_k`` is shorter than that;
* *duration*: a program, ``t_k + 2ε``, longer than Aquila's 4 µs
  (``AQUILA_LIMITS.duration_max``), which the encoding's own
  ``device_violations`` does not see, since it checks ``t_k`` without the
  edges.

The bounds are compared with a relative allowance of ``10⁻¹²`` for
``float64`` rounding (``ε = 0.051`` is not a binary fraction).  The register
and the drive are checked against Aquila by the existing checks, on
request, as before: ``feature_map.register.device_violations(AQUILA_LIMITS)``
and ``program.device_violations()`` for each of
:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`.  The drive's own
``rydbergGlobal.timeDeltaMin`` is ``min_time_step`` of
:class:`~hqnn_forge.rydberg.DeviceLimits`, which that check holds the edges
``τ`` and the plateau ``T_k − τ`` to (#836), on the times before
``discretize``; the local ``timeDeltaMin`` and the ``timeResolution`` are
not fields of it.  What ``discretize`` does to the drive's own points is
checked here, as the next section derives.

The drive on the device's grid
------------------------------
The drive's points ``ε + τ``, ``ε + T_k`` and ``ε + t_k`` are the map's
times, set by ``t_ramp`` and the readout times, moved by ``ε``, a multiple
of ``r``; they are off the grid of ``r`` unless those times are on it.
``discretize`` rounds each of them on its own, as it rounds the local
detuning's, to ``n r`` with ``n = round(Decimal(t · 10⁻⁶) / 10⁻⁹)``, ``t`` in
µs and ``t · 10⁻⁶`` the ``float`` in s the SDK stores, half to even.  Each
point moves by at most ``r/2``, so a step of ``g`` µs between two points
becomes a multiple of ``r`` between ``g − r`` and ``g + r``:

* **both ends on the grid**: it stays ``g``.  With ``τ`` and every readout
  time in whole ns (without readout times, the duration ``T + τ``) every
  point is on the grid, and the device runs the program as written: the
  benchmark's Aquila preset has ``τ = 0.05`` µs (#836, #838), and at the
  reference Ω ``T + τ = 0.3`` µs;
* **ends off the grid**: it can lose up to ``r``.  The two ends of an edge of
  ``τ = 0.05`` µs are the same fraction of ``r`` off the grid; when that
  fraction is ``½``, the ``float64`` sums ``ε + T_k`` and ``ε + t_k`` can lie
  either side of the half, by less than a unit in their last place at
  0.1505 µs, and round apart.
  Read at ``0.15 + 0.0005 k`` µs, ``k < 400``, the falling edge becomes 49 ns
  at 28 of the times, 0.1505 µs the first: under ``timeDeltaMin``, though
  every one of those programs passes ``device_violations``.
  :func:`shortest_drive_step` gives that step for one program, and the
  benchmark's Aquila preset refuses such readout times with it
  (``examples/benchmark_rydberg_features.py``, #853), and such a pulse,
  ``T = 0.2035`` µs at ``Ω = π/0.2035`` rad/µs among them (#857).

So a step of at least ``min_time_step + r`` keeps ``min_time_step`` after
the rounding, and one of at least ``min_time_step`` may not; a slope
``ΔΩ/g`` becomes at most ``ΔΩ/(g − r)``.  Within
:data:`~hqnn_forge.rydberg.AQUILA_LIMITS` that slope is at most
``15.8/0.049 = 322`` rad/µs² on every edge ``device_violations`` passes,
within the 400 of ``omega_slew_max``: on Aquila only ``timeDeltaMin`` can
break this way.

**Why the export checks rather than moves the points** (#842):

* **Putting the drive's times on the grid** would no longer write the
  program the map simulates whenever one of them is off it.  The pulse area
  of the series is ``Ω (c + d − a − b)/2`` for the points ``a, b, c, d`` of
  the rising and the falling edge, Ω linear between them, and with all four
  on the grid it is a multiple of ``Ω r/2``.  So the area ``Ω T_k`` of a
  ``T_k`` off the grid of ``r/2`` cannot be kept at all (rounding ``T_k`` to
  the grid moves it by up to ``Ω r/2 = 0.0063`` rad at the reference Ω), one
  half way between two multiples of ``r`` only with edges whose lengths
  differ by an odd multiple of ``r``, and a ``τ`` off the grid cannot keep
  its length.  Either way the exported Ω(t) is not the map's trapezoid, on
  which every feature depends.
* **A margin of one** ``r`` **on the encoding's edges and plateau**, as the
  local detuning's edges have, would refuse programs the device runs as
  written: the preset's 0.05 µs edge with readout times in whole ns,
  0.05 µs at every ``Ω ≤ 15.8`` rad/µs (#838).  The local detuning's edges
  are the export's own, on which Ω is 0 and their length changes no feature
  (*Aquila's local detuning*); ``τ`` and ``T_k`` are the map's.

:func:`to_braket_ahs` therefore writes the drive's times as they are and
rounds Ω's points as above into the series ``discretize`` gives.  Two points
that round to one time are one point of it, with the later point's value:
``discretize`` puts each rounded time into a new ``TimeSeries``, whose
``put`` on an equal ``Decimal`` overwrites the earlier value.  On that
series, the one the device receives, a second ``UserWarning`` names each
rule of ``rydbergGlobal`` the programs break, so that Aquila would refuse
them, with the number of programs that break it and the readout time of
the first:

* *time step*: two points of Ω less than ``min_time_step`` apart, 50 ns on
  Aquila (``AQUILA_LIMITS.min_time_step``, ``timeDeltaMin``), compared
  exactly: both are decimal multiples of ``r``;
* *slew*: a slope ``|ΔΩ|/Δt`` above ``omega_slew_max``, 400 rad/µs² on
  Aquila (``AQUILA_LIMITS.omega_slew_max``, ``rabiFrequencySlewRateMax``),
  with the allowance of ``10⁻¹²``.

A merge is a different pulse only where the two values differ:

* **Equal values**, the ends of a plateau of at most ``r``: Ω(t) of the merged
  series is that of the points rounded one by one, a plateau of 0 adding no
  area, so the device runs the map's trapezoid moved by the rounding as in
  any other program, each point by at most ``r/2``.  Read at 0.1003 µs with
  ``τ = 0.05`` µs, Ω is on ``0, 51, 101, 151, 202`` ns, both edges 50 ns at
  251.3 rad/µs², and the export does not warn.
* **Different values**, the ends of an edge ``τ`` of at most ``r`` (only an
  edge joins two points of different values, and only points at most ``r``
  apart can round to one time: two ``r`` apart, both half way between two
  ns, can, as their ``float64`` values can lie either side of the half; the
  falling edge of ``τ = 0.001`` µs read at 0.1075 µs has its ends at
  ``157.5 + 8·10⁻¹⁶`` and ``158.5 − 3.5·10⁻¹⁵`` ns, 0.03 and 0.13 of a
  unit in their last place off it, both rounded to 158): the merge drops the edge's first point, and
  Ω ramps from the point before it, a pulse other than the map's whether or
  not it keeps the rules.  ``τ = 0.0003`` µs read at 0.2003 µs gives Ω on
  ``0, 51, 251, 302`` ns: steps of at least 51 ns and at most 246.4
  rad/µs², which Aquila accepts, and a pulse area of 1.58 rad for the
  map's 2.51.  Read at 0.0403 µs it gives ``0, 51, 91, 142`` ns, a step of
  40 ns, which Aquila refuses.  A third ``UserWarning`` names these
  programs, their number and the first one's readout time: where Aquila
  accepts one, it runs a different pulse, which no rule of the device
  catches.  ``device_violations`` names such an edge before any rounding.

These are the bounds ``device_violations`` holds the map's times to, on the
times the device runs.  Only the times are rounded: ``discretize`` also
rounds Ω's values to the device's ``rabiFrequencyResolution``, which this
check does not apply.  The local simulator runs the programs as written,
without the rounding.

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

import itertools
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

__all__ = ["features_from_braket_ahs", "shortest_drive_step", "to_braket_ahs"]

#: µs and µm to s and m; rad/µs to rad/s is the inverse.
_MICRO = 1e-6

#: Aquila's ``rydberg.rydbergLocal.detuningRange`` in rad/µs (``[−1.25e8, 0]`` rad/s).
_LOCAL_DETUNING_RANGE = (-125.0, 0.0)

#: Aquila's ``rydberg.rydbergLocal.detuningSlewRateMax`` in rad/µs² (``2.5e15`` rad/s²).
_LOCAL_DETUNING_SLEW_MAX = 2500.0

#: Aquila's ``rydberg.rydbergLocal.timeDeltaMin`` in µs (``5E-8`` s).
_LOCAL_TIME_DELTA_MIN = 0.05

#: Aquila's ``timeResolution`` in ``rydbergLocal`` and ``rydbergGlobal``, in µs (``1E-9`` s):
#: the SDK's ``discretize`` rounds every time of a series to a multiple of it.
_TIME_RESOLUTION = 0.001

#: Relative allowance for ``float64`` rounding when a value is compared with a bound.
_ROUNDING = 1e-12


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


def _time_resolution() -> Decimal:
    """Aquila's ``timeResolution`` in s as a ``Decimal``: ``0.001`` µs is ``1E-9`` s."""
    return Decimal(repr(_TIME_RESOLUTION)) * Decimal("1E-6")


def _on_the_grid(time_us: float, resolution: Decimal) -> int:
    """
    A time in µs as the SDK's ``discretize`` rounds it, as a number of ``timeResolution`` steps.

    The time is stored as the ``float`` ``t · 10⁻⁶`` s (the ``TimeSeries.put``
    of :func:`to_braket_ahs`), and ``TimeSeries.discretize`` makes it
    ``round(Decimal(t) / r) · r``, with ``Decimal`` arithmetic and Python's
    ``round`` (half to even); this is the integer ``round(Decimal(t) / r)``
    (module docstring, *The drive on the device's grid*).
    """
    return round(Decimal(time_us * _MICRO) / resolution)


def _drive_on_the_grid(times: Sequence[float], values: Sequence[float]) -> tuple[int, float, bool]:
    """
    Ω as the SDK's ``discretize`` gives it: shortest step, steepest slope, and a merge of two values.

    ``times`` in µs and ``values`` (Ω) in rad/µs, the points of the drive as
    :func:`to_braket_ahs` writes them.  Each time ``t_j`` becomes ``n_j r``,
    ``n_j`` from :func:`_on_the_grid` and ``r = 0.001`` µs; the values are not
    rounded.  Points with one ``n`` are one point, with the later point's
    value, as ``TimeSeries.put`` keeps it in ``discretize``.  On that series,
    the shortest step ``n_(j+1) − n_j`` in steps of ``r`` (at least 1), the
    steepest slope ``|Ω_(j+1) − Ω_j| / ((n_(j+1) − n_j) r)`` in rad/µs², and
    whether a merge dropped a point whose value differs from the one kept,
    which makes the series a pulse other than the map's.  Module docstring,
    *The drive on the device's grid*.
    """
    resolution = _time_resolution()
    merged: dict[int, float] = {}
    dropped = False
    for time, value in zip(times, values, strict=True):
        n = _on_the_grid(time, resolution)
        dropped = dropped or (n in merged and merged[n] != value)
        merged[n] = value
    points = sorted(merged.items())
    steps = [(n1 - n0, abs(w1 - w0)) for (n0, w0), (n1, w1) in itertools.pairwise(points)]
    slopes = [change / (step * _TIME_RESOLUTION) for step, change in steps]
    return min(step for step, _ in steps), max(slopes), dropped


def _amplitude(program: GlobalDrivePulseEncoding) -> list[tuple[float, float]]:
    """
    Ω of one program as :func:`to_braket_ahs` writes it: ``(t, Ω)`` in µs and rad/µs.

    The trapezoid of :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`,
    ``(0, 0)``, ``(τ, Ω)``, ``(T_k, Ω)``, ``(t_k, 0)`` with ``τ = t_ramp``,
    ``T_k = t`` and ``t_k`` the program's duration, moved by the local
    detuning's edge ``ε`` (:func:`_edge`), with Ω 0 on ``[0, ε]`` and on
    ``[ε + t_k, t_k + 2ε]`` (module docstring, *The drive* and *Aquila's
    local detuning*).  ``(T_k, Ω)`` is left out when ``T_k = τ``, the
    triangle without a plateau.  The times are the ``float64`` sums the
    export stores, so that their rounding is the device's.
    """
    edge = _edge(program.delta_local)
    tau, plateau_end, t_k = program.t_ramp, program.t, program.duration
    if plateau_end > tau:
        drive = [(edge + tau, program.omega), (edge + plateau_end, program.omega)]
    else:  # a triangle: T = t_ramp, no plateau
        drive = [(edge + tau, program.omega)]
    return [(0.0, 0.0), (edge, 0.0), *drive, (edge + t_k, 0.0), (t_k + 2 * edge, 0.0)]


def shortest_drive_step(program: GlobalDrivePulseEncoding) -> float:
    """
    The shortest step between two points of a program's Ω as Aquila runs it, in µs.

    Ω as :func:`to_braket_ahs` writes it for ``program``, one of a map's
    :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs` (the encoding
    itself without readout times): the trapezoid moved by the local
    detuning's edge ``ε``, Ω 0 on both edges ``ε``.  Its times are rounded
    as the SDK's ``discretize`` rounds them for a device, each on its own to
    a multiple ``n r`` of Aquila's ``timeResolution`` ``r`` = 0.001 µs
    (1 ns), and points on one ``n`` merged (module docstring, *The drive on
    the device's grid*).  With ``n`` the shortest ``n_(j+1) − n_j`` of that
    series, an exact count of ``r``, the result is the step ``n r`` in µs,
    the unit of every other time of :mod:`hqnn_forge.rydberg`.

    It is computed as ``n / 1000``, the ``float`` nearest the decimal
    ``n · 10⁻³`` (``n`` and 1000 are exact in ``float64``, and division is
    correctly rounded; ``n * 0.001`` is not, and differs from it in the last
    place for 564 of the ``n <= 4000``).  So it prints as that decimal, 0.049
    for 49 ns, and compares with a bound written as a decimal of µs as the
    decimals do: rounding to the nearest ``float`` keeps the order of two
    numbers more than a unit in the last place apart, and ``n · 10⁻³`` lies
    at least 10⁻³ µs from 0.05 unless it equals it.  ``step <
    AQUILA_LIMITS.min_time_step`` is therefore exact, ``n < 50``, without the
    allowance of ``device_violations``.

    Aquila refuses the program when the step is below
    ``AQUILA_LIMITS.min_time_step``, 0.05 µs (``rydbergGlobal.timeDeltaMin``):
    :func:`to_braket_ahs` warns then, and the benchmark's Aquila preset
    refuses the readout time (#853) or the pulse (#857).  A step of the map's
    times of at least 0.05 µs can lose ``r`` where both its ends lie half way
    between two ns: the program read at 0.1505 µs with ``t_ramp = 0.05`` µs
    gives 0.049, the one read at 0.151 µs gives 0.05.  The Braket SDK is not
    needed.

    Parameters
    ----------
    program:
        A :class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding` with
        ``t_ramp > 0``, the programs :func:`to_braket_ahs` exports.

    Returns
    -------
    float
        The shortest step of Ω on the device's grid, in µs, a multiple of
        0.001 µs and at least 0.001 µs.

    Raises
    ------
    TypeError
        If ``program`` is not a ``GlobalDrivePulseEncoding``.
    ValueError
        If its ``t_ramp`` is 0, which :func:`to_braket_ahs` does not export.
    """
    if not isinstance(program, GlobalDrivePulseEncoding):
        raise TypeError(
            f"program must be a GlobalDrivePulseEncoding; got {type(program).__name__}."
        )
    if program.t_ramp == 0:
        raise ValueError(
            "program must have t_ramp > 0, as to_braket_ahs exports it: with t_ramp = 0 its "
            "Rabi frequency jumps at both ends, where a device's starts and ends at 0."
        )
    amplitude = _amplitude(program)
    n, _, _ = _drive_on_the_grid([t for t, _ in amplitude], [w for _, w in amplitude])
    return n / 1000  # n r with r = _TIME_RESOLUTION = 0.001 µs, the float nearest n · 10⁻³


def _edge(delta_local: float) -> float:
    """
    ``ε`` in µs, the edge on which the local detuning ramps between 0 and ``−Δ_local``.

    ``max(timeDeltaMin, Δ_local / detuningSlewRateMax) + timeResolution``
    (module docstring, *Aquila's local detuning*): 0.051 µs for
    ``Δ_local ≤ 125`` rad/µs, so that the edge keeps both bounds after the
    SDK's ``discretize`` has moved each of its ends by up to half a
    ``timeResolution``.
    """
    return max(_LOCAL_TIME_DELTA_MIN, delta_local / _LOCAL_DETUNING_SLEW_MAX) + _TIME_RESOLUTION


def _local_detuning_violations(
    times: Sequence[float], values: Sequence[float], duration_max: float
) -> list[str]:
    """
    The rules of Aquila's local detuning that one exported waveform breaks.

    ``times`` in µs and ``values`` (the SDK's ``Δ′(t)``) in rad/µs, the
    points of the local detuning as :func:`to_braket_ahs` writes them; the
    program lasts ``times[-1]``.  Module docstring, *Aquila's local
    detuning*, *What is still checked*.
    """
    low, high = _LOCAL_DETUNING_RANGE
    tol = 1 + _ROUNDING
    violations = []
    if values[0] != 0 or values[-1] != 0:
        violations.append(
            f"start and end at 0: the local detuning starts at {values[0]:.6g} and ends at "
            f"{values[-1]:.6g} rad/µs"
        )
    if max(values) > high:
        violations.append(f"values <= 0: the local detuning reaches {max(values):.6g} rad/µs")
    if min(values) < low * tol:
        violations.append(
            f"detuning range: the local detuning reaches {min(values):.6g} rad/µs, below "
            f"rydbergLocal.detuningRange [{low:.6g}, {high:.6g}] rad/µs, and the global "
            f"detuning {-min(values):.6g} rad/µs is outside rydbergGlobal.detuningRange "
            f"[{low:.6g}, {-low:.6g}] rad/µs"
        )
    steps = [
        (t1 - t0, abs(v1 - v0))
        for t0, t1, v0, v1 in zip(times[:-1], times[1:], values[:-1], values[1:], strict=True)
    ]
    slew = max(change / step for step, change in steps)
    if slew > _LOCAL_DETUNING_SLEW_MAX * tol:
        violations.append(
            f"slew: the local detuning changes by {slew:.6g} rad/µs², more than "
            f"rydbergLocal.detuningSlewRateMax {_LOCAL_DETUNING_SLEW_MAX:.6g} rad/µs²"
        )
    shortest = min(step for step, _ in steps)
    if shortest < _LOCAL_TIME_DELTA_MIN / tol:
        violations.append(
            f"time step: two points of the local detuning are {shortest:.6g} µs apart, less "
            f"than rydbergLocal.timeDeltaMin {_LOCAL_TIME_DELTA_MIN:.6g} µs (a readout time "
            "shorter than that)"
        )
    if times[-1] > duration_max * tol:
        violations.append(
            f"duration: a program lasts {times[-1]:.6g} µs with the two detuning edges, more "
            f"than {duration_max:.6g} µs"
        )
    return violations


def _drive_violations(on_the_grid: Sequence[tuple[float, int, float, bool]]) -> list[str]:
    """
    The rules of Aquila's global drive that Ω breaks on the device's grid, one message each.

    ``on_the_grid`` holds, for each program in the order of the readout
    times, its readout time ``t_k`` in µs and what :func:`_drive_on_the_grid`
    returns for its Ω: the shortest step ``n`` in steps of ``r``, the
    steepest slope ``s`` in rad/µs², and whether a merge dropped a point of
    another value (not a rule; :func:`_drive_merges`).  A step is short when ``n r`` is below
    ``min_time_step``, compared exactly: both are decimal multiples of ``r``,
    ``n`` against ``min_time_step / r`` (50 on Aquila).  A slope is steep when
    ``s`` exceeds ``omega_slew_max`` with the relative allowance of the other
    bounds, ``10⁻¹²``.  Both bounds are read from
    :data:`~hqnn_forge.rydberg.AQUILA_LIMITS` (#836, #838).  Each message gives
    the worst value over the programs that
    break the rule, their number and the first one's readout time.
    """
    shortest_allowed = Decimal(repr(AQUILA_LIMITS.min_time_step)) / Decimal(repr(_TIME_RESOLUTION))
    short = [(t_k, n) for t_k, n, _, _ in on_the_grid if n < shortest_allowed]
    steep = [
        (t_k, s)
        for t_k, _, s, _ in on_the_grid
        if s > AQUILA_LIMITS.omega_slew_max * (1 + _ROUNDING)
    ]
    ns = _TIME_RESOLUTION * 1000  # one r in ns
    found = []
    if short:
        found.append(
            f"time step: two points of Ω are {min(n for _, n in short) * ns:g} ns apart in "
            f"{len(short)} of {len(on_the_grid)} programs, the first read at {short[0][0]:g} "
            f"µs, less than rydbergGlobal.timeDeltaMin {AQUILA_LIMITS.min_time_step * 1000:g} ns"
        )
    if steep:
        found.append(
            f"slew: Ω changes by {max(s for _, s in steep):.6g} rad/µs² in {len(steep)} of "
            f"{len(on_the_grid)} programs, the first read at {steep[0][0]:g} µs, more than "
            f"rydbergGlobal.rabiFrequencySlewRateMax {AQUILA_LIMITS.omega_slew_max:.6g} rad/µs²"
        )
    return found


def _drive_merges(on_the_grid: Sequence[tuple[float, int, float, bool]]) -> str | None:
    """
    The programs whose Ω ``discretize`` turns into a pulse other than the map's, or ``None``.

    ``on_the_grid`` as for :func:`_drive_violations`; a program is named when
    two points of Ω with different values round to one time and the merge
    keeps only the later one, which takes a point of an edge ``τ`` of at most
    ``r`` (module docstring, *The drive on the device's grid*).  The message
    gives their number and the first one's readout time.
    """
    merged = [t_k for t_k, _, _, dropped in on_the_grid if dropped]
    if not merged:
        return None
    return (
        f"in {len(merged)} of {len(on_the_grid)} programs, the first read at {merged[0]:g} µs, "
        "two points of Ω with different values round to one ns, the ends of an edge t_ramp "
        "of at most 1 ns, and discretize keeps only the later one, so that Ω ramps from the "
        "point before it"
    )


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
            "ends at 0. Give the encoding a ramp, e.g. t_ramp >= 0.05 for Aquila's 0.05 µs "
            "between two waveform points and its slew bound."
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
    then has one program).  Each is the register, the trapezoidal drive, a
    global detuning ``Δ_local`` and a local detuning that ramps from 0 to
    ``−Δ_local`` and back on two edges where Ω is 0, with the pattern
    ``h′_k = 1 − h_k`` of the sample's ``h_k``, in SI units, the positions
    rounded to Aquila's 0.01 µm.  The module docstring derives that this is
    the map's Hamiltonian while Ω is on and leaves every feature unchanged
    on the edges, that it keeps the rules of Aquila's local detuning, and
    which settings of the map are refused and which are ignored.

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
        ``PulseEncoding``, or ``X`` is complex or boolean, holds something
        other than real numbers, or is a list or tuple of the tensors of a
        ``torch.func`` transform or a tensor on MPS (see
        :meth:`~hqnn_forge.rydberg.PulseEncoding.detunings`).
    ValueError
        If the encoding has ``t_ramp = 0``, or ``X`` is ragged, has the wrong
        shape or a non-finite entry.

    Warns
    -----
    UserWarning
        If a program breaks a rule of Aquila's local detuning, each named:
        the detuning range (``Δ_local > 125`` rad/µs), the slew, the time
        step (a readout time under 0.05 µs) or the duration (a program longer
        than 4 µs with its two detuning edges).  In a second one, if Ω breaks
        a rule of Aquila's global drive once the SDK's ``discretize`` has
        rounded its times to 1 ns, as a device runs it: two points less than
        ``AQUILA_LIMITS.min_time_step`` apart, or a slope above
        ``AQUILA_LIMITS.omega_slew_max`` (an edge of 0.05 µs whose ends lie
        half way between two ns can become 49 ns).  In a third, if
        ``discretize`` merges two points of Ω with different values, the
        ends of an edge ``t_ramp`` of at most 1 ns, into a pulse other than
        the map's, which Aquila would run where it keeps the rules; a merge of
        two equal values, the ends of a plateau of at most 1 ns, leaves the
        map's pulse and is not named.  Module docstring, *The drive on the
        device's grid*.  The programs are exported as they are; the local
        simulator runs them.

    Examples
    --------
    A resonant atom under a ramped π pulse ends in ``|r⟩`` (``⟨n⟩ =
    sin²(ΩT/2) = 1`` for any ramp), so every shot reads it as excited:

    >>> import math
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
    >>> programs = to_braket_ahs(feature_map, X)  # keeps Aquila's rules: no warning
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
    h = encoding._pattern(X)
    if encoding.levels is None:
        mirrored = 1 - h
    else:  # level m exported as level L − 1 − m, on the grid m/(L − 1) bit for bit
        top = encoding.levels - 1
        mirrored = (top - torch.round(h * top)) / top
    pattern = mirrored.tolist()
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

    # The waveforms in rad/µs and µs (module docstring, *The drive* and
    # *Aquila's local detuning*), one per readout time.
    delta = encoding.delta_local
    edge = _edge(delta)
    waveforms = []
    violations: list[str] = []
    # Ω of each program as discretize rounds it (module docstring, *The drive on the
    # device's grid*): its readout time, shortest step, steepest slope, and whether a
    # merge of two points with different values makes it another pulse.
    on_the_grid: list[tuple[float, int, float, bool]] = []
    for program in feature_map.programs():
        assert isinstance(program, GlobalDrivePulseEncoding)
        t_k = program.duration
        end = t_k + 2 * edge
        amplitude = _amplitude(program)
        local = [(0.0, 0.0), (edge, -delta), (edge + t_k, -delta), (end, 0.0)]
        for rule in _local_detuning_violations(
            [t for t, _ in local], [v for _, v in local], AQUILA_LIMITS.duration_max
        ):
            if rule not in violations:
                violations.append(rule)
        on_the_grid.append(
            (t_k, *_drive_on_the_grid([t for t, _ in amplitude], [w for _, w in amplitude]))
        )
        waveforms.append((end, amplitude, local))
    if violations:
        warnings.warn(
            "the exported programs break the rules of Aquila's local detuning (an "
            "experimental capability), which would refuse them; the local simulator runs "
            "them. Broken: " + "; ".join(violations) + ".",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    drive_violations = _drive_violations(on_the_grid)
    if drive_violations:
        warnings.warn(
            "the exported programs break the rules of Aquila's global drive once the SDK's "
            f"discretize has rounded their times to its {_TIME_RESOLUTION * 1000:g} ns "
            "timeResolution, as a device runs them, so Aquila would refuse them; the local "
            "simulator runs them as written. Broken: " + "; ".join(drive_violations) + ".",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    merges = _drive_merges(on_the_grid)
    if merges is not None:
        warnings.warn(
            "the exported programs differ from the map's pulse once the SDK's discretize has "
            f"rounded their times to its {_TIME_RESOLUTION * 1000:g} ns timeResolution, as a "
            "device runs them, so where Aquila accepts them it would run another pulse; the "
            "local simulator runs them as written. Merged: " + merges + ".",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    resolution = _position_resolution()
    sites = [
        (_discretized(x, resolution), _discretized(y, resolution))
        for x, y in feature_map.register.positions.tolist()
    ]

    def series(points: Sequence[tuple[float, float]]) -> Any:
        """A ``TimeSeries`` in SI units from points in µs and rad/µs."""
        ts = TimeSeries()
        for time, value in points:
            ts.put(time * _MICRO, value / _MICRO)
        return ts

    programs: list[list[AnalogHamiltonianSimulation]] = []
    for h_prime in pattern:
        row = []
        for end, amplitude, local in waveforms:
            register = AtomArrangement()
            for site in sites:
                register.add(site)
            drive_field = DrivingField(
                amplitude=series(amplitude),
                phase=series([(0.0, 0.0), (end, 0.0)]),
                detuning=series([(0.0, delta), (end, delta)]),
            )
            local_detuning = LocalDetuning.from_lists(
                [t * _MICRO for t, _ in local], [v / _MICRO for _, v in local], h_prime
            )
            row.append(
                AnalogHamiltonianSimulation(
                    register=register, hamiltonian=drive_field + local_detuning
                )
            )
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
