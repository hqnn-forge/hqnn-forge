"""
hqnn_forge.rydberg.feature_map
==============================
The fixed feature map of ``docs/rydberg-model.md``: a batch of classical
inputs goes in, a matrix of excitation probabilities comes out, and every
physical setting is recorded.

Units: ħ = 1, angular frequencies (Ω, Δ, γ, ``C6/r⁶``) in rad/µs, lengths in
µm, times in µs.  The inputs and the features are dimensionless.

The map, step by step
---------------------
For one sample ``x ∈ ℝ^N`` and a register of ``N`` atoms::

    x_i  →  Δ_i = Δ_max · σ(x_i)                           (PulseEncoding)
         →  H = Ω/2 Σ_i X_i − Σ_i Δ_i n_i + Σ_{i<j} V_ij n_i n_j   (rydberg_hamiltonian)
         →  ρ(T), from every atom in |g⟩, with dephasing γ   (evolve)
         →  F_i = ⟨n_i⟩ = Tr[ρ(T) n_i]                       (readout)
         →  p01 + (1 − p01 − p10) F_i      (optional detection error)

With ``position_jitter`` the third step evolves ``K`` displaced registers and
reads their mixture ``ρ̄(T)`` (see *Position jitter*); ``detuning_jitter``
adds a random offset to each ``Δ_i`` in each of the same ``K`` realisations,
and ``rabi_spread`` gives each atom its own, fixed ``Ω_i`` (see *Shot-to-shot
detuning and the Rabi-frequency spread*); ``global_rabi_jitter`` and
``global_detuning_jitter`` scale Ω and offset Δ of the whole array in each
realisation (see *Global shot-to-shot fluctuations*); ``detuning_spread``
gives each atom its own, fixed offset of Δ, and ``global_detuning_offset``
adds one fixed ``δ`` to every atom's Δ (see *The detuning spread*), and
*The draws* gives the order in which all of them are drawn (``δ`` draws
nothing).  With a
:class:`GlobalDrivePulseEncoding` the first step quantises the pattern,
``Δ_i = Δ_local · h_i``, and Ω ramps up and down over ``T + t_ramp`` with
the pulse area ``ΩT`` kept (see *A device-compatible pulse*).  With
``readout_times`` the last three steps are taken at each of several times,
one program per time, and the features of the times stand side by side (see
*Readout times*).

* **Which input feeds which atom.**  Column ``i`` of ``X`` sets the detuning
  of atom ``i``, the atom at row ``i`` of the register's positions, which is
  tensor factor (PennyLane wire) ``i`` of the Hamiltonian and feature column
  ``i`` of the result.  There is one input per atom, so the input width
  equals the number of atoms.
* **What carries data.**  Only the detunings.  Ω, ``T``, the positions,
  ``C6`` and γ are fixed controls, the same for every sample.
* **Sign of Δ.**  Δ is the laser frequency minus the transition frequency
  and enters ``H`` as ``−Δ n``; the encoding only produces ``Δ_i > 0``.

Encoding
--------
::

    Δ_i(x_i) = Δ_max · σ(x_i),        σ(x) = 1 / (1 + e^(−x))

σ is strictly increasing from 0 (``x → −∞``) to 1 (``x → +∞``), with
``σ(0) = ½``, so ``Δ_i`` lies in the open interval ``(0, Δ_max)`` for every
finite input.  The bound is enforced by this squashing function and not by
clipping, which would send every input beyond the range to the same
detuning.  There is no scale parameter: scaling the inputs is preprocessing.

The single-atom feature
-----------------------
Without interactions and dephasing each atom evolves alone under
``H_1 = [[0, Ω/2], [Ω/2, −Δ]]`` in the basis ``(|g⟩, |r⟩)``.  With
``n = (1 − Z)/2``::

    H_1 = −(Δ/2) · 1 + ½ (Ω X + Δ Z),        (Ω X + Δ Z)² = (Ω² + Δ²) · 1 = Ω_eff² · 1

so, with ``Ω_eff = √(Ω² + Δ²)``::

    e^(−i H_1 T) = e^(iΔT/2) [ cos(Ω_eff T/2) · 1 − i sin(Ω_eff T/2) · (Ω X + Δ Z)/Ω_eff ]

    ⟨r| e^(−i H_1 T) |g⟩ = −i e^(iΔT/2) · (Ω/Ω_eff) · sin(Ω_eff T/2)

    ⟨n⟩(T) = Ω²/Ω_eff² · sin²(Ω_eff T/2)

With the default pulse ``ΩT = π`` and ``s = Ω_eff/Ω = √(1 + (Δ/Ω)²)`` this is
``f(s) = sin²(π s/2) / s²``.  The default bound ``Δ_max = √3 Ω`` is the
detuning with ``s = 2``, the first zero of ``f``: ``f`` falls strictly from 1
at ``Δ = 0`` to 0 at ``Δ_max``, so the feature

::

    F_i = f( √(1 + 3 σ(x_i)²) )            (interactions off, γ = 0, default pulse)

is strictly decreasing in ``x_i`` and depends on no other input.  With
``γ > 0`` and no interactions the state is still a product of single-atom
states, and each feature solves, for its own ``Δ_i``, with ``p = ρ_rr`` and
``c = ρ_gr``::

    dp/dt = Ω · Im c,        dc/dt = −(γ/2 + iΔ) c − i (Ω/2)(2p − 1)

Readout and its order
---------------------
The features are ``⟨n_0⟩, …, ⟨n_{N−1}⟩``, in the order of the atoms.  With
``correlations=True`` the pair correlations ``⟨n_i n_j⟩``, ``i < j``, are
appended in the order ``(0,1), (0,2), …, (0,N−1), (1,2), …, (N−2,N−1)``,
which gives ``N + N(N−1)/2`` features.  Both are sums over the diagonal of ρ
(:func:`~hqnn_forge.rydberg.readout`).

Shots
-----
By default the features are exact expectation values.  With ``shots=S`` they
are estimated as a device would: ``S`` bitstrings ``b^(1), …, b^(S)`` are
drawn for each sample, each with probability ``ρ_kk`` for the basis state
``k`` (bit ``b_i = 1`` when atom ``i`` is found in ``|r⟩``), and::

    F̂_i = (1/S) Σ_s b_i^(s),        F̂_ij = (1/S) Σ_s b_i^(s) b_j^(s)

``b_i`` is 1 with probability ``Σ_k b_i(k) ρ_kk = ⟨n_i⟩`` and 0 otherwise, so
``F̂_i`` is the mean of ``S`` independent Bernoulli variables: unbiased, with
variance ``F_i (1 − F_i)/S``, i.e. standard error
``√(F_i (1 − F_i)/S) ≤ 1/(2√S)``.  The same holds for ``b_i b_j`` with
``⟨n_i n_j⟩``.  All features of a sample are computed from the same ``S``
bitstrings, so their errors are correlated, as on a device.

Detection error
---------------
By default every atom is read without error.  With
``readout_error=(p01, p10)`` (named and ordered as the ``readout_error`` of
the encoding layers) each atom's measured bit goes through the confusion
matrix::

    C = [[1 − p01,     p01],        row: the atom's state, 0 = |g⟩, 1 = |r⟩
         [    p10, 1 − p10]]        column: the bit read, 0 = g, 1 = r

``p01`` = P(read ``r`` | atom in ``|g⟩``), ``p10`` = P(read ``g`` | atom in
``|r⟩``), both dimensionless probabilities in ``[0, 1]``.  The bit read for an
atom depends on that atom's state alone: the errors of different atoms are
independent of each other and of the states of the other atoms.  For one atom
in state ``b ∈ {0, 1}`` the bit read, ``b̂``, is 1 with probability::

    P(b̂ = 1 | b) = p01 (b = 0),  1 − p10 (b = 1)   =   p01 + c b,    c = 1 − p01 − p10

Averaging over ``b``, which is 1 with probability ``⟨n_i⟩``::

    ⟨n̂_i⟩ = p01 + c ⟨n_i⟩

For ``i ≠ j`` the two bits are read independently given the bitstring
``b``, so ``E[b̂_i b̂_j | b] = (p01 + c b_i)(p01 + c b_j)
= p01² + p01 c (b_i + b_j) + c² b_i b_j``, and averaging over ``b``::

    ⟨n̂_i n̂_j⟩ = p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩

These are the exact features with the option, computed from the exact
``⟨n_i⟩`` and ``⟨n_i n_j⟩`` term by term as written.  The constant terms
``p01`` and ``p01²`` take ``Tr ρ = Σ_k ρ_kk = 1``; the solver keeps the trace
to rounding (about ``1e-14`` with dephasing), and the features differ from a
sum over ``ρ_kk`` by that much.  Only ``[0, 1]`` is required of each
probability, as for the layers, so ``c`` may be 0 (the bits read carry no
information about the state) or negative.

**With shots** the ``S`` bitstrings are drawn as above, and then each bit of
each shot is flipped as a device would misread it: a 0 reads 1 with
probability ``p01`` and a 1 reads 0 with ``p10``, independently.  The shots
are independent, so each bit read is 1 with probability ``⟨n̂_i⟩`` (each
product ``b̂_i b̂_j`` with ``⟨n̂_i n̂_j⟩``), and ``F̂_i`` is unbiased for the
exact feature with the error, ``F′ = ⟨n̂_i⟩``, with standard error
``√(F′(1 − F′)/S)``: the spread of a device with this error, not the spread
without it scaled by ``c``.

The flips are drawn from the same generator, **after every bitstring of the
call**: first the bitstrings of all samples, sample by sample as without the
error, so they are the same as without it, then, sample by sample in order,
one ``torch.rand((S, N), dtype=float64)`` of uniforms ``u``.  Row ``s`` of it
belongs to the ``s``-th shot with the shots sorted by basis index (they are
independent and identically distributed, so their order does not matter),
column ``i`` to atom ``i``; a 0 reads 1 when ``u < p01``, a 1 reads 0 when
``u < p10``.  ``readout_error=(0, 0)`` draws no flips and is the map without
the option bit for bit, on both paths and including the generator's state.

Position jitter
---------------
By default every atom sits exactly at its register position.  On a device the
positions vary from shot to shot.  With ``position_jitter=σ`` (in µm),
``jitter_samples=K`` and ``jitter_seed`` the map uses ``K`` realisations of
the register::

    r_i^(k) = r_i + σ z_ki,        k = 0, …, K − 1,    z_ki ∈ ℝ²

each coordinate of every ``z_ki`` an independent standard normal number, so
each Cartesian coordinate of each atom is displaced by an independent
``N(0, σ²)``.  The register lies in a plane, and only ``x`` and ``y`` are
displaced; an out-of-plane displacement ``δz`` would change a distance ``a``
by ``δz²/(2a)``, at second order only.

**What is averaged.**  Realisation ``k`` has its own couplings
``V_ij^(k) = C6 / |r_i^(k) − r_j^(k)|⁶`` and Hamiltonian ``H_k``, and
``ρ_k(T)`` evolves under ``H_k`` from every atom in ``|g⟩``, with the same
detunings, Ω, ``T`` and γ.  A shot that first takes a realisation ``k``
uniformly and then a bitstring ``b`` with probability ``(ρ_k)_bb`` gives ``b``
with probability ``(1/K) Σ_k (ρ_k)_bb = ρ̄_bb``, the diagonal of the mixture::

    ρ̄ = (1/K) Σ_k ρ_k(T)

and the map reads ``ρ̄``.  Every feature is a sum over the diagonal,
``F[ρ] = Σ_b w(b) ρ_bb`` with ``w(b) = b_i`` (or ``b_i b_j``), linear in
``ρ``, so ``F[ρ̄] = (1/K) Σ_k F[ρ_k]``: the exact features are the mean of the
``K`` features computed on the displaced registers, and with ``shots`` the
bitstrings are drawn from the diagonal of ``ρ̄``, as above.  The detection
error acts on each bit read, after the mixture.  ``ρ̄`` is summed in the order
``k = 0, …, K − 1`` and divided by ``K`` once, for each chunk of samples;
``K = 1`` gives ``ρ_0`` without a division.  :meth:`RydbergFeatureMap.states`
returns ``ρ̄``.

**Drawn once.**  The ``K`` displacement patterns are drawn at construction,
as one ``torch.randn((K, N, 2), dtype=float64)`` from a CPU
``torch.Generator`` seeded with ``jitter_seed`` (the first draw from it,
unless ``rabi_spread`` is on: *The draws*), entry ``[k, i, c]`` for
realisation ``k``, atom ``i`` and coordinate ``c`` (0 = ``x``, 1 = ``y``),
and realisation ``k`` is ``AtomRegister(positions + σ · z[k])``.  The same
``K`` registers serve every input sample and every call, so the map is a
deterministic function of its input and its config, and no draw depends on
the chunking.  ``ρ̄`` is therefore a Monte Carlo estimate, with ``K`` common
draws, of the average of ``ρ(T)`` over Gaussian positions, not a device's
fresh positions for every sample: its error, of order ``1/√K``, is the same
for every sample and does not average out over a data set.  For the same
reason ``jitter_seed`` has no unseeded default: like ``K`` it is required
with ``σ > 0`` (and refused without any option that draws), so
``get_config()`` fixes the draws,
and torch's global generator is neither read nor advanced.

**The spread of a coupling.**  For a pair at distance ``a`` along the unit
vector ``e``, ``|r_i^(k) − r_j^(k)| = a + σ e·(z_ki − z_kj) + O(σ²/a)``, and
``e·(z_ki − z_kj)`` is normal with variance 2.  ``V ∝ r⁻⁶`` gives
``δV/V = −6 δr/a`` to first order, so the standard deviation of the coupling
is ``6 √2 σ V / a``, the expression of the model page's *Hardware realism*.

**Without interactions** the positions enter nothing (they reach the
Hamiltonian only through ``V_ij``): all ``K`` Hamiltonians are the same
matrix, and the map evolves the register's own positions once.  Its features,
states and shot estimates are those of the map without jitter, bit for bit
(with ``detuning_jitter``, ``global_rabi_jitter`` or
``global_detuning_jitter`` the ``K`` realisations still differ in their
detunings or Rabi frequencies, on the register's own positions).

A realisation that brings two atoms so close that ``C6/r⁶`` is not finite in
``float64`` is refused at construction, with the error of
:meth:`~hqnn_forge.rydberg.AtomRegister.interaction_matrix` (or of
:class:`~hqnn_forge.rydberg.AtomRegister`) and the index of the realisation;
without interactions nothing is checked.  The ``C6/r⁶`` form itself is
long-distance (the model page does not use it below 4 µm), and no realisation
is refused for coming closer than that.  Nor is a realisation held to a
device's register bounds (:class:`DeviceLimits`): those bound the nominal
positions, :attr:`RydbergFeatureMap.register`, which a run programs, and the
displacements are the device's own spread about them.

The solver runs ``K`` times per chunk, so the cost grows ``K`` times; the
working memory grows by one tensor of the chunk's states, the sum.  The
displaced registers have their own couplings, and
:meth:`RydbergFeatureMap.step_count` takes a step count from all of them.

Shot-to-shot detuning and the Rabi-frequency spread
---------------------------------------------------
Two more device effects (#889), each off by default: a detuning offset that
is random from shot to shot, averaged as the positions are, and a spread of
the Rabi frequency over the array, which is static.

**Detuning offsets.**  With ``detuning_jitter=σ_Δ`` (rad/µs, ``>= 0``) atom
``i`` of realisation ``k`` has the detuning::

    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki,        k = 0, …, K − 1,    w_ki ~ N(0, 1)

the ``w_ki`` independent over the atoms and the realisations.  ``Δ_i(x_i)``
is the encoding's: ``Δ_max σ(x_i)`` of :class:`PulseEncoding`, or
``Δ_local h_i`` of :class:`GlobalDrivePulseEncoding`, and the offset is added
to it, with the sign of Δ (``H`` holds ``−Δ_i^(k) n_i``; the distribution is
symmetric, so a positive offset is as likely as a negative one).  It is the
same over the whole drive, ramps included, and at every readout time, and
may leave ``[0, Δ_max]``: it is the device's error, not a setting of the
program.  The physical picture is the Doppler shift of an atom whose
velocity is constant over one pulse and random between shots (*Noise* in
``docs/rydberg-model.md``): about 2π × 50 kHz ≈ 0.31 rad/µs at 12 µK in
Bernien et al. (2017, Supplementary §2.2, "Finite atomic temperature"),
independent for each atom.  Aquila's datasheet lists an "RMS shot-to-shot
variance in the detuning" of 0.18 rad/µs (Wurtz et al. 2023, §1.5) and names
two causes, laser noise and the Doppler shift of each atom's velocity
(§1.4); it does not say how much of it is common to all atoms (the laser's)
and how much each atom's own.  The model draws every atom's offset on its
own, the Doppler part; an offset common to the array is not modelled
separately.

**Why an average, and over the same realisations.**  A shot takes one set
of velocities and keeps it, so the state of a shot is ``ρ_k(T)`` of the
Hamiltonian with the offsets ``w_k``, and a shot drawn from a uniformly
chosen realisation gives the bitstring ``b`` with probability ``ρ̄_bb``, as
under *Position jitter*: the map reads the mixture ``ρ̄ = (1/K) Σ_k ρ_k(T)``,
and the features are the mean of the realisations' features.  It is an
average of evolutions under a static offset, not a Lindblad term: for a free
atom (Ω = 0) the coherence of realisation ``k`` turns as
``ρ_gr ∝ e^(−i Δ^(k) t)``, and the average over the Gaussian offset is
``E[e^(−i σ_Δ W t)] = e^(−σ_Δ² t² / 2)`` times the nominal one, a Gaussian
decay in ``t``, where dephasing at rate γ decays as ``e^(−γ t / 2)``.  For
one atom without dephasing each realisation has the detuned Rabi formula,
so::

    ⟨n⟩ = (1/K) Σ_k f(Ω, Δ + σ_Δ w_k),        f(Ω, Δ) = Ω²/(Ω² + Δ²) · sin²(√(Ω² + Δ²) T/2)

a Monte Carlo estimate, with ``K`` common draws, of ``E[f(Ω, Δ + σ_Δ W)]``,
``W`` standard normal, with standard error ``sd[f(Ω, Δ + σ_Δ W)] / √K``.

**The Rabi-frequency spread.**  With ``rabi_spread=s`` (dimensionless,
``>= 0``) atom ``i`` is driven at::

    Ω_i(t) = Ω(t) (1 + s u_i),        u_i ~ N(0, 1)

``Ω(t)`` the drive of the encoding (the square pulse's Ω, or each segment's
``Ω_k`` of a ramp), so the profile scales the whole waveform and atom ``i``
has the pulse area ``ΩT (1 + s u_i)``.  **The pattern is static** (decided
in #889): drawn once, the same in every shot and every realisation, and not
averaged.  The sources describe the spread over the array as a fixed
pattern and the fluctuation between shots as a separate, global effect:

* Wurtz et al. (2023), §1.4: "Due to imperfect holography of the Rydberg
  lasers, the Rabi frequency and detuning may be slightly different across
  the 2D array", listed apart from the laser noise that causes "a coherent
  shot-to-shot variance".  The datasheet (§1.5) gives the two as two rows:
  ``⟨δΩ²⟩^(1/2)/⟨Ω⟩ = 0.02``, the "RMS relative Rabi frequency
  inhomogeneity over the user region", and ``0.008``, the "RMS relative
  shot-to-shot variance in the Rabi frequency".
* Bernien et al. (2017), Supplementary §2.2 and Fig. S2b: "The fitted Rabi
  frequency for each atom across the array ... is homogeneous to within
  < 3%", one fitted value per atom, while "the global Rabi frequency
  fluctuates by small amounts from shot to shot" through pointing
  instability, a fluctuation of the whole beam.

So ``s`` is the inhomogeneity, 0.02 on Aquila.  The shot-to-shot part is
common to the array, a fluctuation of the global Ω, and is not modelled by
this option.  A static pattern means that one map is one device: a shot
sees the factors ``1 + s u_i`` of its map, and ``ρ̄`` averages over the
other effects only.  Another ``jitter_seed`` draws another device.  The
sources give the RMS over the array and no correlation length, so the
``u_i`` are drawn independent per atom; a profile smooth on the scale of the
spacing would make neighbours more alike than that.  Each factor must stay
positive, and a draw with ``1 + s u_i <= 0`` is refused at construction,
naming the atom: at ``s = 0.02`` that would take ``u_i <= −50``.  For one
atom without dephasing ``⟨n_i⟩ = f(Ω (1 + s u_i), Δ_i)`` exactly.

**One set of realisations.**  The pattern, the displacements and the offsets
are drawn from one generator, in the order of *The draws* below: realisation
``k`` is the displaced register ``k`` (or the register itself without
position jitter or interactions) with the offsets ``σ_Δ w[k]``, and every
realisation has the factors ``1 + s u``.  A shot's positions and velocities
are independent, so pairing ``z[k]`` with ``w[k]`` samples their joint
distribution, and the map evolves ``K`` realisations per chunk with both
options on, not ``K²``.

**The settings** (decided in #889).  ``jitter_samples`` and ``jitter_seed``
are reused, not renamed: ``K`` is the number of realisations and the seed
that of every draw, whatever the options.  ``K`` is required with an
averaged option (``position_jitter``, ``detuning_jitter`` and the two of
*Global shot-to-shot fluctuations*) and refused without; the seed is
required with any option that draws, and refused without (``rabi_spread``
alone takes a seed and no ``K``).  A config written before #889 has neither
new key and builds the same map.  :meth:`RydbergFeatureMap.get_config`
records ``detuning_jitter`` and ``rabi_spread`` only when they are above 0,
so the config of a map without them, and every cache key built from it, is
the one from before.

**Both off is the map without them.**  ``σ_Δ = 0`` and ``s = 0`` draw
nothing and build every Hamiltonian with the arguments of the map without
the options (the scalar Ω, the encoding's detunings), so features, states,
shot estimates and the state of the shots' generator are the same, bit for
bit, with and without position jitter.  **Without interactions** the
offsets and the factors still act, atom by atom: feature ``i`` depends on
``x_i``, ``w[:, i]`` and ``u_i`` only, so it does not depend on the
positions.  :meth:`RydbergFeatureMap.step_count` takes its spreads ``W``
from every realisation's Hamiltonian, offsets and factors included.

Global shot-to-shot fluctuations
--------------------------------
Two fluctuations common to the whole array and random between shots
(#896), each off by default and averaged over the same ``K`` realisations
as the positions and the per-atom offsets.  One laser drive addresses every
atom, with one ``Ω(t)`` and one ``Δ(t)`` (Wurtz et al. 2023, §1.3: the
detuning "sets how off resonant the global Rabi drive is"), and its noise
moves both for the whole array at once: §1.4 (*Laser noise*) names "a
coherent shot-to-shot variance and time-dependent noise in the Rabi
frequency Ω and detuning Δ".  Only the shot-to-shot part is modelled, as a
value fixed within a shot; noise that varies during the pulse is not.

**The global Rabi frequency.**  With ``global_rabi_jitter=s_g``
(dimensionless, ``>= 0``) atom ``i`` of realisation ``k`` is driven at::

    Ω_i^(k)(t) = Ω(t) (1 + s u_i) (1 + s_g g_k),        g_k ~ N(0, 1)

one ``g_k`` for every atom, every segment of the drive (ramps included) and
every readout time of realisation ``k``, the ``g_k`` independent over the
realisations; ``1 + s u_i`` is the static pattern above (1 without
``rabi_spread``).  The map computes ``(Ω(t) (1 + s_g g_k)) (1 + s u_i)``,
each factor left out when its option is off.  Atom ``i`` has the pulse area
``ΩT (1 + s u_i)(1 + s_g g_k)`` in realisation ``k``.  The figures:

* Wurtz et al. (2023), §1.5: ``⟨δΩ²⟩^(1/2)/⟨Ω⟩ = 0.008``, the "RMS relative
  shot-to-shot variance in the Rabi frequency", a row apart from the
  inhomogeneity over the user region (0.02, ``rabi_spread``).
* Bernien et al. (2017), Supplementary §2.2: "Primarily because of pointing
  instability, the global Rabi frequency fluctuates by small amounts from
  shot to shot", and Fig. S2a, of their Rabi oscillations: "a typical
  decay time of ∼ 6 µs, which is mainly limited by intensity fluctuations
  from shot to shot".

So ``s_g`` is the RMS of a relative fluctuation of the whole beam, 0.008 on
Aquila; ``g_k`` is common to the atoms because both sources describe the
fluctuation of the global Ω.  Each factor must stay positive, and a draw
with ``1 + s_g g_k <= 0`` is refused at construction, naming the
realisation: at ``s_g = 0.008`` that would take ``g_k <= −125``.

It is an average over a static parameter, not a Lindblad term.  For one
resonant atom (``Δ = 0``, ``s = 0``) realisation ``k`` has
``⟨n⟩_k(t) = sin²(Ω_k t/2) = ½ (1 − cos(Ω_k t))`` with
``Ω_k = Ω (1 + s_g g_k)``, and over a standard normal ``W``, with
``a = s_g Ω t``, ``E[cos(Ωt + aW)] = cos(Ωt) E[cos(aW)] − sin(Ωt) E[sin(aW)]
= cos(Ωt) e^(−a²/2)``: ``E[e^(iaW)] = e^(−a²/2)`` is the characteristic
function of ``W``, real, so ``E[sin(aW)] = 0``.  So::

    E[⟨n⟩(t)] = ½ (1 − cos(Ωt) e^(−(s_g Ω t)²/2))

the Rabi oscillation decays as a Gaussian in ``t``, where dephasing gives
the envelope ``e^(−γt/4)`` (*Noise* in ``docs/rydberg-model.md``).  In
general, for one atom without dephasing::

    ⟨n⟩ = (1/K) Σ_k f(Ω (1 + s u)(1 + s_g g_k), Δ)

a Monte Carlo estimate of ``E[f(Ω (1 + s u)(1 + s_g W), Δ)]`` with standard
error ``sd / √K``, ``f`` the detuned Rabi formula above.

**A detuning offset common to the array.**  With
``global_detuning_jitter=σ_c`` (rad/µs, ``>= 0``) atom ``i`` of realisation
``k`` has the detuning::

    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k,        c_k ~ N(0, 1)

one ``c_k`` for every atom of realisation ``k``, the ``c_k`` independent
over the realisations, computed as ``(Δ_i(x_i) + σ_Δ w_ki) + σ_c c_k`` with
each offset left out when its option is off, and entering ``H`` as Δ does,
``−Δ_i^(k) n_i``, over the whole drive and at every readout time.  The
offset of atom ``i``, ``σ_Δ w_ki + σ_c c_k``, is normal with variance
``σ_Δ² + σ_c²``, and the offsets of two atoms have the covariance
``σ_c²``.  **It
is an option of its own** (decided in #896): the datasheet's 0.18 rad/µs,
the "RMS shot-to-shot variance in the detuning" (Wurtz et al. 2023, §1.5),
has two causes, laser noise, common to the array, and the Doppler shift of
"each atom's velocity", each atom's own (§1.4), and no source gives the
split.  ``detuning_jitter`` draws all of it per atom; with both options a
run can put any share ``σ_c² / 0.18²`` on the laser while keeping each
atom's RMS at 0.18, ``σ_Δ² + σ_c² = 0.18²``.  No share is assumed here.

The two differ only where a feature depends on more than one atom's offset:
with interactions, and in the pair correlations.  One atom sees a normal
offset of the same variance either way, so its feature, and without
interactions every ``⟨n_i⟩``, has the same Gaussian average (that of
*Shot-to-shot detuning and the Rabi-frequency spread*): a measurement on one
atom at a time cannot split the two.  The pair correlations can.  Without
interactions and dephasing realisation ``k`` is a product state, so
``⟨n_i n_j⟩_k = ⟨n_i⟩_k ⟨n_j⟩_k`` and::

    ⟨n_i n_j⟩ = (1/K) Σ_k f(Ω, Δ_i + σ_c c_k) f(Ω, Δ_j + σ_c c_k)        (σ_Δ = 0)

a Monte Carlo estimate of ``E[f(Ω, Δ_i + σ_c W) f(Ω, Δ_j + σ_c W)]``, one
``W`` for both atoms; independent offsets of the same size estimate
``E[f(Ω, Δ_i + σ W)] E[f(Ω, Δ_j + σ W')]``, the product of the means, and
the two limits differ by the covariance of ``f(Ω, Δ_i + σ W)`` and
``f(Ω, Δ_j + σ W)`` over ``W``.  The global Ω correlates the atoms of a
realisation in the same way.

**Both off is the map without them.**  ``s_g = 0`` and ``σ_c = 0`` draw
nothing and leave every Hamiltonian as it was (*The draws*), so the map is
the one without them bit for bit, with and without the options of #731 and
#889.  :meth:`RydbergFeatureMap.get_config` records ``global_rabi_jitter``
and ``global_detuning_jitter`` only when they are above 0.  **Without
interactions** realisation ``k`` still has ``H_k = Σ_i (Ω (1 + s u_i)(1 +
s_g g_k)/2 X_i − (Δ_i + σ_Δ w_ki + σ_c c_k) n_i)``, a sum of single-atom
terms, so feature ``i`` depends on ``x_i``, ``u_i``, ``w[:, i]``, ``g`` and
``c`` only, and not on the positions; a pair column on its two atoms'
inputs.  :meth:`RydbergFeatureMap.step_count` takes its spreads ``W`` from
every realisation's Hamiltonian, with these factors and offsets.

The detuning spread
-------------------
A static pattern of detuning offsets over the array (#897), off by default:
the detuning's counterpart of ``rabi_spread``.  With
``detuning_spread=σ_s`` (rad/µs, ``>= 0``) atom ``i`` of realisation ``k``
has the detuning::

    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k + σ_s v_i,        v_i ~ N(0, 1)

with one ``v_i`` per atom, drawn once, the same in every shot, realisation,
segment of the drive (ramps included) and readout time, computed as
``((Δ_i(x_i) + σ_Δ w_ki) + σ_c c_k) + σ_s v_i`` with each term left out when
its option is off.  ``Δ_i(x_i)`` is the encoding's, ``Δ_max σ(x_i)`` or the
quantised ``Δ_local h_i``, and the offset enters ``H`` as Δ does,
``−Δ_i^(k) n_i``: atom ``i`` is ``σ_s v_i`` farther from the laser's
resonance than programmed (closer for ``v_i < 0``), and the offset may leave
``[0, Δ_max]``, as the device's error, not a setting of the program.  The
units are those of the datasheet's figure, an RMS of Δ in rad/µs, so ``σ_s``
is the standard deviation of the offsets over the array with no factor of
``2π``.

**The pattern is static** (the issue's model, and that of the source).
Wurtz et al. (2023), §1.4 (*Inhomogeneity*): "Due to imperfect holography
of the Rydberg lasers, the Rabi frequency and detuning may be slightly
different across the 2D array", one sentence for both, and the datasheet
(§1.5) gives the detuning's as a row of its own, ``⟨δΔ²⟩^(1/2) = 0.37``
rad/µs, the "RMS detuning inhomogeneity over the user region", apart from
the "RMS shot-to-shot variance in the detuning", 0.18 rad/µs
(``detuning_jitter``), as the "RMS relative Rabi frequency inhomogeneity
over the user region", 0.02 (``rabi_spread``), stands apart from the
"RMS relative shot-to-shot variance in the Rabi frequency", 0.008
(``global_rabi_jitter``).  So ``σ_s`` is the inhomogeneity, 0.37 rad/µs on
Aquila, modelled as ``rabi_spread`` models its twin: one map is one device,
``ρ̄`` averages over the other effects only, and another ``jitter_seed``
draws another device; the source gives an RMS and no correlation length,
so the ``v_i`` are independent per atom.

**The systematic error of the global detuning is not part of it: it is
the option ``global_detuning_offset``** (decided in #897 and #906).  The
datasheet's next row, ``δΔ = 0.63`` rad/µs, is the "Systematic error in
global detuning from specified value" (§1.5):

* it is *global*, an error of the one detuning the laser applies to the
  whole array (§1.3: Δ "sets how off resonant the global Rabi drive is"),
  so it is the same for every atom and is no difference between atoms; a
  share of it in ``v_i`` would make the atoms' shares independent, as an
  inhomogeneity is and a common offset is not;
* it is *systematic*: a fixed deviation from the value programmed, written
  ``δΔ`` where the rows of a spread write ``⟨δ…²⟩^(1/2)`` and name an RMS,
  so the datasheet gives its size and neither its sign nor a distribution,
  and a normal draw of it would add both.

So it is not drawn: it is the option ``global_detuning_offset``, below.

For one atom without dephasing and without the averaged options the
feature is ``f(Ω (1 + s u), Δ + σ_s v)`` exactly, ``f`` the detuned Rabi
formula above, with no Monte Carlo error; its average over devices (over
seeds) is ``E[f(Ω (1 + s u), Δ + σ_s W)]``, ``W`` standard normal.

**Drawn second, after ``u``** (decided in #907).  ``v`` is block 2 of
*The draws*, and with ``σ_s > 0`` block 1, ``u``, is drawn also when
``rabi_spread`` is off, so ``v`` is the second ``N`` normals of the seed
and depends on the seed and ``N`` alone, as ``u`` does: the device, both
of its patterns, does not change with ``K`` (a Monte Carlo choice, not a
device value) or with the other options, so a check of the average over
``K`` at one seed compares one device.  Turning ``σ_s`` on leaves ``u``
as it was and moves the blocks after it, the displacements, offsets and
global fluctuations, to other normals of the seed, as turning ``s`` on did
in #889.  The pattern is the same in every realisation and adds no solver
run: with ``σ_s`` alone the map evolves one Hamiltonian per chunk, as
without any option, and ``jitter_samples`` is refused, as for
``rabi_spread`` alone.
The seed is required.  ``σ_s = 0`` draws nothing and leaves every
Hamiltonian as it was, so the map is the one without the option bit for
bit, with and without the options above, and
:meth:`RydbergFeatureMap.get_config` records ``detuning_spread`` only when
it is above 0.  **Without interactions** feature ``i`` depends on ``x_i``,
``u_i``, ``w[:, i]``, ``g``, ``c`` and ``v_i`` only, so not on the
positions.  :meth:`RydbergFeatureMap.step_count` takes its spreads ``W``
from every realisation's Hamiltonian, with the static offsets.

**The systematic offset** (#906).  With ``global_detuning_offset=δ``
(rad/µs, a finite number of either sign, default 0) atom ``i`` of
realisation ``k`` has the detuning::

    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k + σ_s v_i + δ

computed as ``(((Δ_i(x_i) + σ_Δ w_ki) + σ_c c_k) + σ_s v_i) + δ`` with each
term left out when its option is off, ``δ = 0`` among them: one ``δ`` for
every atom, shot, realisation, segment of the drive (ramps included) and
readout time, deterministic.  **The sign of δ is that of Δ** (*Sign of Δ*
above): ``δ`` is the device's detuning minus the one programmed, and ``H``
holds ``−(Δ_i(x_i) + δ) n_i``, so ``δ > 0`` puts the laser ``δ`` farther
above every atom's transition than programmed.  The encodings program
``Δ_i(x_i) >= 0``: ``δ > 0`` moves every atom away from resonance, and
``δ < 0`` towards it, and through it for an atom with ``Δ_i(x_i) < −δ``,
which no input reaches without the option.  Like the offsets above it is
the device's error, not a setting of the program: ``Δ_i + δ`` may leave
``[0, Δ_max]``, and the programs, their device limits and
:func:`~hqnn_forge.rydberg.to_braket_ahs` do not see it.  The datasheet
gives its size and no sign, so a run brackets it with ``δ = +0.63`` and
``δ = −0.63`` rad/µs rather than drawing it.  It draws nothing: it takes
neither ``jitter_seed`` nor ``jitter_samples`` (alone it refuses both),
every block of *The draws* is the same for every ``δ``, and it adds no
solver run.  ``δ = 0`` (``−0.0`` too) skips the addition, so the map is the
one without the option bit for bit, and
:meth:`RydbergFeatureMap.get_config` records ``global_detuning_offset``
only when it is not 0.

For one atom without dephasing and without the other options the feature
is ``f(Ω, Δ + δ)`` exactly.  ``f`` is even in its detuning, so the sign of
``δ`` against ``Δ`` shows: ``f(Ω, Δ + δ) ≠ f(Ω, Δ − δ)`` for ``Δ ≠ 0``, and
at ``δ = −Δ`` the atom is resonant and oscillates fully,
``⟨n⟩(t) = sin²(Ωt/2)``, which ``δ = +Δ`` (a detuning of ``2Δ``) does not.
**Without interactions** feature ``i`` depends on ``δ`` besides the
inputs and draws named above, still not on the positions, and
:meth:`RydbergFeatureMap.step_count` takes its spreads ``W`` from the
Hamiltonians with ``δ``.

The draws
---------
**The one statement of the order.**  Everything random of the map is drawn
at construction from one CPU ``torch.Generator`` seeded with
``jitter_seed``, in this order, each block only when its option is above 0,
all ``float64``:

1. ``u = randn((N,))``: ``u[i]`` the Rabi-frequency pattern of atom ``i``
   (``rabi_spread``), drawn also with ``s = 0`` when ``σ_s > 0``;
2. ``v = randn((N,))``: ``v[i]`` the static detuning offset of atom ``i``
   (``detuning_spread``);
3. ``z = randn((K, N, 2))``: ``z[k, i, c]`` the displacement of coordinate
   ``c`` (0 = ``x``, 1 = ``y``) of atom ``i`` in realisation ``k``
   (``position_jitter``), drawn also without interactions;
4. ``w = randn((K, N))``: ``w[k, i]`` the detuning offset of atom ``i`` in
   realisation ``k`` (``detuning_jitter``);
5. ``g = randn((K,))``: ``g[k]`` the global Rabi-frequency fluctuation of
   realisation ``k`` (``global_rabi_jitter``);
6. ``c = randn((K,))``: ``c[k]`` the global detuning offset of realisation
   ``k`` (``global_detuning_jitter``).

``global_detuning_offset`` (#906) is a fixed number and draws nothing, so
no block is drawn for it, and every block above is the same for every
``δ``.

Realisation ``k`` takes row ``k`` of every block drawn: the register
``positions + σ z[k]`` (the register itself without position jitter or
interactions), the offsets ``σ_Δ w[k]``, the factor ``1 + s_g g[k]`` and the
offset ``σ_c c[k]``; every realisation has the factors ``1 + s u`` and the
offsets ``σ_s v``.  So the
map evolves ``K`` realisations per chunk with any options on, not a product
of counts.  The static patterns come first, the averaged blocks after
them.  **A new averaged option appends its block after the last one, and a
new static option its block after the last static one, with every static
block before it drawn whenever it is on**, so a config without the new
option draws what it drew before.  The order keeps five things:

* the displacements are the first block whenever ``s = σ_s = 0``, so a
  config from before #889 draws the displacements it drew then;
* ``u`` and ``v`` come first and each depends on the seed and ``N`` alone,
  so the device, its Rabi-frequency and its detuning pattern, does not
  change with ``K`` or with the other options;
* ``z`` is drawn with ``σ > 0`` also without interactions (where no register
  is built from it), so every later block is the same with and without
  them, as the benchmark's arms A and B need;
* ``g`` and ``c`` (#896) come after the blocks of #889, so a config with
  ``s_g = σ_c = 0``, every config from before #896 among them, draws the
  ``u``, ``z`` and ``w`` it drew then;
* ``v`` (#897) is drawn only with ``σ_s > 0``, and ``u`` without ``s``
  only then, so a config with ``σ_s = 0``, every config from before #897
  among them, draws the ``u``, ``z``, ``w``, ``g`` and ``c`` it drew then.
  Turning ``σ_s`` on keeps ``u`` and moves ``z``, ``w``, ``g`` and ``c`` to
  other normals (*The detuning spread*).

A device-compatible pulse
-------------------------
:class:`PulseEncoding` is an idealisation (*Hardware realism* in
``docs/rydberg-model.md``).  :class:`GlobalDrivePulseEncoding` replaces it
with what a device with a local detuning pattern can run: ``h_i`` on ``L``
equally spaced levels, scaled by one ``Δ_local``, and a trapezoidal global
``Ω(t)`` whose edges last ``t_ramp`` each, evolved as ``n_ramp_segments``
constant segments per edge at their midpoints.  Its class docstring derives
the level boundaries, the pulse area and the second-order error of the
segments.  The map evolves the segments in time order, each with
:func:`evolve` from the previous one's state, for every realisation of the
register; the readout, the detection error and the mixture over positions
act on the final state as above.  With dephasing each segment takes its own
number of solver steps, ``n_steps`` scaled down by its duration (*Solver
steps per segment*), and :meth:`RydbergFeatureMap.step_count` chooses
``n_steps`` for the whole chain.
:meth:`GlobalDrivePulseEncoding.device_violations` checks the pulse against
:data:`AQUILA_LIMITS`, on request only.

Solver steps per segment
------------------------
With ``γ > 0`` every segment ``(Ω_k, τ_k)`` of the drive, in the time order
of :meth:`GlobalDrivePulseEncoding.segments` (a square pulse is the one
segment ``(Ω, T)``), is one :func:`evolve` call with a step count of its
own.  For ``n = n_steps`` and ``T = encoding.t`` in µs, the duration of the
square pulse of the same area::

    p_k = the largest integer >= 0 with 2^p_k τ_k <= T,      n_k = ceil(n / 2^p_k)

so a segment in the band ``T/2^(p+1) < τ_k <= T/2^p`` takes ``n/2^p`` steps,
rounded up (``p_k = 0`` for ``τ_k = 0``).  Its step ``dt_k = τ_k / n_k`` is
bounded on both sides: ``n_k >= n/2^p_k`` and ``2^p_k τ_k <= T`` give::

    dt_k <= 2^p_k τ_k / n <= T / n

and where ``2^p_k`` divides ``n``, ``dt_k = 2^p_k τ_k / n > T/(2n)``, since
``2^(p_k+1) τ_k > T``.  **No step is longer than the square pulse's step
``T/n``**, where ``2^p_k`` divides ``n`` every step is within a factor 2 of
it, and the number of steps of a segment grows with its duration: fewer than
``2 n τ_k / T + 1``, since ``n/2^p_k < 2 n τ_k / T`` before the rounding
up.  Each segment's splitting error is of second order in its own ``dt_k``
(:func:`evolve`).

* **What keeps ``n``.**  A segment longer than ``T/2`` has ``p = 0`` and
  ``n`` steps: the square pulse (``τ = T``) makes the same single
  :func:`evolve` call with the same ``n_steps`` as before this rule
  existed, bit for bit, and so do ``t_ramp = 0``, the plateau of every ramp
  with ``t_ramp < T/2`` and a triangle with one segment per edge
  (``τ = T``).  The short segments of an edge take fewer: at the Aquila
  edge of the benchmark preset, ``τ = 0.05/32`` µs and ``T = 0.25`` µs,
  ``T/τ = 160``, so ``p = 7`` and ``ceil(200/128) = 2`` steps each, and
  the pulse of 65 segments takes ``200 + 64 · 2 = 328`` steps instead of
  ``65 · 200 = 13 000``.
* **Why powers of two.**  Let ``P`` be the largest ``p_k``.  Where
  ``2^P`` divides ``n``, every count is exactly ``n_k = n / 2^p_k``, so
  doubling ``n`` doubles every segment's count, ``n_k(2n) = 2 n_k(n)``:
  each count is a fixed multiple ``2^(−p_k)`` of one ``n``, which the
  two-run estimate of :meth:`RydbergFeatureMap.step_count` needs (its
  counts are all multiples of ``2^P``).  ``ceil(n τ_k / T)``, the count
  closest to the durations, does not have this: ``ceil(2x)`` is
  ``2 ceil(x)`` only for some ``x``, and a segment whose count does not
  double between the two runs drops out of their difference, entirely at
  ``x <= ½`` (one step at ``n`` and at ``2n``).  Integer counts that are a
  fixed fraction of every ``n`` in a doubling sequence are fractions
  ``1/2^p`` of it.
* **The two properties of #507.**  The counts depend on ``n_steps`` and the
  drive only, never on the data or the chunk, so a sample's features still
  depend on the chunking by rounding only (:meth:`RydbergFeatureMap.transform`),
  and they are a function of :meth:`RydbergFeatureMap.get_config`, which
  records ``n_steps`` and the encoding:
  :attr:`RydbergFeatureMap.segment_steps` returns them.
* **Without dephasing** :func:`evolve` is exact and uses no steps; the
  counts change nothing.

Readout times
-------------
By default the map reads once, at the end of the drive, at
:attr:`RydbergFeatureMap.evolution_time` (``T``, or ``T + t_ramp`` for a
ramped drive).  With ``readout_times=(t_1, …, t_m)``, ``n_t = m`` strictly
increasing times in µs on the same clock, from the start of the drive to the
measurement, with ``0 <= t_1 < … < t_m <= evolution_time``, it reads at each
of them, and the features are the blocks of the single readout side by side,
**time-major**::

    F = (F(t_1), F(t_2), …, F(t_m)),     F(t_k) = ⟨n_0⟩, …, ⟨n_{N−1}⟩ [, ⟨n_0 n_1⟩, …, ⟨n_{N−2} n_{N−1}⟩]

each block in the order of *Readout and its order*, so column
``k · w + j`` (``k`` counted from 0) is feature ``j`` at ``t_(k+1)``, with
``w = N``, or ``N + N(N−1)/2`` with ``correlations``, and ``n_t · w``
features in all.

**One program per time.**  A device measures destructively: reading the
atoms ends the run, so a feature at ``t_k`` comes from a run of its own, a
program that lasts ``t_k`` and is read at its end.  The map simulates these
programs (:meth:`RydbergFeatureMap.programs`):

* :class:`PulseEncoding`: the square pulse of ``t_k``,
  ``PulseEncoding(..., t=t_k)``.
* :class:`GlobalDrivePulseEncoding`: the encoding's drive with **both edges
  kept and the plateau shortened**, ``GlobalDrivePulseEncoding(..., t=t_k −
  t_ramp)``: a rising edge of ``t_ramp``, a plateau of ``t_k − 2 t_ramp`` and a
  falling edge of ``t_ramp``, so it lasts ``t_k`` and has the area
  ``Ω (t_k − t_ramp)``.  Ω, ``Δ_local``, ``levels``, ``t_ramp`` and
  ``n_ramp_segments`` are the encoding's, so the slope of the edges, the
  device's bounded quantity, stays ``Ω / t_ramp``.  The shortest such program
  is the two edges without a plateau: ``t_k >= 2 t_ramp`` is required, which
  is the encoding's own ``t_ramp <= t`` for ``t = t_k − t_ramp``.
* The program of ``t_k = evolution_time`` is the encoding itself, with its
  own ``T`` (``evolution_time − t_ramp`` rounds and need not give it back).

**No time after the end of the pulse.**  ``t_m <= evolution_time`` is
required, because the encoding's ``T`` is the unit of two guarantees.  The
solver steps (*Solver steps per segment*): a segment of ``τ <= T`` takes
``ceil(n / 2^p)`` steps with ``p >= 0``, none longer than ``T / n``, while a
longer one would take ``n`` steps longer than that.  And the device check:
every program lies within the encoding's pulse, which its own
``device_violations`` checks.  The bound limits no feature.  Program ``k`` is
built from ``t_k`` and the encoding's settings other than ``T``, none of
which depends on ``T`` (``Δ_max`` and ``Δ_local`` default to ``√3 Ω``), so
to read later the pulse is lengthened to the last time,
``PulseEncoding(..., t=t_m)`` or ``GlobalDrivePulseEncoding(..., t=t_m −
t_ramp)``: every block is the features of the same program as with a shorter
pulse, to rounding without dephasing and to the solver's error with it (the
steps are measured against the longer ``T``).  Five π pulses at Ω, for
example, are ``PulseEncoding(N, omega=Ω, t=5π/Ω)`` with
``readout_times=(π/Ω, 2π/Ω, …, 5π/Ω)``.  The injectivity of *Pulse* in
``docs/rydberg-model.md`` and the neglect of decay (``T ≪ τ_r``) are stated
for ``ΩT = π``; a longer pulse is a choice of ``T`` like any other.

**Snapshots and programs.**  Under a square pulse the generator ``𝓛`` of the
master equation is constant, so for ``ρ₀ = |g…g⟩⟨g…g|``::

    ρ(t_k) = e^(𝓛 t_k) ρ₀ = e^(𝓛 (t_k − t_(k−1))) e^(𝓛 t_(k−1)) ρ₀ = e^(𝓛 τ_k) ρ(t_(k−1))

with ``τ_k = t_k − t_(k−1)`` and ``t_0 = 0``: the state at ``t_k`` of one long
pulse is the state at the end of the program of ``t_k``, and the two readings
coincide.  The map evolves one pulse, in the pieces ``τ_1, τ_2, …``, each
from the state the one before returned (:func:`evolve` with ``rho0``), and
reads after each; so does a :class:`GlobalDrivePulseEncoding` with
``t_ramp = 0``, whose drive is that square pulse.  Under a ramp they do not
coincide: the program of ``t_k`` ramps Ω down before it is read, where a
snapshot of the long pulse would read on the plateau (or an edge).  The programs share the rising edge and the start
of the plateau, though: program ``k`` is the rising edge, the plateau
``Ω`` for ``P_k = T_k − t_ramp`` with ``T_k = t_k − t_ramp``, and the falling
edge.  On the plateau the generator is constant again, so
``e^(𝓛 P_k) = e^(𝓛 (P_k − P_(k−1))) e^(𝓛 P_(k−1))`` (``P_0 = 0``), and the map
evolves the rising edge and the plateau in the pieces ``P_1, P_2 − P_1, …``
and, from the state after piece ``k``, the falling edge, which it reads:
program ``k``, up to the cut of its plateau.  A plateau piece of zero length
in the first program (``t_1 = 2 t_ramp``) is left out, as
:meth:`GlobalDrivePulseEncoding.segments` leaves out a plateau of zero.  The
cost is that of the longest program and ``n_t`` falling edges, not of all
programs; the working memory holds the ``n_t`` states of one chunk.

* **How exact.**  Each piece and each segment of an edge is one
  :func:`evolve` call.  Without dephasing every call is exact, and block
  ``k`` is the features of program ``k`` to rounding; the first block, whose
  calls are those of its program, bit for bit.  With dephasing each call is a
  splitting with its own steps, and block ``k`` is program ``k``'s to the
  solver's error, which :meth:`RydbergFeatureMap.step_count` bounds on every
  time.
* **Steps.**  Every piece and edge segment takes ``ceil(n / 2^p)`` steps by
  *Solver steps per segment*, ``p`` measured against the encoding's ``T``.
  No piece is longer than ``T`` (``t_k <= evolution_time``; a plateau piece is
  at most ``T − t_ramp``), so ``p >= 0`` and **no step is longer than
  ``T / n_steps`` at any readout time**, and every count is a fixed fraction
  ``2^(−p)`` of ``n``: the chain of each time is one of the chains
  :meth:`~RydbergFeatureMap.step_count` derives its estimate for.
* **The default is unchanged.**  ``readout_times=None`` reads at
  ``evolution_time`` alone: the encoding's own program, as the one piece
  ``(Ω, T)`` of a square pulse, or the rising edge, the plateau
  ``T − t_ramp`` and the falling edge, the :func:`evolve` calls of the map
  before readout times existed, with the same steps, bit for bit.
  ``readout_times=(evolution_time,)`` makes the same calls and differs only in
  :meth:`~RydbergFeatureMap.states` (below) and :meth:`~RydbergFeatureMap.get_config`.
* **Shots.**  Each time is read from its own runs: ``S`` bitstrings per sample
  *and* time, ``S · n_t`` per sample in all, drawn from the diagonal of that
  time's state, independently of the other times.  They are drawn sample by
  sample and, within a sample, time by time from ``t_1`` on, so the stream
  does not depend on the chunking, and with one time it is the stream of the
  map without readout times.  With a detection error the flips follow every
  bitstring of the call as before, sample by sample and time by time, one
  ``torch.rand((S, N))`` each, on the shots of that time sorted by basis
  index.
* **Jitter.**  The ``K`` registers drawn at construction serve every time;
  each time reads the mixture ``ρ̄(t_k) = (1/K) Σ_r ρ_r(t_k)``.
* **The states.**  With readout times :meth:`RydbergFeatureMap.states`
  returns ``(n_samples, n_t, 2^N, 2^N)``, entry ``[b, k]`` the state read at
  ``t_(k+1)``, and :func:`readout` of it, flattened behind the sample axis,
  ``readout(states, pairs=correlations).flatten(start_dim=1)``, is
  :meth:`~RydbergFeatureMap.transform` (without a detection error): the
  ``(n_samples, n_t, w)`` features read out row by row are the time-major
  blocks above.  Without readout times the shape is that of before,
  ``(n_samples, 2^N, 2^N)``.
* **Device limits.**  Each program is a pulse of its own, checked by its own
  :meth:`GlobalDrivePulseEncoding.device_violations` (on request, as the
  encoding is).  Program ``k`` differs from the encoding only by a plateau
  shorter by ``evolution_time − t_k``: the same Ω, ``Δ_local``, slope and
  edges, and a duration ``t_k <= T + t_ramp``, so it breaks no limit the
  encoding keeps but ``min_time_step``: its plateau ``t_k − 2 t_ramp`` can be
  shorter than the step bound where the encoding's is not (#836).

Not an encoding layer
---------------------
:class:`RydbergFeatureMap` is a preprocessing step, like
:class:`~hqnn_forge.preprocessing.PCANormalizer`, followed by any classifier.
It is not an ``nn.Module``, has no PennyLane circuit (``qlayer``) and no
trainable weights, so the encoding-layer contract
(``hqnn_forge.encoding.EncodingLayer``) does not apply to it, and neither do
the gate-based noise options (``noise_level``, ``apply_depolarizing_noise``,
``apply_readout_error``): its noise is the dephasing rate γ and its own
``readout_error``.  Nothing is differentiated; the results
carry no gradient.
"""

from __future__ import annotations

import inspect
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np
import torch

from hqnn_forge.rydberg.hamiltonian import (
    MAX_ATOMS,
    _bits,
    _finite_tensor,
    rydberg_hamiltonian,
)
from hqnn_forge.rydberg.lindblad import (
    _ROUNDING_PER_STEP,
    _chunked_doubling_count,
    _doubling_count,
    _hermitian,
    _non_negative_number,
    _populations_to_features,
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
    _shown,
)

__all__ = [
    "AQUILA_LIMITS",
    "DeviceLimits",
    "GlobalDrivePulseEncoding",
    "PulseEncoding",
    "RydbergFeatureMap",
]

#: One readout time as the map evolves it: the ``(Ω, τ)`` segments of its piece,
#: continued by the next time, and those of its tail, evolved from the end of the
#: piece and then read (``RydbergFeatureMap._schedule``).
_Read = tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]


class _Realisation(NamedTuple):
    """
    One realisation the map evolves (*The draws* in the module docstring).

    ``register`` is the ``k``-th displaced register or the map's own;
    ``offsets`` the per-atom detuning offsets ``σ_Δ w_k``, shape ``(N,)``, in
    rad/µs; ``rabi_factor`` the global factor ``1 + s_g g_k``; ``offset``
    the global detuning offset ``σ_c c_k`` in rad/µs.  Each of the last three
    is ``None`` when its option is off.
    """

    register: AtomRegister
    offsets: torch.Tensor | None
    rabi_factor: float | None
    offset: float | None


def _listed(options: tuple[tuple[str, float], ...]) -> str:
    """``"a=0.0, b=0.0 and c=0.0"``: the options and their values, for a message."""
    named = [f"{name}={value!r}" for name, value in options]
    return ", ".join(named[:-1]) + f" and {named[-1]}"


#: Matrix entries one chunk may hold per tensor when ``chunk_size`` is not
#: given: ``2^20`` ``complex128`` entries are 16 MiB.  A sample of ``N`` atoms
#: has ``4^N`` entries, so the default chunk is ``2^20 / 4^N`` samples (at
#: least 1): 4096 at 4 atoms, 256 at 6, 1 at 10.
_CHUNK_ENTRIES = 2**20


def _check_encoding_keys(
    encoding: Mapping[Any, Any], kind: type[PulseEncoding | GlobalDrivePulseEncoding]
) -> None:
    """
    A ``TypeError`` naming ``encoding`` for a key ``kind`` does not take or a missing one it requires.

    The keys are the parameters of ``kind``'s constructor, in their order;
    those without a default are required.  Checked before the call, whose own
    ``TypeError`` names ``__init__`` and not the argument.
    """
    parameters = inspect.signature(kind).parameters.values()
    names = [parameter.name for parameter in parameters]
    for key in encoding:
        if key not in names:
            raise TypeError(
                f"encoding has the key {key!r}, which {kind.__name__} does not take; its keys "
                f"are {', '.join(names)}."
            )
    for parameter in parameters:
        if parameter.default is inspect.Parameter.empty and parameter.name not in encoding:
            raise TypeError(
                f"encoding lacks the key {parameter.name!r}, which {kind.__name__} requires."
            )


def _seed(value: Any, name: str) -> int:
    """``value`` as a seed of ``torch.Generator.manual_seed``: an integer in ``[0, 2^64)``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or not 0 <= int(value) < 2**64
    ):
        raise ValueError(f"{name} must be an integer in [0, 2^64); got {_shown(value)}.")
    return int(value)


def _flag(value: Any, name: str) -> bool:
    """
    ``value`` if it is a Python ``bool``, else a ``TypeError`` naming the argument.

    A NumPy bool is refused too (#527), as ``ccz`` of the encoding layers and
    the classifier trunk refuses it; the message names ``bool(...)`` for it.
    """
    if not isinstance(value, bool):
        hint = f" Pass bool({name}) for a NumPy bool." if isinstance(value, np.bool_) else ""
        raise TypeError(f"{name} must be a bool; got {value!r}.{hint}")
    return value


def _halvings(tau: float, t: float) -> int:
    """
    ``p``, the largest integer ``>= 0`` with ``2^p τ <= T``; 0 when ``τ`` or ``T`` is 0.

    A segment of ``τ`` µs in the band ``T/2^(p+1) < τ <= T/2^p`` (*Solver
    steps per segment* in the module docstring).  From the binary exponents
    of the two floats (``math.frexp``: ``x = m 2^e`` with ``½ <= m < 1``), so
    the comparison is exact, with no product that could round or overflow:
    ``2^p τ <= T`` is ``m_τ 2^(e_τ + p) <= m_T 2^(e_T)``, which holds for
    ``p = e_T − e_τ`` when ``m_τ <= m_T`` and for one less otherwise.
    """
    if tau <= 0 or t <= 0:
        return 0
    m_tau, e_tau = math.frexp(tau)
    m_t, e_t = math.frexp(t)
    return max(0, e_t - e_tau - (1 if m_tau > m_t else 0))


def _segment_steps(
    segments: tuple[tuple[float, float], ...], t: float, n_steps: int
) -> tuple[int, ...]:
    """
    The solver steps of each ``(Ω_k, τ_k)`` segment at ``n_steps``: ``ceil(n / 2^p_k)``.

    ``p_k = _halvings(τ_k, T)``; ``-(-n >> p)`` is ``ceil(n / 2^p)`` in
    integers.  The rule is derived under *Solver steps per segment* in the
    module docstring.
    """
    return tuple(-(-n_steps >> _halvings(tau, t)) for _, tau in segments)


def _readout_times(value: Any, evolution_time: float, t_ramp: float) -> tuple[float, ...] | None:
    """
    ``value`` as the strictly increasing readout times in µs, or ``None``.

    A tuple or a list of finite numbers ``>= 0`` (no tensor, array or bool, as
    for the times of :func:`evolve`), at least one, each at most
    ``evolution_time`` and at least ``2 t_ramp``, the program of two edges
    without a plateau (*Readout times* in the module docstring).
    """
    if value is None:
        return None
    if not isinstance(value, (tuple, list)):
        raise TypeError(
            f"readout_times must be None, a tuple or a list of times in µs; "
            f"got {type(value).__name__}."
        )
    if not value:
        raise ValueError(
            "readout_times must hold at least one time; pass None to read at the evolution "
            "time alone."
        )
    times = tuple(_non_negative_number(t, f"readout_times[{k}]") for k, t in enumerate(value))
    for k in range(1, len(times)):
        if times[k] <= times[k - 1]:
            raise ValueError(
                f"readout_times must be strictly increasing; got readout_times[{k - 1}]="
                f"{times[k - 1]!r} and readout_times[{k}]={times[k]!r}."
            )
    for k, t in enumerate(times):
        if t > evolution_time:
            raise ValueError(
                f"readout_times[{k}] must be at most the evolution time {evolution_time!r} µs, "
                f"the end of the encoding's pulse; got {t!r}.  To read later, lengthen the "
                f"encoding's pulse to the last time."
            )
        if t < 2 * t_ramp:
            raise ValueError(
                f"readout_times[{k}] must be at least 2 * t_ramp = {2 * t_ramp!r} µs, the "
                f"program of both edges without a plateau; got {t!r}."
            )
    return times


class PulseEncoding:
    """
    The map from inputs to bounded pulse parameters: ``Δ_i = Δ_max · σ(x_i)``.

    One input per atom sets that atom's detuning through the logistic
    function ``σ(x) = 1/(1 + e^(−x))``; the Rabi frequency Ω and the pulse
    duration ``T`` are fixed, the same for every atom and sample.  Input
    column ``i`` gives the detuning of atom ``i``.  The module docstring
    states the conventions and derives what the defaults give.

    Parameters
    ----------
    n_features:
        Width of the inputs, an integer ``>= 1``: the number of atoms.
    omega:
        Rabi frequency Ω in rad/µs, finite and positive (the coefficient of
        ``X`` in the Hamiltonian is ``Ω/2``).  Required: Ω sets the scale of
        the model, and ``docs/rydberg-model.md`` names ``4π`` rad/µs as its
        reference value, not as a default.
    t:
        Pulse duration ``T`` in µs, finite and ``>= 0``.  Default: ``π/Ω``,
        a π pulse (``ΩT = π``).
    delta_max:
        Upper bound ``Δ_max`` of the detunings in rad/µs, finite and
        positive; the lower bound is 0.  Default: ``√3 Ω``, the first zero of
        the single-atom feature at ``ΩT = π``.

    Attributes
    ----------
    n_features : int
    omega : float
    t : float
        The resolved duration, ``π/Ω`` if none was given.
    delta_max : float
        The resolved bound, ``√3 Ω`` if none was given.

    Raises
    ------
    ValueError
        If ``n_features`` is not an integer ``>= 1``, ``omega`` or
        ``delta_max`` is not a finite number ``> 0``, ``t`` is not a
        finite number ``>= 0``, or ``omega`` is so small or so large that a
        default (``π/Ω`` or ``√3 Ω``) is not finite.

    Examples
    --------
    >>> import math
    >>> from hqnn_forge.rydberg import PulseEncoding
    >>> encoding = PulseEncoding(2, omega=4 * math.pi)
    >>> encoding.t  # ΩT = π
    0.25
    >>> round(encoding.delta_max / encoding.omega, 12)  # √3
    1.732050807569
    >>> (encoding.detunings([[0.0, math.log(3)]]) / encoding.delta_max).tolist()  # σ(x)
    [[0.5, 0.75]]
    """

    def __init__(
        self,
        n_features: int,
        *,
        omega: float,
        t: float | None = None,
        delta_max: float | None = None,
    ) -> None:
        self._n_features = _positive_integer(n_features, "n_features")
        self._omega = _finite_number(omega, "omega", positive=True)
        # ΩT = π and Δ_max = √3 Ω, the defaults of docs/rydberg-model.md.
        self._t = math.pi / self._omega if t is None else _non_negative_number(t, "t")
        self._delta_max = (
            math.sqrt(3.0) * self._omega
            if delta_max is None
            else _finite_number(delta_max, "delta_max", positive=True)
        )
        # π/Ω overflows for a subnormal Ω and √3 Ω for an Ω next to the largest float.
        if not (math.isfinite(self._t) and math.isfinite(self._delta_max)):
            raise ValueError(
                "omega must give a finite default t = π/Ω and delta_max = √3 Ω; "
                f"got omega={self._omega!r}."
            )

    @property
    def n_features(self) -> int:
        """Width of the inputs: one per atom."""
        return self._n_features

    @property
    def omega(self) -> float:
        """Rabi frequency Ω in rad/µs."""
        return self._omega

    @property
    def t(self) -> float:
        """Pulse duration ``T`` in µs."""
        return self._t

    @property
    def delta_max(self) -> float:
        """Upper bound ``Δ_max`` of the detunings in rad/µs."""
        return self._delta_max

    def detunings(self, X: Any) -> torch.Tensor:
        """
        The detunings ``Δ_i = Δ_max · σ(x_i)`` of a batch of inputs.

        Parameters
        ----------
        X:
            Inputs of shape ``(n_samples, n_features)``, any real-valued
            array-like.  They are converted to ``float64`` and not modified.
            A list or tuple of tensors is read as its values, as one tensor
            is: whatever derivative its tensors carry (``requires_grad``, a
            forward-mode tangent), the result has none.

        Returns
        -------
        torch.Tensor
            Shape ``(n_samples, n_features)``, ``float64``, in rad/µs, on the
            device of ``X`` and without a gradient: entry ``[b, i]`` is the
            detuning of atom ``i`` for sample ``b``.

        Raises
        ------
        TypeError
            If ``X`` is complex or boolean, holds something other than real
            numbers (``None``, text, other objects), is a list or tuple of
            the tensors of a ``torch.func`` transform (``grad``, ``jvp``),
            which NumPy cannot read: pass ``torch.stack(...)`` of them, or
            is a tensor on MPS, which has no ``float64``: pass ``X.cpu()``.
        ValueError
            If ``X`` is ragged, does not have shape
            ``(n_samples, n_features)``, or holds a NaN or an infinity (a
            non-finite input is an error, not a
            value to squash).

        Notes
        -----
        ``0 < Δ_i < Δ_max`` holds for every finite input in exact arithmetic.
        In ``float64``, ``σ(x)`` rounds to 1 for ``x`` above about 37 and to
        0 for ``x`` below about −700, where ``Δ_i`` equals a bound.  The exact
        lower value depends on how the torch build evaluates σ: −709.8 where
        ``e^(−x)`` overflows, −745.2 where ``e^x`` itself rounds to 0.
        """
        n = self._n_features
        x = _finite_tensor(X, "X", detached=True).detach()
        if x.ndim != 2 or x.shape[1] != n:
            raise ValueError(
                f"X must have shape (n_samples, {n}), one input per atom; "
                f"got shape {tuple(x.shape)}."
            )
        return self._delta_max * torch.sigmoid(x)

    def get_config(self) -> dict[str, Any]:
        """
        The constructor arguments, as a fresh JSON-serialisable dict.

        ``t`` and ``delta_max`` are the resolved values, so
        ``PulseEncoding(**encoding.get_config())`` is the same pulse whatever
        the defaults are.
        """
        return {
            "n_features": self._n_features,
            "omega": self._omega,
            "t": self._t,
            "delta_max": self._delta_max,
        }

    def __repr__(self) -> str:
        return (
            f"PulseEncoding(n_features={self._n_features}, omega={self._omega!r}, "
            f"t={self._t!r}, delta_max={self._delta_max!r})"
        )


@dataclass(frozen=True)
class DeviceLimits:
    """
    Bounds a device puts on a pulse and on a register.

    The first four fields and ``min_time_step``, the last, bound the pulse
    and are checked by :meth:`GlobalDrivePulseEncoding.device_violations`;
    the four in between bound the positions and are checked by the
    register's :meth:`~hqnn_forge.rydberg.AtomRegister.device_violations`.
    A device is one set of limits, the bounds its datasheet lists for a
    program, so that both checks read one value (:data:`AQUILA_LIMITS`).

    **The register bounds are on the nominal positions**, the ones a run
    programs (the device's "user-defined sites"), not on the displaced
    registers of ``position_jitter`` (*Position jitter*): those model the
    device's own shot-to-shot spread about the nominal sites (0.2 µm on
    Aquila), which no setting of the run controls.  A nominal spacing just
    above ``min_spacing`` therefore keeps the bound although some realisations
    come closer, as they would on the device.

    Attributes
    ----------
    omega_max : float
        Largest Rabi frequency Ω, in rad/µs.
    detuning_max : float
        Largest ``|Δ_i|`` of any atom, in rad/µs.
    duration_max : float
        Longest pulse, from the start of the rising edge to the end of the
        falling one, in µs.
    omega_slew_max : float
        Largest rate of change ``|dΩ/dt|``, in rad/µs².
    min_spacing : float
        Smallest distance ``|r_i − r_j|`` between two atoms, in µm.  Default
        ``0``: no bound, since a register never holds two atoms at one point.
    region : tuple of float
        ``(width, height)`` in µm: the largest difference between the ``x``
        coordinates of two atoms, and between their ``y`` coordinates, i.e.
        the sides of the axis-aligned box around the register, wherever it
        lies.  This is how the Braket device schema defines a device's area
        (``lattice.area``: "largest allowed difference between x coordinates
        of any two sites", and the same in y).  Default ``(inf, inf)``: no
        bound.  The two register fields have defaults so that a
        ``DeviceLimits`` of the four pulse fields, as written before they
        existed, still builds and bounds no register.
    min_row_spacing : float
        Smallest difference in ``y`` between two rows, in µm, where a row is
        the atoms whose ``y`` coordinates are equal at
        ``position_resolution``.  This is Aquila's "minimum vertical spacing
        between rows" (Wurtz et al. 2023, §1.5; the Braket schema's
        ``lattice.geometry.spacingVerticalMin``, "minimum spacing between any
        two rows in the lattice"), which the same document states as "the Y
        coordinate must be either equal or at least 4µm away from all other
        sites" (§1.2).  Default ``0``: no bound.
    position_resolution : float
        ``δ``, in µm, the step to which the device takes a coordinate (the
        Braket schema's ``lattice.geometry.positionResolution``, "resolution
        with which site positions can be specified"); the Braket SDK's
        ``AtomArrangement.discretize`` rounds every coordinate to the nearest
        multiple of it before a program is submitted.  It enters only the
        row check, where it says which ``y`` are equal; a position between
        two multiples is not a violation, since the rounding moves it by at
        most ``δ/2``, and the other bounds are compared on the nominal
        positions.  Default ``0``: ``y`` coordinates are equal only when
        they are equal in ``float64``.  The two row fields come after the
        other register fields and have defaults for the same reason as
        ``min_spacing`` and ``region``.
    min_time_step : float
        Shortest time between two consecutive points of the drive's
        waveform, in µs.  This is the Braket schema's
        ``rydberg.rydbergGlobal.timeDeltaMin``, the "minimum time step with
        which times for global Rydberg drive parameters can be specified":
        "the time points have to be separated by at least" it.  A device
        interpolates Ω linearly between its points, so a linear edge of the
        trapezoid is one segment between two points and lasts at least
        this, whatever ``omega_slew_max`` allows, and so does the plateau
        between them.  Default ``0``: no bound.  It comes last, with a
        default, so that a ``DeviceLimits`` written before it existed, with
        its other fields by position, still builds and bounds no step.
    """

    omega_max: float
    detuning_max: float
    duration_max: float
    omega_slew_max: float
    min_spacing: float = 0.0
    region: tuple[float, float] = (math.inf, math.inf)
    min_row_spacing: float = 0.0
    position_resolution: float = 0.0
    min_time_step: float = 0.0


#: The bounds of QuEra's Aquila listed under *Hardware realism* in
#: ``docs/rydberg-model.md`` (Wurtz et al. 2023; AWS 2024): ``Ω ≤ 15.8``
#: rad/µs, ``|Δ| ≤ 125`` rad/µs, at most 4 µs, and Ω changing by at most 400
#: rad/µs².  The 400 rad/µs² is the ``rabiFrequencySlewRateMax`` of ``4E14``
#: rad/s² that Aquila's Braket device properties give since April 2024, as
#: printed by the Braket examples' ``01_Introduction_to_Aquila.ipynb`` from
#: 83f1a32 (2024-04-17) through ac2ea5a (2025-03-24) (#838).  The datasheet
#: gives 250, ``|dΩ/dt| ≤ 250`` rad/µs² (Wurtz et al. 2023, arXiv:2306.11727v1,
#: §1.5), and so did the same properties before, ``2.5E14`` rad/s² up to
#: ce27958 (2024-02-21); the field held 250 until ``min_time_step`` existed
#: (#824).  The same properties put the points of the global drive's waveform
#: at least ``rydbergGlobal.timeDeltaMin = 5E-8`` s, 0.05 µs, apart
#: (``min_time_step``, #836), as printed by the same notebook in every version
#: from 0f4df24 (2022-11-29) through ac2ea5a (``1E-8`` s in its first version,
#: b88696e, 2022-11-01).  An edge is one linear segment between two points, so
#: it lasts at least 0.05 µs whatever the slew bound allows.  Within 400 an
#: edge of amplitude Ω may last ``Ω/400 ≤ 15.8/400 = 0.0395`` µs at every Ω up
#: to ``omega_max``, so the 0.05 µs bind throughout: the shortest edge is 0.05
#: µs, about a fifth of ``T = 0.25`` µs at the reference ``Ω = 4π`` rad/µs, a
#: slope of 251 rad/µs², and an edge of at least 0.05 µs has a slope of at most
#: ``15.8/0.05 = 316`` rad/µs².  Within 250 an edge lasted ``Ω/250``, 0.0503 µs
#: at the reference Ω, and the step bound decided only for ``Ω ≤ 12.5`` rad/µs.
#: The register's sites are at least 4 µm apart, in a site pattern at most 75 µm
#: wide (``x``) and 76 µm high (``y``), with rows (atoms of equal ``y``) at least
#: 4 µm apart, the datasheet of Wurtz et al. (2023, §1.5).  Positions are
#: specified to 0.01 µm, the ``positionResolution`` of ``1E-8`` m that Aquila's
#: Braket device properties give since April 2024 (``1E-7`` m before), as
#: printed by the Braket examples' ``01_Introduction_to_Aquila.ipynb`` (#794).
#: The resolution and the magnitude limits of the local detuning pattern were
#: not verified for the model page and are not part of it.
AQUILA_LIMITS: DeviceLimits = DeviceLimits(
    omega_max=15.8,
    detuning_max=125.0,
    duration_max=4.0,
    omega_slew_max=400.0,
    min_spacing=4.0,
    region=(75.0, 76.0),
    min_row_spacing=4.0,
    position_resolution=0.01,
    min_time_step=0.05,
)

#: Relative allowance for ``float64`` rounding when a step of the drive is compared with
#: ``min_time_step``, the ``_ROUNDING`` with which ``braket_ahs`` compares the local
#: detuning's ``timeDeltaMin``: 5e-14 µs at 0.05 µs (#849).
_TIME_STEP_ROUNDING = 1e-12


class GlobalDrivePulseEncoding:
    """
    A device-compatible pulse: a quantised local detuning pattern under a ramped global drive.

    :class:`PulseEncoding` sets a detuning freely for every atom under a square
    pulse.  On QuEra's Aquila (*Hardware realism* in ``docs/rydberg-model.md``)
    Ω and the phase are global, a local detuning is a static pattern
    ``0 ≤ h_i ≤ 1`` of finite resolution scaled by one waveform ``Δ_local``
    shared by all atoms, and Ω changes at a bounded rate, so each edge of the
    pulse is a ramp.  This encoding has those three features and is otherwise
    :class:`PulseEncoding`: :class:`RydbergFeatureMap` takes either.  Units:
    Ω and ``Δ_local`` in rad/µs, times in µs.

    **The pattern.**  One input per atom; input column ``i`` sets ``h_i`` of
    atom ``i``, and::

        h_i = round(σ(x_i) · (L − 1)) / (L − 1)     (levels = L ≥ 2)
        h_i = σ(x_i)                                (levels = None)

        Δ_i = Δ_local · h_i,        σ(x) = 1 / (1 + e^(−x))

    so ``0 ≤ Δ_i ≤ Δ_local``, one-signed as in :class:`PulseEncoding`, and
    there is no global detuning.  With ``levels = L``, input ``x`` falls into
    level ``m ∈ {0, …, L − 1}``, ``h = m/(L − 1)``, when
    ``m − ½ < σ(x)(L − 1) < m + ½``.  σ is strictly increasing, and
    ``σ(x) = p`` at ``x = ln(p/(1 − p))``, so with ``p = (2m − 1)/(2(L − 1))``
    the boundary between levels ``m − 1`` and ``m`` is::

        x_m = ln((2m − 1) / (2L − 2m − 1)),        m = 1, …, L − 1

    Level 0 is ``x < x_1`` (``Δ_i = 0``, resonant), level ``L − 1`` is
    ``x > x_(L−1)`` (``Δ_i = Δ_local``), and level ``m`` in between is
    ``x_m < x < x_(m+1)``.  For ``L = 2`` the one boundary is ``x_1 = 0``.  An
    input on a boundary goes to whichever neighbour the rounding of
    ``σ(x)(L − 1)`` in ``float64`` and ``torch.round`` (half to even) give
    it; ``x = 0`` at ``L = 2`` gives exactly ``½``, and level 0.  **Inputs in
    the same level give the same detuning, bit for bit, and so the same
    features**: the map sees only the level.  The levels are equally spaced in
    ``h``, not in ``x``.

    **The drive.**  A trapezoid ``Ω(t)``, the same for every atom, with linear
    edges of duration ``t_ramp`` and the constant Ω between them::

        Ω(t) = Ω t / t_ramp                   0 ≤ t ≤ t_ramp
               Ω                              t_ramp ≤ t ≤ T
               Ω (T + t_ramp − t) / t_ramp    T ≤ t ≤ T + t_ramp

    **The pulse area is kept.**  The total duration is ``T + t_ramp``, and::

        ∫ Ω dt = Ω t_ramp/2 + Ω (T − t_ramp) + Ω t_ramp/2 = Ω T

    (two triangles of base ``t_ramp`` and height Ω, and the plateau), so the
    default ``T = π/Ω`` is a π pulse with or without ramps.  This requires
    ``0 ≤ t_ramp ≤ T``; ``t_ramp = T`` is a triangle without plateau.  The
    detunings are constant over the whole pulse, ramps included.  For one
    atom at ``Δ = 0`` every ``H(t) = Ω(t)/2 · X`` commutes with every other,
    the propagator is ``exp(−i (∫Ω dt / 2) X)``, and ``⟨n⟩ = sin²(ΩT/2)`` for
    any ramp.

    **The segments.**  Each edge is evolved as ``n = n_ramp_segments``
    piecewise-constant segments of duration ``τ = t_ramp / n``, each at the
    value of Ω at its midpoint::

        rising edge:    Ω_k = Ω (k + ½) / n,          k = 0, …, n − 1
        plateau:        Ω, for T − t_ramp
        falling edge:   Ω_k = Ω (n − k − ½) / n,      k = 0, …, n − 1

    :meth:`segments` returns them in this order as ``(Ω_k, τ_k)``; the
    plateau is left out when ``t_ramp = T > 0``.  Ω(t) is linear on each
    segment, so its midpoint value is its mean, and each segment has the
    exact area: ``Σ_k Ω_k τ_k = ΩT``, so the resonant result above holds for
    the segments too, for every ``n``.  :class:`RydbergFeatureMap` evolves
    the segments in order, each by :func:`~hqnn_forge.rydberg.evolve` from
    the state the previous one returned (``rho0``), as the analog layer does
    (:mod:`hqnn_forge.encoding.analog_rydberg`).

    **The order of the discretisation error is two**: doubling ``n`` divides
    it by 4.  On a segment centred at ``t_c``, ``H(t) = H_c + (t − t_c) Ḣ``
    with ``Ḣ = ±(Ω/t_ramp) · ½ Σ_i X_i``.  The Magnus expansion of the exact
    propagator is ``exp(M_1 + M_2 + …)`` with ``M_1 = −i ∫ H dt = −i H_c τ``
    exactly, since H is linear, which is the segment's own exponent.  The
    first term the segment misses is::

        M_2 = −½ ∫_0^τ dt_1 ∫_0^(t_1) dt_2 [H(t_1), H(t_2)] = (τ³/12) [H_c, Ḣ]

    (``[H(t_1), H(t_2)] = (t_1 − t_2) [Ḣ, H_c]`` and the integral of
    ``t_1 − t_2`` over the triangle is ``τ³/6``), and ``M_3`` is ``O(τ⁴)``.
    Each segment's propagator is thus off by ``O(τ³)`` and the ``n``
    segments of an edge by ``n τ³/12 · ‖[H_c, Ḣ]‖ = t_ramp³/(12 n²) ·
    ‖[H_c, Ḣ]‖`` to leading order.  For one atom
    ``[H_c, Ḣ] = ∓(ΔΩ/(2 t_ramp)) [n, X]`` and ``‖[n, X]‖₂ = 1``, so each edge
    is off by ``t_ramp² ΔΩ/(24 n²)`` in the operator norm.  The commutator
    vanishes, and the segments are exact, when all ``H(t)`` commute: one atom
    at ``Δ = 0``, or atoms without interactions at ``Δ_i = 0``.  The plateau
    is one constant segment and is exact.  With dephasing every segment adds
    the splitting error of :func:`~hqnn_forge.rydberg.evolve`, of second
    order in its own step.

    **The square-pulse limit.**  ``levels=None, t_ramp=0`` gives one segment
    ``(Ω, T)`` and ``Δ_i = Δ_local · σ(x_i)``, the same expression
    :class:`PulseEncoding` evaluates; the map makes the same calls with the
    same numbers, so its features equal those of
    ``PulseEncoding(n, omega=Ω, t=T, delta_max=Δ_local)`` bit for bit.

    Parameters
    ----------
    n_features:
        Width of the inputs, an integer ``>= 1``: the number of atoms.
    omega:
        Peak Rabi frequency Ω in rad/µs, finite and positive, the value on
        the plateau.  Required, as for :class:`PulseEncoding`.
    levels:
        ``L``, the number of values of ``h_i``, an integer ``>= 2``, or
        ``None`` for the continuous ``h_i = σ(x_i)``.  Required, without a
        default: the resolution of a device's pattern was not verified for
        ``docs/rydberg-model.md``, and none is assumed.
    t_ramp:
        Duration of each edge in µs, a finite number with
        ``0 <= t_ramp <= t``.  Required, without a default; ``0`` is the
        square pulse.  :data:`AQUILA_LIMITS` asks for at least ``Ω/400``
        and at least 0.05 µs, the longer of the two: 0.05 µs at every
        ``Ω <= 15.8`` rad/µs.
    n_ramp_segments:
        Segments per edge, an integer ``>= 1``.  Required when
        ``t_ramp > 0`` and refused when it is 0, where there is no edge.
    t:
        ``T`` in µs, finite and ``>= 0``, such that ``ΩT`` is the pulse
        area; the pulse lasts ``T + t_ramp``.  Default: ``π/Ω``.
    delta_local:
        ``Δ_local`` in rad/µs, finite and positive, the detuning of an atom
        with ``h_i = 1``.  Default: ``√3 Ω``, the ``delta_max`` default of
        :class:`PulseEncoding`.

    Attributes
    ----------
    n_features : int
    omega, t, delta_local, t_ramp : float
        ``t`` and ``delta_local`` resolved.
    levels : int or None
    n_ramp_segments : int or None
    duration : float
        ``T + t_ramp``, the whole pulse.

    Raises
    ------
    ValueError
        If ``n_features`` is not an integer ``>= 1``, ``omega`` or
        ``delta_local`` is not a finite number ``> 0``, ``t`` is not a
        finite number ``>= 0``, ``levels`` is neither ``None`` nor an
        integer ``>= 2``, ``t_ramp`` is not a finite number in ``[0, t]``,
        ``n_ramp_segments`` is not an integer ``>= 1``, is missing with
        ``t_ramp > 0`` or given with ``t_ramp = 0``, or a default
        (``π/Ω``, ``√3 Ω``) is not finite.

    Examples
    --------
    >>> import math
    >>> from hqnn_forge.rydberg import GlobalDrivePulseEncoding
    >>> encoding = GlobalDrivePulseEncoding(
    ...     2, omega=4 * math.pi, levels=3, t_ramp=0.0503, n_ramp_segments=4
    ... )
    >>> X = [[-1.5, 0.5], [-2.0, 0.9]]  # L = 3: boundaries at ±ln 3 = ±1.0986
    >>> (encoding.detunings(X) / encoding.delta_local).tolist()
    [[0.0, 0.5], [0.0, 0.5]]
    >>> round(sum(o * tau for o, tau in encoding.segments()), 12) == round(math.pi, 12)
    True
    >>> encoding.device_violations()
    []
    """

    def __init__(
        self,
        n_features: int,
        *,
        omega: float,
        levels: int | None,
        t_ramp: float,
        n_ramp_segments: int | None = None,
        t: float | None = None,
        delta_local: float | None = None,
    ) -> None:
        # The validation and defaults of PulseEncoding, with Δ_local in place of Δ_max.
        self._n_features = _positive_integer(n_features, "n_features")
        self._omega = _finite_number(omega, "omega", positive=True)
        self._t = math.pi / self._omega if t is None else _non_negative_number(t, "t")
        self._delta_local = (
            math.sqrt(3.0) * self._omega
            if delta_local is None
            else _finite_number(delta_local, "delta_local", positive=True)
        )
        if not (math.isfinite(self._t) and math.isfinite(self._delta_local)):
            raise ValueError(
                "omega must give a finite default t = π/Ω and delta_local = √3 Ω; "
                f"got omega={self._omega!r}."
            )
        if levels is not None and (
            isinstance(levels, bool) or not isinstance(levels, numbers.Integral) or levels < 2
        ):
            raise ValueError(f"levels must be an integer >= 2 or None; got {_shown(levels)}.")
        self._levels = None if levels is None else int(levels)
        self._t_ramp = _non_negative_number(t_ramp, "t_ramp")
        if self._t_ramp > self._t:
            raise ValueError(
                f"t_ramp must be at most t, so that the pulse keeps its area Ω t with a "
                f"plateau of t - t_ramp >= 0; got t_ramp={self._t_ramp!r}, t={self._t!r}."
            )
        if self._t_ramp == 0:
            if n_ramp_segments is not None:
                raise ValueError(
                    f"n_ramp_segments is used only with t_ramp > 0; got "
                    f"n_ramp_segments={_shown(n_ramp_segments)} with t_ramp={self._t_ramp!r}."
                )
            self._n_ramp_segments: int | None = None
        else:
            if n_ramp_segments is None:
                raise ValueError(
                    "n_ramp_segments is required when t_ramp > 0: each edge is evolved as that "
                    "many constant segments, with an error of order 1/n_ramp_segments^2, and "
                    "no count is assumed."
                )
            self._n_ramp_segments = _positive_integer(n_ramp_segments, "n_ramp_segments")

    @property
    def n_features(self) -> int:
        """Width of the inputs: one per atom."""
        return self._n_features

    @property
    def omega(self) -> float:
        """Peak Rabi frequency Ω in rad/µs, on the plateau."""
        return self._omega

    @property
    def t(self) -> float:
        """``T`` in µs: the pulse area is ``ΩT``."""
        return self._t

    @property
    def delta_local(self) -> float:
        """``Δ_local`` in rad/µs, the detuning at ``h_i = 1``."""
        return self._delta_local

    @property
    def levels(self) -> int | None:
        """``L``, the number of values of ``h_i``, or ``None`` for the continuous pattern."""
        return self._levels

    @property
    def t_ramp(self) -> float:
        """Duration of each edge in µs."""
        return self._t_ramp

    @property
    def n_ramp_segments(self) -> int | None:
        """Segments per edge, or ``None`` without edges."""
        return self._n_ramp_segments

    @property
    def duration(self) -> float:
        """The whole pulse, ``T + t_ramp``, in µs."""
        return self._t + self._t_ramp

    def detunings(self, X: Any) -> torch.Tensor:
        """
        The detunings ``Δ_i = Δ_local · h_i`` of a batch of inputs.

        ``h_i = round(σ(x_i)(L − 1))/(L − 1)``, or ``σ(x_i)`` with
        ``levels=None``; the class docstring gives the level boundaries.

        Parameters
        ----------
        X:
            Inputs of shape ``(n_samples, n_features)``, any real-valued
            array-like, converted to ``float64``.  A list or tuple of tensors
            is read as its values, as one tensor is: whatever derivative its
            tensors carry (``requires_grad``, a forward-mode tangent), the
            result has none.

        Returns
        -------
        torch.Tensor
            Shape ``(n_samples, n_features)``, ``float64``, in rad/µs, in
            ``[0, Δ_local]``, on the device of ``X`` and without a gradient:
            entry ``[b, i]`` is the detuning of atom ``i`` for sample ``b``.

        Raises
        ------
        TypeError
            If ``X`` is complex or boolean, holds something other than real
            numbers (``None``, text, other objects), is a list or tuple of
            the tensors of a ``torch.func`` transform (``grad``, ``jvp``),
            which NumPy cannot read: pass ``torch.stack(...)`` of them, or
            is a tensor on MPS, which has no ``float64``: pass ``X.cpu()``.
        ValueError
            If ``X`` is ragged, does not have shape
            ``(n_samples, n_features)`` or holds a NaN or an infinity.
        """
        return self._delta_local * self._pattern(X)

    def _pattern(self, X: Any) -> torch.Tensor:
        """
        The pattern ``h_i`` of a batch of inputs, ``(n_samples, n_features)`` in ``[0, 1]``.

        ``round(σ(x_i)(L − 1))/(L − 1)``, or ``σ(x_i)`` with ``levels=None``:
        the factor :meth:`detunings` scales by ``Δ_local``, and the pattern
        :func:`~hqnn_forge.rydberg.to_braket_ahs` exports.  Validates ``X``
        as :meth:`detunings` documents.
        """
        n = self._n_features
        x = _finite_tensor(X, "X", detached=True).detach()
        if x.ndim != 2 or x.shape[1] != n:
            raise ValueError(
                f"X must have shape (n_samples, {n}), one input per atom; "
                f"got shape {tuple(x.shape)}."
            )
        h = torch.sigmoid(x)
        if self._levels is not None:
            top = self._levels - 1
            h = torch.round(h * top) / top
        return h

    def segments(self) -> tuple[tuple[float, float], ...]:
        """
        The piecewise-constant drive as ``(Ω_k, τ_k)`` pairs, in rad/µs and µs, in time order.

        The rising edge's ``n_ramp_segments`` segments at ``Ω (k + ½)/n``,
        the plateau ``(Ω, T − t_ramp)`` and the falling edge at
        ``Ω (n − k − ½)/n``, each edge segment lasting ``t_ramp/n`` (class
        docstring).  Without ramps this is ``((Ω, T),)``; a triangle
        (``t_ramp = T > 0``) has no plateau.
        """
        n = self._n_ramp_segments
        if n is None:
            return ((self._omega, self._t),)
        tau = self._t_ramp / n
        rising = tuple((self._omega * (k + 0.5) / n, tau) for k in range(n))
        falling = tuple((self._omega * (n - k - 0.5) / n, tau) for k in range(n))
        plateau = self._t - self._t_ramp
        middle = ((self._omega, plateau),) if plateau > 0 else ()
        return rising + middle + falling

    def device_violations(self, limits: DeviceLimits = AQUILA_LIMITS) -> list[str]:
        """
        The device limits this pulse breaks, as messages naming each limit; empty if none.

        Checked, in the field order of :class:`DeviceLimits`, its five pulse
        fields (an encoding has no positions; ``min_spacing``, ``region``,
        ``min_row_spacing`` and ``position_resolution`` are the register's,
        checked by its
        :meth:`~hqnn_forge.rydberg.AtomRegister.device_violations`):

        * ``omega_max``: the peak Ω;
        * ``detuning_max``: the largest ``|Δ_i|``, which is ``Δ_local``
          (``h_i = 1``; with ``levels=None`` it is approached, not reached);
        * ``duration_max``: the whole pulse, ``T + t_ramp``;
        * ``omega_slew_max``: the slope of the edges, ``Ω / t_ramp``,
          infinite without ramps;
        * ``min_time_step``: the time between two consecutive points of the
          drive.  The trapezoid's points are ``(0, 0)``, ``(t_ramp, Ω)``,
          ``(T, Ω)`` and ``(T + t_ramp, 0)``, Ω in rad/µs at times in µs, so
          the steps are the rising edge ``t_ramp``, the plateau
          ``T − t_ramp`` and the falling edge ``t_ramp``.  The edges are
          checked first, in one message for both (they are equal), then
          the plateau in a message of its own.  A plateau of ``0``
          (``t_ramp = T``, the triangle) is no step: ``(t_ramp, Ω)`` and
          ``(T, Ω)`` are one point, and :meth:`segments` leaves it out.
          Without ramps (``t_ramp = 0``) Ω jumps, an edge of ``0`` µs, which
          breaks any positive bound, and the plateau is all of ``T``.

        A value equal to its limit passes.  ``min_time_step`` is compared
        with a relative allowance of ``10⁻¹²`` for ``float64`` rounding, as
        :func:`~hqnn_forge.rydberg.to_braket_ahs` compares the
        local detuning's ``timeDeltaMin``: a step is short when it is below
        ``min_time_step / (1 + 10⁻¹²)``.  A program's plateau is a difference
        of differences, ``(t_k − t_ramp) − t_ramp``
        (:meth:`RydbergFeatureMap.programs`), and can land an ulp or two
        below its value on paper: ``t_k = 0.15`` µs at ``t_ramp = 0.05`` µs
        gives ``0.04999999999999999``, a plateau the device, which rounds
        each point to its 1 ns ``timeResolution``, runs as 50 ns.  The
        allowance, ``5 · 10⁻¹⁴`` µs at 0.05 µs, is far below that
        nanosecond, which the grid can still take off a step of 0.05 µs
        where its points round apart.  That rounding depends on the times
        a program is written at, so it is checked not here but by
        :func:`~hqnn_forge.rydberg.to_braket_ahs`, on the times it exports
        (#842).  A short step is printed to 13 significant digits, so that
        it never reads as the bound.  Each message starts with the
        field name and a colon.  The check is never run by the map itself:
        a pulse outside the limits is simulated as given.

        Parameters
        ----------
        limits:
            The bounds to check against; default :data:`AQUILA_LIMITS`.
        """
        slew = self._omega / self._t_ramp if self._t_ramp > 0 else math.inf
        plateau = self._t - self._t_ramp  # as segments() computes it
        checks = (
            ("omega_max", "Ω", self._omega, limits.omega_max, "rad/µs"),
            (
                "detuning_max",
                "max |Δ_i| = Δ_local",
                self._delta_local,
                limits.detuning_max,
                "rad/µs",
            ),
            ("duration_max", "T + t_ramp", self.duration, limits.duration_max, "µs"),
            ("omega_slew_max", "Ω / t_ramp", slew, limits.omega_slew_max, "rad/µs²"),
        )
        found = [
            f"{name}: {what} = {value:.6g} {unit} exceeds {limit:.6g} {unit}"
            for name, what, value, limit, unit in checks
            if value > limit
        ]
        # The steps between the drive's points: the edges, then the plateau, which has no
        # points of its own when it is 0 (the triangle).
        steps = [("t_ramp", self._t_ramp)] + ([("T − t_ramp", plateau)] if plateau > 0 else [])
        shortest = limits.min_time_step / (1 + _TIME_STEP_ROUNDING)
        found.extend(
            f"min_time_step: {what} = {step:.13g} µs is below {limits.min_time_step:.6g} µs"
            for what, step in steps
            if step < shortest
        )
        return found

    def get_config(self) -> dict[str, Any]:
        """
        The constructor arguments, as a fresh JSON-serialisable dict.

        ``t`` and ``delta_local`` are the resolved values.  The key
        ``t_ramp``, which :class:`PulseEncoding` does not have, is how
        :class:`RydbergFeatureMap` tells the two configs apart.
        """
        return {
            "n_features": self._n_features,
            "omega": self._omega,
            "t": self._t,
            "delta_local": self._delta_local,
            "levels": self._levels,
            "t_ramp": self._t_ramp,
            "n_ramp_segments": self._n_ramp_segments,
        }

    def __repr__(self) -> str:
        return (
            f"GlobalDrivePulseEncoding(n_features={self._n_features}, omega={self._omega!r}, "
            f"t={self._t!r}, delta_local={self._delta_local!r}, levels={self._levels!r}, "
            f"t_ramp={self._t_ramp!r}, n_ramp_segments={self._n_ramp_segments!r})"
        )


class RydbergFeatureMap:
    """
    A fixed map from a batch of inputs to the excitation probabilities of a Rydberg array.

    Each sample sets the detunings of the atoms (``encoding``), the array
    evolves for the pulse duration under the Hamiltonian of
    ``docs/rydberg-model.md`` and dephasing at rate γ, and the features are
    ``⟨n_i⟩`` of every atom, optionally followed by ``⟨n_i n_j⟩`` of every
    pair.  The module docstring gives the pipeline, the conventions (input
    ``i`` feeds atom ``i``, the pair order) and the closed form without
    interactions.

    The map has no trainable parameters and nothing to fit: it is a
    preprocessing step, like :class:`~hqnn_forge.preprocessing.PCANormalizer`,
    and not an encoding layer.

    Parameters
    ----------
    register:
        The atoms' positions: an :class:`~hqnn_forge.rydberg.AtomRegister`,
        or its positions in µm, shape ``(n_atoms, 2)``, as :meth:`get_config`
        records them.  1 to :data:`~hqnn_forge.rydberg.MAX_ATOMS` atoms.
    encoding:
        The :class:`PulseEncoding` (detuning bound, Ω and ``T``) or a
        :class:`GlobalDrivePulseEncoding` (quantised pattern, ramped drive),
        or the ``get_config()`` dict of either; a dict with the key
        ``t_ramp`` builds the second.  Its ``n_features`` must equal the
        number of atoms.
    c6:
        The ``C6`` coefficient in rad/µs · µm⁶, e.g.
        :data:`~hqnn_forge.rydberg.DEFAULT_C6`.  Required, also with
        ``interactions=False``.
    gamma:
        Dephasing rate γ in rad/µs, ``>= 0``: the rate of the local collapse
        operators ``√γ n_i``, so a single-atom coherence decays at ``γ/2``.
        Required; ``0.0`` is the noiseless map.
    n_steps:
        Number of splitting steps of the solver, an integer ``>= 1``.
        **Required when ``gamma > 0``, without a default** (see
        :func:`~hqnn_forge.rydberg.evolve` on how to choose it, and
        :meth:`step_count`, called once on all inputs, for a count that
        meets a tolerance with any encoding and jitter, for the features or,
        with ``target="state"``, for :meth:`states`); not used
        when ``gamma = 0``, where the evolution is exact.  It is the step
        count of the square pulse, ``dt = T/n_steps``.  Each segment of the
        drive (the plateau and each ramp segment of a
        :class:`GlobalDrivePulseEncoding`) is one solver call with
        ``ceil(n_steps / 2^p)`` steps, ``2^p`` the largest power of two with
        ``2^p τ <= T`` for its duration ``τ`` (:attr:`segment_steps`, *Solver
        steps per segment* in the module docstring), so no step is longer than
        ``T/n_steps``, and a segment longer than ``T/2``, the square pulse
        among them, takes ``n_steps``.  With ``gamma > 0`` less than
        ``2^1024 − 2^970``, the counts that convert to a finite ``float64``
        for that step, as :func:`~hqnn_forge.rydberg.evolve` takes them
        (#884); with ``gamma = 0`` any count is accepted.  The counts are
        never derived from the data, so the features of a sample do not
        depend, beyond rounding, on which other samples it is processed with
        (see :meth:`transform`).
    interactions:
        ``False`` drops the term ``Σ_{i<j} V_ij n_i n_j`` and nothing else:
        the non-interacting control, in which feature ``i`` depends on input
        ``i`` alone.  A Python ``bool``; a NumPy bool (``np.True_``, an
        element of a boolean array) is refused, as by ``ccz`` of the encoding
        layers; pass ``bool(value)`` instead.
    correlations:
        Append the pair correlations ``⟨n_i n_j⟩``, ``i < j``, in the order
        ``(0,1), (0,2), …, (N−2,N−1)``.  A Python ``bool``, as
        ``interactions``.
    readout_error:
        ``None`` (default): every atom is read without error.  A pair
        ``(p01, p10)`` of probabilities in ``[0, 1]``: ``p01`` = P(read ``r``
        | atom in ``|g⟩``), ``p10`` = P(read ``g`` | atom in ``|r⟩``), named,
        ordered and validated as the ``readout_error`` of the encoding layers
        (:func:`hqnn_forge.noise.validate_readout_error`), independently for
        every atom.  The exact features become ``p01 + c ⟨n_i⟩`` and
        ``p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩`` with
        ``c = 1 − p01 − p10``; with ``shots`` each bit of each shot is
        flipped (see *Detection error* in the module docstring).  ``(0, 0)``
        gives the features without it, bit for bit.
    position_jitter:
        ``σ`` in µm, a finite number ``>= 0``.  ``0.0`` (default): every atom
        sits at its register position.  ``σ > 0``: each Cartesian coordinate
        of each atom is displaced by an independent ``N(0, σ²)`` in each of
        ``jitter_samples`` realisations, and the features are read from the
        mixture of the ``K`` evolved states (see *Position jitter* in the
        module docstring).  With ``interactions=False`` it changes nothing.
    jitter_samples:
        ``K``, the number of realisations (displaced registers, detuning
        offsets, global fluctuations), an integer ``>= 1``.  Required when
        ``position_jitter``, ``detuning_jitter``, ``global_rabi_jitter`` or
        ``global_detuning_jitter`` is above 0 and refused when all four are
        0.  At most ``(2^63 − 1) // (16 N)`` with ``position_jitter > 0``,
        the most realisations whose ``(K, N, 2)`` ``float64`` displacements,
        drawn in one tensor, torch holds, with or without interactions (the
        displacements are drawn without them too, so that the later draws
        stay the same); else with ``detuning_jitter > 0`` at most
        ``(2^63 − 1) // (8 N)``, for the ``(K, N)`` ``float64`` offsets
        (#884); else, with a global option alone, at most
        ``(2^63 − 1) // 8``, for its ``(K,)`` ``float64`` draw (#896).
    jitter_seed:
        The seed everything random of the map is drawn from, once, at
        construction (the Rabi-frequency and detuning patterns, the
        displacements, the detuning offsets and the global fluctuations, in
        the order of *The draws* in the module docstring), an integer in
        ``[0, 2^64)``.  Required when ``position_jitter``,
        ``detuning_jitter``, ``rabi_spread``, ``global_rabi_jitter``,
        ``global_detuning_jitter`` or ``detuning_spread`` is above 0 and
        refused when all six are 0: there is no unseeded
        draw, so ``get_config()`` fixes the draws, a map rebuilt from it
        draws the same ones, and building the map takes nothing from torch's
        global generator.
    readout_times:
        ``None`` (default): read once, at :attr:`evolution_time`.  A tuple
        or list of ``n_t >= 1`` strictly increasing times in µs, from the
        start of the drive to the measurement, each finite, ``>= 0`` and at
        most :attr:`evolution_time` (and, with a ramped drive, at least
        ``2 t_ramp``): the map reads at each, from the program of that time
        (:meth:`programs`: the square pulse of ``t_k``, or the ramped drive
        with both edges kept and the plateau shortened to last ``t_k``), and
        the features are the blocks of the times side by side, time-major
        (see *Readout times* in the module docstring).
        ``(evolution_time,)`` gives the features of ``None`` bit for bit.
        To read after the end of the pulse, lengthen the encoding's ``t`` to
        the last time; the programs of the earlier times stay the same.
    detuning_jitter:
        ``σ_Δ`` in rad/µs, a finite number ``>= 0``.  ``0.0`` (default): the
        detunings are the encoding's.  ``σ_Δ > 0``: in each of the
        ``jitter_samples`` realisations atom ``i`` has
        ``Δ_i + σ_Δ w_ki`` with an independent standard normal ``w_ki``
        (Doppler shifts, random from shot to shot), and the features are
        read from the mixture of the realisations, the same realisations as
        the position jitter's (see *Shot-to-shot detuning and the
        Rabi-frequency spread* in the module docstring).
    rabi_spread:
        ``s``, dimensionless, a finite number ``>= 0``.  ``0.0`` (default):
        every atom is driven at Ω.  ``s > 0``: atom ``i`` is driven at
        ``Ω (1 + s u_i)`` with a standard normal ``u_i`` drawn once from
        ``jitter_seed``, a **static** pattern, the same in every shot and
        realisation and not averaged (Aquila: ``s = 0.02``, Wurtz et al.
        2023, §1.5).  A draw with ``1 + s u_i <= 0`` is refused.
    global_rabi_jitter:
        ``s_g``, dimensionless, a finite number ``>= 0``.  ``0.0`` (default):
        Ω is the same in every shot.  ``s_g > 0``: in each of the
        ``jitter_samples`` realisations every atom is driven at
        ``Ω (1 + s u_i)(1 + s_g g_k)`` with one standard normal ``g_k`` for
        the whole array (the global Rabi frequency, random from shot to shot;
        Aquila: ``s_g = 0.008``, Wurtz et al. 2023, §1.5), and the features
        are read from the mixture of the realisations (see *Global
        shot-to-shot fluctuations* in the module docstring).  A draw with
        ``1 + s_g g_k <= 0`` is refused.
    global_detuning_jitter:
        ``σ_c`` in rad/µs, a finite number ``>= 0``.  ``0.0`` (default): no
        offset common to the atoms.  ``σ_c > 0``: in each of the
        ``jitter_samples`` realisations every atom's detuning is offset by
        the same ``σ_c c_k``, ``c_k`` standard normal, on top of
        ``detuning_jitter``'s own offsets (the laser's share of the
        shot-to-shot detuning, which no source gives a figure for: see
        *Global shot-to-shot fluctuations*).
    detuning_spread:
        ``σ_s`` in rad/µs, a finite number ``>= 0``.  ``0.0`` (default): the
        detunings are the encoding's.  ``σ_s > 0``: atom ``i`` has
        ``Δ_i + σ_s v_i`` with a standard normal ``v_i`` drawn once from
        ``jitter_seed`` right after ``u``, a **static** pattern, the
        same in every shot and realisation and not averaged (the detuning
        inhomogeneity over the array; Aquila: ``σ_s = 0.37`` rad/µs, Wurtz
        et al. 2023, §1.5; see *The detuning spread* in the module
        docstring).  It takes no ``jitter_samples``.
    global_detuning_offset:
        ``δ`` in rad/µs, a finite number of either sign.  ``0.0`` (default):
        the detunings are the encoding's.  ``δ ≠ 0``: every atom has
        ``Δ_i + δ``, on top of the offsets above, in every shot, realisation,
        segment and readout time, and ``H`` holds ``−(Δ_i + δ) n_i``: a
        fixed, systematic error of the global detuning (Aquila:
        ``|δ| = 0.63`` rad/µs, sign not given, Wurtz et al. 2023, §1.5; see
        *The detuning spread* in the module docstring).  It draws nothing and
        takes neither ``jitter_seed`` nor ``jitter_samples``.

    Attributes
    ----------
    n_features_in : int
        Width of the inputs, the number of atoms ``N``.
    n_features_out : int
        Width of the features: ``n_t · N``, or ``n_t · (N + N(N−1)/2)`` with
        ``correlations=True``, ``n_t = 1`` without readout times.
    evolution_time : float
        The pulse duration in µs: ``encoding.t``, or ``encoding.duration``
        (``T + t_ramp``) for a :class:`GlobalDrivePulseEncoding`.  The read
        time without ``readout_times``, and the latest one allowed with them.
    readout_times : tuple of float or None
        The times as given, ``None`` without them.
    register, encoding, c6, gamma, n_steps, interactions, correlations, readout_error
        The settings, read-only; ``readout_error`` as a tuple of two
        ``float`` or ``None``.
    segment_steps : tuple of int or None
        The step count of each segment of the encoding's drive, from
        ``n_steps``.
    position_jitter, jitter_samples, jitter_seed, detuning_jitter, rabi_spread
        The jitter settings, read-only: ``float`` for the three options, and
        an ``int`` each or ``None`` for the count and the seed.
        ``register`` stays the undisplaced one.
    global_rabi_jitter, global_detuning_jitter
        ``s_g`` and ``σ_c`` in rad/µs, read-only, each a ``float``.
    detuning_spread : float
        ``σ_s`` in rad/µs, read-only.
    global_detuning_offset : float
        ``δ`` in rad/µs, read-only.

    Raises
    ------
    TypeError
        If ``encoding`` is neither a :class:`PulseEncoding`, a
        :class:`GlobalDrivePulseEncoding` nor a mapping, is a mapping with a
        key the encoding it builds does not take or without one it requires
        (``n_features``, ``omega``; also ``levels`` with ``t_ramp``), or
        ``interactions`` or ``correlations`` is not a Python ``bool`` (a
        NumPy bool is refused too), or ``readout_times`` is neither
        ``None``, a tuple nor a list.
    ValueError
        If the register has more than
        :data:`~hqnn_forge.rydberg.MAX_ATOMS` atoms or another number of
        atoms than ``encoding.n_features``; if ``c6`` is not a finite number
        or ``gamma`` not a finite number ``>= 0``; if ``n_steps`` is not an
        integer ``>= 1``, or is missing or at least ``2^1024 − 2^970`` with
        ``gamma > 0``; if
        ``readout_error`` is neither ``None`` nor a pair of numbers in
        ``[0, 1]``; if ``position_jitter``, ``detuning_jitter``,
        ``rabi_spread``, ``global_rabi_jitter``, ``global_detuning_jitter``
        or ``detuning_spread`` is not a finite number ``>= 0``,
        ``global_detuning_offset`` not a finite number, ``jitter_samples``
        not an integer ``>= 1`` or above its bound (see
        ``jitter_samples``) or ``jitter_seed`` not an integer in
        ``[0, 2^64)``, or either of the two is missing where an option
        requires it or given where none does (``jitter_samples`` with
        ``position_jitter``, ``detuning_jitter``, ``global_rabi_jitter`` or
        ``global_detuning_jitter``, ``jitter_seed`` with any of the six); if
        a displaced register has a coupling that is not finite (the message
        names the realisation), the Rabi-frequency pattern draws a factor
        ``1 + s u_i <= 0`` (the message names the atom) or the global
        fluctuation a factor ``1 + s_g g_k <= 0`` (the message names the
        realisation); if ``readout_times`` is empty, not strictly
        increasing, or holds a time that is not a finite number ``>= 0``,
        exceeds :attr:`evolution_time` or is below ``2 t_ramp`` (the message
        names its index); or if positions or an encoding config are
        refused by :class:`~hqnn_forge.rydberg.AtomRegister`,
        :class:`PulseEncoding` or :class:`GlobalDrivePulseEncoding`.

    Examples
    --------
    >>> import math
    >>> import torch
    >>> from hqnn_forge.rydberg import DEFAULT_C6, AtomRegister, PulseEncoding, RydbergFeatureMap
    >>> omega = 4 * math.pi
    >>> spacing = AtomRegister.blockade_radius(DEFAULT_C6, omega)  # V = Ω
    >>> control = RydbergFeatureMap(
    ...     AtomRegister.chain(4, spacing),
    ...     PulseEncoding(4, omega=omega),
    ...     c6=DEFAULT_C6,
    ...     gamma=0.0,
    ...     interactions=False,
    ... )
    >>> X = torch.tensor([[-40.0, 0.0, 0.0, 40.0]])
    >>> [round(v, 3) for v in control.transform(X)[0].tolist()]  # f(1), f(√1.75), ·, f(2)
    [1.0, 0.437, 0.437, 0.0]
    >>> noisy = RydbergFeatureMap(
    ...     AtomRegister.chain(4, spacing),
    ...     PulseEncoding(4, omega=omega),
    ...     c6=DEFAULT_C6,
    ...     gamma=omega,
    ...     n_steps=200,
    ...     correlations=True,
    ... )
    >>> noisy.n_features_out
    10
    >>> rebuilt = RydbergFeatureMap(**noisy.get_config())
    >>> torch.equal(rebuilt.transform(X), noisy.transform(X))
    True

    Read at half the pulse and at its end, one block of ``N`` features per time
    (``+ 0.0`` prints a last feature that rounds to ``-0.0`` as ``0.0``):

    >>> timed = RydbergFeatureMap(
    ...     AtomRegister.chain(4, spacing),
    ...     PulseEncoding(4, omega=omega),
    ...     c6=DEFAULT_C6,
    ...     gamma=0.0,
    ...     interactions=False,
    ...     readout_times=(0.125, 0.25),
    ... )
    >>> [round(v, 3) + 0.0 for v in timed.transform(X)[0].tolist()]  # sin²(π/4) = 0.5 at Δ = 0
    [0.5, 0.424, 0.424, 0.25, 1.0, 0.437, 0.437, 0.0]
    >>> timed.states(X).shape  # (n_samples, n_t, 2^N, 2^N)
    torch.Size([1, 2, 16, 16])
    """

    def __init__(
        self,
        register: Any,
        encoding: PulseEncoding | GlobalDrivePulseEncoding | Mapping[str, Any],
        *,
        c6: float,
        gamma: float,
        n_steps: int | None = None,
        interactions: bool = True,
        correlations: bool = False,
        readout_error: tuple[float, float] | None = None,
        position_jitter: float = 0.0,
        jitter_samples: int | None = None,
        jitter_seed: int | None = None,
        readout_times: tuple[float, ...] | list[float] | None = None,
        detuning_jitter: float = 0.0,
        rabi_spread: float = 0.0,
        global_rabi_jitter: float = 0.0,
        global_detuning_jitter: float = 0.0,
        detuning_spread: float = 0.0,
        global_detuning_offset: float = 0.0,
    ) -> None:
        # Imported here: hqnn_forge.noise imports PennyLane, which the rest of
        # hqnn_forge.rydberg does not need.
        from hqnn_forge.noise import validate_readout_error

        if not isinstance(register, AtomRegister):
            register = AtomRegister(register)
        if isinstance(encoding, Mapping):
            # Only GlobalDrivePulseEncoding has (and requires) t_ramp.
            kind = GlobalDrivePulseEncoding if "t_ramp" in encoding else PulseEncoding
            _check_encoding_keys(encoding, kind)
            encoding = kind(**encoding)
        elif not isinstance(encoding, (PulseEncoding, GlobalDrivePulseEncoding)):
            raise TypeError(
                f"encoding must be a PulseEncoding, a GlobalDrivePulseEncoding or the "
                f"get_config() dict of one; got {type(encoding).__name__}."
            )
        n = register.n_atoms
        if n > MAX_ATOMS:
            raise ValueError(
                f"RydbergFeatureMap evolves dense 2^n x 2^n density matrices and accepts at "
                f"most {MAX_ATOMS} atoms; got {n} (4^{n} matrix entries per sample)."
            )
        if encoding.n_features != n:
            raise ValueError(
                f"the encoding takes one input per atom: encoding.n_features must equal the "
                f"register's {n} atoms; got {encoding.n_features}."
            )
        self._register = register
        self._encoding = encoding
        self._c6 = _finite_number(c6, "c6")
        self._gamma = _non_negative_number(gamma, "gamma")
        # The step of the square pulse is T / n_steps, and no segment's is longer.
        self._n_steps = _solver_steps(n_steps, self._gamma)
        if self._gamma > 0 and self._n_steps is None:
            raise ValueError(
                "n_steps is required when gamma > 0: the solver's splitting has an error of "
                "order (t / n_steps)^2, and no step count is assumed (see evolve)."
            )
        self._interactions = _flag(interactions, "interactions")
        self._correlations = _flag(correlations, "correlations")
        self._readout_error = validate_readout_error(readout_error)
        self._position_jitter = _non_negative_number(position_jitter, "position_jitter")
        self._detuning_jitter = _non_negative_number(detuning_jitter, "detuning_jitter")
        self._rabi_spread = _non_negative_number(rabi_spread, "rabi_spread")
        self._global_rabi_jitter = _non_negative_number(global_rabi_jitter, "global_rabi_jitter")
        self._global_detuning_jitter = _non_negative_number(
            global_detuning_jitter, "global_detuning_jitter"
        )
        self._detuning_spread = _non_negative_number(detuning_spread, "detuning_spread")
        self._global_detuning_offset = _finite_number(
            global_detuning_offset, "global_detuning_offset"
        )
        self._jitter_samples, self._jitter_seed = self._draw_settings(jitter_samples, jitter_seed)
        drawn = self._draw()
        self._rabi_factors, self._jitter_registers, self._detuning_offsets = drawn[:3]
        self._global_rabi_factors, self._global_offsets, self._detuning_pattern = drawn[3:]
        t_ramp = encoding.t_ramp if isinstance(encoding, GlobalDrivePulseEncoding) else 0.0
        self._readout_times = _readout_times(readout_times, self.evolution_time, t_ramp)
        self._programs = tuple(self._program(t) for t in self._times())

    def _draw_settings(self, samples: Any, seed: Any) -> tuple[int | None, int | None]:
        """
        ``jitter_samples`` and ``jitter_seed`` as the options that are on require them.

        ``K`` with an option averaged over realisations (``position_jitter``,
        ``detuning_jitter``, ``global_rabi_jitter``,
        ``global_detuning_jitter``) and only then; the seed with any option
        that draws (those four and the static ``rabi_spread`` and
        ``detuning_spread``) and only then (*The draws* in the module
        docstring).  A missing value names the first option on, in that
        order.  ``K`` is bounded by the largest tensor :meth:`_draw` draws
        with ``K`` rows (#884); the static patterns have ``N`` rows and no
        ``K``.  ``global_detuning_offset`` draws nothing and requires
        neither; a refusal with it on says so (#906).
        """
        averaged_options = (
            ("position_jitter", self._position_jitter),
            ("detuning_jitter", self._detuning_jitter),
            ("global_rabi_jitter", self._global_rabi_jitter),
            ("global_detuning_jitter", self._global_detuning_jitter),
        )
        static_options = (
            ("rabi_spread", self._rabi_spread),
            ("detuning_spread", self._detuning_spread),
        )
        averaged = [name for name, value in averaged_options if value > 0]
        patterns = [name for name, value in static_options if value > 0]
        drawn = averaged + patterns
        fixed = (
            "  global_detuning_offset is one fixed offset and draws nothing."
            if self._global_detuning_offset != 0
            else ""
        )
        if not averaged and samples is not None:
            if len(patterns) == 2:
                static = (
                    "  rabi_spread and detuning_spread are static patterns, the same in every "
                    "realisation, and are not averaged."
                )
            elif patterns:
                static = (
                    f"  {patterns[0]} is one static pattern, the same in every realisation, and "
                    "is not averaged."
                )
            else:
                static = ""
            raise ValueError(
                "jitter_samples is used only with position_jitter > 0, detuning_jitter > 0, "
                "global_rabi_jitter > 0 or global_detuning_jitter > 0, the options averaged "
                f"over realisations; got jitter_samples={_shown(samples)} with "
                f"{_listed(averaged_options)}.{static}{fixed}"
            )
        if not drawn and seed is not None:
            every = (
                *averaged_options[:2],
                static_options[0],
                *averaged_options[2:],
                static_options[1],
            )
            raise ValueError(
                "jitter_seed is used only with position_jitter > 0, detuning_jitter > 0, "
                "rabi_spread > 0, global_rabi_jitter > 0, global_detuning_jitter > 0 or "
                f"detuning_spread > 0; got jitter_seed={_shown(seed)} with {_listed(every)}."
                f"{fixed}"
            )
        for name, value in (("jitter_samples", samples), ("jitter_seed", seed)):
            if value is None and averaged:
                raise ValueError(
                    f"{name} is required when {averaged[0]} > 0: the jitter_samples "
                    "realisations are drawn once, at construction, from jitter_seed, so that "
                    "get_config() fixes them; pass integers, e.g. jitter_samples=16, "
                    "jitter_seed=0."
                )
        if seed is None and drawn:
            what = "Rabi frequencies" if patterns[0] == "rabi_spread" else "detuning offsets"
            raise ValueError(
                f"jitter_seed is required when {patterns[0]} > 0: the pattern of the atoms' "
                f"{what} is drawn once, at construction, from jitter_seed, so that "
                "get_config() fixes it; pass an integer, e.g. jitter_seed=0."
            )
        count = None if samples is None else _positive_integer(samples, "jitter_samples")
        if count is not None:
            n = self._register.n_atoms
            # The largest of _draw's tensors with K rows: z, one (K, N, 2)
            # float64 tensor, 16 N bytes per realisation, drawn with
            # position_jitter > 0 with or without interactions; else w, one
            # (K, N) float64 tensor, 8 N bytes per realisation; else g or c,
            # one (K,) float64 tensor each, 8 bytes per realisation.
            if self._position_jitter > 0:
                rows = f"realisations whose (jitter_samples, {n}, 2) float64 displacements"
                _held_count(count, samples, "jitter_samples", 16 * n, rows)
            elif self._detuning_jitter > 0:
                rows = f"realisations whose (jitter_samples, {n}) float64 detuning offsets"
                _held_count(count, samples, "jitter_samples", 8 * n, rows)
            else:
                what = (
                    "Rabi-frequency fluctuations"
                    if self._global_rabi_jitter > 0
                    else "detuning offsets"
                )
                rows = f"realisations whose (jitter_samples,) float64 global {what}"
                _held_count(count, samples, "jitter_samples", 8, rows)
        return count, None if seed is None else _seed(seed, "jitter_seed")

    def _draw(
        self,
    ) -> tuple[
        torch.Tensor | None,
        tuple[AtomRegister, ...],
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """
        ``(1 + s u, registers, σ_Δ w, 1 + s_g g, σ_c c, σ_s v)``: every draw from the seed, once.

        One CPU generator seeded with ``jitter_seed``, and from it the blocks
        ``u``, ``v``, ``z``, ``w``, ``g``, ``c`` in the order, shapes and
        indexing of *The draws* in the module docstring, each only when its
        option is on (``u`` also with ``σ_s > 0``), returned as: the factors
        ``1 + s u``, each checked ``> 0``; the registers ``AtomRegister(positions + σ · z[k])``; the
        offsets ``σ_Δ w`` in rad/µs; the factors ``1 + s_g g``, each checked
        ``> 0``; the offsets ``σ_c c`` in rad/µs; and the static offsets
        ``σ_s v`` in rad/µs, shape ``(N,)``.  ``None`` (no register) for an
        option that is off.

        ``z`` is drawn with ``σ > 0`` also without interactions, so that the
        blocks after it are the same with and without them, but the registers
        are built, and checked for finite couplings so that a failing
        realisation is named once, here, only with interactions: without them
        the positions enter nothing, and no register is returned.
        """
        seed = self._jitter_seed
        if seed is None:
            return None, (), None, None, None, None
        n = self._register.n_atoms
        samples = 0 if self._jitter_samples is None else self._jitter_samples
        generator = torch.Generator(device="cpu").manual_seed(seed)
        factors = None
        # u is drawn also with rabi_spread off when detuning_spread is on, so v
        # takes the same normals of the seed whatever the other options are.
        if self._rabi_spread > 0 or self._detuning_spread > 0:
            u = torch.randn((n,), generator=generator, dtype=torch.float64)
        if self._rabi_spread > 0:
            factors = 1 + self._rabi_spread * u
            for i in range(n):
                if not factors[i] > 0:
                    raise ValueError(
                        f"rabi_spread={self._rabi_spread!r} with jitter_seed={seed} draws a "
                        f"factor 1 + s u_i = {float(factors[i])!r} <= 0 for atom {i} "
                        f"(u_i = {float(u[i])!r}): Ω_i = Ω (1 + s u_i) must stay positive "
                        "for every atom; pass a smaller rabi_spread."
                    )
        pattern = None
        if self._detuning_spread > 0:
            v = torch.randn((n,), generator=generator, dtype=torch.float64)
            pattern = self._detuning_spread * v
        registers: list[AtomRegister] = []
        if self._position_jitter > 0:
            z = torch.randn((samples, n, 2), generator=generator, dtype=torch.float64)
            positions = self._register.positions
            for k in range(samples if self._interactions else 0):
                try:
                    register = AtomRegister(positions + self._position_jitter * z[k])
                    register.interaction_matrix(self._c6)
                except ValueError as error:
                    raise ValueError(
                        f"position_jitter realisation {k} of {samples} "
                        f"(jitter_seed={seed}) is refused: {error}"
                    ) from error
                registers.append(register)
        offsets = None
        if self._detuning_jitter > 0:
            w = torch.randn((samples, n), generator=generator, dtype=torch.float64)
            offsets = self._detuning_jitter * w
        global_factors = None
        if self._global_rabi_jitter > 0:
            g = torch.randn((samples,), generator=generator, dtype=torch.float64)
            global_factors = 1 + self._global_rabi_jitter * g
            for k in range(samples):
                if not global_factors[k] > 0:
                    raise ValueError(
                        f"global_rabi_jitter={self._global_rabi_jitter!r} with "
                        f"jitter_seed={seed} draws a factor 1 + s_g g_k = "
                        f"{float(global_factors[k])!r} <= 0 for realisation {k} of {samples} "
                        f"(g_k = {float(g[k])!r}): Ω (1 + s_g g_k) must stay positive in every "
                        "realisation; pass a smaller global_rabi_jitter."
                    )
        global_offsets = None
        if self._global_detuning_jitter > 0:
            c = torch.randn((samples,), generator=generator, dtype=torch.float64)
            global_offsets = self._global_detuning_jitter * c
        return factors, tuple(registers), offsets, global_factors, global_offsets, pattern

    @property
    def register(self) -> AtomRegister:
        """The atoms' positions."""
        return self._register

    @property
    def encoding(self) -> PulseEncoding | GlobalDrivePulseEncoding:
        """The map from inputs to detunings, with Ω and ``T``."""
        return self._encoding

    @property
    def c6(self) -> float:
        """The ``C6`` coefficient in rad/µs · µm⁶."""
        return self._c6

    @property
    def gamma(self) -> float:
        """Dephasing rate γ in rad/µs."""
        return self._gamma

    @property
    def n_steps(self) -> int | None:
        """Splitting steps of the solver; ``None`` only when ``gamma = 0``."""
        return self._n_steps

    @property
    def segment_steps(self) -> tuple[int, ...] | None:
        """
        The solver steps of each segment of the drive, in time order; ``None`` without ``n_steps``.

        ``ceil(n_steps / 2^p_k)`` for segment ``k`` of ``τ_k`` µs, ``p_k``
        the largest integer ``>= 0`` with ``2^p_k τ_k <= T`` (*Solver steps
        per segment* in the module docstring): ``(n_steps,)`` for a square
        pulse.  The segments are those of
        :meth:`GlobalDrivePulseEncoding.segments`, or ``(Ω, T)`` alone.  A
        function of ``n_steps`` and the encoding, so of :meth:`get_config`.
        With ``gamma = 0`` the counts are given but not used: the evolution
        is exact.  With ``readout_times`` these are the counts of the
        encoding's own program; the map cuts the drive at the readout times
        and gives every piece its count by the same rule (*Readout times* in
        the module docstring).
        """
        if self._n_steps is None:
            return None
        return _segment_steps(self._segments(), self._encoding.t, self._n_steps)

    @property
    def interactions(self) -> bool:
        """Whether the Hamiltonian keeps its ``n_i n_j`` term."""
        return self._interactions

    @property
    def correlations(self) -> bool:
        """Whether the pair correlations are appended to the features."""
        return self._correlations

    @property
    def readout_error(self) -> tuple[float, float] | None:
        """The detection error ``(p01, p10)``, or ``None`` for an error-free readout."""
        return self._readout_error

    @property
    def position_jitter(self) -> float:
        """``σ`` in µm, the standard deviation of each displaced coordinate; 0 without jitter."""
        return self._position_jitter

    @property
    def jitter_samples(self) -> int | None:
        """``K``, the number of realisations, or ``None`` without an averaged option."""
        return self._jitter_samples

    @property
    def jitter_seed(self) -> int | None:
        """The seed of every draw (patterns, displacements, offsets, global), or ``None``."""
        return self._jitter_seed

    @property
    def detuning_jitter(self) -> float:
        """``σ_Δ`` in rad/µs, the standard deviation of each detuning offset; 0 without."""
        return self._detuning_jitter

    @property
    def rabi_spread(self) -> float:
        """``s``, the relative standard deviation of the atoms' Rabi frequencies; 0 without."""
        return self._rabi_spread

    @property
    def global_rabi_jitter(self) -> float:
        """``s_g``, the relative standard deviation of the global Ω between shots; 0 without."""
        return self._global_rabi_jitter

    @property
    def global_detuning_jitter(self) -> float:
        """``σ_c`` in rad/µs, the standard deviation of the global detuning offset; 0 without."""
        return self._global_detuning_jitter

    @property
    def detuning_spread(self) -> float:
        """``σ_s`` in rad/µs, the standard deviation of the atoms' static offsets; 0 without."""
        return self._detuning_spread

    @property
    def global_detuning_offset(self) -> float:
        """``δ`` in rad/µs, the fixed offset of every atom's detuning, either sign; 0 without."""
        return self._global_detuning_offset

    @property
    def n_features_in(self) -> int:
        """Width of the inputs: the number of atoms."""
        return self._register.n_atoms

    @property
    def n_features_out(self) -> int:
        """
        Width of the features: ``n_t · N``, or ``n_t · (N + N(N−1)/2)`` with ``correlations``.

        ``n_t`` is the number of readout times, 1 without them.
        """
        return len(self._times()) * self._block_width()

    def _block_width(self) -> int:
        """``N``, or ``N + N(N−1)/2`` with ``correlations``: the features of one readout time."""
        n = self._register.n_atoms
        return n + n * (n - 1) // 2 if self._correlations else n

    @property
    def readout_times(self) -> tuple[float, ...] | None:
        """The readout times in µs, as given; ``None`` reads at :attr:`evolution_time` alone."""
        return self._readout_times

    def _times(self) -> tuple[float, ...]:
        """The times read, ``(evolution_time,)`` without ``readout_times``."""
        return (self.evolution_time,) if self._readout_times is None else self._readout_times

    def _program(self, t: float) -> PulseEncoding | GlobalDrivePulseEncoding:
        """
        The encoding of the program read at ``t`` µs (*Readout times* in the module docstring).

        The encoding itself at :attr:`evolution_time`; otherwise its square
        pulse of ``t``, or its ramped drive with ``T = t − t_ramp``, which
        lasts ``t``.
        """
        encoding = self._encoding
        if t == self.evolution_time:
            return encoding
        if isinstance(encoding, GlobalDrivePulseEncoding):
            return GlobalDrivePulseEncoding(**{**encoding.get_config(), "t": t - encoding.t_ramp})
        return PulseEncoding(**{**encoding.get_config(), "t": t})

    def programs(self) -> tuple[PulseEncoding | GlobalDrivePulseEncoding, ...]:
        """
        The program read at each readout time, as an encoding, in the order of the times.

        For ``t_k``: ``PulseEncoding(..., t=t_k)`` for a square pulse, and
        ``GlobalDrivePulseEncoding(..., t=t_k − t_ramp)`` for a ramped drive,
        both edges kept and the plateau shortened so that it lasts ``t_k``
        (``duration = t_k``), with every other setting the encoding's.  At
        :attr:`evolution_time`, and without ``readout_times``, it is
        :attr:`encoding` itself.  Block ``k`` of :meth:`transform` is the
        features of program ``k`` (*Readout times* in the module docstring):
        a map built on ``programs()[k]`` without readout times gives them, to
        rounding without dephasing and to the solver's error with it.  A
        device runs each program on its own, so each is checked against a
        device's limits by its own
        :meth:`GlobalDrivePulseEncoding.device_violations`.
        """
        return self._programs

    def _schedule(self) -> tuple[_Read, ...]:
        """
        The drive as the map evolves it: one ``(piece, tail)`` per readout time, in order.

        ``piece`` holds the ``(Ω_k, τ_k)`` segments evolved from the state the
        previous piece left (``|g…g⟩`` for the first), and ``tail`` the
        segments evolved from the state after ``piece`` before the read; the
        state after ``piece``, not after ``tail``, goes on to the next piece.
        A square pulse (or a drive without ramp) is cut at the times, with an
        empty tail: pieces ``(Ω, t_k − t_(k−1))``.  A ramped drive is the
        rising edge and the plateau pieces ``P_k − P_(k−1)``, with
        ``P_k = T_k − t_ramp`` the plateau of program ``k`` (``T_k`` its
        ``T``), and the falling edge as every tail; a first plateau of zero is
        left out, as :meth:`GlobalDrivePulseEncoding.segments` leaves it out.
        With one time at :attr:`evolution_time` these are the encoding's
        segments in order, each the same pair of floats.
        """
        encoding = self._encoding
        omega = encoding.omega
        program_t = [program.t for program in self._programs]
        reads: list[_Read] = []
        previous = 0.0
        if isinstance(encoding, GlobalDrivePulseEncoding) and encoding.n_ramp_segments is not None:
            edges = encoding.n_ramp_segments
            drive = encoding.segments()
            rising, falling = drive[:edges], drive[-edges:]
            for k, t in enumerate(program_t):
                plateau = t - encoding.t_ramp  # P_k, as segments() computes it
                if k == 0:
                    piece = rising + (((omega, plateau),) if plateau > 0 else ())
                else:
                    piece = ((omega, plateau - previous),)
                reads.append((piece, falling))
                previous = plateau
            return tuple(reads)
        for t in program_t:
            reads.append((((omega, t - previous),), ()))
            previous = t
        return tuple(reads)

    @property
    def evolution_time(self) -> float:
        """The pulse duration in µs: ``T``, or ``T + t_ramp`` with a ramped drive."""
        if isinstance(self._encoding, GlobalDrivePulseEncoding):
            return self._encoding.duration
        return self._encoding.t

    def _segments(self) -> tuple[tuple[float, float], ...]:
        """The drive as ``(Ω_k, τ_k)`` segments: one, ``(Ω, T)``, for a square pulse."""
        if isinstance(self._encoding, GlobalDrivePulseEncoding):
            return self._encoding.segments()
        return ((self._encoding.omega, self._encoding.t),)

    def _chunk_size(self, chunk_size: int | None) -> int:
        if chunk_size is None:
            return max(1, _CHUNK_ENTRIES // 4**self._register.n_atoms)
        return _positive_integer(chunk_size, "chunk_size", or_none=True)

    def _realisations(self) -> tuple[_Realisation, ...]:
        """
        The realisations evolved, as :class:`_Realisation` records: ``K`` of them, or one.

        ``K`` when the positions enter (position jitter with interactions) or
        any of the other averaged options is on: realisation ``k`` has the
        ``k``-th displaced register, or the map's own, the per-atom offsets
        ``σ_Δ w_k`` of shape ``(N,)`` in rad/µs, the global factor
        ``1 + s_g g_k`` and the global offset ``σ_c c_k`` in rad/µs, each
        ``None`` when its option is off.  Otherwise the map's own register
        alone, with nothing else, as without any option.  The Rabi-frequency
        factors ``1 + s u`` and the detuning offsets ``σ_s v`` are static
        patterns and are the same in every realisation (:meth:`_hamiltonian`
        applies them).
        """
        registers = self._jitter_registers if self._interactions else ()
        offsets = self._detuning_offsets
        factors = self._global_rabi_factors
        common = self._global_offsets
        if not registers and offsets is None and factors is None and common is None:
            return (_Realisation(self._register, None, None, None),)
        assert self._jitter_samples is not None
        return tuple(
            _Realisation(
                registers[k] if registers else self._register,
                None if offsets is None else offsets[k],
                None if factors is None else float(factors[k]),
                None if common is None else float(common[k]),
            )
            for k in range(self._jitter_samples)
        )

    def _hamiltonian(
        self,
        realisation: _Realisation,
        omega: float,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        """
        ``H`` of one realisation for the detunings ``delta`` of a chunk, at the drive's ``omega``.

        ``Ω_i = (omega · (1 + s_g g_k)) · (1 + s u_i)`` and
        ``Δ_i = (((delta_i + σ_Δ w_ki) + σ_c c_k) + σ_s v_i) + δ``, term by
        term and in this order, as in *Global shot-to-shot fluctuations* and
        *The detuning spread* of the module docstring, every ``Δ_i`` entering
        ``H`` as ``−Δ_i n_i``; without an option (``δ = 0`` for the last) its
        term is left out, so the call is the one of the map without it,
        argument for argument.  The drawn tensors live on the CPU and are
        moved to the device of ``delta``; ``δ`` is a Python float.
        """
        if realisation.rabi_factor is not None:
            omega = omega * realisation.rabi_factor
        factors = self._rabi_factors
        omegas: Any = omega if factors is None else omega * factors.to(delta.device)
        offset = realisation.offsets
        detunings = delta if offset is None else delta + offset.to(delta.device)
        if realisation.offset is not None:
            detunings = detunings + realisation.offset
        pattern = self._detuning_pattern
        if pattern is not None:
            detunings = detunings + pattern.to(delta.device)
        if self._global_detuning_offset != 0:
            detunings = detunings + self._global_detuning_offset
        return rydberg_hamiltonian(
            realisation.register, omegas, detunings, c6=self._c6, interactions=self._interactions
        )

    def _evolve(self, delta: torch.Tensor) -> torch.Tensor:
        """:meth:`_evolve_with` at the map's own ``n_steps``."""
        return self._evolve_with(delta, self._n_steps)

    @torch.no_grad()
    def _evolve_with(self, delta: torch.Tensor, n_steps: int | None) -> torch.Tensor:
        """
        ``ρ(t_k)`` at every readout time for the detunings of one chunk, at ``n_steps``.

        ``delta`` has shape ``(chunk, N)``, the result
        ``(chunk, n_t, 2^N, 2^N)``, ``n_t = 1`` without readout times.  With
        ``K`` realisations (:meth:`_realisations`: position jitter with
        interactions, detuning offsets or a global fluctuation), the mixture
        ``ρ̄ = (1/K) Σ_k ρ_k`` of their states, summed in the order
        ``k = 0, …, K − 1`` and divided by ``K`` once (not at all for
        ``K = 1``).  Without interactions the positions do not enter, and
        the register's own positions are evolved, once without the other
        options, as without jitter.  Each Hamiltonian is :meth:`_hamiltonian`,
        with the realisation's offsets and factors, the static
        Rabi-frequency and detuning patterns and the fixed offset ``δ``.

        Each register is evolved through :meth:`_schedule` in time order:
        every segment of a piece by :func:`evolve` with
        ``ceil(n_steps / 2^p_k)`` steps (``_segment_steps``, *Solver steps
        per segment* in the module docstring) from the state the previous one
        returned, the first from ``|g…g⟩``, and from the state after each
        piece the segments of its tail, whose end is read.  A square pulse
        without readout times is one segment with ``n_steps``, the single
        ``evolve`` call of the map without a ramp.  The Hamiltonian of each
        Ω is built once per realisation and chunk.  :meth:`step_count` runs this
        at other counts than the map's.
        """
        realisations = self._realisations()
        schedule = self._schedule()
        t = self._encoding.t

        def counts(segments: tuple[tuple[float, float], ...]) -> tuple[int | None, ...]:
            if n_steps is None:
                return (None,) * len(segments)
            return _segment_steps(segments, t, n_steps)

        total: torch.Tensor | None = None
        for realisation in realisations:
            hamiltonians: dict[float, torch.Tensor] = {}

            def step(
                rho: torch.Tensor | None,
                segment: tuple[float, float],
                segment_steps: int | None,
                realisation: _Realisation = realisation,
                hamiltonians: dict[float, torch.Tensor] = hamiltonians,
            ) -> torch.Tensor:
                omega, tau = segment
                if omega not in hamiltonians:
                    hamiltonians[omega] = self._hamiltonian(realisation, omega, delta)
                hamiltonian = hamiltonians[omega]
                if rho is None:  # from |g…g⟩: the one call of a square pulse, unchanged
                    return evolve(hamiltonian, tau, gamma=self._gamma, n_steps=segment_steps)
                return evolve(hamiltonian, tau, gamma=self._gamma, n_steps=segment_steps, rho0=rho)

            rho: torch.Tensor | None = None
            reads: list[torch.Tensor] = []
            for piece, tail in schedule:
                for segment, segment_steps in zip(piece, counts(piece), strict=True):
                    rho = step(rho, segment, segment_steps)
                read = rho
                for segment, segment_steps in zip(tail, counts(tail), strict=True):
                    read = step(read, segment, segment_steps)
                assert read is not None
                reads.append(read)
            states = torch.stack(reads, dim=1)
            total = states if total is None else total + states
        assert total is not None
        return total if len(realisations) == 1 else total / len(realisations)

    def _active_readout_error(self) -> tuple[float, float] | None:
        """``(p01, p10)``, or ``None`` when no bit is ever misread (also for ``(0, 0)``)."""
        if self._readout_error is None or self._readout_error == (0.0, 0.0):
            return None
        return self._readout_error

    def _read_exact(self, features: torch.Tensor, p01: float, p10: float) -> torch.Tensor:
        """
        Exact features read through the detection error, from the exact ones.

        With ``c = 1 − p01 − p10``, term by term as derived under *Detection
        error* in the module docstring::

            ⟨n̂_i⟩     = p01 + c ⟨n_i⟩
            ⟨n̂_i n̂_j⟩ = p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩

        ``features`` holds the atoms in its first ``N`` columns and, with
        ``correlations``, the pairs after them in the order
        ``(0,1), (0,2), …, (N−2,N−1)`` of :func:`readout`.
        """
        n = self._register.n_atoms
        c = 1.0 - p01 - p10
        singles = features[:, :n]
        read = p01 + c * singles
        if not self._correlations:
            return read
        # The same row-major upper triangle as _populations_to_features.
        first, second = torch.triu_indices(n, n, offset=1, device=features.device)
        pairs = features[:, n:]
        read_pairs = p01**2 + p01 * c * (singles[:, first] + singles[:, second]) + c**2 * pairs
        return torch.cat([read, read_pairs], dim=1)

    @torch.no_grad()
    def _counts(self, rho: torch.Tensor, shots: int, generator: torch.Generator) -> torch.Tensor:
        """
        How often each basis state was drawn in ``shots`` bitstrings per sample and time.

        ``rho`` has shape ``(chunk, n_t, 2^N, 2^N)``.  The outcome
        probabilities are the diagonal of ρ; ``counts[b, t, k]`` is how often
        basis state ``k`` was drawn for sample ``b`` of the chunk at readout
        time ``t``, as ``int64`` on the generator's device.  The samples are
        drawn one at a time, in order, and within a sample the times in order,
        so the generator's stream does not depend on how the samples are
        chunked, and with one time it is that of the map without readout
        times.
        """
        # A population can come out of the splitting as −1e-17; a probability cannot.
        populations = rho.diagonal(dim1=-2, dim2=-1).real.clamp(min=0.0).to(generator.device)
        counts = torch.empty(populations.shape, dtype=torch.int64, device=generator.device)
        for sample in range(populations.shape[0]):
            for time in range(populations.shape[1]):
                outcomes = torch.multinomial(
                    populations[sample, time], shots, replacement=True, generator=generator
                )
                counts[sample, time] = torch.bincount(outcomes, minlength=populations.shape[2])
        return counts

    def _estimates(self, counts: torch.Tensor, shots: int) -> torch.Tensor:
        """
        The features estimated from the counts of the basis states.

        ``counts`` has shape ``(chunk, n_t, 2^N)``, the result
        ``(chunk, n_t · w)``: the blocks of the times side by side.  The
        integer counts of each feature are summed first, ``counts @ bits``
        and the same for the pairs, converted to ``float64``, and divided by
        ``shots`` once without building a dense diagonal state: the estimates
        are the correctly rounded value of ``count / S``, the same bit for bit
        in every chunk as long as the drawn bitstrings are the same.
        """
        features = _populations_to_features(counts.to(torch.float64), pairs=self._correlations)
        return (features / shots).flatten(start_dim=1)

    @torch.no_grad()
    def _flip(
        self,
        counts: torch.Tensor,
        shots: int,
        generator: torch.Generator,
        p01: float,
        p10: float,
    ) -> torch.Tensor:
        """
        The counts of the bitstrings read, each bit of each shot flipped.

        ``counts`` has shape ``(n_samples, n_t, 2^N)``.  For each sample in
        order, and within it each readout time in order: its ``S`` shots as
        basis indices in ascending order, their bits ``b_i(k)`` (atom 0 the
        most significant), one ``torch.rand((S, N))`` from ``generator``, row
        ``s`` for shot ``s`` and column ``i`` for atom ``i``; a 0 reads 1
        when ``u < p01`` and a 1 reads 0 when ``u < p10`` (it stays 1 when
        ``u >= p10``).  The bits read are put back together into a basis
        index with the same ordering and counted.
        """
        n = self._register.n_atoms
        device = counts.device
        bits = _bits(n, device).bool()
        weights = 2 ** torch.arange(n - 1, -1, -1, device=device)
        states = torch.arange(2**n, device=device)
        read_counts = torch.empty_like(counts)
        for sample in range(counts.shape[0]):
            for time in range(counts.shape[1]):
                true_bits = bits[torch.repeat_interleave(states, counts[sample, time])]
                u = torch.rand((shots, n), generator=generator, dtype=torch.float64, device=device)
                read = torch.where(true_bits, u >= p10, u < p01)
                index = (read.to(torch.int64) * weights).sum(dim=1)
                read_counts[sample, time] = torch.bincount(index, minlength=2**n)
        return read_counts

    @torch.no_grad()
    def transform(
        self,
        X: Any,
        *,
        shots: int | None = None,
        generator: torch.Generator | None = None,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """
        The features of a batch of inputs.

        Parameters
        ----------
        X:
            Inputs of shape ``(n_samples, n_features_in)``, any real-valued
            array-like; column ``i`` sets the detuning of atom ``i``.
        shots:
            ``None`` (default): exact expectation values.  An integer
            ``S >= 1``: each feature is estimated from ``S`` bitstrings
            sampled from the diagonal of that sample's ρ, as the mean of
            ``b_i`` (and of ``b_i b_j``); with ``readout_times``, ``S`` per
            sample and time, independent between the times.  The estimate is unbiased with
            standard error ``√(F(1 − F)/S) ≤ 1/(2√S)`` for a feature of
            value ``F``.  There is no default number of shots.  With a
            ``readout_error`` each bit is flipped as read by a device, and
            ``F`` is the exact feature with the error.  At most
            ``(2^63 − 1) // 8 = 2^60 − 1``, the most bitstrings whose ``(S,)``
            ``int64`` draw (``torch.multinomial``) torch holds, and with a
            ``readout_error`` other than ``(0, 0)`` at most
            ``(2^63 − 1) // (8 N)``, the most shots whose ``(S, N)``
            ``float64`` flips torch holds (#884).
        generator:
            The ``torch.Generator`` the bitstrings are drawn with, and with
            a ``readout_error`` the flips, after every bitstring of the call.
            Required when ``shots`` is given, so that every estimate comes
            from a stated source of randomness; it is advanced by the call,
            and a generator with the same seed repeats the estimates.  Not
            used with ``shots=None``.
        chunk_size:
            Samples evolved at a time, an integer ``>= 1``.  Default: as
            many as hold ``2^20`` matrix entries, ``max(1, 2^20 / 4^N)``.
            It changes the result by rounding only (see the Notes).

        Returns
        -------
        torch.Tensor
            Shape ``(n_samples, n_features_out)``, ``float64``, on the device
            of ``X``, without a gradient: ``⟨n_0⟩, …, ⟨n_{N−1}⟩`` and, with
            ``correlations=True``, the pairs in the order
            ``(0,1), (0,2), …, (N−2,N−1)``.  With ``readout_times`` one such
            block per time, time-major: the block of ``t_1`` first.

        Raises
        ------
        TypeError
            If ``X`` is complex or boolean, holds something other than real
            numbers (``None``, text, other objects), is a list or tuple of
            the tensors of a ``torch.func`` transform or a tensor on MPS (see
            :meth:`PulseEncoding.detunings`), or ``generator`` is not a
            ``torch.Generator``.
        ValueError
            If ``X`` is ragged, does not have shape
            ``(n_samples, n_features_in)`` or holds a NaN or an infinity; if
            ``shots`` or ``chunk_size`` is not
            an integer ``>= 1`` or ``None``, or ``shots`` is above its bound
            (see ``shots``); or if ``shots`` is given without
            a ``generator``.

        Notes
        -----
        * **Memory.**  The samples are evolved ``chunk_size`` at a time and
          the features written into one preallocated result, so the working
          memory is that of one chunk: the solver holds a handful of
          ``complex128`` tensors of ``chunk_size · 4^N`` entries
          (``16 · 4^N`` bytes per sample each; 16 MiB each at the default).
          With ``shots`` and a ``readout_error`` the counts of every sample,
          ``n_samples · n_t · 2^N`` ``int64``, are also held until all
          bitstrings are drawn, since the flips are drawn after them.  With
          ``position_jitter`` (and interactions), ``detuning_jitter``,
          ``global_rabi_jitter`` or ``global_detuning_jitter`` the
          solver runs once per realisation, ``K`` times, and the chunk's
          mixture is one more tensor of that size.  With ``readout_times``
          the chunk's states at the ``n_t`` times are held, ``n_t`` tensors
          of that size.
        * **Chunked and unchunked results are equal to rounding, not bit for
          bit.**  Every sample is evolved with the same ``T``, γ and
          ``n_steps`` whatever the chunk, and bitstrings are drawn sample by
          sample in order, so no setting and no random draw depends on
          ``chunk_size``.  What is left is the rounding of the solver's
          batched matrix products, which a linear-algebra backend may sum in
          another order for another batch size.  Measured on a CPU, features
          and states of two chunkings do not differ at all up to 4 atoms;
          from 5 atoms on they differ by up to ``1e-15`` at ``gamma = 0`` and
          by up to ``2e-16`` per solver step with dephasing (``3e-13`` at
          2000 steps), the size of the rounding error either result has
          anyway, and orders of magnitude below the splitting error.  The
          same holds for :meth:`states`.  With ``shots`` the drawn bitstrings
          were the same in every chunking tried, and the estimates are the
          correctly rounded value of ``count / S``, the same bit for bit in
          every chunking as long as the drawn bitstrings are the same.  For bit-for-bit
          repeatable features without shots, keep ``chunk_size`` (and the
          machine) fixed.
        * **Precision.**  ``X`` is converted to ``float64`` whatever its
          dtype.  With ``shots``, a population that rounding left slightly
          below 0 is taken as 0.
        """
        error = self._active_readout_error()
        if shots is not None:
            count = _positive_integer(shots, "shots", or_none=True)
            n = self._register.n_atoms
            if error is None:
                # _counts: one (S,) int64 torch.multinomial draw per sample and time.
                _held_count(count, shots, "shots", 8, "bitstrings whose (shots,) int64 draw")
            else:
                # _flip: one (S, N) float64 torch.rand per sample and time, 8 N
                # bytes per shot, the most of any of its tensors: the (S, N)
                # int64 index terms take as many, the (S,) int64 indices and
                # (S, N) bools at most as many.
                rows = f"shots whose (shots, {n}) float64 readout-error flips"
                _held_count(count, shots, "shots", 8 * n, rows)
            shots = count
            if generator is None:
                raise ValueError(
                    "generator is required when shots is given: pass a torch.Generator, "
                    "e.g. torch.Generator().manual_seed(0)."
                )
            if not isinstance(generator, torch.Generator):
                raise TypeError(
                    f"generator must be a torch.Generator; got {type(generator).__name__}."
                )
        delta = self._encoding.detunings(X)
        size = self._chunk_size(chunk_size)
        n_samples = delta.shape[0]
        features = torch.empty(
            n_samples, self.n_features_out, dtype=torch.float64, device=delta.device
        )
        if shots is None or generator is None:
            for start in range(0, n_samples, size):
                rho = self._evolve(delta[start : start + size])
                # One row per sample and time, (chunk · n_t, 2^N, 2^N): with one time
                # the (chunk, 2^N, 2^N) read before readout times existed.
                chunk = readout(rho.flatten(0, 1), pairs=self._correlations)
                if error is not None:
                    chunk = self._read_exact(chunk, *error)
                features[start : start + size] = chunk.reshape(rho.shape[0], -1)
            return features
        if error is None:
            for start in range(0, n_samples, size):
                counts = self._counts(self._evolve(delta[start : start + size]), shots, generator)
                features[start : start + size] = self._estimates(counts, shots).to(delta.device)
            return features
        # The flips are drawn after every bitstring of the call, so the
        # bitstrings are those drawn without the error (see the module docstring).
        dim = 2**self._register.n_atoms
        all_counts = torch.empty(
            n_samples, len(self._times()), dim, dtype=torch.int64, device=generator.device
        )
        for start in range(0, n_samples, size):
            rho = self._evolve(delta[start : start + size])
            all_counts[start : start + size] = self._counts(rho, shots, generator)
        read_counts = self._flip(all_counts, shots, generator, *error)
        return self._estimates(read_counts, shots).to(delta.device)

    @torch.no_grad()
    def states(self, X: Any, *, chunk_size: int | None = None) -> torch.Tensor:
        """
        The density matrices ``ρ(T)`` the features are read from.

        Without a ``readout_error`` (or with ``(0, 0)``),
        ``readout(feature_map.states(X), pairs=feature_map.correlations)``
        equals ``feature_map.transform(X)``; with ``readout_times`` the
        states have a time axis, and the readout flattened behind the sample
        axis, ``readout(...).flatten(start_dim=1)``, equals it.  With one, ``readout`` gives the
        error-free ``⟨n_i⟩`` and ``⟨n_i n_j⟩`` of these states, and
        ``transform`` (without ``shots``) applies the detection error on top:
        ``p01 + c ⟨n_i⟩`` and ``p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩``
        with ``c = 1 − p01 − p10``, derived under *Detection error* in the
        module docstring.  The states themselves carry no detection error.
        With ``position_jitter`` (and interactions), ``detuning_jitter``,
        ``global_rabi_jitter`` or ``global_detuning_jitter`` each state is
        the mixture ``ρ̄ = (1/K) Σ_k ρ_k(T)`` of the
        realisations.  A step count
        for these states, in the trace distance, is
        ``step_count(X, tol=..., target="state")``; the default target is the
        features of :meth:`transform`.

        Parameters
        ----------
        X:
            Inputs of shape ``(n_samples, n_features_in)``, as for
            :meth:`transform`.
        chunk_size:
            Samples evolved at a time, as for :meth:`transform`: it changes
            the states by rounding only.  It bounds the solver's working
            memory, not the result, which holds ``n_samples · n_t · 4^N`` entries.

        Returns
        -------
        torch.Tensor
            Shape ``(n_samples, 2^N, 2^N)``, ``complex128``, on the device of
            ``X``, without a gradient.  Entry ``[b, k, l]`` is ``⟨k|ρ|l⟩`` of
            sample ``b`` in the basis of
            :func:`~hqnn_forge.rydberg.rydberg_hamiltonian` (atom 0 the most
            significant bit of the index).  With ``readout_times``, shape
            ``(n_samples, n_t, 2^N, 2^N)``: entry ``[b, t]`` is the state of
            sample ``b`` read at readout time ``t`` (counted from 0), the end
            of its program (*Readout times* in the module docstring); also for
            a single time.

        Raises
        ------
        TypeError
            If ``X`` is complex or boolean, holds something other than real
            numbers (``None``, text, other objects), or is a list or tuple of
            the tensors of a ``torch.func`` transform or a tensor on MPS (see
            :meth:`PulseEncoding.detunings`).
        ValueError
            If ``X`` is ragged, does not have shape
            ``(n_samples, n_features_in)`` or holds a NaN or an infinity, or
            ``chunk_size`` is not an integer
            ``>= 1`` or ``None``.
        """
        delta = self._encoding.detunings(X)
        size = self._chunk_size(chunk_size)
        n_samples = delta.shape[0]
        dim = 2**self._register.n_atoms
        states = torch.empty(
            n_samples, len(self._times()), dim, dim, dtype=torch.complex128, device=delta.device
        )
        for start in range(0, n_samples, size):
            states[start : start + size] = self._evolve(delta[start : start + size])
        # Without readout times the shape of before, (n_samples, 2^N, 2^N).
        return states[:, 0] if self._readout_times is None else states

    @torch.no_grad()
    def step_count(
        self,
        X: Any,
        *,
        tol: float,
        chunk_size: int | None = None,
        target: Literal["features", "state"] = "features",
    ) -> int:
        """
        A step count for this map whose estimated feature or state error is at most ``tol``.

        :func:`~hqnn_forge.rydberg.step_count` for the solver runs this map
        makes: one integer for the inputs ``X``, the smallest count tried at
        which the estimated error of ``⟨n_i⟩`` and ``⟨n_i n_j⟩``
        (``target="features"``, the default) or the trace distance of the
        state :meth:`states` returns (``target="state"``, see *The state*)
        is at most ``tol`` for every sample, to pass as ``n_steps`` to a map
        with this config, ``RydbergFeatureMap(**{**m.get_config(), "n_steps": n})``.
        The map evolves every register through every segment of its drive,
        segment ``k`` with ``ceil(n_steps / 2^p_k)`` steps (*A
        device-compatible pulse*, *Solver steps per segment*, *Position
        jitter*, *Shot-to-shot detuning and the Rabi-frequency spread* and
        *Global shot-to-shot fluctuations* in the module docstring): a
        :class:`GlobalDrivePulseEncoding` has ``2n + 1`` segments
        (``n = n_ramp_segments``) with their own Ω and duration, and the
        jitter ``K`` realisations with their own couplings, detunings or
        global Rabi frequency, so neither one Hamiltonian nor one time describes the
        run, and the count is taken from the run itself; the Rabi-frequency
        factors and the fixed offset ``δ`` of ``global_detuning_offset``
        enter every Hamiltonian.  Below, a "register" ``r`` is a
        realisation, with its own couplings, detunings and factors.  With
        none of them, the map
        makes the one :func:`~hqnn_forge.rydberg.evolve` call of
        ``step_count``, and the
        result is ``step_count`` of its Hamiltonians at ``t = encoding.t``,
        refusals included (*Counts the estimate cannot back*).
        It does not depend on the map's own ``n_steps``: a map built with any
        count, ``n_steps=1`` for example, gives it.

        **The target** is that of ``step_count``: with ``target="features"``
        the largest error, over the samples, of ``⟨n_i⟩`` and ``⟨n_i n_j⟩``
        of the state the map reads, whatever ``correlations`` is.  With
        jitter that state is the mixture ``ρ̄`` of the ``K`` registers, whose
        features are those of :meth:`transform` (the mean of the ``K``
        registers' features), so
        ``tol`` bounds the solver's error of the map's features.  It does not
        cover the Monte Carlo error of ``ρ̄`` as an average over positions,
        of order ``1/√K``, nor the detection error, which acts after the
        state (``⟨n̂_i⟩ = p01 + c ⟨n_i⟩``: an error ``e`` of ``⟨n_i⟩`` is
        ``c e`` there).

        **With readout times** the target covers every time: the largest error
        over the samples and the times of every time's ``⟨n_i⟩`` and
        ``⟨n_i n_j⟩`` (or the largest trace distance of every time's state),
        so ``tol`` holds for each block of :meth:`transform` and each state
        of :meth:`states`.  The state read at ``t_k`` is that of a chain of
        segments too, the pieces of the drive up to ``t_k`` and the tail of
        ``t_k`` (*Readout times* in the module docstring), each a segment of
        the encoding's drive or a plateau piece at Ω no longer than ``T``,
        and so in a band ``p_k >= 0`` with ``n / 2^p_k`` steps: what follows
        holds for each time's chain, and the starting count is taken over
        every segment of every chain.  Two times ``τ`` apart make a piece of
        ``τ``, so close times cost as a short segment does (*The starting
        count* below): ``n₀`` is at least ``2^P > T/(2τ)``, and they are
        refused as a short edge is (*Counts the estimate cannot back*).

        **Why the two-run estimate carries over to the chain.**  Segment
        ``k`` (``Ω_k`` for ``τ_k`` µs, Liouvillian ``𝓛_k`` of register
        ``r``) is in the band ``p_k`` of *Solver steps per segment*.  Every
        count tried is a multiple of ``2^P``, ``P`` the largest ``p_k`` (see
        *The starting count*), so at ``n`` the segment takes exactly
        ``n_k = n / 2^p_k`` steps and is evolved by
        ``P_k(n) = S_k(τ_k/n_k)^(n_k)``, the Strang splitting of
        :func:`~hqnn_forge.rydberg.evolve` with ``dt = τ_k/n_k``.  Its
        logarithm has odd powers of ``dt`` only (``step_count``), so, with
        ``n_k² = n² / 4^p_k``::

            P_k(n) = exp(𝓛_k τ_k + τ_k³ C_k / n_k² + O(n⁻⁴)) = E_k + 4^p_k D_k / n² + O(n⁻⁴)

        with ``E_k = exp(𝓛_k τ_k)`` the exact map of the segment and ``D_k``,
        the derivative of the exponential at ``𝓛_k τ_k`` in the direction
        ``τ_k³ C_k``, fixed by the segment and independent of ``n``.  Every
        segment's count is the fixed fraction ``2^(−p_k)`` of the same ``n``,
        so all steps halve together when ``n`` doubles, and the chain of the
        ``m`` segments is, to that order::

            P_m(n) ⋯ P_1(n) = E_m ⋯ E_1
                              + (1/n²) Σ_k 4^p_k E_m ⋯ E_(k+1) D_k E_(k−1) ⋯ E_1 + O(n⁻⁴)

        the exact chain plus ``1/n²`` times a map that does not depend on
        ``n``.  The features are linear in ρ, and the mixture is the mean
        over the registers, so every feature of the map comes out of ``n``
        as::

            F̄_n = F̄ + Ā / n² + O(n⁻⁴),        Ā = (1/K) Σ_r Σ_k a_(r,k)

        ``a_(r,k)`` the part of segment ``k`` of register ``r``, and
        ``F̄_n − F̄_2n = 3 (F̄_2n − F̄)`` as for one segment: **the finer run
        is off by a third of their difference**.  This needs one doubling
        for the whole pulse: a count fixed for the edges and doubled for the
        plateau, or one rounded so that it does not double with ``n``
        (``ceil(n τ_k / T)``, *Solver steps per segment*), would leave part
        of the edges' error out of the difference.  What the derivation does
        not settle is the size of the ``O(n⁻⁴)`` rest where the ``a_(r,k)``
        of segments or registers cancel in ``Ā``, hence the measurement
        below.

        **The state** (``target="state"``, #774).  The error is that of
        ``step_count(..., target="state")``: the trace distance
        ``D(ρ̄_n, ρ̄) = ½ ‖ρ̄_n − ρ̄‖₁`` (no unit) of the state :meth:`states`
        returns, with jitter the mixture ``ρ̄ = (1/K) Σ_r ρ_r(T)``.  The
        expansion of the chain above is one of maps on ρ, and ``ρ̄_n`` is the
        mean over the registers of the chain of register ``r`` applied to
        ``ρ₀ = |g…g⟩⟨g…g|``, so it holds for the matrix itself, before any
        readout::

            ρ̄_n = ρ̄ + B̄ / n² + O(n⁻⁴),
            B̄ = (1/K) Σ_r Σ_k E_(r,m) ⋯ E_(r,k+1) D_(r,k) E_(r,k−1) ⋯ E_(r,1) ρ₀

        with ``E_(r,k)`` and ``D_(r,k)`` the ``E_k`` and ``D_k`` of register
        ``r``, so ``B̄`` is a matrix independent of ``n``, and
        ``ρ̄_n − ρ̄_2n = 3 (ρ̄_2n − ρ̄)`` as matrices to that order.  ``D`` is
        half a norm and scales with its argument, so
        ``D(ρ̄_2n, ρ̄) ≈ D(ρ̄_n, ρ̄_2n) / 3``: the estimate at ``2n`` steps is
        the largest ``D(ρ̄_n, ρ̄_2n) / 3`` over the samples, from one
        ``eigvalsh`` of the Hermitian ``ρ̄_n − ρ̄_2n`` each.  The features
        are ``F̄ = Tr[n_i ρ̄]`` and ``Tr[n_i n_j ρ̄]``, so ``Ā`` above is this
        expansion read out, and what ``step_count`` derives from ``D`` holds
        for ``ρ̄``, a state because it is a mean of states: every feature of
        :meth:`transform` before the detection error is off by at most
        ``D``, so the count is at least the features' count up to rounding;
        every entry of ``ρ̄`` by at most ``D``; and the state kernel
        ``Tr[ρ̄(x) ρ̄(x′)]`` by at most ``D(x) + D(x′)``.  The target is the
        mixture, as for the features: by the triangle inequality ``D`` of
        the mixture is at most the mean of the registers' own, so bounding
        each register alone would bound more than :meth:`states` returns.  The
        Monte Carlo error of ``ρ̄`` and the detection error stay outside it.

        **The starting count.**  Each ``P_k`` needs its own step to resolve
        its generator, ``dt_k · (W + Nγ/2) <= 1/2`` with ``dt_k = τ_k/n_k``
        and ``W`` the spread ``E_max − E_min`` of that segment's Hamiltonian
        (``step_count``), for every segment, register and sample: at least
        ``c_k = ceil(2 τ_k · (W_k + Nγ/2))`` steps (at least 1), ``W_k`` the
        largest spread of segment ``k`` over the registers and samples
        (``τ_k`` in µs, rates in rad/µs).  With ``n_k = n / 2^p_k`` that is
        ``n >= 2^p_k c_k``, and ``n`` has to be a multiple of ``2^P`` for
        every ``n_k`` to be exact, so the coarsest run is at::

            n₀ = the smallest multiple of 2^P with n₀ >= max over k of 2^p_k c_k

        where every segment has at least its ``c_k`` steps.  One segment has
        ``P = 0`` and ``n₀ = c``, as in ``step_count``.  ``2^p_k τ_k`` lies
        in ``(T/2, T]`` for every segment, so ``2^p_k c_k`` is
        ``2T (W_k + Nγ/2)`` to within a factor 2 before the rounding of
        ``c_k``, and any segment can set it.  For one atom at
        ``Δ = √3 σ(0.4) Ω ≈ 1.04 Ω`` and ``γ = Ω``, the plateau's own count
        is 10 at ``t_ramp = 0.2 T`` and 7 at ``0.45 T``, but with two
        segments per edge in the first case (``τ = T/10``, ``p = 3``) the two
        next to the plateau (``Ω_k = 3Ω/4``) need ``8 · 2 = 16``
        (``c = ceil(1.12)``), and with one in the second (``p = 1``)
        ``2 · 5 = 10``.  A segment much shorter than ``T/n₀`` raises ``n₀`` to
        at least ``2^P``, more than ``T/(2 τ_min)``, since it takes at least
        one step at ``n₀``.  The counts tried are ``2n₀, 4n₀, …``, each a run
        of the whole map at that count, and the first whose estimate is at
        most ``tol`` comes back: ``2^k n₀`` with ``k >= 1``.

        **Counts the estimate cannot back** (#808, #815).  The estimate measures
        the splitting's error, which falls by 4 per doubling; the rounding of
        the runs grows with the steps they take, by up to about one machine
        epsilon of ``float64``, ``ε = 2^-52``, per solver step, and two runs
        say little about it.  Measured on one atom (``Ω = 4π``, ``ΩT = π``,
        ``γ = Ω``, ``Δ = √3 σ(x) Ω`` at ``x`` = −2, −1, 0, 0.3, 0.4, 1, 2) at
        ``n = 2^18`` steps, where the splitting's own error is below a
        twentieth of the total: the features were off the exponential by
        0.24 to 1.20 times ``n ε``, and the estimate from ``2^17`` and
        ``2^18`` steps was 0.020 to 0.33 times that error.  At a count ``n``
        the chain read last, every time's piece and the last time's tail,
        takes the most steps (the chain of an earlier time is part of its
        pieces and the same tail)::

            S(n) = Σ_k n / 2^p_k        over the segments of that chain

        Every count it can return is a multiple of ``2^P``, where each
        ``n / 2^p_k`` is exact and ``S`` grows with ``n``, and at least
        ``2n₀``, so where::

            ε S(2n₀) > tol        (no unit, as tol)

        the rounding of every such count can reach ``tol`` without the
        estimate showing it, and none would be backed: ``step_count`` raises
        a ``RuntimeError`` before its first run, naming the shortest segment,
        its ``p``, ``n₀`` and ``ε S(2n₀)``.  It is the line of
        :func:`~hqnn_forge.rydberg.step_count` (``S(n) = n``) and of
        :meth:`~hqnn_forge.encoding.AnalogRydbergLayer.step_count`
        (``S(n) = K n``), each with the steps of its own run, and the reason
        is the same.  Where the map has no ramp and no jitter (and no
        readout times) its chain is the one segment of ``step_count``,
        ``P = 0``, ``S(n) = n`` and the same ``n₀``, so it refuses exactly
        where ``step_count`` of its Hamiltonians does and its count is
        otherwise that one.  It is where the rounding reaches ``tol``, not a
        cost: below it the count comes back at the cost of the Notes.  Two
        things put ``2n₀`` past the line.  **A short segment** forces
        ``n₀ >= 2^P``, and ``S(2^(P+1)) = Σ_k 2^(P+1−p_k)`` depends on the
        durations alone, so where ``ε S(2^(P+1)) > tol`` the map is refused
        whatever Ω, γ and the samples (#808).  Ramp edges and readout gaps
        are segments alike: segment ``k`` takes ``n / 2^p_k >= n τ_k / T``
        steps and the chain lasts ``t_m`` (the last readout time,
        ``evolution_time`` without readout times), so with
        ``2^(P+1) > T / τ_min``,
        ``S(2^(P+1)) > t_m / τ_min``: a segment no longer than
        ``ε t_m / tol`` is always refused.  An edge of ``6e-17`` µs at
        ``T = 0.25`` µs (``p = 51``, one segment per edge) has
        ``n₀ = 2^51``, ``S(2^52) = 2^52 + 4`` and ``ε S = 1 + 2^-50``,
        refused at any ``tol`` up to 1, where the doubling would have run
        ``2^51 + 2`` steps first; one of ``1e-5`` µs (``p = 14``) has
        ``ε S ≈ 7.3e-12``, and at ``tol = 1e-6``, ``γ = Ω`` gives
        ``2n₀ = 32768``.  **A large spread** ``W_k`` (``V`` in the
        blockade) raises ``n₀`` above ``2^P`` through the resolution counts:
        a square pulse of ``T = 1`` µs on two atoms 0.5 µm apart, at
        ``Ω = γ = 4π`` and ``x = 0.3``, has ``n₀ = 693816475`` and
        ``ε S(2n₀) = 3.08e-7`` (``step_count``, *Counts the estimate cannot
        back*).  **The advice** in the message follows the line of the
        durations alone, ``ε S(2^(P+1))``, #808's refusal.  Where it is
        above ``tol``, no Ω, γ or sample is kept with these durations at
        that ``tol``, and the message advises lengthening the shortest
        segment or raising ``tol``, as since #808, naming that rounding too
        where ``n₀ > 2^P``.  Where it is at most ``tol``, ``n₀ > 2^P`` (at
        ``n₀ = 2^P`` the two lines are one), so some ``c_k 2^p_k`` is above
        ``2^P``; the message names that rounding and advises raising ``tol``.
        A ``tol`` of at least ``ε S(2n₀)`` always keeps the start, and the
        message names no other change, since none keeps it in every case
        (#832).  One atom at ``T = 0.25`` µs, ``Ω = 4π``, ``γ = 1e10`` rad/µs
        and ``x = 0.3``, one segment per edge, has ``n₀ = 3 · 2^30`` and
        ``ε S(2n₀) ≈ 1.43e-6`` with an edge of ``2e-10`` µs (``p = 30``), and
        ``n₀ = 150 · 2^24`` and ``ε S(2n₀) ≈ 1.12e-6`` with one of ``1e-8``
        µs (``p = 24``), so a longer edge keeps it at ``tol = 1.2e-6``.  At
        ``tol = 1e-7``, without readout times, no edge length and no spread
        does: every segment of positive length has ``2^p_k τ_k > T/2``, so::

            n₀ >= 2^p_k c_k >= 2^(p_k+1) τ_k (W_k + Nγ/2) > T (W_k + Nγ/2) >= T Nγ/2

        ``= 1.25e9`` whatever ``t_ramp``, ``n_ramp_segments`` and ``W_k``;
        without readout times the chain read last lasts ``t_m >= T``, and
        ``n / 2^p_k >= n τ_k / T``, so ``S(2n₀) >= 2n₀ t_m / T > Nγ t_m`` and
        ``ε S(2n₀) > ε T Nγ ≈ 5.55e-7``.  A smaller γ never raises ``n₀``
        (``c_k`` does not fall as γ grows, and ``W_k`` and ``p_k`` do not
        depend on it),
        but need not keep it either: the square pulse on two atoms 0.5 µm
        apart above has ``n₀ = 693816450`` and ``ε S(2n₀) ≈ 3.08e-7`` at
        every ``0 < γ <= 0.39`` rad/µs.

        The doubling stops at this line too (#818), with this ``S``, as that
        of :func:`~hqnn_forge.rydberg.step_count` does with its own: a start
        below the line can double past it, since ``S`` grows with ``n``, and
        such a count is no better backed.  After a count ``n`` whose estimate
        is above ``tol``, where ``ε S(2n) > tol``, ``step_count`` raises a
        ``RuntimeError`` before the run at ``2n``, naming ``n``, ``2n``,
        ``S(n)`` and ``S(2n)`` (solver steps on the chain read last, as the
        start's message counts them) and their roundings, so every count
        tried and returned has ``ε S <= tol``.  It advises raising ``tol``
        and nothing more, as the start's message does where only the
        start's line is crossed: the start was kept, so
        ``ε S(2^(P+1)) <= ε S(2n₀) <= tol``.  That is enough: at ``tol``
        equal to the last estimate, every check passed below it still
        passes, and that count or an earlier one comes back (#832).
        An edge of ``0.9 T/2^20`` µs
        (``p = 20``, one segment per edge) at ``γ = Ω`` has ``n₀ = 2^20`` and
        ``S(n) = n + 2n/2^20``: at ``tol = 1e-9`` the start is kept
        (``ε S(2^21) = 4.66e-10``) and ``2^22`` can be tried
        (``9.31e-10``), ``2^23`` not (``1.86e-9``).
        Features whose error is ``a/n²`` with ``a = 1.5 · 4e-9 · 2^46`` have
        the estimates ``9.6e-8``, ``2.4e-8``, ``6e-9``, ``1.5e-9`` and
        ``3.75e-10`` at ``2^21`` to ``2^25``: before #818 the doubling
        returned ``2^25``, at ``ε S = 7.45e-9``, and it now stops after the
        run at ``2^22``.

        **Measured** against the exponential of the full Liouvillian per
        segment, chained, and averaged over the registers, on the features
        ``⟨n_i⟩``, ``⟨n_i n_j⟩`` of two inputs per case: 1 to 4 atoms in a
        chain, ``V/Ω`` 0, 1, 10, 100, ``γ/Ω`` 0.1, 1, 10, 100, ``ΩT`` π and
        4π, the square pulse, ramps of ``0.2 T`` with 1 and 4 segments per
        edge and a triangle (``t_ramp = T``) with 2, each without jitter and,
        with interactions, with ``σ = 0.3`` µm and ``K = 3``.  The inputs are
        standard normal, ``torch.randn(2, N)`` per case in the order of that
        grid from one generator seeded 768 (#774), and the figures hold for
        these inputs: other draws move them (see below).  Kept are the 419
        cases whose ``n₀`` was at most 1000 (800 for 4 atoms), 316 of them
        ramped and 146 jittered.  At ``2n₀`` the error was 0.977 to
        1.019 times a third of the difference (all 419 above ``1e-9``).  At
        the count returned for ``tol = 1e-6`` it was 0.9988 to 1.0025 times
        the estimate, and every count met ``tol`` (largest error
        ``0.9987 tol``), as close as for the one segment of ``step_count``
        (0.987 to 1.084 over #598's sweep); square, ramped and jittered cases
        do not differ.  For ``target="state"``, in the trace distance from
        the chained ``ρ̄``, the same cases gave 0.989 to 1.019 times a third
        of ``D(ρ̄_n₀, ρ̄_2n₀)`` at ``2n₀`` (all 419 above ``1e-9``) and
        0.998 to 1.001 times the estimate at the count returned for
        ``tol = 1e-6``; every count met ``tol`` (largest error
        ``0.9956 tol``), and it was the features' count in 241 cases, twice
        it in 176 and four times it in 2.  The opt-in tests
        ``test_the_count_meets_tol_over_the_sweep_of_768`` in
        ``tests/test_rydberg_lindblad.py`` (``HQNN_FORGE_REPRODUCE=1``) rerun
        both and check each figure above to the digits given, the features'
        (#778) and the state's with its split (#803).  Before #782, with ``n``
        steps on every segment, #768's 446 cases gave 0.987 to 1.018 at
        ``2n₀`` and 0.9994 to 1.0077 at the count, on inputs it did not
        record.  Under that rule the seeded inputs above kept 443 cases: in
        one of them, a single atom at ``n₀ = 10`` (``γ = Ω``, ``ΩT = π``, a
        ramp of ``0.2 T`` with one segment per edge), the features gave
        0.953 at ``2n₀``, below #768's low end, and for the state the 443
        gave 0.989 to 1.019 and 0.998 to 1.001 (#774).  Bounding each
        register's features instead of the mixture's would have doubled the
        count in 10 of #768's 163 jittered cases, without changing what the
        map returns.

        Parameters
        ----------
        X:
            Inputs of shape ``(n_samples, n_features_in)``, as for
            :meth:`transform`, with at least one sample.  **Pass all inputs
            at once**: as for ``step_count`` the count is a maximum over the
            samples, and one value for the whole dataset keeps the features
            of a sample independent of the chunks it is processed in.
        tol:
            The largest estimated error of ``⟨n_i⟩`` and ``⟨n_i n_j⟩``, or
            of the trace distance of ``ρ̄``, over the samples, a finite number
            ``>= 1e-9``, without a default, as for ``step_count``.
        chunk_size:
            Samples evolved at a time, as for :meth:`transform`.  It bounds
            the working memory, with either target (see Notes), and changes
            the estimates by rounding only.
        target:
            ``"features"`` (the default) for ``⟨n_i⟩`` and ``⟨n_i n_j⟩``,
            what :meth:`transform` returns; ``"state"`` for ``ρ̄`` in the
            trace distance, what :meth:`states` returns (see *The state*).

        Returns
        -------
        int
            The count to pass as ``n_steps``, ``2^k n₀`` with ``k >= 1``, a
            multiple of ``2^(P+1)``, at which segment ``k`` takes
            ``n_steps / 2^p_k`` steps (:attr:`segment_steps`), and with
            ``ε S(2^k n₀) <= tol``; 1 when ``gamma = 0``, where every segment
            is exact without steps.

        Raises
        ------
        TypeError
            If ``X`` is complex or boolean, holds something other than real
            numbers (``None``, text, other objects), or is a list or tuple of
            the tensors of a ``torch.func`` transform or a tensor on MPS (see
            :meth:`PulseEncoding.detunings`).
        ValueError
            If ``X`` is ragged, does not have shape
            ``(n_samples, n_features_in)``, holds a NaN or an infinity, or
            holds no sample; if ``chunk_size``
            is not an integer ``>= 1`` or ``None``; if ``tol`` is not a
            finite number ``>= 1e-9``; if ``target`` is neither
            ``"features"`` nor ``"state"``.
        RuntimeError
            If an estimate above ``tol`` is more than half of the one before,
            as for ``step_count``: the solver's rounding has taken over.  Also
            if an estimate is not finite, naming the count it is for: with
            ``target="state"``, a run returned a state with an entry that is
            NaN or infinite, in any chunk (#787).  With ``"features"``
            :func:`~hqnn_forge.rydberg.readout` refuses such a state first,
            with a ``ValueError`` (``rho must be finite``); its estimate is
            not finite only for a finite state whose features overflow.  And
            before the first run, if the rounding of the smallest count it
            can return, ``ε S(2n₀)``, is above ``tol``, naming the shortest
            segment, its ``p`` and ``n₀`` (*Counts the estimate cannot
            back*, #808, #815); and after a count ``n`` whose estimate is
            above ``tol``, before the run at ``2n``, if ``ε S(2n)`` is above
            ``tol`` (#818).

        Notes
        -----
        * **Cost.**  One ``eigvalsh`` per segment, register and sample for
          ``n₀``, then ``k + 1`` runs of the map's solver on ``X``, at
          ``n₀, 2n₀, …, 2^k n₀``: ``(2 · result − n₀) / 2^p_k`` steps on
          segment ``k`` per register in all, less than twice the cost of
          one :meth:`transform` at the result, plus one eigendecomposition
          per segment, register, sample and run.  The memory is that of one
          chunk of :meth:`transform` plus two matrices of the features,
          ``n_samples × (N + N(N−1)/2)``.
        * **Memory with** ``target="state"``.  The estimate compares the
          states of two runs, ``n_samples · 4^N`` ``complex128`` entries
          each (16 MiB per sample at :data:`~hqnn_forge.rydberg.MAX_ATOMS`).
          They are compared one chunk at a time, so that ``chunk_size`` keeps
          bounding the working memory: each chunk is evolved at ``n`` and at
          ``2n`` steps, its largest ``D`` kept and its states dropped, which
          holds the states of two runs of one chunk.  When ``X`` spans more
          than one chunk, the coarser run of every chunk is therefore
          computed again at each doubling: ``3 · (result − n₀) / 2^p_k``
          steps on segment ``k`` per register in all instead of
          ``(2 · result − n₀) / 2^p_k``: the same at one doubling, up to 1.5
          times the cost at many.  When it
          fits in one chunk (the default chunk
          holds ``2^20`` entries: 4096 samples at 4 atoms, 1 at 10) the finer
          run is kept for the next doubling and nothing is computed twice.
          Either way one ``eigvalsh`` per sample and comparison of two runs
          is added, and the result is the same up to rounding.

        Examples
        --------
        >>> import math
        >>> import torch
        >>> from hqnn_forge.rydberg import (
        ...     DEFAULT_C6, AtomRegister, GlobalDrivePulseEncoding, RydbergFeatureMap,
        ... )
        >>> omega = 4 * math.pi
        >>> probe = RydbergFeatureMap(
        ...     AtomRegister.chain(2, AtomRegister.blockade_radius(DEFAULT_C6, omega)),
        ...     GlobalDrivePulseEncoding(
        ...         2, omega=omega, levels=None, t_ramp=0.0503, n_ramp_segments=4
        ...     ),
        ...     c6=DEFAULT_C6,
        ...     gamma=omega,
        ...     n_steps=1,
        ...     position_jitter=0.2,
        ...     jitter_samples=4,
        ...     jitter_seed=0,
        ... )
        >>> X = torch.tensor([[-1.0, 2.0], [0.5, 0.5], [3.0, -2.0]])
        >>> n = probe.step_count(X, tol=1e-6)
        >>> n  # n₀ = 2^4 · 2 = 32 from the two edge segments next to the plateau (it needs 19)
        256
        >>> feature_map = RydbergFeatureMap(**{**probe.get_config(), "n_steps": n})
        >>> feature_map.get_config()["n_steps"] == n
        True
        >>> feature_map.segment_steps  # edges of 0.0503/4 µs, T/τ = 19.9: p = 4
        (16, 16, 16, 16, 256, 16, 16, 16, 16)

        For :meth:`states`, the same map needs one doubling more here:

        >>> probe.step_count(X, tol=1e-6, target="state")
        512
        """
        tol = _tolerance(tol)
        target = _target(target)
        delta = self._encoding.detunings(X)
        size = self._chunk_size(chunk_size)
        n_samples = delta.shape[0]
        if n_samples == 0:
            raise ValueError(
                "X must hold at least one sample: the count is fixed by all inputs at once; "
                "got an empty batch."
            )
        if self._gamma == 0:  # every segment is exact without steps: any count, so the smallest
            return 1
        n_atoms = self._register.n_atoms
        realisations = self._realisations()
        # Every segment the map evolves: the pieces and tails of every readout time.
        reads = self._schedule()
        segments = [segment for read in reads for part in read for segment in part]
        halvings = [_halvings(tau, self._encoding.t) for _, tau in segments]
        spreads: dict[float, float] = {}  # W of each Ω, which alone sets the Hamiltonian
        # n₀: the smallest multiple of 2^P at which every segment k, which takes
        # n / 2^p_k steps there, meets its resolution count, from the largest spread W
        # over the registers and samples.
        start = 1
        for (omega, tau), p in zip(segments, halvings, strict=True):
            if omega not in spreads:
                spread = 0.0
                for realisation in realisations:
                    for first in range(0, n_samples, size):
                        hamiltonian = self._hamiltonian(
                            realisation, omega, delta[first : first + size]
                        )
                        spread = max(spread, _spread(_hermitian(hamiltonian)))
                spreads[omega] = spread
            start = max(start, _starting_count(spreads[omega], tau, n_atoms, self._gamma) << p)
        unit = 1 << max(halvings)
        start = -(-start // unit) * unit
        # Counts the estimate cannot back: the chain read last, every time's pieces
        # and the last tail, has the most steps, S(n) = Σ n / 2^p_k, exact on the
        # multiples of 2^P, and every count tried is at least 2n₀, so its rounding is
        # at least ε S(2n₀): the line of step_count and of the layer (#815).  The
        # doubling checks every later count against the same line (#818).
        last = tuple(segment for piece, _ in reads for segment in piece) + reads[-1][1]

        def solver_steps(n_steps: int) -> int:
            return sum(_segment_steps(last, self._encoding.t, n_steps))

        # Where the messages count S: a run takes more steps in all (the tails of
        # earlier readout times, one chain per register), none more in one chain.
        chain = " on the chain read last"
        steps = solver_steps(2 * start)
        rounding = _ROUNDING_PER_STEP * steps
        if rounding > tol:
            # The shortest segment of positive length has p = P (_halvings falls as τ
            # grows, and is 0 at τ = 0).  One exists: with none, n₀ = 1 and S(2) is
            # twice the chain's segments, above tol/ε >= 4.5e6 only for millions.
            omega, tau = min((s for s in segments if s[1] > 0), key=lambda s: s[1])
            p = _halvings(tau, self._encoding.t)
            first = solver_steps(start)
            # The line the durations alone draw, at the smallest start they allow,
            # 2^P: #808's refusal, with #808's advice wherever it is crossed.
            floor_steps = solver_steps(2 * unit)
            floor = _ROUNDING_PER_STEP * floor_steps
            remedy = (
                "Lengthen that segment (t_ramp, n_ramp_segments, or readout times further "
                "apart) or raise tol"
            )
            if floor <= tol:  # so n₀ > 2^P (at n₀ = 2^P the two lines are one)
                remedy = (
                    f"Its durations alone are not past the line: at 2^{p + 1} = {2 * unit}, "
                    f"the smallest count they allow, the chain takes {floor_steps} solver "
                    f"steps, a rounding of {floor:.3g}.  n₀ is above 2^{p} because a "
                    "segment's resolution count ceil(2τ_k (W_k + Nγ/2)) times 2^p_k is.  "
                    "Raise tol"
                )
            elif start > unit:
                remedy = (
                    f"Its durations alone are past the line as well: at 2^{p + 1} = "
                    f"{2 * unit}, the smallest count they allow, the chain takes "
                    f"{floor_steps} solver steps, a rounding of {floor:.3g}.  {remedy}"
                )
            raise RuntimeError(
                f"no count step_count can try for this map is backed at tol={tol:g}: its "
                f"shortest segment, {tau!r} µs at Ω = {omega!r} rad/µs, has p = {p} "
                f"(2^p τ <= T = {self._encoding.t!r} µs), so every count tried is a multiple "
                f"of 2^{p}: the start is n₀ = {start}, whose run takes {first} solver steps "
                f"on the chain read last.  Every count it can return is at least "
                f"2n₀ = {2 * start}, which takes {steps} solver steps there, and their "
                "rounding, about one machine epsilon (2^-52) per step, is "
                f"{rounding:.3g}, above tol; the two-run estimate does not see it.  {remedy}; "
                "transform at the map's own n_steps is not affected."
            )

        if target == "state":
            # ρ̄ of `states`, one chunk at a time (Notes, *Memory*)
            chunks = [slice(first, first + size) for first in range(0, n_samples, size)]
            return _chunked_doubling_count(
                start,
                lambda chunk, n_steps: self._evolve_with(delta[chunk], n_steps),
                chunks,
                tol,
                solver_steps=solver_steps,
                chain=chain,
            )

        def features(n_steps: int) -> torch.Tensor:
            # ⟨n_i⟩ and ⟨n_i n_j⟩ of the states the map reads at every readout time,
            # whatever `correlations`
            width = len(self._times()) * (n_atoms + n_atoms * (n_atoms - 1) // 2)
            out = torch.empty(n_samples, width, dtype=torch.float64, device=delta.device)
            for first in range(0, n_samples, size):
                rho = self._evolve_with(delta[first : first + size], n_steps)
                out[first : first + size] = readout(rho.flatten(0, 1), pairs=True).reshape(
                    rho.shape[0], -1
                )
            return out

        return _doubling_count(start, features, tol, solver_steps=solver_steps, chain=chain)

    def get_config(self) -> dict[str, Any]:
        """
        Every setting of the map, as a fresh JSON-serialisable dict.

        The keys are the constructor's arguments, so
        ``type(m)(**m.get_config())`` builds a map with the same features,
        also after a round trip through JSON:

        ``register``
            The positions in µm, a list of ``[x, y]`` per atom.
        ``encoding``
            ``PulseEncoding.get_config()``: ``n_features``, Ω (``omega``),
            ``T`` (``t``) and the bound ``delta_max``, in rad/µs and µs; or
            ``GlobalDrivePulseEncoding.get_config()``, which adds ``levels``,
            ``t_ramp`` and ``n_ramp_segments`` and has ``delta_local`` in
            place of ``delta_max``.
        ``c6``, ``gamma``, ``n_steps``, ``interactions``, ``correlations``
            As passed; ``n_steps`` is the solver's step count, ``None`` if
            none was given (``gamma = 0``).  With the encoding it fixes the
            count of every segment of the drive, :attr:`segment_steps`.
        ``readout_error``
            ``[p01, p10]`` as a list of two floats, or ``None``.
        ``position_jitter``, ``jitter_samples``, ``jitter_seed``
            ``σ`` in µm, ``K`` and the seed, or ``0.0``, ``None`` and
            ``None`` without jitter (``K`` is ``None`` also with
            ``rabi_spread`` or ``detuning_spread`` alone).  The seed fixes
            every draw, so the rebuilt map draws the same registers, offsets
            and patterns.
        ``detuning_jitter``, ``rabi_spread``
            ``σ_Δ`` in rad/µs and ``s``, **only when above 0**: without them
            the keys are left out, so the config of a map without them is the
            one from before #889, and so are the cache keys of
            ``examples/benchmark_rydberg_features.py``.  The constructor's
            defaults, ``0.0``, rebuild it.
        ``global_rabi_jitter``, ``global_detuning_jitter``
            ``s_g`` and ``σ_c`` in rad/µs, **only when above 0**, for the
            same reason: the config of a map without them is the one from
            before #896.
        ``detuning_spread``
            ``σ_s`` in rad/µs, **only when above 0**: the config of a map
            without it is the one from before #897.
        ``global_detuning_offset``
            ``δ`` in rad/µs, **only when not 0** (of either sign): the config
            of a map without it is the one from before #906.
        ``readout_times``
            The times in µs as a list, **only when given**: without them the
            key is left out, so the config of a map without readout times is
            the one from before they existed, and so is everything built from
            it (the cache keys and shot streams of
            ``examples/benchmark_rydberg_features.py``).  The constructor's
            default, ``None``, rebuilds it.

        The number of shots and the chunk size are arguments of
        :meth:`transform`, not settings of the map, and are not recorded.
        """
        config: dict[str, Any] = {
            "register": self._register.positions.tolist(),
            "encoding": self._encoding.get_config(),
            "c6": self._c6,
            "gamma": self._gamma,
            "n_steps": self._n_steps,
            "interactions": self._interactions,
            "correlations": self._correlations,
            "readout_error": None if self._readout_error is None else list(self._readout_error),
            "position_jitter": self._position_jitter,
            "jitter_samples": self._jitter_samples,
            "jitter_seed": self._jitter_seed,
        }
        if self._readout_times is not None:
            config["readout_times"] = list(self._readout_times)
        if self._detuning_jitter > 0:
            config["detuning_jitter"] = self._detuning_jitter
        if self._rabi_spread > 0:
            config["rabi_spread"] = self._rabi_spread
        if self._global_rabi_jitter > 0:
            config["global_rabi_jitter"] = self._global_rabi_jitter
        if self._global_detuning_jitter > 0:
            config["global_detuning_jitter"] = self._global_detuning_jitter
        if self._detuning_spread > 0:
            config["detuning_spread"] = self._detuning_spread
        if self._global_detuning_offset != 0:
            config["global_detuning_offset"] = self._global_detuning_offset
        return config

    def __repr__(self) -> str:
        return (
            f"RydbergFeatureMap(n_atoms={self._register.n_atoms}, encoding={self._encoding!r}, "
            f"c6={self._c6!r}, gamma={self._gamma!r}, n_steps={self._n_steps!r}, "
            f"interactions={self._interactions}, correlations={self._correlations}, "
            f"readout_error={self._readout_error!r}, "
            f"position_jitter={self._position_jitter!r}, jitter_samples={self._jitter_samples!r}, "
            f"jitter_seed={self._jitter_seed!r}, detuning_jitter={self._detuning_jitter!r}, "
            f"rabi_spread={self._rabi_spread!r}, "
            f"global_rabi_jitter={self._global_rabi_jitter!r}, "
            f"global_detuning_jitter={self._global_detuning_jitter!r}, "
            f"detuning_spread={self._detuning_spread!r}, "
            f"global_detuning_offset={self._global_detuning_offset!r}, "
            f"readout_times={self._readout_times!r})"
        )
