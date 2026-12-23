# The Rydberg feature model

This page specifies a small simulated array of neutral atoms whose excitation probabilities
serve as precomputed features for a classical head. It fixes every convention before any code:
units, Hamiltonian, geometry, encoding, pulse, readout and noise. The register and Hamiltonian
(#496), the solver (#497) and the feature map (#499) implement exactly what is written here,
and each convention comes with a closed-form limit that their tests check (see
[Closed-form limits](#closed-form-limits)).

The defaults are chosen so that the interaction strength and the dephasing rate are the only
swept quantities, and so that the model without interactions stays a closed-form reference:

| | Default | Section |
|---|---|---|
| Atoms | `N = d`, one per input, `4 ≤ N ≤ 6` by default, open chain at spacing `a` | Geometry |
| Interaction | `C6 / r⁶` between every pair (full tail), `C6 = 2π × 862 690 MHz µm⁶` | Hamiltonian |
| Encoding | `Δ_i = Δ_max · σ(x_i)`, one-signed, `Δ_max = √3 Ω` | Encoding |
| Pulse | constant, `ΩT = π`, global Ω | Pulse |
| Readout | exact `⟨n_i⟩`, optionally `⟨n_i n_j⟩`, a stated number of shots and a detection error, at the end of the pulse or at several times | Readout |
| Noise | Markovian dephasing, `L_i = √γ n_i`, no decay; optionally shot-to-shot detuning offsets, a static spread of Ω, shot-to-shot fluctuations of the global Ω and Δ, a static spread of Δ, and a fixed offset of the global Δ | Noise, Detuning offsets and Rabi-frequency spread, Global shot-to-shot fluctuations, Detuning spread |
| Swept | `V/Ω` through the spacing, and `γ/Ω` | Geometry, Noise |

Everything here is a simulation of an idealised model. Which assumptions a current device
supports is listed under [Hardware realism](#hardware-realism). How the map relates to quantum
reservoir learning on such a device (Kornjača, Hu et al. 2024) is under
[Quantum reservoir learning](#quantum-reservoir-learning).

## Units

- **ħ = 1**, so energies are angular frequencies. **Angular frequencies are in rad/µs, lengths
  in µm, times in µs.** A frequency of `f` MHz is `2π f` rad/µs; `C6` is in rad/µs · µm⁶.
- **Results are reported in dimensionless groups:** the pulse area `ΩT`, the detuning `Δ/Ω`,
  the interaction `V/Ω` with `V` the nearest-neighbour interaction, and the dephasing rate
  `γ/Ω`.
- **Ω only sets the scale.** Dividing the master equation below by Ω and measuring time as
  `Ωt` leaves `Δ_i/Ω`, `V_ij/Ω`, `γ/Ω` and `ΩT` as its only parameters, so the features depend
  on nothing else. The same features result at any Ω when the spacing is rescaled to keep `V/Ω`.
  A value of Ω is needed only to convert to µm and µs: the **reference value is
  `Ω = 4π rad/µs` (2π × 2 MHz)**, the Rabi frequency of Bernien et al. (2017) and inside the
  range of the device compared against below.

## Hamiltonian

Each atom is a two-level system of its ground state `|g⟩ = |0⟩` and one Rydberg state
`|r⟩ = |1⟩`. In the frame rotating at the laser frequency, with the rotating-wave
approximation:

```text
H = Ω/2 · Σ_i X_i  −  Σ_i Δ_i n_i  +  Σ_{i<j} V_ij n_i n_j

n_i = |r⟩⟨r|_i = (1 − Z_i)/2        V_ij = C6 / |r_i − r_j|⁶
```

For one atom, in the basis `(|g⟩, |r⟩)`, this is the matrix `[[0, Ω/2], [Ω/2, −Δ]]`. The
evolution starts with every atom in `|g⟩`.

- **Ω is the Rabi frequency, not half of it.** The coefficient of `X` is `Ω/2`, so a resonant
  atom has `⟨n⟩(t) = sin²(Ωt/2)`: the population oscillates at angular frequency Ω, and
  `ΩT = π` is a π pulse. Off resonance, with `Ω_eff = √(Ω² + Δ²)`,

    ```text
    ⟨n⟩(t) = Ω²/Ω_eff² · sin²(Ω_eff t / 2)
    ```

    With the other common convention, `H = Ω X`, the same pulse would be a 2π pulse.

- **Δ is the laser frequency minus the atomic transition frequency.** In the laboratory frame
  the atom has energy `ω₀ n`; rotating at the laser frequency `ω_L` subtracts `ω_L n`, which
  leaves `−(ω_L − ω₀) n = −Δ n`. A positive Δ therefore lowers the energy of `|r⟩`. The
  interaction enters with the opposite sign: an atom whose neighbours are excited sees the
  effective detuning `Δ_i − Σ_j V_ij n_j`, and the doubly excited state of two atoms has the
  diagonal entry `−Δ_0 − Δ_1 + V_01`.
- **Basis ordering.** Atom `i` (counted from 0) is tensor factor `i` from the left and PennyLane
  wire `i`. The basis state `|b_0 b_1 … b_{N−1}⟩`, with `b_i = 1` for `|r⟩`, has the index
  `Σ_i b_i 2^(N−1−i)`: atom 0 is the most significant bit. For two atoms the order is
  `|gg⟩, |gr⟩, |rg⟩, |rr⟩`, and `n_0 = diag(0, 0, 1, 1)`. This is the matrix
  `qml.matrix(op, wire_order=range(N))` returns.
- **C6.** The default is `C6 = 2π × 862 690 MHz µm⁶ = 5 420 441 rad/µs · µm⁶`, positive
  (repulsive), for two ⁸⁷Rb atoms in `70S₁/₂`. Up to PennyLane 0.45 it is the default of
  `qml.pulse.rydberg_interaction`, so a cross-check against those versions needs no
  coefficient passed; PennyLane 0.46 removes `qml.pulse`. The Aquila device description
  (Wurtz et al. 2023) states 5 420 503 for the same state, 1.1 × 10⁻⁵ larger, which changes
  no number on this page. As an independent check, Bernien et al. (2017) measured
  `V = 2π × 24.4 MHz` between `70S` atoms about 5.7 µm apart; the default gives
  `2π × 24.1 MHz` at 5.74 µm. The interaction is taken as isotropic.
- **The same model in other software.** With a drive phase φ the first term reads
  `Ω/2 · Σ_i (cos φ X_i − sin φ Y_i) = Ω/2 · Σ_i (e^{iφ} |g⟩⟨r|_i + h.c.)`, the form of the
  trainable analog layer (#420), of `qml.pulse.rydberg_drive` (PennyLane up to 0.45) and of
  Wurtz et al. (2023). This page fixes `φ = 0` and constant Ω and Δ, the special case of one
  pulse segment; nothing here conflicts with a time-dependent `Ω(t)`, `Δ_i(t)`, `φ(t)`.
  PennyLane takes its amplitudes in MHz and multiplies by 2π internally; with that conversion
  its matrix equals this one.

**What the two-level model leaves out:**

- **Intermediate-state scattering.** The transition is driven with two photons through
  `6P₃/₂`. In Bernien et al. (2017), scattering from that state occurs on a timescale of 40 µs
  and gives, together with the Rydberg lifetime, an effective lifetime of 50 µs.
- **Other Rydberg levels.** One interaction channel `C6/r⁶` stands for the full pair-state
  structure. It is a long-distance form; this page does not use it below 4 µm.
- **Atomic motion.** Atoms at 12 µK have random Doppler shifts of about 2π × 50 kHz (Bernien
  et al. 2017), and their positions vary from shot to shot (0.2 µm in Wurtz et al. 2023), which
  changes `V_ij`. See [Noise](#noise) for why the Doppler shift is not the dephasing modelled
  here. The position spread is left out by default and is an option of the geometry (see
  [Geometry](#geometry)); the Doppler shift is left out by default and is an option too (see
  [Detuning offsets and Rabi-frequency spread](#detuning-offsets-and-rabi-frequency-spread)).
- **Laser noise.** The laser's phase and amplitude noise moves the global Ω and Δ (Wurtz et
  al. 2023, §1.4). Its shot-to-shot part is left out by default and is an option (see
  [Global shot-to-shot fluctuations](#global-shot-to-shot-fluctuations)); noise within a shot
  is left out.
- **Decay of the Rydberg state, preparation errors, pulse ramps** and inhomogeneity of Ω and
  Δ across the array. Detection errors are left out by default and are an option of the
  readout (see [Readout](#readout)); pulse ramps are left out by default and are an option
  of the pulse (see [Pulse](#pulse)); the inhomogeneity of Ω is left out by default and is the
  option `rabi_spread` (see
  [Detuning offsets and Rabi-frequency spread](#detuning-offsets-and-rabi-frequency-spread));
  the inhomogeneity of Δ is left out by default and is the option `detuning_spread` (see
  [Detuning spread](#detuning-spread)).

## Geometry

**The default shape: an open chain.** `N` atoms on a line at spacing `a`, atom `i` at
`r_i = (i · a, 0)`, in the order of the inputs: input `x_i` goes to atom `i`, so neighbouring
inputs sit on neighbouring atoms. `N` equals the input dimension `d`. The default sizes are
`4 ≤ N ≤ 6`; nothing on this page depends on that range. Every formula holds for any `N ≥ 1`,
and the [closed-form limits](#closed-form-limits) use one to three atoms, so an implementation
limits `N` only from above.

**Two more shapes** (#733), for asking whether what the chain shows is a property of the
chain: on a chain each atom has at most two neighbours, and the next pair is already `1/64`
as strong. In all three, input `x_i` goes to atom `i` in the order of the register's
constructor, every nearest-neighbour pair is exactly `a` apart and no pair is closer, so
**`V = C6/a⁶` is the nearest-neighbour interaction in every shape** and `V/Ω` and the spacing
below mean the same in each. What changes is the number of neighbours, which inputs they
hold, and the distance to the next-nearest pair:

| Shape | Atom `i` at | Neighbours of input `i` | Per atom | Next-nearest |
|---|---|---|---|---|
| chain (`AtomRegister.chain`) | `(i · a, 0)` | `i ± 1` | 1–2 | `2a`, `V/64` |
| ring (`AtomRegister.ring`) | corner `i` of a regular `N`-gon of side `a`, counterclockwise | `i ± 1` mod `N` | 2 | `2a cos(π/N)`, `V/(2 cos(π/N))⁶` |
| grid (`AtomRegister.grid`) | `(c · a, r · a)` for `i = r · cols + c`, row-major | `i ± 1` in a row, `i ± cols` | 2–4 | `√2 a`, `V/8` |

- **Ring.** Atoms `k` steps apart are the chord `a · sin(πk/N) / sin(π/N)` apart, so the
  next-nearest pair (`k = 2`) is `2a cos(π/N)` apart: `√2 a` and `V/8` for `N = 4`, `√3 a` and
  `V/27` for `N = 6`. Inputs `0` and `N − 1` are neighbours. A ring needs `N ≥ 3`; one of two
  atoms is a chain.
- **Grid.** `rows × cols` with `rows · cols = N`; at least two of each, since one row is a
  chain. The inputs `cols − 1` and `cols` that end one row and start the next are not
  neighbours but `√(1 + (cols − 1)²) · a` apart. The benchmark's default shape is the most
  nearly square one with `rows ≤ cols`: `2 × 2` for four atoms, `2 × 3` for six.
- **Four atoms.** The ring and the `2 × 2` grid are the same square; they differ in which
  inputs are neighbours: `(0,1), (1,2), (2,3), (3,0)` on the ring, `(0,1), (2,3), (0,2), (1,3)`
  on the grid.
- **Next-nearest couplings** at the swept `V/Ω`, as `V_ij/Ω` of the next-nearest pair (four
  and six atoms on the ring):

    | `V/Ω` | 0.1 | 0.3 | 1 | 3 | 10 | 30 | 100 |
    |---|---|---|---|---|---|---|---|
    | chain, `2a` | 0.0016 | 0.0047 | 0.016 | 0.047 | 0.16 | 0.47 | 1.6 |
    | ring of 6, `√3 a` | 0.0037 | 0.011 | 0.037 | 0.11 | 0.37 | 1.1 | 3.7 |
    | ring of 4 and grid, `√2 a` | 0.0125 | 0.0375 | 0.125 | 0.375 | 1.25 | 3.75 | 12.5 |

    The next-nearest pairs enter the blockade (`V_ij > Ω`) from `V/Ω > 8` on a grid or a
    ring of four, `27` on a ring of six, and `64` on the chain.

- **The full `1/r⁶` tail is kept.** On the chain `V_ij = V / |i − j|⁶` with `V = C6/a⁶` the
  nearest-neighbour interaction: next-nearest neighbours interact with `V/64`, the next with
  `V/729`; on the other shapes `V_ij = V · (a/|r_i − r_j|)⁶` for every pair alike. At this size
  the tail costs nothing, and truncating to nearest neighbours would be one more approximation
  to justify.
- **Blockade radius.** `R_b = (C6/Ω)^(1/6)` is the distance at which two atoms interact with
  `V_ij = Ω`, so `V/Ω = (R_b/a)⁶` and `a = R_b · (V/Ω)^(−1/6)`. At the reference Ω,
  `R_b = 8.69 µm`. A unit-disk graph at radius `R_b` (`AtomRegister.interaction_graph`, the
  graph of the gate-based `hqnn_forge.circuits.neutral_atom_layer`) connects the pairs with
  `V_ij > Ω`. A pair at exactly `R_b` has `V_ij = Ω` and lies on the boundary of that graph,
  as the nearest neighbours do in the `V/Ω = 1` column below; the graph leaves it out
  (strict `|r_i − r_j| < R_b`), and this model does not depend on it. The encoders'
  `entangler="rydberg"` uses this `R_b` and a chain at `a = 6 µm` by default, where only
  nearest neighbours are inside the radius (`V/Ω = 9.25`, next-nearest `0.14`); their
  `atom_register`, `blockade_radius` and `ccz` arguments take another register.
- **The regime is not fixed: `V/Ω` is swept through the spacing**, from weakly interacting
  through `V ≈ Ω` into the blockade. At the reference Ω:

    | `V/Ω` | 0.1 | 0.3 | 1 | 3 | 10 | 30 | 100 |
    |---|---|---|---|---|---|---|---|
    | `a` in µm | 12.76 | 10.62 | 8.69 | 7.24 | 5.92 | 4.93 | 4.03 |

- **The non-interacting control is `V_ij = 0` exactly**, the Hamiltonian without its third
  term, not a large spacing. Everything else stays the same.
- **Positions are exact by default.** As an option, `position_jitter=σ` (in µm) with
  `jitter_samples=K` and `jitter_seed` displaces each Cartesian coordinate (`x` and `y`; the
  register is planar) of each atom by an independent `N(0, σ²)`, in `K` realisations of the
  register. Realisation `k` has its own `V_ij^(k)`, and `ρ_k(T)` evolves under it; the
  features are read from the mixture `ρ̄ = (1/K) Σ_k ρ_k(T)`. Since the readout is linear in
  the diagonal of ρ, the exact features are the mean of the `K` per-realisation features, and
  shots are drawn from the diagonal of `ρ̄` (a realisation taken uniformly, then a bitstring).
  A detection error acts after the mixture. To first order in `σ/a` a nearest-neighbour
  coupling spreads by `6 √2 σ V / a`. The `K` displacements are drawn once, when the map is
  built, from `jitter_seed`, and shared by every input sample, so the map stays a
  deterministic function of its input and settings (the seed is therefore required with
  `σ > 0`, as `K` is, and has no unseeded default): `ρ̄` is a Monte Carlo estimate of the
  average over positions with `K` common draws, not fresh positions per sample. Without
  interactions the positions enter nothing, and the features equal those without jitter
  exactly. Derived in `hqnn_forge.rydberg.feature_map`; see
  [Hardware realism](#hardware-realism) for the device's `σ`.

## Encoding

**One input per atom, in a one-signed local detuning:**

```text
Δ_i(x_i) = Δ_max · σ(x_i)        σ(x) = 1 / (1 + e^(−x))        Δ_max = √3 Ω
```

- **Data and controls.** The detunings `Δ_i` carry the data and nothing else does. Ω, `T`, the
  positions and `C6` are fixed controls, the same for every sample.
- **Bounds.** `Δ_i` lies in the open interval `(0, Δ_max)` for every finite input. The bound is
  enforced by the logistic function, not by clipping: clipping would map every input beyond
  the range to the same detuning. A non-finite input is an error, not a value to squash.
  This holds in exact arithmetic. In double precision `σ(x)` rounds to 1 for `x ≳ 37` and
  underflows to 0 for `x` below about −700, so such inputs land on a bound and are no longer
  told apart. In floating point the interval is therefore closed, and the strict monotonicity
  stated in the next section holds for inputs short of those values.
- **Why the logistic function.** Any strictly increasing map onto `(0, Δ_max)` keeps the
  properties below; the logistic function is fixed here because it uses the range for both
  input scales the library produces. Standardised inputs within ±2 cover 12 % to 88 % of the
  range, and `PCANormalizer` outputs in (−π, π) cover 4 % to 96 %. No scale parameter is added:
  scaling the inputs is preprocessing.
- **Why local detuning.** It keeps the control informative: without interactions each feature
  is the single-atom formula of that atom's own input (next section), and no other input
  enters it.
- **Why one-signed.** Without interactions the excitation probability depends on Δ only
  through Δ² (the formula above contains Δ only in `Ω_eff`). A symmetric range would discard
  the sign of the input in the control. Interactions shift the effective detuning by
  `−Σ_j V_ij n_j` and would recover the sign, which would credit them with information the
  encoding itself threw away.
- **A device-compatible variant** (`GlobalDrivePulseEncoding`). The encoding above already
  has the form `Δ_i = Δ_local · h_i` with `h_i = σ(x_i)` and no global detuning, the form of
  a local detuning pattern scaled by one waveform (see [Hardware realism](#hardware-realism)).
  The variant gives the pattern a finite resolution of `L` levels,

    ```text
    h_i = round(σ(x_i) · (L − 1)) / (L − 1)        Δ_i = Δ_local · h_i
    ```

    or `h_i = σ(x_i)` without levels. Input `x_i` lands in level `m`, `h_i = m/(L − 1)`,
    between the boundaries `x_m = ln((2m − 1)/(2L − 2m − 1))` and `x_(m+1)`, `m = 1, …, L − 1`
    (level 0 below `x_1`, level `L − 1` above `x_(L−1)`). Inputs in the same level give the
    same detunings and therefore the same features, so the control is no longer injective,
    only monotone. `Δ_local` defaults to `√3 Ω` as `Δ_max` does.

## Pulse

**Constant Ω and `Δ_i` for a time `T`, with `ΩT = π`.** Without interactions and noise, feature
`i` is then, with `s_i = Ω_eff,i / Ω = √(1 + (Δ_i/Ω)²)`,

```text
⟨n_i⟩ = f(s_i),        f(s) = sin²(π s / 2) / s²,        s_i ∈ (1, 2)
```

- **`f` falls strictly from 1 at `Δ = 0` to 0 at `Δ_max`.** Its derivative is
  `sin(πs/2) · [π s cos(πs/2) − 2 sin(πs/2)] / s³`; on `1 < s < 2` the sine is positive and the
  cosine negative, so it is negative. The control therefore loses no information about its
  input: the composition with σ is strictly decreasing in `x_i`, from 1 as `x_i → −∞` to 0 as
  `x_i → +∞`, and 0.437 at `x_i = 0`.
- **Why `Δ_max = √3 Ω`.** It is the detuning with `s = 2`, the first zero of `f`. Beyond it `f`
  rises again (to 0.116 at `Δ = 2.68 Ω`), and two inputs would give the same feature.
- **Why `ΩT = π`.** It is the shortest pulse with full contrast: the feature reaches 1 at
  `Δ = 0`.
- **The ends are flat.** `f ≈ 1 − (Δ/Ω)²` near `Δ = 0` and
  `f ≈ (3π²/64) · (√3 − Δ/Ω)²` near `Δ_max`: injective, but with vanishing slope at both ends.
- **A ramped drive** (`GlobalDrivePulseEncoding`, `t_ramp > 0`). On a device Ω changes at a
  bounded rate (see [Hardware realism](#hardware-realism)), so the variant replaces the square
  pulse by a trapezoid: Ω rises linearly over `t_ramp`, stays at Ω, and falls linearly over
  `t_ramp`, for a total duration `T + t_ramp`. **The pulse area is kept**,
  `∫Ω dt = Ω t_ramp/2 + Ω (T − t_ramp) + Ω t_ramp/2 = ΩT`, so `T = π/Ω` stays a π pulse and
  a resonant atom still ends at `⟨n⟩ = sin²(ΩT/2)`; `0 ≤ t_ramp ≤ T`. The detunings and the
  phase are constant over the whole pulse. Each edge is evolved as `n_ramp_segments`
  constant segments at the value of Ω at their midpoints, which have the exact area of the
  ramp; the error, from the commutator of the Hamiltonians at different times, is of second
  order in `1/n_ramp_segments` and vanishes when they commute (one atom at `Δ = 0`). Off
  resonance the ramp changes the features: they are the device's features, not those of
  `f(s)`. `t_ramp = 0` and no levels give the features of the square pulse bit for bit.
  Derived in `hqnn_forge.rydberg.feature_map`.
- **Shorter programs of the ramped drive.** A feature read at a time `t_k` before the end of
  the drive comes from a program of its own (see [Readout](#readout)). For the trapezoid that
  program **keeps both edges and shortens the plateau**: it rises over `t_ramp`, stays at Ω
  for `t_k − 2 t_ramp` and falls over `t_ramp`, so it lasts `t_k` and has the area
  `Ω (t_k − t_ramp)`; it is the same drive with `T = t_k − t_ramp`. The slope of the edges,
  `Ω / t_ramp`, a quantity the device bounds, stays that of the full pulse, and so do Ω and
  the detunings. The plateau is shorter, though, and a device also bounds the time between two
  points of the drive (0.05 µs on Aquila, see "Constant pulse" under
  [Hardware realism](#hardware-realism)), so a program whose plateau `t_k − 2 t_ramp` lies
  between 0 and that bound breaks a limit its full pulse keeps. The shortest program is the
  two edges without a plateau, `t_k = 2 t_ramp`, the condition `t_ramp ≤ T` for
  `T = t_k − t_ramp`. A resonant atom ends the program of `t_k` at
  `⟨n⟩ = sin²(Ω (t_k − t_ramp)/2)`, where the state of the long pulse at `t_k`, on its
  plateau, has `sin²(Ω (t_k − t_ramp/2)/2)`.
- **Time-dependent schedules beyond the ramp are out of scope.**

## Readout

- **Features are excitation probabilities,** `F_i = ⟨n_i⟩ = Tr[ρ(T) n_i]`, one per atom, in
  the order of the atoms.
- **Pair correlations are optional:** `⟨n_i n_j⟩` for `i < j`, appended in the order
  `(0,1), (0,2), …, (N−2,N−1)`, which gives `N + N(N−1)/2` features.
- **Both come from the diagonal of ρ alone,** as `Σ_b b_i ρ_bb` and `Σ_b b_i b_j ρ_bb` over the
  basis states `b`. This is a measurement of every atom in the `(|g⟩, |r⟩)` basis.
- **Exact expectation values by default.** As an option, the features are estimated from `S`
  bitstrings sampled from the diagonal of ρ, as the mean of `b_i` (and of `b_i b_j`). The
  estimate is unbiased with standard error `√(p(1 − p)/S) ≤ 1/(2√S)` for a feature of value
  `p`. `S` has no default and is stated with every result that uses it, so the effect of
  finite statistics is shown separately from that of the model.
- **No detection error by default.** As an option, `readout_error=(p01, p10)` reads every
  atom through the confusion matrix `[[1 − p01, p01], [p10, 1 − p10]]` (row the atom's
  state `g`, `r`; column the bit read): `p01` = P(read `r` | atom in `|g⟩`), `p10` = P(read
  `g` | atom in `|r⟩`), named and ordered as the `readout_error` of the encoding layers, each
  in `[0, 1]`. Each atom's error is independent of the other atoms and of their states. With
  `c = 1 − p01 − p10` the exact features become
  `⟨n̂_i⟩ = p01 + c ⟨n_i⟩` and `⟨n̂_i n̂_j⟩ = p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩`
  for `i ≠ j`, derived in `hqnn_forge.rydberg.feature_map`. With shots, each bit of each
  shot is flipped with the probability for its value, from the same generator after all of
  the call's bitstrings, so those bitstrings are the ones drawn without the error and the
  estimate is unbiased for the features with the error. Aquila's values are
  `(0.01, 0.08)` (see [Hardware realism](#hardware-realism)).
- **One readout time by default, several as an option.** By default the features are read
  once, at the end of the pulse (`T`, or `T + t_ramp` with ramps). As an option,
  `readout_times = (t_1, …, t_m)`, strictly increasing times in µs from the start of the drive
  with `t_m` at most the end of the pulse, reads at each, and the features are the blocks of
  the single readout side by side, **time-major**: `⟨n_i⟩` (and `⟨n_i n_j⟩`) at `t_1`, then at
  `t_2`, and so on, `m` times as many features. A device measures destructively, so each time
  is **one program of its own**, a drive that lasts `t_k` and is read at its end, with `S`
  shots per time (`S · m` in all) that are independent of the other times'. Under the square
  pulse that program is the pulse of length `t_k`, and since the Hamiltonian is constant its
  final state is the state of the long pulse at `t_k`: one evolution read at several times
  gives the same features. Under ramps it is not; the program of `t_k` keeps both edges and
  shortens the plateau (see [Pulse](#pulse)). The detection error and the position jitter act
  at every time as above, the jitter with the same `K` registers. **No time lies after the end
  of the pulse:** the pulse's `T` sets the longest solver step, `T/n_steps`, and the pulse that
  the device check covers. This limits no feature, since the program of `t_k` does not depend
  on `T`: to read later, the pulse is lengthened to the last time, so five π pulses are
  `T = 5π/Ω` with `readout_times = (π/Ω, …, 5π/Ω)`. The injectivity of `f` ([Pulse](#pulse)) and the
  neglect of decay ([Noise](#noise)) are stated for `ΩT = π`, not for such a pulse. Derived
  in `hqnn_forge.rydberg.feature_map`.

## Noise

**One mechanism: Markovian dephasing during the evolution,** given by a rate γ and the
evolution time `T`. The state follows the Lindblad equation

```text
dρ/dt = −i [H, ρ] + Σ_i ( L_i ρ L_i† − ½ { L_i† L_i , ρ } ),        L_i = √γ n_i
```

with one collapse operator per atom, independent of the others.

- **What γ means.** Between basis states `a` and `b`, `n_i ρ n_i` contributes `a_i b_i ρ_ab`
  and the anticommutator `−½ (a_i + b_i) ρ_ab`, together `−½ (a_i − b_i)² ρ_ab`. Summed over
  the atoms,

    ```text
    (dρ_ab/dt)_dephasing = −(γ/2) · d_H(a, b) · ρ_ab
    ```

    with `d_H` the Hamming distance. **The coherence of a single atom decays at rate `γ/2`**
    (`T₂ = 2/γ` without a drive), and populations are untouched. Over a time τ the dissipator
    alone multiplies ρ elementwise by `exp(−γ τ d_H(a, b) / 2)`, exactly.

- **Other ways to write it.** `√γ n_i` and `√(γ/4) Z_i` give the same equation. A collapse
  operator `√κ Z_i` corresponds to `γ = 4κ`.
- **One atom.** With `p = ρ_rr` and `c = ρ_gr`:

    ```text
    dp/dt = Ω · Im c
    dc/dt = −(γ/2 + iΔ) c − i (Ω/2)(2p − 1)
    ```

    At `Δ = 0` this is a damped oscillator, `q'' + (γ/2) q' + Ω² q = 0` for `q = p − ½`, with
    `q(0) = −½` and `q'(0) = 0`:

    ```text
    γ < 4Ω:   ⟨n⟩(t) = ½ − ½ e^(−γt/4) [ cos λt + γ/(4λ) · sin λt ],     λ = √(Ω² − γ²/16)
    γ = 4Ω:   ⟨n⟩(t) = ½ − ½ e^(−Ωt) (1 + Ωt)
    γ > 4Ω:   ⟨n⟩(t) = ½ − ½ e^(−γt/4) [ cosh κt + γ/(4κ) · sinh κt ],   κ = √(γ²/16 − Ω²)
    ```

    Rabi oscillations decay with the envelope `e^(−γt/4)`, and `γ = 4Ω` is critical damping.
    After the π pulse, `⟨n⟩ ≈ 1 − πγ/(8Ω)` for `γ ≪ Ω`.

- **Why local operators.** The elementwise action above is exact, and without interactions
  both `H` and the dissipator are sums of single-atom terms, so the state stays a product of
  single-atom states. The control stays analytic under noise: each of its features solves the
  two equations above for its own `Δ_i`. Its range shrinks with γ (from 0.72 to 0.21 at
  `γ = Ω`), and it stayed strictly decreasing in `Δ_i` at every rate checked numerically
  (`γ/Ω` from 0.03 to 10); that is an observation, not a proof.
- **Strong dephasing.** Every `L_i` is Hermitian, so the generator is unital and the maximally
  mixed state `1/2^N` is stationary for any `H`. For `Ω > 0` and `γ > 0` it is the only
  stationary state. The Hamiltonian part does not change the purity and the dissipator gives
  `d/dt Tr ρ² = −γ Σ_i ‖[n_i, ρ]‖²` (Hilbert-Schmidt norm), so a stationary state commutes
  with every `n_i`. An operator that commutes with every `n_i` is diagonal, and the dissipator
  vanishes on it, so a stationary one also commutes with `H`; a diagonal operator that
  commutes with `H` is a multiple of the identity, because the drive connects all basis
  states. So `ρ(t) → 1/2^N`, every `⟨n_i⟩ → ½` and every `⟨n_i n_j⟩ → ¼` as `t → ∞`,
  whatever the input and the interaction.

    How fast is set by `g`, the smallest nonzero decay rate of the Liouvillian (minus the
    largest real part among its nonzero eigenvalues): at long times the distance from `1/2^N`
    falls as `e^(−gt)`, times a power of `t` where that eigenvalue is defective (`t e^(−gt)`
    at critical damping, `γ = 4Ω` and `Δ = 0`), so the limit is reached when `gt ≫ 1`.
    `γt ≫ 1` does not ensure that. For one atom at `Δ = 0` the closed form above gives
    `g = γ/4` up to `γ = 4Ω` and `g = γ/4 − κ` above it, exactly. `g` is largest at `γ = 4Ω`,
    where it equals Ω, and falls beyond it, approaching `2Ω²/γ` only for `γ ≫ 4Ω` (the exact
    `γ/4 − κ` is 1.64 times that at `γ = 4.1 Ω`, 1.04 times at `10 Ω`): at `γ = 100 Ω` and
    `Ωt = 10`, `γt = 1000` and `⟨n⟩ = 0.0905`.

    The rest of this item is numerical, from the spectrum and the exponential of the
    Liouvillian of one to four atoms, and is not derived here. Without interactions `g` is the
    smallest of the single-atom values; over `Δ ∈ [0, Δ_max]` and `γ/Ω` from 0.01 to 1000 a
    single-atom `g` was never below 1/3.5 of its `Δ = 0` value (lowest ratio at `γ = 4Ω`,
    `Δ = Δ_max`, where `g = 0.289 Ω`), and a small detuning can raise it. Strong interactions
    lower `g` without bound: for `V ≫ Ω, γ` it is of order `γΩ²/V²` (at `Δ = 0`,
    `0.667 γΩ²/V²` for two atoms and `0.432 γΩ²/V²` for three, within 2.5 % for `V/Ω ≥ 10`
    and `γ/Ω` from 0.1 to 3), so two atoms at `γ = Ω` and `Ωt = 40` still have
    `⟨n_i⟩ = 0.372` at `V/Ω = 10` and 0.334 at 100. A point that does reach the limit:
    `γ = 4Ω`, `Ωt = 100`, `V/Ω` of 0 or 1 puts every element of ρ within `10⁻¹²` of `1/2^N`
    for one to four atoms, at every set of detunings in `[0, Δ_max]` that was sampled.

Two idealisations are part of this choice:

- **Doppler noise is a different model and is left out of γ.** An atom's velocity is constant
  over one pulse, so its Doppler shift is a detuning offset that is fixed within a shot and
  random between shots. Its effect is an average of unitary evolutions over that offset, not a
  Lindblad term. It is left out by default and is the option `detuning_jitter` (see
  [Detuning offsets and Rabi-frequency spread](#detuning-offsets-and-rabi-frequency-spread)).
- **Decay of the Rydberg state is neglected, which requires `T ≪ τ_r`.** For `70S` of ⁸⁷Rb,
  `τ_r ≈ 150 µs` at 300 K including blackbody radiation (Bernien et al. 2017, from Beterov et
  al. 2009). At the reference Ω, `T = π/Ω = 0.25 µs`, so `T/τ_r = 1.7 × 10⁻³`: an excited atom
  decays during the pulse with a probability below 0.2 %. `T ≤ τ_r/100` holds for
  `Ω ≥ 2.1 rad/µs`.

## Detuning offsets and Rabi-frequency spread

Two device effects that are not dephasing, each an option of the feature map and off by
default (#889). Derived in `hqnn_forge.rydberg.feature_map` (*Shot-to-shot detuning and the
Rabi-frequency spread*).

- **Detuning offsets, random from shot to shot.** `detuning_jitter=σ_Δ` (rad/µs) gives atom `i`
  in realisation `k` the detuning

    ```text
    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki,        w_ki ~ N(0, 1), independent over atoms and realisations
    ```

    `Δ_i(x_i)` is the encoding's (`Δ_max σ(x_i)`, or `Δ_local · h_i` for the global drive), the
    offset is constant over the whole drive, and it enters `H` as Δ does, `−Δ_i^(k) n_i`. This
    is the Doppler shift of [Noise](#noise): an atom's velocity is fixed within a shot and
    random between shots, about 2π × 50 kHz ≈ 0.31 rad/µs at 12 µK (Bernien et al. 2017,
    Supplementary §2.2). Aquila's datasheet gives an RMS shot-to-shot variance in the detuning
    of 0.18 rad/µs, from laser noise and from each atom's Doppler shift (Wurtz et al. 2023,
    §1.4–1.5), without saying how much of it is common to all atoms; the model draws each
    atom's offset on its own. A shot keeps its offsets, so its state is `ρ_k(T)` and the map
    reads the mixture `ρ̄ = (1/K) Σ_k ρ_k(T)`, as for the positions (see
    [Geometry](#geometry)). It is not a Lindblad term: for a free atom the average of
    `e^(−iσ_Δ W t)` over a standard normal `W` is `e^(−σ_Δ² t²/2)`, a Gaussian decay of the
    coherence, where dephasing gives `e^(−γt/2)`. For one atom without dephasing the feature is
    `(1/K) Σ_k Ω²/Ω_eff,k² · sin²(Ω_eff,k T/2)` with `Ω_eff,k = √(Ω² + (Δ + σ_Δ w_k)²)`, a Monte
    Carlo estimate of the Gaussian average with standard error `sd/√K`.
- **A static spread of the Rabi frequency over the array.** `rabi_spread=s` drives atom `i` at

    ```text
    Ω_i(t) = Ω(t) (1 + s u_i),        u_i ~ N(0, 1), drawn once
    ```

    so the beam profile scales the whole drive and atom `i` has the pulse area
    `ΩT (1 + s u_i)`. **The pattern is static**, the same in every shot, and is not averaged:
    Wurtz et al. (2023, §1.4) attribute the spread across the array to "imperfect holography of
    the Rydberg lasers", and their datasheet (§1.5) lists it, `⟨δΩ²⟩^(1/2)/⟨Ω⟩ = 0.02`, the "RMS
    relative Rabi frequency inhomogeneity over the user region", apart from the "RMS relative
    shot-to-shot variance in the Rabi frequency", 0.008. Bernien et al. (2017, Fig. S2b) fit one
    Rabi frequency per atom, "homogeneous to within < 3%", and describe the shot-to-shot
    fluctuation as one of "the global Rabi frequency". The global shot-to-shot fluctuation is
    not modelled. One map is therefore one device, and another seed is another device; the
    `u_i` are independent per atom because the sources give an RMS and no correlation length.
    A draw with `1 + s u_i ≤ 0` is refused.
- **One set of realisations.** Positions, offsets and the pattern come from one generator
  seeded with `jitter_seed`, in the order: the pattern `u` (`N` values), the pattern of
  [Detuning spread](#detuning-spread) (`N` values), the displacements (`K × N × 2`), the
  offsets (`K × N`), then the two draws of
  [Global shot-to-shot fluctuations](#global-shot-to-shot-fluctuations) (`K` each), each only
  when its option is on (`u` also when the detuning spread is); a later averaged option
  appends its draw after these, a later static one after the two patterns. Realisation `k`
  pairs displacement `k` with offset `k`, so `K` realisations cost `K` evolutions, not `K²`.
  `jitter_samples` (`K`) is required with `position_jitter`, `detuning_jitter` or a global
  option, the averaged options; `jitter_seed` with any of them, `rabi_spread` or
  `detuning_spread`. With `σ_Δ = 0`
  and `s = 0` the map is the map without the options, bit for bit, and a configuration written
  before them builds the same map. Without interactions the offsets and the pattern still act,
  atom by atom: feature `i` depends on its own input, offsets and factor only.

## Global shot-to-shot fluctuations

Two more fluctuations that are random from shot to shot and, unlike those above, common to the
whole array, each an option of the feature map and off by default (#896). One laser drive
addresses every atom with one `Ω(t)` and one `Δ(t)` (Wurtz et al. 2023, §1.3), and its noise
causes "a coherent shot-to-shot variance and time-dependent noise in the Rabi frequency Ω and
detuning Δ" (§1.4, *Laser noise*). Only the shot-to-shot part is modelled, as a value fixed
within a shot. Both are averaged over the same `K` realisations as the positions and the
offsets, with their own draws after those, so they cost no evolution beyond those `K`. Derived
in `hqnn_forge.rydberg.feature_map` (*Global shot-to-shot fluctuations*, and *The draws* for
the order).

- **The global Rabi frequency.** `global_rabi_jitter=s_g` (dimensionless) drives every atom of
  realisation `k` at

    ```text
    Ω_i^(k)(t) = Ω(t) (1 + s u_i) (1 + s_g g_k),        g_k ~ N(0, 1), one per realisation
    ```

    the same `g_k` for every atom, segment and readout time of the realisation. Aquila's
    datasheet gives the "RMS relative shot-to-shot variance in the Rabi frequency",
    `⟨δΩ²⟩^(1/2)/⟨Ω⟩ = 0.008` (Wurtz et al. 2023, §1.5), and Bernien et al. (2017,
    Supplementary §2.2) write that "the global Rabi frequency fluctuates by small amounts from
    shot to shot", from pointing instability. For a resonant atom the average over `g` is
    `⟨n⟩(t) = ½ (1 − cos(Ωt) e^(−(s_g Ω t)²/2))`: the Rabi oscillation decays as a Gaussian in
    `t`, where dephasing gives the envelope `e^(−γt/4)`, so it is not a Lindblad term either. A
    draw with `1 + s_g g_k ≤ 0` is refused.
- **A detuning offset common to the array.** `global_detuning_jitter=σ_c` (rad/µs) gives
  atom `i` of realisation `k` the detuning

    ```text
    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k,        c_k ~ N(0, 1), one per realisation
    ```

    so each atom's offset has the variance `σ_Δ² + σ_c²` and two atoms' offsets the
    covariance `σ_c²`. **It is an option of its own** (decided in #896): the datasheet's
    0.18 rad/µs has two named causes, laser noise, common to the array, and the Doppler shift
    of "each atom's velocity" (§1.4), and no source splits it, so the split is a setting:
    `σ_Δ² + σ_c² = 0.18²` keeps each atom's RMS at the datasheet's for any share. A single
    atom cannot tell the two apart: its offset is normal with the same variance either way, and
    without interactions so is every `⟨n_i⟩`. The pair correlations can: without interactions
    each realisation is a product state, and the mixture's `⟨n_i n_j⟩` is the average of
    `f_i f_j` over one common offset, where independent offsets give the product of the
    averages.

With `s_g = 0` and `σ_c = 0` the map is the map without them, bit for bit, with and without
the options above, and a configuration written before #896 builds the same map, with the same
draws.

## Detuning spread

A static pattern of detuning offsets over the array, the counterpart of `rabi_spread` for Δ,
an option of the feature map and off by default (#897). Derived in
`hqnn_forge.rydberg.feature_map` (*The detuning spread*).

- **The offsets.** `detuning_spread=σ_s` (rad/µs) gives atom `i` the detuning

    ```text
    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k + σ_s v_i,        v_i ~ N(0, 1), drawn once
    ```

    the same `v_i` in every shot, realisation, segment and readout time, entering `H` as Δ
    does, `−Δ_i^(k) n_i`. **The pattern is static** and is not averaged: Wurtz et al. (2023,
    §1.4) write that "due to imperfect holography of the Rydberg lasers, the Rabi frequency and
    detuning may be slightly different across the 2D array", and their datasheet (§1.5) gives
    `⟨δΔ²⟩^(1/2) = 0.37` rad/µs, the "RMS detuning inhomogeneity over the user region", as a row
    apart from the "RMS shot-to-shot variance in the detuning", 0.18 rad/µs, just as it gives
    the Rabi frequency's inhomogeneity (0.02) apart from its shot-to-shot variance (0.008). So
    `σ_s` is that inhomogeneity, modelled as `rabi_spread` models the Rabi frequency's: one map
    is one device, another seed another device, and the `v_i` are independent per atom because
    the source gives an RMS and no correlation length. For one atom without dephasing and
    without the averaged options the feature is `Ω²/Ω_eff² · sin²(Ω_eff T/2)` at
    `Ω_eff = √(Ω² + (Δ + σ_s v)²)`, exactly; averaged over seeds it is the Gaussian average over
    the offset.
- **The systematic error of the global detuning is not part of it: it is the option
  `global_detuning_offset`** (decided in #897 and #906). The datasheet's next row,
  `δΔ = 0.63` rad/µs, the "Systematic error in global detuning from specified value" (§1.5),
  is common to all atoms, an error of the one detuning the laser applies (§1.3), and is a
  fixed deviation whose size the datasheet gives without a sign or a distribution (it writes
  `δΔ`, where its spreads are written `⟨δ…²⟩^(1/2)` and called RMS). Drawn into `v_i` it would
  become independent between atoms and normal, neither of which the source says, and drawn as
  a normal of its own it would still add a sign and a distribution. So it is not drawn:
  `global_detuning_offset=δ` (rad/µs, finite, either sign, default 0) adds one fixed `δ` to
  every atom's detuning,

    ```text
    Δ_i^(k) = Δ_i(x_i) + σ_Δ w_ki + σ_c c_k + σ_s v_i + δ
    ```

    in every shot, realisation, segment and readout time, entering `H` as `−Δ_i^(k) n_i`.
    `δ` has the sign of Δ (see [Hamiltonian](#hamiltonian)): it is the device's detuning minus
    the one programmed, so `δ > 0` moves every atom of the one-signed encoding away from
    resonance and `δ < 0` towards it, and through it for the atoms with `Δ_i(x_i) < −δ`, which
    no input reaches otherwise. It draws nothing, takes neither `jitter_seed` nor
    `jitter_samples`, and costs no evolution; every draw of the seed is the same for every `δ`.
    Since the source gives no sign, a run brackets the error with `δ = +0.63` and
    `δ = −0.63` rad/µs, and neither the default nor the benchmark's Aquila preset sets it. For
    one atom without dephasing and the other options the feature is
    `Ω²/Ω_eff² · sin²(Ω_eff T/2)` at `Ω_eff = √(Ω² + (Δ + δ)²)`, and at `δ = −Δ` the atom is
    resonant and oscillates fully. `δ = 0` gives the map without it bit for bit, and the
    configuration records it only when it is not 0.
- **Drawn second** (decided in #907). `v` is drawn right after the Rabi-frequency pattern
  `u`, which is then drawn also without `rabi_spread`, so `v` is the second `N` normals of the
  seed: like `u`, it depends on the seed and `N` alone, and the device does not change with
  `K`, a Monte Carlo choice, or with the other options. A configuration without the option,
  every one written before #897 among them, draws what it drew before. Turning it on keeps
  `u` and moves the later draws, the displacements, offsets and global fluctuations, to other
  normals of the seed, as `rabi_spread` did in #889. It needs `jitter_seed` and takes no
  `jitter_samples`, and it costs no evolution: with the option alone the map evolves one
  register, as without it. `σ_s = 0` gives the map without it bit for bit.

## Closed-form limits

Each convention above is fixed by a limit that the tests of #496 and #497 check; the last nine
rows are checked by the feature map (#499, #730, #731, #732, #804, #889, #896, #897, #906).

| Convention | Closed-form check |
|---|---|
| Factor of 2 in Ω | One atom, `Δ = γ = 0`: `⟨n⟩(t) = sin²(Ωt/2)`; the matrix is `[[0, Ω/2], [Ω/2, −Δ]]` |
| Sign of Δ, sign of `C6` | Two atoms at distance `r`: the diagonal entry of the doubly excited state is `−Δ_0 − Δ_1 + C6/r⁶` |
| Detuned Rabi formula | One atom, `γ = 0`: `⟨n⟩(t) = Ω²/Ω_eff² · sin²(Ω_eff t/2)` |
| Basis ordering | A detuning on atom `i` alone changes exactly the diagonal entries with `b_i = 1` |
| Full tail | Three atoms in a chain: the next-nearest coupling is 1/64 of the nearest |
| Interactions off | `H` is the Kronecker sum of single-atom Hamiltonians, and ρ their tensor product, with and without dephasing |
| Blockade | Two atoms, `V ≫ Ω`, `Δ = γ = 0`: `⟨n_0 + n_1⟩ → sin²(√2 Ωt/2)` as `Ω/V → 0`, and the doubly excited population stays below `(Ω/V)²` (its maximum over `Ωt ≤ 20` was 0.57, 0.52 and 0.51 times that at `V/Ω` = 10, 30 and 100) |
| What γ means | No drive: a single-atom coherence decays as `e^(−γt/2)` and `ρ_ab` as `e^(−γ t d_H(a,b)/2)` |
| Dephasing against the drive | One atom, `Δ = 0`: the damped oscillation above, in all three cases |
| Strong dephasing | `Ω > 0`, `γ > 0`, any input and any `V`: `ρ → 1/2^N` and every `⟨n_i⟩ → ½` once `gt ≫ 1`, with `g` the smallest nonzero decay rate of the Liouvillian (one atom, `Δ = 0`: `γ/4` up to `γ = 4Ω`, `γ/4 − κ` above). `γt ≫ 1` alone is not sufficient. Reached at `γ = 4Ω`, `Ωt = 100`, `V/Ω` of 0 or 1 |
| Pulse and bound | Interactions off, `γ = 0`: feature `i` equals `f(√(1 + 3σ(x_i)²))` and does not change with any other input |
| Detection error | One atom, `Δ ≈ 0`: the feature is `1 − p10` after `ΩT = π` and `p01` after `ΩT = 2π`; atoms and pairs equal the confusion matrix summed over the true and read bitstrings |
| Position jitter | Interactions off: the features without jitter, exactly. Otherwise the mean of the maps on the `K` displaced registers; for small `σ` the drawn nearest-neighbour `V` spread by `6 √2 σ V / a` |
| Ramp and levels | One atom, `Δ = 0`: `⟨n⟩ = sin²(ΩT/2)` for any ramp and segmentation. Off resonance the segments converge to the time-dependent Schrödinger equation at second order; without ramp and levels, the square pulse bit for bit; the level boundaries are `ln((2m − 1)/(2L − 2m − 1))` |
| Detuning offsets and Rabi-frequency spread | One atom, `γ = 0`: the feature is the mean of `Ω²/Ω_eff² · sin²(Ω_eff T/2)` at the drawn offsets, and within its Monte Carlo error of the average over the Gaussian offset (by quadrature); at a spread `s` it is that formula at `Ω (1 + s u)`, and its average over seeds is the Gaussian average over `u`. `σ_Δ = 0` and `s = 0` give the map without them bit for bit |
| Global shot-to-shot fluctuations | One atom, `γ = 0`: the feature is the mean of the detuned Rabi formula at `Ω (1 + s_g g_k)` and within its Monte Carlo error of the average over the Gaussian `g` (by quadrature); resonant, that average is `½ (1 − cos(Ωt) e^(−(s_g Ω t)²/2))`. Two atoms without interactions under `σ_c`: `⟨n_0 n_1⟩` is within its Monte Carlo error of the average of `f_0 f_1` over one common offset, and away from the product of the averages. `s_g = 0` and `σ_c = 0` give the map without them bit for bit |
| Detuning spread | One atom, `γ = 0`: the feature is `Ω²/Ω_eff² · sin²(Ω_eff T/2)` at the offset `Δ + σ_s v` drawn right after the Rabi-frequency pattern, exactly, also with the averaged options (then the mean over their realisations); averaged over seeds, within its Monte Carlo error of the average over the Gaussian offset (by quadrature). `σ_s = 0` gives the map without it bit for bit |
| Global detuning offset | One atom, `γ = 0`: the feature is `Ω²/Ω_eff² · sin²(Ω_eff T/2)` at `Δ + δ`, for `δ = +0.63` and `−0.63` rad/µs, and not at `Δ − δ`; at `δ = −Δ` it is `sin²(Ωt/2)`, the full Rabi oscillation, also through a ramp with levels. Two interacting atoms: the state is `exp(−iHT)` of `H` with `−(Δ_i + δ) n_i`. `δ = 0` gives the map without it bit for bit, and `δ ≠ 0` draws what `δ = 0` draws |
| Readout times | One atom, square pulse, `γ = 0`: block `k` is `Ω²/Ω_eff² · sin²(Ω_eff t_k/2)`. A resonant atom under the ramp: `sin²(Ω (t_k − t_ramp)/2)`, the area of its program. Block `k` equals the features of the program of `t_k` alone, to rounding at `γ = 0` and to the solver's tolerance with dephasing; one time at the end of the pulse gives the features without readout times bit for bit |

## Separation measures

A classification score does not say why a fixed feature map helps or fails. The measures below
are properties of the map on a set of inputs, computed without any trained head: on the states
`ρ(x)` (`RydbergFeatureMap.states`), or on the feature matrix `F` the head actually sees
(`RydbergFeatureMap.transform`, one row per sample), with binary labels `y`. The feature
measures are in `hqnn_forge.diagnostics` (`separation_measures` computes all of them); their
definitions, derivations and edge cases are in that module's docstring.

| Measure | Computed from | Range | Statement it supports |
|---|---|---|---|
| State kernel `K(x, x′) = Tr[ρ(x) ρ(x′)]`, and its centred alignment with the labels | `kernel_from_density_matrices`, `kernel_target_alignment` | `K ∈ [0, 1]`, purity on the diagonal; alignment in `[0, 1]` | An upper bound on what any measurement of these states could distinguish (below) |
| Pairwise feature distances `‖F(x) − F(x′)‖`, within and between classes, and the ratio of the two means | `pairwise_distances` | Distances in `[0, √N]`; ratio in `(0, ∞]`, about 1 without class information | How far apart this readout puts two inputs, in units of excitation probability: the scale to hold against the shot error `≤ 1/(2√S)` of [Readout](#readout) |
| Fisher discriminant ratio along the best linear direction, `J = δᵀ S_w⁻¹ δ` with the pooled within-class covariance `S_w` (the squared Mahalanobis distance between the class means) | `fisher_discriminant_ratio` | `[0, ∞]`, 0 for equal class means | How far apart a linear function of the readout puts the class means, in units of the spread within the classes |
| Effective rank of the feature covariance | `effective_rank` | `[1, min(N, M − 1)]` for `M` samples | In how many directions the readout varies: features collapsing onto fewer directions lower it |
| Centred alignment of the linear feature kernel `F Fᵀ` with the labels | `linear_feature_kernel`, `kernel_target_alignment` | `[0, 1]`, 1 for features that are affine in the label | How much of the readout's variation is the label, to set beside the alignment of the state kernel |

- **The state kernel bounds what any measurement could distinguish.** Its entries give the
  Hilbert–Schmidt distance of two states,
  `‖ρ − ρ′‖² = Tr[(ρ − ρ′)²] = K(x, x) + K(x′, x′) − 2 K(x, x′)` (the diagonal is the purity,
  not 1). For any observable `A` and any number `c`, because `Tr[ρ − ρ′] = 0` and by the
  Cauchy–Schwarz inequality, with `‖·‖` the Hilbert–Schmidt norm throughout,

    ```text
    | Tr[A ρ] − Tr[A ρ′] | = | Tr[(A − c) (ρ − ρ′)] | ≤ ‖A − c‖ · ‖ρ − ρ′‖
    ```

    For the readout, `n_i − ½ = −Z_i / 2`, and the `Z_i / √(2^N)` are orthonormal in the
    Hilbert–Schmidt inner product, so the squared feature differences sum to at most the
    squared norm of `ρ − ρ′` (Bessel's inequality) times `2^N / 4`:

    ```text
    ‖F(x) − F(x′)‖ ≤ ½ √(2^N) · ‖ρ(x) − ρ(x′)‖
    ```

    with equality when `ρ − ρ′` is a combination of the `Z_i`, as for one atom and two diagonal
    states. This holds for the `N` excitation probabilities, not for the appended pair
    correlations. Two inputs with the same state give the same value of every measurement, and
    the bound is far from tight in general: the state has `4^N − 1` real parameters, the readout
    `N`.
- **The feature measures describe what this readout distinguishes,** and nothing about the
  state beyond it: the readout can leave a large state distance unused, which the bound
  allows and the distances show. The alignments of the two kernels are not ordered either: a
  readout that drops variation unrelated to the label can align better than the state kernel.
- **None of them predicts the test score of a particular head.** They are computed on one
  sample with its labels, without held-out data, a model or a threshold. The Fisher ratio and
  the feature alignment see linear structure only, which a nonlinear head is not limited to,
  and both grow on a small sample without any class difference behind them (`J = ∞` with fewer
  samples than features plus two). For `M` samples of `d` features in classes of `n0` and `n1`
  that do not differ, `J` is about `d · M/(n0 n1)` on average, roughly `d` over the size of
  the rarer class: values of `J` from sets of different size or class balance compare only
  where they are large against that level, and with unequal class covariances `J` weights the
  larger class more. The Fisher ratio gives an error rate, `Φ(−√J / 2)`, only
  for two Gaussian classes of equal covariance and prior, which excitation probabilities are
  not.
- **Under strong dephasing every distance falls to 0,** since every `⟨n_i⟩ → ½` (see
  [Noise](#noise)). The ratios, the rank and the alignments do not depend on the scale of the
  features, so a collapse alone does not change them; they change because inputs lose their
  trace in the state at different rates. On the way to the limit they moved towards their
  no-information values in the cases tried (`γ = 4Ω`, three atoms, `V/Ω` of 0 and 1: Fisher
  ratio from 19 and 17 after the π pulse to 1.6 and 1.1 at `Ωt = 30`); that is an observation.
- **No monotonicity is claimed.** The Hamiltonian depends on the input, so two inputs do not
  pass through the same channel and the data-processing inequality does not apply to their
  states directly. Whether dephasing contracts the state or feature distances with γ in this
  model is an open question, not an assumption of the code.

## Hardware realism

The comparison is with QuEra's Aquila, an analog device of ⁸⁷Rb atoms using the same Rydberg
state, as described by Wurtz et al. (2023) and the Amazon Braket documentation (AWS 2024). A
device run of this model is out of scope; this section says which assumptions one would meet,
and [Programs for a device](#programs-for-a-device) how the map's programs are written in the
device's format and checked on the Braket SDK's local simulator.

| Assumption | On a current device | Status |
|---|---|---|
| Hamiltonian, units, `C6` | Aquila's native Hamiltonian has this form, with the phase convention above and `C6` of `70S` | Supported |
| Chain, spacings 4 to 15 µm | Sites at least 4 µm apart in a region 75 µm wide and 76 µm high (Wurtz et al. 2023), the largest difference of the `x` and of the `y` coordinates of two sites, as the Braket device schema defines its area: a row of 6 atoms fits up to `a = 15 µm`, so `0.04 ≤ V/Ω ≤ 105` at the reference Ω. Sites stand in rows at least 4 µm apart: "the Y coordinate must be either equal or at least 4µm away from all other sites" (Wurtz et al. 2023, §1.2; `spacingVerticalMin` in the Braket device schema). Positions are specified to 0.01 µm, the `positionResolution` of `1E-8` m in Aquila's Braket device properties since April 2024 (`1E-7` m before), and the Braket SDK's `AtomArrangement.discretize` rounds every coordinate to a multiple of it. The chain is one row and the grid's rows are `a` apart; the ring of 4, a square on a corner, has rows `a/√2` apart, under 4 µm from `V/Ω = (R_b/(4√2))⁶ = 13.2` on, and the ring of 6 rows `a√3/2` apart, from `(R_b √3/8)⁶ = 44.4` on | Supported; `AQUILA_LIMITS` holds these as `min_spacing`, `region`, `min_row_spacing` and `position_resolution`, and `AtomRegister.device_violations()` checks a register's nominal positions against them, not the positions a shot-to-shot spread displaces. A row is the atoms whose `y` round to one multiple of the resolution, and the gap between rows is of the nominal `y`; a position between two multiples is not refused, since the rounding moves it by at most 0.005 µm. The benchmark's Aquila preset refuses the ring of 4 at `V/Ω = 30` and 100, as `AtomRegister.ring` places it, and does not turn it onto rows: turned by 45° it is the `2 × 2` grid's square with its atoms in another order, which the grid geometry already runs (#797) |
| Fixed positions | Positions vary by 0.2 µm from shot to shot, which near `a = R_b` spreads `V` by about 20 % (`6 √2 · 0.2 µm / a`); the same expression gives about 42 % at `a = 4.03 µm`. Wurtz et al. advise placing atoms well inside or outside `R_b` | Idealisation by default; the spread of `V` grows as the spacing shrinks. `position_jitter=0.2` with `jitter_samples` and `jitter_seed` models it (see [Geometry](#geometry)) |
| Pulse bounds | `Ω ≤ 15.8 rad/µs`, `−125 ≤ Δ ≤ 125 rad/µs`, at most 4 µs: the reference `Ω = 12.57`, `Δ_max = 21.8 rad/µs` and `T = 0.25 µs` are inside, and so is the benchmark preset's ramped pulse, `T + t_ramp = 0.3 µs` with edges of 0.05 µs | Supported; `AQUILA_LIMITS` holds these, the slew bound of 400 rad/µs² and the shortest time step of 0.05 µs (see "Constant pulse"), and `GlobalDrivePulseEncoding.device_violations()` checks a pulse against them |
| Constant pulse | Ω may change by at most 400 rad/µs², the `rabiFrequencySlewRateMax` of `4E14` rad/s² in Aquila's Braket device properties since April 2024 (AWS 2024; #838). The datasheet gives 250 rad/µs² (Wurtz et al. 2023, §1.5), and so did the properties before April 2024 (`2.5E14` rad/s²; #824). The same properties put the points of the global drive's waveform at least `timeDeltaMin = 5E-8` s apart (in every version of the Braket examples' notebook since November 2022). An edge of the trapezoid is one linear segment between two points, so it lasts at least 0.05 µs, whatever the slew bound allows, and so does the plateau `T − t_ramp` between its two points, unless it is 0 (a triangle, whose top is one point). Within 400 rad/µs² an edge may last `Ω/400 ≤ 15.8/400 = 0.0395 µs`, so the 0.05 µs bind at every `Ω ≤ 15.8 rad/µs`: each edge of the pulse takes at least 0.05 µs, about a fifth of `T = 0.25 µs` at the reference Ω, where it is a slope of 251 rad/µs², and no edge of at least 0.05 µs is steeper than `15.8/0.05 = 316` rad/µs² | Idealisation by default; `GlobalDrivePulseEncoding` with `t_ramp ≥ max(Ω/400, 0.05 µs)`, 0.05 µs at every `Ω ≤ 15.8 rad/µs`, ramps the edges and keeps the pulse area (see [Pulse](#pulse)). `AQUILA_LIMITS` holds both bounds, as `omega_slew_max` and `min_time_step` (#836), and `device_violations()` names an edge, or a plateau longer than 0, shorter than 0.05 µs. The benchmark's Aquila preset sets `t_ramp` to the longer of the two: 0.05 µs at every `Ω ≤ 15.8 rad/µs`, the reference Ω among them (#838). Earlier preset runs used `Ω/250` rounded up to 10⁻⁴ µs, 0.0503 µs at the reference Ω, and from #836 on at least 0.05 µs |
| Local addressing: one detuning per atom | Ω and the phase are global. A local detuning `−Δ_local(t) · h_k n_k` with a static pattern `0 ≤ h_k ≤ 1` exists as an experimental capability, on request (AWS 2024); with the global detuning it reaches a one-signed range. Its magnitude limits and the resolution of `h_k` were not verified for this page | Idealisation by default; `GlobalDrivePulseEncoding` encodes into such a pattern, `Δ_i = Δ_local · h_i` with `levels` of resolution and no global detuning (see [Encoding](#encoding)). `to_braket_ahs` writes the same `Δ_i` as a global detuning `Δ_local` and a local one `−Δ_local` on the pattern `1 − h_i` (see [Programs for a device](#programs-for-a-device)) |
| Doppler shifts | Atoms at 12 µK have random Doppler shifts of about 2π × 50 kHz ≈ 0.31 rad/µs (Bernien et al. 2017, Supplementary §2.2). Aquila's datasheet gives an RMS shot-to-shot variance in the detuning of 0.18 rad/µs, from laser noise and the Doppler shift of each atom's velocity (Wurtz et al. 2023, §1.4–1.5), without splitting the two | Idealisation by default; `detuning_jitter=0.18` with `jitter_samples` and `jitter_seed` models it as an offset of each atom's detuning, independent between atoms and shots, averaged over the same realisations as the positions (see [Detuning offsets and Rabi-frequency spread](#detuning-offsets-and-rabi-frequency-spread)). An offset common to all atoms, the laser's share, is the option `global_detuning_jitter` (see [Global shot-to-shot fluctuations](#global-shot-to-shot-fluctuations)); no source gives that share, so nothing sets it by default. The benchmark's Aquila preset sets `detuning_jitter` (#889) and not `global_detuning_jitter` (#896) |
| Uniform Rabi frequency | Aquila's Rabi frequency differs across the array by `⟨δΩ²⟩^(1/2)/⟨Ω⟩ = 0.02` RMS over the user region, from imperfect holography of the lasers, and fluctuates from shot to shot by 0.008 RMS relative (Wurtz et al. 2023, §1.4–1.5); Bernien et al. (2017, Fig. S2b) fit each atom's Rabi frequency homogeneous to within < 3 % | Idealisation by default; `rabi_spread=0.02` with `jitter_seed` models the spread as one static pattern `Ω (1 + s u_i)`, not averaged (see [Detuning offsets and Rabi-frequency spread](#detuning-offsets-and-rabi-frequency-spread)). `global_rabi_jitter=0.008` with `jitter_samples` and `jitter_seed` models the shot-to-shot fluctuation as one factor `1 + s_g g_k` of the global Ω per realisation, averaged (see [Global shot-to-shot fluctuations](#global-shot-to-shot-fluctuations)). The inhomogeneity of the detuning is the next row. The benchmark's Aquila preset sets the spread (#889) and the fluctuation (#896) |
| Uniform detuning | Aquila's detuning differs across the array by `⟨δΔ²⟩^(1/2) = 0.37` rad/µs RMS over the user region, from the same imperfect holography of the lasers as the Rabi frequency's, apart from the 0.18 rad/µs that varies from shot to shot; and the global detuning has a "systematic error … from specified value" of `δΔ = 0.63` rad/µs (Wurtz et al. 2023, §1.4–1.5) | Idealisation by default; `detuning_spread=0.37` with `jitter_seed` models the inhomogeneity as one static pattern `Δ_i + σ_s v_i`, not averaged (see [Detuning spread](#detuning-spread)). The systematic error is not drawn: it is common to all atoms and a fixed deviation of unknown sign, not a spread (#897); `global_detuning_offset=δ` adds it as one fixed `δ` to every atom's detuning, so a run brackets it with `δ = ±0.63` (see [Detuning spread](#detuning-spread), #906). The benchmark's Aquila preset sets the spread (#897) and not the offset, which no source gives a sign for (#906) |
| Dephasing rate | Aquila reports `T₂* = 5.8 µs`, an echo time of 11.4 µs and a Rabi decay time of 7.5 µs. Read as this model's `2/γ`, `2/γ` and `4/γ`, they give `γ` between 0.18 and 0.53 rad/µs, so `γ/Ω` between 0.014 and 0.042 at the reference Ω. The ratio grows as Ω falls: the slowest π pulse within 4 µs, `Ω = π/4 rad/µs`, gives 0.22 to 0.68, where a row of 6 atoms reaches only `V/Ω ≥ 0.6` (`R_b = 13.8 µm`); the whole sweep down to `V/Ω = 0.1` fits for `Ω ≥ 4.8 rad/µs`, where `γ/Ω ≤ 0.11` | Indicative only: those decays include shot-to-shot noise and loss, which are not Markovian dephasing. `γ/Ω` well above 0.7 is a stress test, not a device regime. `T₂*` and the Rabi decay include coherent processes, the shot-to-shot detuning among them; with `detuning_jitter` on, the echo time, from incoherent processes only (Wurtz et al. 2023, §1.5), is the reading that does not count that part twice: `γ = 2/11.4 µs = 0.18 rad/µs`. The same holds with `global_detuning_jitter` or `global_rabi_jitter` on: the Rabi decay includes the shot-to-shot Ω as well, which Bernien et al. (2017, Fig. S2a) name as the main limit of theirs, "intensity fluctuations from shot to shot" |
| No decay | `T/τ_r = 1.7 × 10⁻³` for the Rydberg lifetime, `5 × 10⁻³` against the 50 µs effective lifetime of Bernien et al. | Good approximation |
| No detection error | Aquila misreads a ground-state atom as excited with probability 0.01 and an excited atom as ground with 0.08; Bernien et al. report detection fidelities of 98 to 99 % and 93 %. With independent errors `ε` and `ε′` a feature becomes `ε + (1 − ε − ε′) ⟨n_i⟩` | Idealisation by default; `readout_error=(ε, ε′)` models it (see [Readout](#readout)) |
| Exact expectation values | 1 to 1000 shots per task at fewer than 10 shots per second, and each input sample is its own task; about 100 shots are typical | Idealisation; the shots option models the statistics |
| The program format | Aquila runs a Braket `AnalogHamiltonianSimulation`: an atom arrangement (positions to 0.01 µm), a global drive whose Ω, phase and detuning are piecewise linear in time, and a local detuning `−Δ_local(t) h_k n_k`. The local detuning "must start and end at zero with all values being less than or equal to zero" (AWS, *Explore Experimental Capabilities*), within `rydbergLocal.detuningRange` `[−125, 0]` rad/µs, changing by at most 2500 rad/µs² with its points at least `timeDeltaMin` = 0.05 µs apart, every time on a grid of `timeResolution` = 1 ns; the map holds a positive `Δ_local` constant over the whole drive | Supported for `Δ_local ≤ 125` rad/µs: `to_braket_ahs` writes each program of a `GlobalDrivePulseEncoding` with `t_ramp > 0` in this format with the same Hamiltonian while Ω is on, the sign moved into a global detuning, and the local detuning ramped from and to 0 on two 0.051 µs edges where Ω is 0, which leave every feature unchanged and keep `timeDeltaMin` and the slew bound after the SDK's `discretize` has rounded each time to 1 ns; it warns about any rule a program still breaks (a larger `Δ_local`, a readout time under 0.05 µs, more than 4 µs with the edges), and in a second warning about a step of Ω under 0.05 µs or a slope over 400 rad/µs² once `discretize` has rounded the drive's own times to 1 ns (an edge of 0.05 µs whose ends lie half way between two ns can become 49 ns), on the series `discretize` gives, where points that round to one ns are one, and in a third about a program whose edge `t_ramp`, of at most 1 ns, `discretize` merges into a pulse other than the map's. `features_from_braket_ahs` reads the shots back. The SDK's local simulator runs the programs, and its features agree with the map's within five standard errors (see [Programs for a device](#programs-for-a-device)) |

**The encoding is an idealisation.** A detuning that is set freely and independently for each
atom is more than current devices offer as a standard capability. A device-compatible variant
would have to give up the following; `GlobalDrivePulseEncoding` gives up the exact `Δ_i` and the
square pulse (see [Encoding](#encoding) and [Pulse](#pulse)):

- **the exact `Δ_i`:** each sample's detunings become one pattern `h_k` of finite resolution,
  scaled by a waveform shared by all atoms;
- **the square pulse and exact features:** ramped edges, and at most 1000 shots per sample
  with the detection errors above;
- **on a device with global detuning only, one input per atom itself.** The inputs would have
  to enter global pulse parameters or the positions, and the control without interactions
  would no longer have features that each depend on one input.

### Programs for a device

`to_braket_ahs(feature_map, X)` (the `braket` extra) returns, for each sample and readout time,
the program the map simulates as an `AnalogHamiltonianSimulation` of the Braket SDK, in SI
units: the register with every site filled and atom `i` at site `i`, rounded to 0.01 µm as the
SDK's `AtomArrangement.discretize` rounds it; the trapezoid `Ω(t)` itself, with zero phase; and
a detuning that keeps Aquila's rules for its local detuning (start and end at 0, values at most
0). The SDK writes the detuning of atom `k` as `−Δ_global(t) n_k − Δ′(t) h′_k n_k`, so with
`Δ_global = Δ_local`, `Δ′ = −Δ_local` and the pattern `h′_k = 1 − h_k` it is the map's
`−Δ_local h_k n_k = −Δ_k n_k`, exactly; with `levels = L` the pattern takes the same `L` values,
level `m` exported as level `L − 1 − m`. The local detuning ramps from 0 to `−Δ_local` on a
0.051 µs edge before the drive and back after it, where Ω is 0: there the Hamiltonian is diagonal,
`|g…g⟩` stays as it is before the drive, and after it only the phases of the bitstrings move,
so no feature changes, and the program, 0.102 µs longer, is the map's. Each edge is Aquila's
`timeDeltaMin` of 0.05 µs and one `timeResolution` of 1 ns: a device runs the program as the
SDK's `discretize` rounds it, every time to the nearest ns, which can take up to 1 ns off an
edge. The drive's own points are the map's times and are written as they are, since points
moved onto the 1 ns grid would change the pulse the map simulates. With `t_ramp` and every
readout time (without them, the pulse's duration) in whole ns, the Aquila preset's 0.05 µs
edge among them, the rounding moves none; otherwise `to_braket_ahs` rounds them as `discretize`
does and warns when a step of Ω falls under Aquila's 0.05 µs or a slope rises over its
400 rad/µs², so that Aquila would refuse the program; the benchmark's Aquila preset refuses a
readout time whose program the rounding leaves with a step under 0.05 µs, as 0.1505 µs at the
reference Ω (#853), and a pulse the rounding leaves so, as `T = 0.2035` µs at `Ω = π/0.2035`
rad/µs (#857). Two points that round to one ns are one
point of the series a device receives, with the later value: the ends of a plateau of at most
1 ns leave the map's pulse, but the ends of an edge `t_ramp` of at most 1 ns can give another
pulse, which Aquila would run where it keeps the rules, and a warning of its own says so. A
square pulse (`PulseEncoding`, or `t_ramp = 0`) is refused, since a device's Ω starts and ends
at 0. The dephasing, the detection error, the position jitter, `C6` and `interactions` are how
the map models the device that runs a program and do not enter it.
`features_from_braket_ahs(feature_map, results)` reads the shots back: an atom is in `|r⟩`
when its `post_sequence` bit is 0, and a shot with an empty site in its `pre_sequence` is
dropped as an erasure. Both are derived in `hqnn_forge.rydberg.braket_ahs`.

```python
import math

import numpy as np
from braket.devices import LocalSimulator

from hqnn_forge.rydberg import (
    DEFAULT_C6,
    AtomRegister,
    GlobalDrivePulseEncoding,
    RydbergFeatureMap,
    features_from_braket_ahs,
    to_braket_ahs,
)

omega = 4 * math.pi
feature_map = RydbergFeatureMap(
    AtomRegister.chain(2, 6.0),
    GlobalDrivePulseEncoding(2, omega=omega, levels=None, t_ramp=0.0503, n_ramp_segments=32),
    c6=DEFAULT_C6,
    gamma=0.0,
    correlations=True,
)
X = [[0.3, -1.2]]
programs = to_braket_ahs(feature_map, X)  # keeps Aquila's local-detuning rules: no warning
simulator = LocalSimulator("braket_ahs")
np.random.seed(0)  # the simulator draws its shots from NumPy's global generator
results = [
    [
        simulator.run(p, shots=10_000, rydberg_interaction_coef=feature_map.c6 * 1e-30).result()
        for p in row
    ]
    for row in programs
]
print(features_from_braket_ahs(feature_map, results))  # within 5 standard errors of:
print(feature_map.transform(X))
```

`tests/test_rydberg_braket.py` runs this comparison for one to four atoms on the chain and on
the `2 × 2` grid, with and without interactions, at `γ = 0`, and with readout times: every
feature of `10⁴` shots lies within five standard errors, plus `2.1 × 10⁻³` for the map's ramp
segments and the atoms 30 µm apart that stand in for no interactions, of the map's. The
simulator takes `C6` in rad/s · m⁶, `feature_map.c6 · 10⁻³⁰`: `5.420441 × 10⁻²⁴` for
`DEFAULT_C6`, where its default and Aquila's is `5.42 × 10⁻²⁴`. The same file checks Aquila's
local-detuning rules on each program's IR, and propagates programs from their IR with SciPy's
`expm`: their features are the map's, and the same at the end of the drive and 0.051 µs later.
It also rounds programs as `discretize` does for Aquila and checks the rules again, with the
drive's steps and slopes on both sides of their bounds.

## Quantum reservoir learning

With `readout_times`, `RydbergFeatureMap` has the shape of the quantum reservoir that
Kornjača, Hu et al. (2024) run on Aquila: the data enter the parameters of fixed neutral-atom
dynamics, nothing in the dynamics is trained, one- and two-point correlators read at several
times form the embedding, and only a classical model on that embedding is trained. This
section maps the steps of the paper's pipeline onto hqnn-forge's and states where the two
differ. It compares pipelines, not results: no number of hqnn-forge is set beside one of the
paper's (see [The paper's claims](#the-papers-claims)).

Every value quoted from the paper was checked against the text of arXiv:2407.02553**v1**
(2 July 2024), the only version listed on arXiv when this section was written. Section and
figure numbers are those of that version; "Suppl." is its supplementary part (Secs. I–IV),
and an italic name is a heading of its main text. The paper writes its Hamiltonian
(Eqs. (1)–(2)) in the form of [Hamiltonian](#hamiltonian), with `Ω/2` on the drive and
`−Δ n_j` for the detuning, so its "Ω = 2π MHz" is `Ω = 2π rad/µs` on this page. Its Pauli
`Z` has the opposite sign of this page's: the paper's `Z_j = 2 n_j − I_j` is `+1` on `|r⟩`,
where [Hamiltonian](#hamiltonian)'s `n_i = (1 − Z_i)/2` makes `Z_i` `+1` on `|g⟩`. Below,
`Z` is the paper's.

### The two pipelines

| Step | Kornjača, Hu et al. (v1) | hqnn-forge |
|---|---|---|
| Dimension reduction | For MNIST, PCA fitted on the training data; the components are "shifted and scaled such that they fit [0,1] interval" (Suppl. I.1.1); the tomato-leaf images are downscaled and the time series cut into windows instead | `PCANormalizer`, fitted on the training rows: standardised components, squashed into `(−π, π)` by `π · tanh` (`scale_to_pi`, the default) |
| Encoding | Local detuning, `α_i Δ_l(t) = Δ_l^max x_i` with a site pattern `α_j ∈ [0, 1]`, beside a global detuning `Δ_g` (Eq. (2), *Co-designed Algorithm*) | `PulseEncoding`, `Δ_i = Δ_max σ(x_i)`, or `GlobalDrivePulseEncoding`, `Δ_i = Δ_local h_i` with a pattern `0 ≤ h_i ≤ 1`, the paper's `α_i` ([Encoding](#encoding)) |
| Fixed dynamics | From the all-ground state under the Hamiltonian of Eqs. (1)–(2); Ω "ramped up from zero in 0.05 µs" and "ramped down to zero in 0.05 µs" in each instance (Suppl. I.1.2) | `evolve`, the Lindblad equation of [Noise](#noise) with dephasing `γ ≥ 0`, called by `RydbergFeatureMap` with the square pulse or the ramped drive; nothing in it is trained |
| Readout | `⟨Z_j⟩` and `⟨Z_j Z_k⟩`, `Z_j = 2 n_j − I_j`; the dynamics "is probed in several successive timesteps" (*Co-designed Algorithm*), for MNIST and the position- and local-detuning Santa Fe runs at "5 successive timesteps, each lasting Δt = 0.5 µs" (Suppl. I.1.2), for the tomato-leaf arrays at 5 steps of Δt = 0.3 µs, and for global pulse encoding at 10 steps of Δt = 0.35 µs (same section). Every pair `i < j` in the chain experiments, nearest-neighbour pairs only in 2D (Suppl. I.2.1) | `readout` with `pairs=True`, and `RydbergFeatureMap(..., correlations=True)`: `⟨n_i⟩` and every `⟨n_i n_j⟩`, `i < j`. `readout_times` reads them at several times, one program per time, time-major ([Readout](#readout)) |
| Shots | "each instance repeated in `N_s` measurement shots" (*Co-designed Algorithm*); "we opt for `N_s ∼ 100` shots per data point" (*Image classification and qubit scaling performance*) | `RydbergFeatureMap.transform(X, shots=S)`: `S` bitstrings per sample and readout time, independent between the times; exact expectation values without `shots` |
| Trained model | "linear support vector machine (SVM), with the C-SVC algorithm" for classification, linear support vector regression for the time series (Suppl. I.2.2) | The benchmark's linear head (`examples/benchmark_rydberg_features.py`): `LinearClassifier`, `d + 1` parameters on `d` features, trained with BCE by default, a logistic regression |

- **The paper's MNIST grid on the map.** At Ω = 2π rad/µs a step of Δt = 0.5 µs is `ΩΔt = π`, so
  the five steps are five π pulses. Reading step `k` at `t_k = k Δt` (this page's reading; the
  paper gives the length of a step, not the times), the square pulse reads them as
  `PulseEncoding(N, omega=2π, t=2.5)` with `readout_times=(0.5, 1.0, 1.5, 2.0, 2.5)`, that is
  `T = 5π/Ω` and `(π/Ω, …, 5π/Ω)` at any Ω: no readout time lies after the end of the pulse,
  so the pulse is lengthened to the last one ([Readout](#readout)). This reproduces the grid,
  not the experiment: the detunings stay those of the encoding (`Δ_max = √3 Ω`, no global
  detuning). The programs of `GlobalDrivePulseEncoding` keep both edges ([Pulse](#pulse)), as
  the paper ramps Ω down at the end of each instance; whether its `Δt` counts the 0.05 µs
  edges, v1 does not say.
- **This grid in the benchmark.** [Rydberg features read at five
  times](results/rydberg-readout-times-benchmark.md) (#821) runs the benchmark's arms A and B
  on this grid at the reference Ω, with and without the pair correlations, against one
  readout at the end of the 5π pulse and against the published `ΩT = π` run. It reports the
  benchmark's own heads and datasets and sets none of its numbers beside the paper's.
- **The correlators are the same block in another basis.** With the paper's `Z`,
  `⟨Z_i⟩ = 2⟨n_i⟩ − 1` and `⟨Z_i Z_j⟩ = 4⟨n_i n_j⟩ − 2⟨n_i⟩ − 2⟨n_j⟩ + 1` (with this page's,
  `⟨Z_i⟩` changes sign and `⟨Z_i Z_j⟩` does not), so at each time the paper's embedding is an
  invertible affine map of the features with `correlations=True`. A linear model with a bias
  represents the same functions of either; a regulariser such as the SVM's `C`, and so what a
  fit finds, is not invariant under that map. The nearest-neighbour subset of the paper's 2D
  experiments is not an option here: `correlations` appends every pair.

### Differences

- **Some of the paper's tasks encode into the interactions, not the detunings.** Its
  *position encoding* moves the atoms so that `V_il = V^(0)(1 + λ x_i)` for a nearest
  neighbour `l` of `i` (*Co-designed Algorithm*): MNIST puts 8 PCA components into the 8
  nearest-neighbour interactions of a 9-qubit chain, and the tomato-leaf task encodes pixels
  into a 2D array (Suppl. I.1.2). Its *global pulse encoding* puts a time window into the
  profile of the global detuning `Δ_g(t)`. Local detuning, the encoding of this map, is used on
  hardware for the Santa Fe laser time series (12-qubit chains) and in the simulations of
  10-class MNIST (Suppl. II.1–II.2, Fig. 5(a), Fig. 6(a)). Here the positions, Ω and `T` are
  fixed controls, the same for every sample ([Encoding](#encoding)), and the inputs enter the
  local detunings only, one-signed and without a global detuning. The paper's Santa Fe run
  sets "Δ_g = 4 MHz" and "Δ_l^max = −8 MHz" (Suppl. I.1.2), so its detuning
  `Δ_g + Δ_l^max x_i` changes sign at `x_i = 1/2`.
- **Up to 108 atoms on hardware, against at most 10 in dense simulation here.** The paper
  reports "system sizes of up to 108 qubits" (abstract), a "9 × 12 rectangular geometry"
  (*Image classification and qubit scaling performance*, Fig. 3(e)). Its chain experiments
  run "in parallel on 6 identical parallel chains" of 9 or 12 atoms (Suppl. I.1.2), and it
  validates its parameter regime in simulation "on small (<16 qubits) 2D QRC systems"
  (*Image classification and qubit scaling performance*). hqnn-forge holds the density matrix
  of the whole register, `4^N` entries: `MAX_ATOMS = 10` (16 MiB per matrix). The default
  sizes of this page are 4 to 6 atoms, the benchmark's `n_atoms` defaults to 4, and the
  Rydberg runs in `docs/results/` use 4. On hardware, the paper's 9-atom chains and its
  smallest 2D array, `3 × 3`, are within `MAX_ATOMS`; its 12-atom chains and its larger 2D
  arrays (up to `9 × 9` in a square, and `9 × 12`) are not. Of the small 2D arrays it
  simulates for the tomato-leaf task, "3×2, 4×2, 3×3, 4×3, 3×4, 5×3, and 4×4" (Suppl. IV,
  Fig. 11(a)), the first three are within `MAX_ATOMS` and the other four are not.
- **Its "universal" regime against this model's defaults.** The paper places its parameters
  where the mixing scale Ω, the interaction `V`, the encoding scale and the probing frequency
  `1/Δt` are comparable, `Ω̄ ∼ V̄ ∼ λ̄ ∼ (Δt̄)^−1 ∼ (Δτ̄)^−1` (Suppl. II.2, Eq. (8)), with "up to
  between a quarter and half a decade of difference between the ratios"; for local detuning
  the optimum is "concentrated around both of the parameter ratios ∼1" in `Δ_l^max/Ω` and
  `R_b/a = (V_n.n./Ω)^(1/6)` (Fig. 6(a)). This model does not fix a regime. `V/Ω` is swept
  over 0.1, 0.3, 1, 3, 10, 30 and 100 ([Geometry](#geometry)), `R_b/a` from 0.68 to 2.15, so
  only `V/Ω = 1` is `R_b/a = 1`; `Δ_max/Ω = √3`; and the pulse is `ΩT = π`, the area of one
  of the paper's MNIST steps, with one readout at its end unless `readout_times` adds more.
  Whether a point of that grid lies in the paper's regime is the paper's criterion, and
  nothing here tests it.
- **Its readout model against the heads.** The paper trains a linear SVM whose `C` is chosen
  by grid search, its results "very weakly dependent on C close to C=1" (Suppl. I.2.2), on
  10-class and 3-class tasks as well as binary ones, and compares it with a linear SVM on the
  features it would otherwise encode, a feedforward network of "two hidden layers, each with
  100 nodes" and a classical spin reservoir. The benchmark's heads are binary: the linear head
  above and an MLP head `ClassicalBaseline(d, [hidden])`, trained with Adam, MCC early
  stopping and a threshold that maximises MCC on validation rows, on features standardised per
  column. The two linear models have the same role and different losses (hinge with `C`
  against logistic, or focal with `--loss focal`), so they need not agree on the same
  features.
- **Time-series prediction, which hqnn-forge does not cover.** The paper predicts the Santa
  Fe laser series one step ahead from sliding windows, with support vector regression
  (Fig. 2, Suppl. III). hqnn-forge has no regression head, and end-to-end time-series
  pipelines are outside its scope (README, *Scope*).

### The paper's claims

The paper reports "competitive performance across various categories of machine learning
tasks", "Effective and improving learning" with "increasing system sizes of up to 108 qubits",
and "comparative quantum kernel advantage" on synthetic datasets built from the geometric
difference between a quantum and a classical kernel (abstract). It calls that advantage
comparative and adds that "One can similarly construct a synthetic dataset where the classical
kernel can outperform the quantum kernel" (*Comparative quantum kernel advantage*). Its
classical kernel there is the classical spin reservoir, "the entanglement-less limit of the
QRC" (Suppl. I.2.2), which keeps the interactions; the benchmark's arm B switches them off,
so the two controls measure different things.

These are the paper's statements about its own experiments and simulations; this page neither
reproduces nor tests them. `RydbergFeatureMap` is a classical simulation of at most
`MAX_ATOMS` atoms, and nothing it produces bears on computational advantage (see the
benchmark's [Limits](results/rydberg-features-benchmark.md#limits)). That each step of the
table has a counterpart says the two pipelines have the same shape, not that they perform
alike.

## References

- AWS (2024), "Submit an analog program using QuEra Aquila", *Amazon Braket Developer Guide*,
  <https://docs.aws.amazon.com/braket/latest/developerguide/braket-quera-submitting-analog-program-aquila.html>,
  and the device schema it refers to, `quera_ahs_paradigm_properties_v1.py` of
  <https://github.com/amazon-braket/amazon-braket-schemas-python>, whose `lattice.area` has a
  `width` and a `height`, the "largest allowed difference between x coordinates of any two
  sites" and the same in y, and whose `lattice.geometry` has `spacingVerticalMin`, the
  "minimum spacing between any two rows in the lattice", and `positionResolution`, the
  "resolution with which site positions can be specified". Aquila's values of both,
  `0.000004` and `1E-8` m, are those its device properties return, as printed by
  `examples/analog_hamiltonian_simulation/01_Introduction_to_Aquila.ipynb` of
  <https://github.com/amazon-braket/amazon-braket-examples> (`1E-7` m in that notebook until
  February 2024, `1E-8` m from April 2024). The same notebook prints the global drive's
  `rabiFrequencySlewRateMax`, `2.5E14` rad/s² until February 2024 and `4E14` rad/s² from
  April 2024, and its `timeDeltaMin`, `5E-8` s (see "Constant pulse" under
  [Hardware realism](#hardware-realism)). `AtomArrangement.discretize`
  (`src/braket/ahs/atom_arrangement.py` of
  <https://github.com/amazon-braket/amazon-braket-sdk-python>) rounds "all site coordinates
  to the closest multiple of the resolution";
  and Komar, Bylinskii, Becker & Lin (2024), "Local detuning now available on QuEra's Aquila
  device with Braket Direct", *AWS Quantum Technologies Blog*, 17 April 2024.
- AWS (accessed 2026-12-04), "Explore Experimental Capabilities", *Amazon Braket Developer Guide*,
  <https://docs.aws.amazon.com/braket/latest/developerguide/braket-experimental-capabilities.html>,
  section *Access to local detuning on QuEra Aquila*; Aquila's `rydberg.rydbergLocal`
  (`detuningRange` `[−1.25e8, 0]` rad/s, `detuningSlewRateMax` `2.5e15` rad/s²,
  `siteCoefficientRange` `[0, 1]`, `timeDeltaMin` `5E-8` s, `timeResolution` `1E-9` s) as
  printed by the Braket examples' `01_Introduction_to_Aquila.ipynb`.
- Bernien, Schwartz, Keesling, Levine, Omran, Pichler, Choi, Zibrov, Endres, Greiner, Vuletić
  & Lukin (2017), "Probing many-body dynamics on a 51-atom quantum simulator", *Nature* 551,
  579–584, doi:10.1038/nature24622, arXiv:1707.04344.
- Beterov, Ryabtsev, Tretyakov & Entin (2009), "Quasiclassical calculations of
  blackbody-radiation-induced depopulation rates and effective lifetimes of Rydberg nS, nP,
  and nD alkali-metal atoms with n ≤ 80", *Physical Review A* 79, 052504,
  doi:10.1103/PhysRevA.79.052504.
- Kornjača, Hu, Zhao, Wurtz, Weinberg, Hamdan, Zhdanov, Cantu, Zhou, Bravo et al. (2024),
  "Large-scale quantum reservoir learning with an analog quantum computer",
  arXiv:2407.02553, version v1 of 2 July 2024 (53 authors; checked for
  [Quantum reservoir learning](#quantum-reservoir-learning)).
- Wurtz, Bylinskii, Braverman, Amato-Grill, Cantu, Huber, Lukin, Liu, Weinberg, Long, Wang,
  Gemelke & Keesling (2023), "Aquila: QuEra's 256-qubit neutral-atom quantum computer",
  arXiv:2306.11727.
