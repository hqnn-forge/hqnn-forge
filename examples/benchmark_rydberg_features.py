"""
examples/benchmark_rydberg_features.py
======================================
Do the interactions of a Rydberg feature map add anything a head can use?
The benchmark runner behind #501.

``RydbergFeatureMap`` (``docs/rydberg-model.md``) turns each sample into the
excitation probabilities of a small simulated atom array.  This script
trains small classical heads on those features, on the same features with
the interactions switched off, on the inputs themselves, and on a
gate-based feature map, and, when asked, the map's pulse itself with and
without interactions, on identical folds, and writes one JSON line per
arm, head, grid point and fold.  It produces records; it draws no
conclusion.

Arms
----
Every arm starts from the same inputs ``x ∈ (−π, π)^N`` (below), ``N`` the
number of atoms.

``A``
    ``RydbergFeatureMap`` with interactions → head.
``B``
    The same map, register, pulse and dephasing with ``interactions=False``
    → the same head.
``C``
    The inputs themselves → the same two heads: the linear one is then a
    logistic regression (with the default loss).  Its heads have the
    parameter counts of A's when A reads once and without
    ``--correlations``, because inputs and features then both have width
    ``N``; with ``--readout-times`` of ``n_t`` times A's features have width
    ``n_t · N``, with ``--correlations`` ``n_t · (N + N(N−1)/2)``, and its
    heads more parameters than C's ("Readout times" and "Pair correlations"
    below).
``D``
    ``⟨Z_i⟩`` of a frozen angle-embedding circuit of ``N`` qubits → the same
    head: the like-for-like gate-based feature map.  Its rotation angles are
    drawn once, uniformly from ``(−π, π)``, and never trained.
``D-hybrid``
    A ``HybridBinaryClassifier`` (the same circuit shape, trained end to end
    with a linear head on its ``⟨Z_i⟩``).  **Less comparable than every
    other row**: its feature map is trained, the others are fixed.  Its lines
    carry ``"feature_map_trained": true``.
``A-hybrid``
    Arm A's map with its pulse trained (#891): a ``HybridBinaryClassifier``
    with ``encoding_type="analog"`` (#902), whose
    :class:`~hqnn_forge.encoding.AnalogRydbergLayer` has arm A's register, Ω,
    ``C6`` and γ at each grid point, its piecewise-constant pulse trained
    end to end with a linear head on its ``⟨Z_i⟩``, starting from arm A's π
    pulse ("Trained pulses" below).  Like ``D-hybrid``, its feature map is
    trained and its head is the classifier's own, and its lines carry
    ``"feature_map_trained": true``.
``B-hybrid``
    The same with ``interactions=False``: arm B's map, trained.

``A-hybrid`` and ``B-hybrid`` run only when ``--arms`` names them (their
cost, "Trained pulses"); a run without them writes the lines of a run before
#891.

Heads: ``linear`` (:class:`~hqnn_forge.models.LinearClassifier`, ``d + 1``
parameters for ``d`` features) and ``mlp``
(``ClassicalBaseline(d, [hidden])``, ``hidden · (d + 2) + 1`` parameters),
each on A, B, C and D; ``hybrid``, the trained model's own, on ``D-hybrid``,
``A-hybrid`` and ``B-hybrid``.

What ``A − B`` measures, and what it does not
---------------------------------------------
**Arm B is a classical model.**  With interactions off each atom's feature
is a closed-form function of the input on that atom: at ``γ = 0``,
``f(√(1 + 3 σ(x_i)²))`` with ``f(s) = sin²(π s/2)/s²``, and with dephasing
the solution of that atom's two equations (``docs/rydberg-model.md``);
with ``--correlations`` its pair columns are products of two of these
("Pair correlations").  The difference between A and B is therefore
**what the interaction-induced mixing of inputs adds to the features**: in
A, feature ``i`` also depends on the inputs of the other atoms.  It is not
a comparison of anything "quantum" against "classical".  Arm A is itself
a classical simulation of at most a handful of atoms, and no line of the
output supports a statement about computational advantage.

**Parameter counts are recorded, not offered as proof of a fair
comparison.**  Without ``--readout-times`` and ``--correlations`` the heads
of A, B, C and D have the same count by construction.  With ``n_t`` readout
times (``n_t = 1`` without the option) and ``w`` features per readout,
``w = N``, or ``N + N(N−1)/2`` with ``--correlations``, A and B have
``d = n_t · w`` features and their heads ``d + 1`` and
``hidden · (d + 2) + 1`` parameters, against ``N + 1`` and
``hidden · (N + 2) + 1`` for C and D ("Readout times", "Pair
correlations"): at ``N = 4``, ``hidden = 8`` and one readout, 11 and 97
with the pairs against 5 and 49.  ``D-hybrid`` has
more (its circuit weights), ``A-hybrid`` and ``B-hybrid`` ``3K`` more than
a linear head (their pulse, ``n_parameters_split``), and the fixed maps
differ in what they compute before the first trainable parameter.  Every
line records its ``n_parameters`` and ``feature_dim``.

One fold, step by step
----------------------
For a dataset ``(X, y)`` and one outer fold of :func:`stratified_kfold`
(training part and test rows):

1. **Validation split.**  The training part is split once more, stratified;
   one ``validation_folds``-th is held out for early stopping and the
   threshold.
2. **Inputs.**  Every raw column is standardised with the mean and standard
   deviation of the training part (:func:`standardise_features`, so a
   column constant there up to rounding is only centred), and a
   :class:`PCANormalizer` fitted on the training part reduces the result to
   ``N`` components, each squashed to ``(−π, π)`` (``π · tanh`` of the
   standardised component).  Test rows enter neither fit.  **Component
   ``i`` is input ``i``, and input ``i`` sets the detuning of atom ``i``**,
   atom ``i`` in the order of the register's constructor: on the default
   chain the atom at ``(i · a, 0)``, so that neighbouring components sit on
   neighbouring atoms (the other geometries are under "Geometry" below).
3. **Oversampling.**  :func:`smote` on the training rows' inputs.  The
   synthetic rows are made once, in input space, so every arm trains on the
   same samples; validation and test rows are real rows only.
4. **Features.**  Each arm maps those inputs (training rows with the
   synthetic ones, validation rows, test rows) to its features, and every
   column of them is then standardised (:func:`standardise_features`) with
   its mean and standard deviation on the fold's **real training rows**:
   the training rows without the synthetic ones, never validation or test
   rows.  This is the same for A, B, C (the inputs) and D; the heads see
   the standardised matrix.  ``--no-standardise`` (``"standardise":
   false`` in ``settings``) hands them the features as the map returns
   them instead.  ``D-hybrid`` is never standardised: its inputs are the
   rotation angles of the circuit it trains, which their range
   ``(−π, π)`` is part of.  Nor are ``A-hybrid`` and ``B-hybrid``, by the
   same rule: their inputs set the local detunings ``√3 Ω σ(x_i)`` of the
   pulse they train, as in arm A ("Trained pulses").

   *Why (#518).*  Under strong dephasing every excitation probability
   tends to ½ (``docs/rydberg-model.md``, "Strong dephasing"), so the
   features of all samples shrink towards one point.  With exact
   expectation values that is a change of scale only, which a head could
   undo with larger weights, but a head trained with Adam from the fixed
   search space does not get there within its epochs: without this step a
   score falls with ``γ/Ω`` because of the optimiser, not because the
   features carry less.  Standardised, a matrix ``a_j + ε_j F[·, j]`` gives
   the same input to the head for every ``ε_j > 0``, so the scores do not
   depend on the scale of a collapse; **with exact features the collapse
   then shows only through ``--shots``** (whether a small difference is
   resolvable is a question about the measurement) and in the
   ``separation`` distances, which stay on the unstandardised features
   (below).  Arms whose features have different ranges (``[0, 1]``,
   ``[−1, 1]``, ``(−π, π)``) are compared on one scale as well.
5. **Tuning** (below), then **training** with :func:`train_model`: Adam,
   the loss of ``--loss``, MCC early stopping on the validation rows.
6. **Scoring.**  The threshold is the one that maximises MCC on the
   validation rows at the best epoch, applied unchanged to the test rows
   for ``mcc``; ``pr_auc`` is threshold-free.

Steps 5 and 6 are those of ``run_benchmark``: :func:`fit_and_score` trains
and scores every trial and every final fit through
:func:`hqnn_forge.benchmark.fit_and_predict`, the function behind every
model ``run_benchmark`` trains.

The outer folds, the validation split, the SMOTE draw, the initialisation
seed, the batch order and the tuning seed belong to the fold, not to the
arm: every line of a fold records the same row indices and seeds.

The grid
--------
A grid point is ``(V/Ω, γ/Ω)`` at a fixed pulse area ``ΩT`` (default π,
``--omega-t``, "Readout times" below); ``--v-over-omega`` and
``--gamma-over-omega`` list the values and the grid is their product.  The
default γ list starts with ``γ = 0``, the noiseless map.

* **``V/Ω`` is set through the spacing.**  The nearest-neighbour interaction
  of a chain at spacing ``a`` is ``V = C6/a⁶``, and the blockade radius
  ``R_b = (C6/Ω)^(1/6)`` is the distance with ``V = Ω``, so

  ::

      V/Ω = (R_b/a)⁶,        a = R_b · (V/Ω)^(−1/6)        [µm]

  (:func:`spacing`).  The full ``1/r⁶`` tail is kept.  ``V`` is the
  nearest-neighbour interaction in every geometry (below), so ``a`` is the
  same function of ``V/Ω`` in all three.
* **``γ/Ω``** is the dephasing rate of the collapse operators ``√γ n_i`` in
  units of Ω: ``γ = (γ/Ω) · Ω`` rad/µs.
* **Solver steps.**  With ``γ > 0`` the Lindblad solver needs an explicit
  step count and has no default (#507).  ``--n-steps`` (default 200) is
  passed to every map and recorded in its config.  It is the count over the
  whole pulse, ``T = ΩT/Ω``, so its step ``T/n_steps`` grows with ``ΩT`` (*A
  longer pulse* under "Readout times").  At ``ΩT = π``, 200 steps
  left the features within ``2.8e-6`` of a reference at ``γ = Ω`` and within
  ``1.0e-4`` at ``γ = 10 Ω`` (#507); the error grows about as ``γ²``, so
  raise the count for larger rates.  With ``γ = 0`` the evolution is exact
  and the count is not used.  A ramped drive keeps the count on every
  segment longer than ``T/2``, its plateau when ``t_ramp < T/2``, and takes
  fewer steps on the shorter ones (#782), and the check of 200 for the
  ramped and jittered maps is under *Step counts* in "Device realism".
* **Arms C and D have no grid.**  They are run once per fold, with ``null``
  in the grid fields.  Arm B does not depend on ``V/Ω`` (its Hamiltonian has
  no interaction term): its non-interacting features are computed once per
  dephasing rate and fold and reused across the interaction grid, so every
  A line has its B line.  Nor does it depend on the geometry: each feature
  is a function of its own atom's input only (a pair column of
  ``--correlations``, of its two atoms' inputs; "Pair correlations"),
  wherever the atom sits, so B is computed at the first geometry and
  ``V/Ω`` of the run and reused for every other (``reused_from_geometry``),
  never recomputed per geometry, as long as the label is the same: the
  positive control's follows the geometry, so B is trained per label there
  (below).
* **``A-hybrid`` and ``B-hybrid`` follow arm A's grid** ("Trained pulses"):
  each grid point and geometry of A has its ``A-hybrid`` line, and
  ``B-hybrid``, whose layer has no interaction term and so does not see
  the positions, is trained once per dephasing rate and fold and reused
  across ``V/Ω`` and the geometries as B is.

Geometry
--------
``--geometry`` lists one or more of :data:`GEOMETRIES`; every geometry is
run over the whole ``(V/Ω, γ/Ω)`` grid, geometry varying slowest.  The
default is ``chain`` alone, the geometry of every run before #733, and a
chain map's cache entry has the same key as before (below).

**``V/Ω`` means the same in every geometry**: ``V = C6/a⁶`` is the
interaction of the nearest neighbours, all at the spacing ``a`` of
:func:`spacing`, and no pair is closer.  **Component ``i`` goes to atom
``i`` in the order of the constructor** (:func:`atom_register`).  What
changes is how many neighbours an atom has, which components they hold,
and how far the next-nearest pairs are:

``chain`` (:meth:`~hqnn_forge.rydberg.AtomRegister.chain`)
    Atom ``i`` at ``(i · a, 0)``.  Neighbours: components ``i ± 1``, one at
    each end, two inside.  Next-nearest: ``i ± 2`` at ``2a``, ``V/64``.
``ring`` (:meth:`~hqnn_forge.rydberg.AtomRegister.ring`)
    The corners of a regular ``N``-gon of side ``a``, counterclockwise.
    Neighbours: ``i ± 1`` modulo ``N``, two for every atom, so components
    ``0`` and ``N − 1`` are neighbours as well.  Atoms ``k`` steps apart are
    the chord ``a · sin(πk/N)/sin(π/N)`` apart; the next-nearest, ``k = 2``,
    at ``2a cos(π/N)``, with ``V/(2 cos(π/N))⁶``: ``√2 a`` and ``V/8`` for
    ``N = 4`` (the square's diagonals), ``√3 a`` and ``V/27`` for ``N = 6``.
    ``N >= 3``: a ring of two atoms is a chain.
``grid`` (:meth:`~hqnn_forge.rydberg.AtomRegister.grid`)
    ``rows × cols`` atoms on a square lattice, row-major: component
    ``k = r · cols + c`` on the atom at ``(c · a, r · a)``.  Neighbours:
    ``k ± 1`` in the same row and ``k ± cols``, two to four per atom; the
    components ``k`` and ``k + 1`` at the end of one row and the start of
    the next are not neighbours.  Next-nearest: the diagonals at ``√2 a``,
    ``V/8``.  The shape is :func:`grid_shape`: ``--grid-cols`` columns, or
    by default the most nearly square shape with ``rows <= cols``
    (``2 × 2`` for 4 atoms, ``2 × 3`` for 6); a column count that does not
    divide ``N``, or a shape with a single row or column (a chain), is
    refused.

**The positive control's label follows the geometry** (#738): it is the
sign of the sum of ``z_j z_k`` over the nearest-neighbour bonds of the
run's geometry, :func:`control_bonds`, so it asks for exactly the products
the interactions of that geometry form.  The chain's bonds are
``(i, i + 1)`` and its label is the one from before ``--geometry``,
sample by sample, so chain results stay comparable with earlier ones; the
inputs do not depend on the geometry, only the label does.  **A run of
several geometries runs the control once per geometry** (#741): a ring and
a chain label the same inputs differently, and the outer folds are
stratified on the label, so every arm, B, C and D included, is trained per
label.  Each label is run as a run of that one geometry would run it (same
``data_seed`` and inputs, same seeds, its own folds) and writes the same
lines but for ``settings``, which is the run's; ``label_bonds`` tells the
labels apart.  B is shared across the geometries of a UCI dataset only,
whose label does not depend on the geometry.

Units: ħ = 1, angular frequencies (Ω, γ, ``C6/r⁶``) in rad/µs, lengths in
µm, times in µs; inputs and features are dimensionless.

Measurement
-----------
By default every feature is an exact expectation value
(``"measurement": "exact"``).  With ``--shots S`` the features of A, B and D
are estimated from ``S`` sampled bitstrings per sample
(``"measurement": "shots"``).  ``D-hybrid``, ``A-hybrid`` and ``B-hybrid``
are always trained and scored on exact expectation values, and arm C has
nothing to measure.

**Every feature matrix draws from a shot stream of its own** (#523).  A
matrix is what one fetch from the feature cache returns: the features of one
arm at one grid point and geometry for the rows of one fold, or of one
tuning fold (its training rows with the synthetic ones, its validation rows
and, for a fold, its test rows, stacked into one input matrix).  Its
generator is seeded with
(:func:`shot_stream_seed`)::

    seed = int.from_bytes(sha256(json({"config": config,
                                       "inputs": inputs_sha256}))[:4], "big")

``config`` is the matrix's ``Representation.config``, which holds the map's
``get_config()`` (or arm D's circuit settings), ``shots``, the run's
``shot_seed`` (:func:`run_seeds`) and ``"shot_stream": "per-matrix"``;
``inputs_sha256`` is the SHA-256 over the shape and float64 bytes of the
input matrix (:func:`inputs_sha256`, the ``X`` half of the data fingerprint,
without the labels); ``json`` is the canonical text of :func:`cache_key`;
and the first four bytes of the digest, big-endian, are the seed.  Arms A
and B seed a ``torch.Generator`` with it for
:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.transform`; arm D builds its
circuit per matrix on a ``default.qubit`` device seeded with it.  So:

* **folds and tuning folds** have their own streams (their inputs differ);
* **grid points and geometries** have their own streams (the config
  differs);
* **arms A and B** have their own streams at the same grid point and fold
  (the ``interactions`` flag differs), and so does arm D;
* **the same matrix** (the same inputs under the same config) is drawn from
  the same stream wherever and whenever it is computed: by another head, on
  a cache miss, in a repeated or a resumed run, in any order.  An arm B line
  reused at another ``V/Ω`` or geometry carries the features, and so the
  draws, of the line it was reused from.

The features of a matrix are thus a function of its inputs and its config
alone, ``shot_seed`` included, which is what the cache key already says;
the labels do not enter.

*Why.*  Before #523 every matrix of A and B was drawn from the start of the
one ``shot_seed`` stream, so row ``r`` of any two of them consumed the same
uniforms: common random numbers across arms, grid points and folds.

* **Across folds** that is wrong for this script's statistics.  The fold
  spread of :func:`summarise`, the intervals and the paired Wilcoxon tests
  over folds of ``examples/summarise_rydberg_benchmark.py`` treat the folds
  as separate units; with one shot-noise realisation shared by all of them
  the spread leaves out the part of the shot noise they share and
  understates it.
* **Across grid points** the same holds for a trend over ``V/Ω`` or ``γ/Ω``
  and for the Spearman correlation across grid points of the *Mechanism*
  tables.
* **A against B on one fold.**  Common draws would reduce the variance of
  the paired difference ``A − B`` and are defensible on their own.  They
  are not possible here without breaking one of the two rules above: arm B
  is computed once per ``γ/Ω`` and fold and reused across ``V/Ω`` and the
  geometries (*The grid*), so it could share draws with arm A at the first
  ``V/Ω`` only, unless arm A shared one stream across ``V/Ω`` too.  ``A −
  B`` would then carry less shot noise at the first ``V/Ω`` than at the
  others, and its trend over ``V/Ω`` would mix any effect with that change
  of variance.  Arms A and B therefore get their own streams as well; each
  paired difference then holds the shot noise of both arms in full (the
  sum of their variances, with no covariance to subtract), so its variance
  is larger than common draws would give and the paired test over folds
  has less power; the folds stay independent units, so it remains valid.

The seed has 32 bits, as the script's other seeds: a ``torch.Generator``
uses only the low 32 bits of its seed (two seeds that differ above them
give the same stream), so a wider one would only seem to give more
streams.  Two different matrices of a run therefore share a seed with a
probability of about ``n²/2³³`` for ``n`` matrices (about 2e-4 for the
roughly 1,300 matrices of a default 10-fold run with tuning); such a pair
would draw coupled, not equal, estimates, since their probabilities differ.

Each line records the seed of its fold's matrix as ``shot_stream_seed`` and
those of its tuning folds' matrices as ``tuning["shot_stream_seeds"]``
(``null`` for exact features, arm C and ``D-hybrid``), so a line's features
can be drawn again as ``transform(inputs, shots=S,
generator=torch.Generator().manual_seed(shot_stream_seed))``.  A line with
shots written before #523 records neither, and its ``feature_map`` has no
``shot_stream``: its arms A and B were drawn from the start of the
``shot_seed`` stream itself, arm D from a device seeded with ``shot_seed``
for every matrix, so its fold spread understates the shot noise as above.
Such lines are still read and summarised as before, but not pooled with
lines measured otherwise (#763): :func:`summarise` and
``examples/summarise_rydberg_benchmark.py`` refuse a row whose lines differ
in ``(measurement, shots, feature_map["shot_stream"])``
(:func:`feature_measurement`), such as a shots line from before #523 and
one since, or an exact line and a shots line, read together.

Device realism
--------------
By default every map is the idealised model of ``docs/rydberg-model.md``: a
square pulse, a free detuning per atom, fixed positions and a readout
without error.  Each idealisation that its *Hardware realism* table names a
model for has an option here, every one off by default (#775).  The
formulas are the model page's and are only referred to:

``--readout-error P01 P10`` (``Settings.readout_error``)
    Every atom read through the confusion matrix ``[[1 − p01, p01], [p10,
    1 − p10]]`` (*Readout*): ``p01`` = P(read ``r`` | ``g``), ``p10`` =
    P(read ``g`` | ``r``), independently per atom, so the exact features
    become ``⟨n̂_i⟩ = p01 + c ⟨n_i⟩``, ``c = 1 − p01 − p10``, and with
    ``--shots`` every bit of every shot is flipped after the bitstrings are
    drawn.  The error acts before the standardisation of step 4, as on a
    device.  With exact features it maps each column of ``⟨n_i⟩`` to
    ``a + c F[·, j]`` with ``c > 0`` (``p01 + p10 < 1``, as for any
    device), which that step removes (*Why (#518)*): with
    ``--standardise``, the default, the heads of A, B and D get the same
    input with and without the error, to rounding.  Their scores then
    show the error only with ``--shots``, whose spread
    ``√(F̂(1 − F̂)/S)`` it changes against the contrast ``c``; without
    shots it shows only in the ``separation`` distances.  **Not so for the
    pair columns of ``--correlations``**: a pair is read as ``p01² + p01 c
    (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩`` ("Pair correlations"), an affine map
    of the whole block but not of the column alone, so step 4 leaves the
    error in it, and with the option the exact scores of A and B can show
    it.
``--position-jitter σ --jitter-samples K``
    Each coordinate of each atom displaced by an independent ``N(0, σ²)``
    (σ in µm) in ``K`` registers drawn once, when the map is built, from
    :func:`jitter_seed`; the features are read from the mixture
    ``ρ̄ = (1/K) Σ_k ρ_k(T)``, the detection error after it (*Geometry*).
    ``K`` has no default, as in the library, and is refused without σ (and
    without ``--detuning-jitter``, ``--global-rabi-jitter`` and
    ``--global-detuning-jitter``).
``--detuning-jitter σ_Δ --jitter-samples K`` (#889)
    An offset ``σ_Δ w_ki`` (rad/µs, ``w_ki`` standard normal) added to the
    detuning of atom ``i`` in each of the same ``K`` realisations, drawn
    from :func:`jitter_seed`: a Doppler shift, fixed within a shot and random
    between shots, averaged into ``ρ̄`` as the positions are (*Detuning
    offsets and Rabi-frequency spread*).  With ``--position-jitter`` too,
    realisation ``k`` has both, so the cost stays ``K`` evolutions.
``--rabi-spread s`` (#889)
    Atom ``i`` driven at ``Ω (1 + s u_i)``, ``u_i`` standard normal, one
    static pattern drawn from :func:`jitter_seed`, the same in every shot,
    realisation, grid point and fold: the spread of Ω over the array, which
    the sources describe as fixed (*Detuning offsets and Rabi-frequency
    spread*).  It takes no ``K``.
``--global-rabi-jitter s_g --jitter-samples K`` (#896)
    Every atom of realisation ``k`` driven at ``Ω (1 + s u_i)(1 + s_g g_k)``,
    ``g_k`` standard normal, one factor for the whole array in each of the
    same ``K`` realisations, drawn from :func:`jitter_seed` after the other
    draws: the global Rabi frequency, fixed within a shot and random between
    shots, averaged into ``ρ̄`` (*Global shot-to-shot fluctuations*).
``--global-detuning-jitter σ_c --jitter-samples K`` (#905)
    Every atom of realisation ``k`` detuned by ``Δ_i + σ_Δ w_ki + σ_c c_k``
    (rad/µs), ``c_k`` standard normal, one offset for the whole array in
    each of the same ``K`` realisations, drawn from :func:`jitter_seed` last,
    after the global factors: the laser's share of the shot-to-shot detuning,
    common to the atoms, beside ``--detuning-jitter``'s share of each atom
    (*Global shot-to-shot fluctuations*).  Atom ``i``'s offset
    ``σ_Δ w_ki + σ_c c_k`` is normal with variance ``σ_Δ² + σ_c²``, and two
    atoms' offsets have the covariance ``σ_c²``.  Without interactions every
    ``⟨n_i⟩`` has the same average for any split of one variance; the pair
    columns of ``--correlations`` and arm A's interacting map do not, and
    those are what A − B compares.  **Bracketing the split.**  No source
    splits Aquila's 0.18 rad/µs between the laser and each atom's Doppler
    shift, so ``--device aquila`` draws all of it per atom and refuses this
    option ("Device realism").  A run that measures how much its results
    depend on the split passes the preset's values without ``--device``,
    with ``--detuning-jitter √(0.18² − σ_c²)`` beside
    ``--global-detuning-jitter σ_c``, so that each atom's RMS stays the
    datasheet's, and its own ``--levels`` and ``--jitter-samples``.  Three
    points bracket it:

    * ``σ_c = 0``, all per atom: ``--device aquila`` itself;
    * ``σ_c = 0.18/√2 ≈ 0.127`` rad/µs, equal shares: ``--readout-error
      0.01 0.08 --position-jitter 0.2 --detuning-jitter 0.12728
      --global-detuning-jitter 0.12728 --rabi-spread 0.02
      --global-rabi-jitter 0.008 --detuning-spread 0.37 --encoding
      global-drive --t-ramp 0.05 --n-ramp-segments 32 --shots 100`` (the
      preset's ``t_ramp`` at every ``Ω <= 15.8`` rad/µs);
    * ``σ_c = 0.18`` rad/µs, all common: the same with ``--detuning-jitter
      0 --global-detuning-jitter 0.18``.

    Such a run is not refused at the device's limits, but those are bounds
    on what it programs (Ω, ``Δ_local``, the times, the register), which
    the split does not change, and its lines still record
    ``device_violations`` and ``register_violations`` ("Device limits").
``--detuning-spread σ_s`` (#897)
    Atom ``i`` detuned by ``Δ_i + σ_s v_i`` (rad/µs), ``v_i`` standard
    normal, one static pattern drawn from :func:`jitter_seed` right after
    the Rabi-frequency pattern, the same in every shot, realisation, grid
    point and fold: the spread of Δ over the array, which the source
    describes as fixed (*Detuning spread*).  It takes no ``K``, and like
    ``--rabi-spread``'s pattern it depends on the seed and ``N`` alone, not
    on ``--jitter-samples`` or the other options (#907).
``--global-detuning-offset δ`` (#906)
    Every atom detuned by ``Δ_i + δ`` (rad/µs, either sign), on top of the
    offsets above: one fixed ``δ`` in every shot, realisation, segment, grid
    point and fold, the systematic error of the global detuning, which
    Aquila's datasheet gives as 0.63 rad/µs and no sign (*Detuning spread*).
    ``δ`` has the sign of Δ: ``δ > 0`` moves every atom of the one-signed
    encodings away from resonance, ``δ < 0`` towards it and through it for
    the atoms below ``−δ``.  It draws nothing, so it takes no ``K`` and no
    seed and adds no solver run.  **Bracketing the error.**  No source gives
    its sign, so no preset sets it: ``--device aquila`` sets it to 0 and
    refuses this option ("Device realism").  A run that measures how much
    its results depend on it passes the preset's values without
    ``--device``, with its own ``--levels`` and ``--jitter-samples``, at the
    two ends of the bracket:

    * ``δ = +0.63`` rad/µs: ``--readout-error 0.01 0.08 --position-jitter
      0.2 --detuning-jitter 0.18 --rabi-spread 0.02 --global-rabi-jitter
      0.008 --detuning-spread 0.37 --encoding global-drive --t-ramp 0.05
      --n-ramp-segments 32 --shots 100 --global-detuning-offset 0.63`` (the
      preset's ``t_ramp`` at every ``Ω <= 15.8`` rad/µs);
    * ``δ = −0.63`` rad/µs: the same with ``--global-detuning-offset -0.63``.

    ``δ = 0`` is ``--device aquila`` itself.  Such a run is not refused at
    the device's limits, but those are bounds on what it programs (Ω,
    ``Δ_local``, the times, the register), which ``δ``, the device's
    deviation from the program, does not change, and its lines still record
    ``device_violations`` and ``register_violations`` ("Device limits").
``--encoding global-drive --levels L --t-ramp τ [--n-ramp-segments n]``
    ``Δ_i = Δ_local · h_i``, ``h_i = round(σ(x_i)(L − 1))/(L − 1)``,
    ``Δ_local = √3 Ω`` (*Encoding*), under a global trapezoid ``Ω(t)``
    with edges of ``τ`` µs that keeps the pulse area ``ΩT`` over
    ``T + τ``, each edge evolved as ``n`` midpoint segments with an error
    of second order in ``1/n`` (*Pulse*); :func:`pulse_encoding`.
    ``--levels`` has no default, as in the library: the device's pattern
    resolution was never verified, so a run states it, ``continuous``
    (``h_i = σ(x_i)``) included.  ``--t-ramp`` has none either (0 is the
    square pulse).  ``--levels continuous --t-ramp 0`` gives the square
    pulse's features bit for bit.

Each option is part of the map's ``get_config()``, so of ``feature_map`` and
the cache key: realistic and ideal entries never collide.  **A run without
any of them writes the lines, features and cache keys of a run before
#775**: the map's config already recorded ``readout_error``,
``position_jitter``, ``jitter_samples`` and ``jitter_seed`` with their
defaults, arm D's records ``readout_error`` only with one, and ``seeds``
records ``jitter_seed`` only with jitter.  ``settings`` gains the new fields,
at their defaults.  The same holds for the two options of #889: the map's
config records ``detuning_jitter`` and ``rabi_spread`` only when they are
above 0, so a run without them, ``--position-jitter`` runs included, keeps
the features and cache keys it had (the displacements are still the first
draw from the seed); every line's ``settings`` records both, at ``0.0``
without them.  A run under ``--device aquila`` from before #889 does not:
the preset sets both options now, so its maps have other configs, cache
keys and displacements (the Rabi-frequency pattern is drawn first).  So
does ``--global-rabi-jitter`` (#896): recorded in the config only when on,
and in every line's ``settings``, ``0.0`` without it.  A run under
``--device aquila`` from before #896 gets other configs and cache keys, as
the preset sets it now; its pattern, displacements and offsets stay those of
#889, since the global factors are drawn after them.  So does
``--detuning-spread`` (#897): recorded in the config only when on, and in
every line's ``settings``, ``0.0`` without it.  A run under ``--device
aquila`` from before #897 gets other features, configs and cache keys, as
the preset sets it now; its Rabi-frequency pattern stays that of #896, and
its displacements, offsets and global factors are others, since the
detuning pattern is drawn right after the Rabi-frequency pattern and before
them (#907).  So does ``--global-detuning-jitter`` (#905): recorded in the
config only when on, and in every line's ``settings``, ``0.0`` without it.
A run under ``--device aquila`` keeps its lines, configs and cache keys:
the preset sets it to ``0.0``, which the map neither draws for nor records,
and ``settings`` gains the field at ``0.0``, as for every option above.
So does ``--global-detuning-offset`` (#906): recorded in the config only
when it is not 0, and in every line's ``settings``, ``0.0`` without it; it
draws nothing, so a run with it draws what the run without it draws, and a
run under ``--device aquila``, which sets it to ``0.0``, keeps its lines,
configs and cache keys as for #905.  A line's ``evolution_time_us`` is the
whole pulse, ``T + t_ramp`` with a ramp.

**Arm B keeps its definition**: the map of arm A with the same encoding,
detection error and jitter (the jitter seed included), and
``interactions=False`` (:func:`feature_map`).  Its reuse across ``V/Ω`` and
the geometries (*The grid*) rests on each of its features depending on its
own atom's input alone (a pair column of ``--correlations`` on its two
atoms' inputs, "Pair correlations"), which still holds:

* *The drive and the levels act on each atom alone.*  Without interactions
  each segment of the drive has ``H_k = Σ_i (Ω_k/2 X_i − Δ_i n_i)``, a sum
  of single-atom terms: ``Ω_k`` is the drive's, the same for every atom and
  sample, and ``Δ_i = Δ_local h_i(x_i)`` depends on input ``i`` only, since
  the levels quantise each input on its own.  The dephasing
  ``Σ_i D[√γ n_i]`` is a sum of single-atom terms too.  So each segment's
  generator is a sum of commuting single-atom generators and keeps a
  product state a product: from ``|g…g⟩``, ``ρ(T) = ⊗_i ρ_i(T)`` through
  the whole chain of segments, and so for the splitting of ``evolve``, both
  of whose factors are products over the atoms.  ``⟨n_i⟩`` is therefore a
  function of ``x_i``, the drive and γ only.
* *Jitter has no effect without interactions.*  The positions enter the
  Hamiltonian only through ``V_ij n_i n_j``, which arm B does not have:
  every displaced register gives the same matrix, and the library evolves
  the register once, bit for bit the map without jitter.
* *The detuning offsets and the Rabi-frequency pattern act on each atom
  alone* (#889).  Without interactions realisation ``k`` has
  ``H_k = Σ_i (Ω (1 + s u_i)/2 X_i − (Δ_i + σ_Δ w_ki) n_i)``, a sum of
  single-atom terms, so ``⟨n_i⟩`` of each realisation, and their mean, is a
  function of ``x_i``, ``w_ki`` and ``u_i`` only.  The draws depend on the
  seed, ``K`` and ``N`` alone, not on the positions, and the displacements
  are drawn without interactions too, so arm B's offsets are arm A's.
  The global factor of ``--global-rabi-jitter`` (#896) scales every
  ``Ω (1 + s u_i)`` of a realisation alike, which keeps ``H_k`` a sum of
  single-atom terms, and is drawn after the offsets, so it is arm A's too.
  So are the static offsets of ``--detuning-spread`` (#897): ``σ_s v_i``
  adds to atom ``i``'s detuning alone, and ``v`` is drawn before the
  displacements, from the seed and ``N`` alone.  So is the common offset
  of ``--global-detuning-jitter`` (#905): ``σ_c c_k`` adds to each atom's
  detuning, a single-atom term for each, and ``c`` is drawn last, after the
  same draws of the same seed, ``K`` and ``N``, so it is arm A's too.
  So is the fixed offset of ``--global-detuning-offset`` (#906): ``δ``
  adds to each atom's detuning, a single-atom term for each, and is a
  number of the run, not a draw.
* *The detection error acts per atom*: ``p01 + c ⟨n_i⟩`` is a function of
  ``⟨n_i⟩`` alone.

So B's features do not depend on ``V/Ω`` or the geometry, and B is still
computed once per ``γ/Ω`` and fold; with ``--shots`` a reused line carries
the draws of its source ("Measurement").

**Arm D reads through the same detection error** (decided here).  Its
``⟨Z_i⟩`` are read with ``hqnn_forge.noise.apply_readout_error`` and the run's
``(p01, p10)`` (the frozen circuit runs in eval mode, where the layer's own
``readout_error`` would not act): ``⟨Z⟩ → c ⟨Z⟩ + (p10 − p01)``, which for
``n = (1 − Z)/2`` is ``⟨n̂⟩ = p01 + c ⟨n⟩``, the model of A and B, bit 1 the
excited state in both; with ``--shots`` every shot is flipped, from the
device's generator, seeded with the matrix's stream.  Why: "Measurement"
compares A, B and D on one measurement (with ``--shots`` all three are
sampled), and D is the like-for-like gate-based map; exact D beside A and B
read through the error would credit D with a cleaner readout, and an A − D
or D − C difference would mix the maps with the measurement.  D records
``readout_error`` in its config only with the option.  ``D-hybrid`` stays
exact, as it does with ``--shots`` (it trains its map end to end), and arm
C has nothing to measure.

**The jitter seed** is a fourth seed of the run, :func:`jitter_seed`: one
for every map, so A and B share it at every grid point, also where B is
reused.  The ``K`` displacement patterns (and detuning offsets, global
factors and common offsets) are therefore common to the grid points and
the folds of a run, and the Monte
Carlo error of ``ρ̄`` (of order ``1/√K``) is common to them as well and not
in the fold spread; ``K``, not the folds, controls it.  So are the
Rabi-frequency pattern of ``--rabi-spread`` and the detuning pattern of
``--detuning-spread``: a run is one device, and another ``--seed`` is
another; ``--jitter-samples`` and the other options do not change it, since
both patterns are drawn first (#907).  It is recorded in ``seeds["jitter_seed"]`` and in
``feature_map["config"]["jitter_seed"]``.

**Device limits.**  Every map of a global drive is checked with
``device_violations(AQUILA_LIMITS)`` (``Ω``, ``max |Δ_i| = Δ_local``,
``T + t_ramp``, the slope ``Ω/t_ramp``, and the edges ``t_ramp`` and a
plateau ``T − t_ramp`` other than 0 against the 0.05 µs between two
waveform points, #836), and its ``feature_map`` records
the list as ``device_violations``, empty when compatible.  Without
``--device`` a run outside the limits is simulated as given.  A square pulse
records no list (decided in #781), so its config, and with it a default
run's cache keys and shot streams, is the one from before: the list would be
the same at every Ω within the device's other bounds, and never empty.  The
square pulse is the global drive
with ``levels`` continuous and ``t_ramp = 0`` (their features agree bit for
bit), and that drive's slope ``Ω/t_ramp`` is infinite over edges of 0 µs, so
its list always holds ``omega_slew_max`` and ``min_time_step``; its other
entries follow from the line's ``omega`` and ``omega_t`` (``Δ_max = √3 Ω``,
``T = ΩT/Ω``).  A run that wants the
list recorded for the ideal pulse runs ``--encoding global-drive --levels
continuous --t-ramp 0``, which has the same features under cache entries of
its own.

**Register limits** (#783).  Next to it each such ``feature_map`` records
``register_violations``, the map's register checked with
``AtomRegister.device_violations(AQUILA_LIMITS)``: sites at least
``min_spacing = 4`` µm apart, within ``region = (75, 76)`` µm, the
largest difference of the ``x`` and of the ``y`` coordinates of two atoms,
and in rows ``min_row_spacing = 4`` µm apart (#794), a row being the atoms
whose ``y`` are equal at Aquila's ``position_resolution`` of 0.01 µm
(*Hardware realism* in ``docs/rydberg-model.md``).  The check is of the
**nominal positions**, the register of :func:`atom_register`, never of the
displaced registers of ``--position-jitter``: the device's bounds are on the
sites a program asks for, and the 0.2 µm spread about them is the device's
own, not a setting of the run.  At ``V/Ω = 100`` the nearest neighbours are
4.03 µm apart and keep the bound, although a realisation can bring a pair
closer than 4 µm, as the device itself would.  On the default grid the
chain and the grid pass: ``a = R_b (V/Ω)^(−1/6) >= 4.03`` µm is the closest
pair of each shape, the widest register, the chain of 4, is ``3a <= 38.3``
µm long, the chain is one row and the grid's rows are ``a`` apart.  The
bounds give way at ``V/Ω > (R_b/4)⁶ = 105.3`` at the reference Ω, and for a
row of 6 below ``(R_b/15)⁶ = 0.0379``.  The ring of 4, a square on a
corner, has rows ``a/√2`` apart, under 4 µm from
``V/Ω = (R_b/(4√2))⁶ = 13.2`` on, so the preset refuses it at ``V/Ω = 30``
and 100; the ring of 6 has rows ``a√3/2`` apart and gives way above
``(R_b √3/8)⁶ = 44.4``.  The preset refuses the ring as :func:`atom_register`
builds it and does not turn it onto rows (#797).  Turned by 45° the square
stands on a side, the 2 × 2 grid's square with its atoms in another order,
which ``--geometry grid`` already runs.  A turn under the preset alone would
give a ring line another ``register``, cache key and jitter realisation than
the same grid point without ``--device``.

**The Aquila preset**, ``--device aquila`` (:func:`device_preset`), sets
every value the model page documents for the device: the detection error
``(0.01, 0.08)``; ``σ = 0.2`` µm; ``σ_Δ = 0.18`` rad/µs and ``s = 0.02``
(#889); ``s_g = 0.008`` (#896); ``σ_s = 0.37`` rad/µs (#897); ``σ_c = 0``,
the 0.18 rad/µs all per atom (#905); ``global-drive`` with ``t_ramp`` the
longer of the edge at the slew bound, ``Ω/400`` µs rounded up to ``10⁻⁴`` µs
(:func:`ramp_at_slew_bound`), and Aquila's 0.05 µs between two waveform
points (#836), which binds at every ``Ω <= 15.8`` rad/µs: ``0.05`` µs, a
slope of 251.33 rad/µs² at the reference Ω (#838; ``Ω/250`` rounded up
before, ``0.0503`` µs there), and :data:`AQUILA_RAMP_SEGMENTS` segments per
edge; and ``--shots 100``.  An
option it sets is refused beside it.  **Why the preset sets the options of
#889** (decided there): it is defined as every value the model page
documents for the device, and the page's *Hardware realism* now documents
both, from the datasheet that gives the preset its ``σ`` and detection
error (Wurtz et al. 2023, §1.5: the RMS shot-to-shot variance in the
detuning, 0.18 rad/µs, and the RMS relative Rabi frequency inhomogeneity
over the user region, 0.02).  They add no solver run: the offsets share the
``K`` realisations the preset's position jitter already evolves, and the
pattern is static.  The datasheet does not say how much of the 0.18 rad/µs
is common to all atoms; the preset draws it per atom (*Detuning offsets and
Rabi-frequency spread* in ``docs/rydberg-model.md``).  **Why it sets
``s_g`` and not ``σ_c``** (decided in #896): the datasheet gives the RMS
relative shot-to-shot variance in the Rabi frequency, 0.008, as a row of its
own (§1.5), and Bernien et al. (2017, Supplementary §2.2) describe that
fluctuation as one of "the global Rabi frequency", so it is a documented
value of the device and the preset sets it.  It adds no solver run either:
its factors share the same ``K`` realisations.  No source gives the share
of the 0.18 rad/µs that is common to the atoms (the laser's, against each
atom's Doppler shift, §1.4), so the preset keeps drawing the 0.18 rad/µs per
atom, as before; splitting it would need a figure nobody measured.  **Why
it sets ``σ_c`` to 0 and refuses ``--global-detuning-jitter``** (decided in
#905): the preset is taken whole, and a split under its name would change
its own ``σ_Δ`` (0.18 → ``√(0.18² − σ_c²)``), so ``device: aquila`` would
no longer name one set of maps, and it would put that unmeasured figure
under the device's name.  The bracket stays one command away, without
``--device`` (``--global-detuning-jitter`` above).  **Why it sets
``σ_s``** (decided in #897): the datasheet gives the RMS detuning
inhomogeneity over the user region, 0.37 rad/µs, as a row of its own
(§1.5), from the "imperfect holography of the Rydberg lasers" that also
makes the Rabi frequency differ across the array (§1.4), so it is a
documented value of the device, of the same kind as the 0.02 the preset
already sets, and the preset sets it.  It adds no
solver run: the pattern is static.  **Why it sets ``δ`` to 0 and refuses
``--global-detuning-offset``** (decided in #906): the row after the
inhomogeneity, the 0.63 rad/µs "Systematic error in global detuning from
specified value", is common to the atoms and a fixed error of unknown sign,
not a spread (*Detuning spread* in ``docs/rydberg-model.md``), so the
source gives no value of ``δ`` to set, only its size.  It is refused beside
``--device`` as #905's option is, so a line's ``device`` always means the
preset's values; the bracket ``δ = ±0.63`` is one command away, without
``--device`` (``--global-detuning-offset`` above).  A run that wants the
preset of before #889, #896 or #897 gives its options without ``--device``,
which then does not check the device's limits.  It still requires ``--levels``, as
above, and ``--jitter-samples``: ``K`` is the number of Monte Carlo
realisations, a numerical choice like ``levels`` is a resolution nobody
verified, not a value of the device.  The pulse is the same at every grid
point (Ω, T and ``t_ramp`` are settings of the run), so a pulse that breaks
the device's limits is refused before any dataset is loaded, naming each
bound broken.  A pulse that keeps them is also checked as the SDK's
``discretize`` rounds its exported times to Aquila's 1 ns
``timeResolution`` (#857, as the readout programs are, #853), and refused,
naming Ω and the step, when two points of Ω are then less than 0.05 µs
apart: at ``Ω = π/0.2035`` rad/µs, ``T = 0.2035`` µs, the falling edge
has both ends half way between two ns and becomes 49 ns, while at the
reference Ω (``T + t_ramp = 0.3`` µs) every point is on the grid.  The
register changes with the geometry and ``V/Ω``, so the preset checks each
of those grid points (with arm A or B) and refuses the
run, also before any dataset is loaded, if a register breaks a bound,
naming every such grid point and its bounds.

**Step counts.**  Both discretisations of a preset map are held to
``tol = 1e-4``, about a hundredth of the smallest shot standard error of a
preset feature ``⟨n_i⟩``: with the detection error every one read lies in
``[p01, 1 − p10] = [0.01, 0.92]``, so ``√(F(1 − F)/100) >= 0.0099``.  A
pair column of ``--correlations`` is read in ``[p01², (1 − p10)²] =
[0.0001, 0.8464]`` ("Pair correlations"), so its error can be as small as
0.001, and ``tol`` is a tenth of that.
Measured on the default grid (a chain of 4 atoms, ``V/Ω`` 0.1 to 100),
with ``levels`` continuous and the preset's ``t_ramp`` before #838,
``0.0503`` µs, on the largest difference over ``⟨n_i⟩`` and ``⟨n_i n_j⟩``
and the inputs (the 0.05 µs edge since then: the last item of the list):

* *Segments per edge.*  At ``γ = 0`` (exact evolution, so the segments are
  the only error), on 64 random inputs in ``(−π, π)``, with and without
  ``σ = 0.2`` µm (``K = 4``), and on five inputs at the bounds of the
  pattern (``h_i`` 0 and 1) without it, ``|F_n − F_2n|`` fell by 4.0 per
  doubling from ``n = 1`` to 64, the second order of the midpoint rule, so
  the error of ``n`` segments is ``(4/3) |F_n − F_2n|``: 0.038, 9.5e-3,
  2.4e-3, 5.9e-4, 1.5e-4 and 3.7e-5 for ``n`` = 1, 2, 4, 8, 16 and 32.
  32 is the first power of two within ``tol``.
* *Solver steps.*  The default ``n_steps = 200`` is kept.  It is the
  count of the plateau; each edge segment of ``0.0503/32`` µs, in the band
  ``2^7 τ <= T < 2^8 τ``, takes ``ceil(200/128) = 2`` (*Solver steps per
  segment* in ``hqnn_forge.rydberg.feature_map``, #782).  On 14 random
  inputs in ``(−π, π)`` and two at the bounds, with 32 segments per edge
  and ``σ = 0.2`` µm (``K = 2``), at ``γ/Ω`` 0.1, 1 and 10, the features
  at 200 were off by at most 4.1e-7, 2.5e-6 and 5.6e-5 over the whole
  grid, against the Richardson value of runs at 3200 and 6400 (multiples
  of ``2^7``, so every segment doubles).  A third of ``|F_100 − F_200|``
  (one and two steps per edge segment) agreed with these within 1 %.
  With 200 steps on every segment, the rule before #782, the same
  measurement gave 6.9e-7, 3.5e-6 and 5.1e-5 (#781 had 6.8e-7, 3.5e-6 and
  5.1e-5 from its estimate), and the square pulse has 6.4e-7, 3.2e-6 and
  1.0e-4 at 200 steps (#507 has 6.7e-7, 2.8e-6 and 1.0e-4 against the
  Liouvillian).  That is within ``tol`` everywhere, so the preset uses
  200, and the two errors together stay below ``1e-4``
  (``3.7e-5 + 5.6e-5``).  ``RydbergFeatureMap.step_count(X, tol=1e-4)``,
  which runs the whole chain of 65 segments and the ``K`` registers and
  whose counts are multiples of 256 here, returned 256 at ``γ/Ω`` 0.1 and
  1 and ``V/Ω <= 3``, 512 at ``γ = 10 Ω``, and from ``V/Ω = 10`` on, its
  doubling from a starting count that resolves the interaction
  (``dt · (W + Nγ/2) <= 1/2``, ``W`` the largest spread of the energies
  over the ``K`` displaced registers and the inputs).  Re-measured at the 0.05 µs
  edge (#851) in arm A at the default ``random_state`` 0 (``--seed``), that
  is 512, 512 and 768 at ``γ/Ω`` 0.1, 1 and 10 and ``V/Ω = 10``, 1024, 1024
  and 1280 at 30, and 3328, 3328 and 3584 at 100: 512 to 3584.  From
  ``V/Ω = 10`` on the count varies with the jitter seed (:func:`jitter_seed`
  of ``random_state``), whose displacements move the atoms and with them
  ``W`` through ``V ∝ 1/r⁶``: over ``random_state`` 0 to 9 it was 512 to
  768 at ``V/Ω = 10``, 1024 to 1536 at 30 and 3072 to 5120 at 100, 512 to
  5120 in all, while up to ``V/Ω = 3`` every seed gave the counts above
  (before #889; the next item gives the counts with its options).
  **These figures hold at ``ΩT = π`` only** (decided in #810).  Runs at
  other Ω, ``ΩT`` (``--omega-t``) or rates are not covered by this check;
  ``step_count`` gives their count.  A longer pulse at 200 steps takes
  longer steps everywhere, and the square pulse's own error alone exceeds
  ``tol`` at ``5π`` and ``γ = 10 Ω`` (1.0e-3 read at the end, *A longer
  pulse* under "Readout times"), so the 200 steps checked here do not
  carry over to it.
* *The 0.05 µs edge* (#838).  At ``γ = 0`` without ``σ``, on 64 random
  inputs in ``(−π, π)`` and five at the bounds of the pattern, the error
  of ``n`` segments, ``(4/3) |F_n − F_2n|``, was 1.46e-4 at 16 and 3.66e-5
  at 32, against 1.48e-4 and 3.70e-5 at ``0.0503`` µs on the same inputs,
  so 32 is still the first power of two within ``tol``.  An edge segment of
  ``0.05/32`` µs is in the same band, ``T/τ = 160``, so every segment takes
  the step count it took before.  On 14 other random inputs in ``(−π, π)``
  and two at the bounds, with ``σ = 0.2`` µm (``K = 2``), the features at
  200 steps were off the Richardson value of 3200 and 6400 by at most
  4.1e-7, 1.9e-6 and 5.6e-5 at ``γ/Ω`` 0.1, 1 and 10 over the whole grid,
  at either edge, and ``step_count`` returned the same count at both edges
  at every grid point and in both arms, so the solver-step figures above
  hold for the 0.05 µs edge.  That is at ``random_state`` 0; over 1 to 9,
  arm A's count at ``0.0503`` µs was 256 more at one or two grid points of
  ``V/Ω >= 30`` with 1, 2, 3 and 5, and the same elsewhere (#851).
* *The options of #889.*  The preset adds ``σ_Δ = 0.18`` rad/µs and
  ``s = 0.02``, and with ``s > 0`` the Rabi-frequency pattern is the first
  draw from the seed, so the displacements of a seed are others than
  before.  Re-measured as above at the 0.05 µs edge with both options:
  the error of ``n`` segments at ``γ = 0``, with ``σ = 0.2`` µm (``K = 2``)
  and both options, on 64 random inputs in ``(−π, π)``, was 1.53e-4 at 16
  and 3.83e-5 at 32, so 32 is still the first power of two within ``tol``;
  the features at 200 steps on the 14 random inputs and two at the bounds
  were off the Richardson value of 3200 and 6400 by at most 4.3e-7,
  2.7e-6 and 5.6e-5 at ``γ/Ω`` 0.1, 1 and 10 over the whole grid (a third
  of ``|F_100 − F_200|`` gave the same to two digits), and the two errors
  together stay below ``1e-4`` (``3.83e-5 + 5.6e-5``).  ``step_count(X,
  tol=1e-4)`` in arm A at ``random_state`` 0 returned the counts above at
  every grid point; over ``random_state`` 0 to 9 it was 512 to 768 at
  ``V/Ω = 10``, 1024 to 1536 at 30 and 3072 to 4608 at 100, and up to
  ``V/Ω = 3`` the counts above at every seed.
* *The option of #896.*  The preset adds ``s_g = 0.008``, drawn after the
  options of #889, so the pattern, the displacements and the offsets of a
  seed are those of the item above.  Re-measured as there, on the same
  inputs, with ``σ = 0.2`` µm (``K = 2``) and all three options: the error
  of ``n`` segments at ``γ = 0`` was 1.52e-4 at 16 and 3.80e-5 at 32 (1.53e-4
  and 3.83e-5 with ``s_g = 0``), so 32 is still the first power of two
  within ``tol``; the features at 200 steps were off the Richardson value of
  3200 and 6400 by at most 4.5e-7, 2.8e-6 and 5.6e-5 at ``γ/Ω`` 0.1, 1 and
  10 over the whole grid (a third of ``|F_100 − F_200|`` gave the same to
  three digits), and the two errors together stay below ``1e-4``
  (``3.80e-5 + 5.57e-5``).  ``step_count(X, tol=1e-4)`` in arm A returned
  the same count as with ``s_g = 0`` at every grid point of ``γ/Ω`` 0.1, 1
  and 10 and every ``random_state`` from 0 to 9, so the counts and ranges
  of the item above hold with it.
* *The option of #897.*  The preset adds ``σ_s = 0.37`` rad/µs, drawn
  right after the Rabi-frequency pattern (#907), so the pattern of a seed
  is that of the items above and its displacements, offsets and global
  factors are others.  Re-measured with and without it, every other option
  of the preset on, ``σ = 0.2`` µm (``K = 2``) and ``--correlations``, at
  ``random_state`` 0, on inputs of ``np.random.default_rng(0)`` (other
  inputs than the items above): the error of ``n`` segments at ``γ = 0``
  over the default grid, on 64 random inputs in ``(−π, π)``, was 1.34e-4 at
  16 and 3.36e-5 at 32 (1.33e-4 and 3.34e-5 with ``σ_s = 0``), so 32 is
  still the first power of two within ``tol``; on 14 random inputs and two
  at the bounds the features at 200 steps were off the Richardson value of
  3200 and 6400 by at most 3.8e-7, 2.2e-6 and 5.12e-5 at ``γ/Ω`` 0.1, 1 and
  10 over the whole grid (3.8e-7, 2.3e-6 and 5.07e-5 with ``σ_s = 0``; a
  third of ``|F_100 − F_200|`` gave the same to three digits), and the two
  errors together stay below ``1e-4`` (``3.36e-5 + 5.12e-5``).
  ``step_count(X, tol=1e-4)`` in arm A returned the counts above at every
  grid point at ``random_state`` 0; over 0 to 9 (210 counts at ``γ/Ω`` 0.1,
  1 and 10) it was 512 to 768 at ``V/Ω = 10``, 1024 to 1536 at 30 and 3328
  to 4608 at 100, and up to ``V/Ω = 3`` the counts above at every seed.  It
  differs from the count without ``σ_s`` at 25 of the 210, all at ``V/Ω >=
  10`` and ``random_state`` 2 to 8, by 256 to 768 either way: the
  displacements of those seeds are others.

**Cost.**  Position jitter evolves arm A ``K`` times (not arm B); detuning
jitter and the global Rabi-frequency and detuning jitters evolve both arms
``K`` times, the same ``K`` realisations as the position jitter's when it is on, and the
Rabi-frequency and detuning spreads and the global detuning offset cost
nothing.  The ramp evolves
each register through ``2n + 1`` segments, 65 instead of one for the preset,
with ``n_steps`` steps on the plateau and fewer on each edge segment when
``γ > 0``: ``200 + 64 · 2 = 328`` steps for the preset instead of the square
pulse's 200, and 65 eigendecompositions instead of one.

**Not pooled.**  :func:`summarise` and ``examples/summarise_rydberg_benchmark.py``
refuse a row whose lines differ in the detection error, the jitter
(``σ`` or ``K``), the encoding, the detuning jitter, the Rabi-frequency
spread, the global Rabi-frequency jitter, the detuning spread, the global
detuning jitter or the global detuning offset (:func:`feature_realism`), as
they refuse lines measured differently.

Readout times
-------------
By default every map of arms A and B reads once, at the end of its pulse.
``--readout-times t_1 … t_n`` (``Settings.readout_times``, #805) reads it
at each of ``n_t`` times instead, in the form of
:class:`~hqnn_forge.rydberg.RydbergFeatureMap`'s ``readout_times`` (#804):
absolute times in µs from the start of the drive, strictly increasing,
``0 <= t_1 < … < t_n <= T`` (``T + t_ramp`` with a ramped drive, the line's
``evolution_time_us``), and with a ramp ``t_1 >= 2 t_ramp``.  Each time is
a program of its own, as a device reads destructively: the square pulse of
``t_k``, or the ramped drive with both edges kept and its plateau
shortened to last ``t_k``
(:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`; *Readout times*
in :mod:`hqnn_forge.rydberg.feature_map`).  The features are the blocks of
the times side by side, time-major: column ``k · N + i`` is ``⟨n_i⟩`` at
``t_(k+1)``, ``n_t · N`` features in all, which a line records as
``feature_dim`` (with ``--correlations`` blocks of ``w = N + N(N−1)/2``,
column ``k · w + i``, "Pair correlations").  With ``--shots`` every time is read from ``S`` bitstrings
per sample of its own.

* *No time after the end of the pulse.*  A later time is refused, by
  :class:`Settings` before any dataset is loaded, as by the map.  **The
  times never change the pulse** (decided in #805): ``omega_t``, ``T`` and
  a line's ``evolution_time_us`` are those of the run without them.  To
  read later, the pulse is lengthened to the last time with a larger pulse
  area, ``--omega-t`` (below), and each block is then the features of the
  same program (#804).  Without the option the times end at ``T = π/Ω``,
  0.25 µs at the reference Ω (0.3 µs with the preset's ramp).  The
  refusal names ``--omega-t`` and the smallest value that reads the last
  time, :func:`omega_t_to_read`: not ``Ω (t − t_ramp)`` itself, which
  rounds below the bound for some times (``(Ω t)/Ω < t`` for 10 of the 200
  times 0.05, 0.10, …, 10 µs at the reference Ω).  Under ``--device aquila``
  it also says when the pulse of that value breaks the device's 4 µs bound,
  ``duration_max``: then no ``--omega-t`` reads the time on the device
  (#819).
* *A longer pulse: ``--omega-t``* (``Settings.omega_t``, #810).  The pulse
  area ``ΩT`` in rad, finite and ``> 0``, the same at every grid point:
  ``T = ΩT/Ω``, the whole pulse ``T + t_ramp``.  Its default is π, the
  pulse of every run before the option, so without it the lines, features
  and cache keys are those of before bit for bit; every line already
  records ``omega_t`` and ``evolution_time_us``, and the map's config, so
  the cache key and the shot stream, holds the encoding's ``t``.  #804's
  grid of five π pulses at the reference Ω is ``--omega-t 15.707963267948966
  --readout-times 0.25 0.5 0.75 1 1.25`` (``5π``, ``T = 1.25`` µs); without
  readout times a run reads once, at the end of the longer pulse.
* *Steps of a longer pulse.*  **``--n-steps`` stays the count over the
  whole pulse** (decided in #810): the map's longest step is
  ``T/n_steps``, and every piece between two readout times takes
  ``ceil(n_steps / 2^p)`` with ``2^p τ <= T``, so at the same count a
  pulse ``k`` times as long takes steps up to ``k`` times as long at every
  time, with an error of second order in the step.  Measured on the chain
  of 4 at ``V/Ω = 1``, 16 random inputs in ``(−π, π)``, 200 steps, the
  largest error against the same pulse at ``12800 k`` steps, at ``γ/Ω``
  0.1, 1 and 10:

  ======================  ==================  ==================  ==================
  read                    ``ΩT = π``          ``2π``              ``5π``
  ======================  ==================  ==================  ==================
  once, at the end        6.4e-7, 3.0e-6,     2.3e-6, 5.5e-6,     6.4e-6, 6.0e-6,
                          1.0e-4              4.2e-4              1.0e-3
  at 0.125 and 0.25 µs    9.4e-7, 8.4e-6,     3.8e-6, 3.4e-5,     1.5e-5, 1.3e-4,
                          1.0e-4              4.0e-4              1.6e-3
  ======================  ==================  ==================  ==================

  (the second row against ``ΩT = π`` at 12800 steps, #805's measurement:
  4 and 16 times the error of ``π``, the steps of a 0.125 µs piece being 2
  and 4 times as long).  #804's grid at ``5π``, read at 0.25, …, 1.25 µs,
  is off by 1.0e-5, 4.8e-5 and 1.7e-3 at 200 steps (reference 64000).
  The count is kept rather than scaled with ``ΩT``, because a run records
  the count it passes: ``n_steps`` is a field of ``settings``, of every
  map's config, so of the cache key, and of every line, and a count the
  map derived from ``--omega-t`` would make two options write one quantity,
  the pattern #805 rejected for the pulse.  **To keep the step of ``ΩT =
  π``, pass ``--n-steps`` of at least ``200 · ΩT/π``** (rounded up): then
  ``T/n_steps`` is at most the ``(π/Ω)/200`` of the default, and on the
  measurements above every error is at or below that of ``π`` (at the end
  of the pulse 2.5e-7, 2.4e-7 and 4.2e-5 at ``5π`` and 1000 steps; at
  #804's grid 4.1e-7, 1.9e-6 and 6.7e-5).  The preset's *Step counts* in
  "Device realism" are figures of ``ΩT = π`` only.
* *What stops holding at ``ΩT ≠ π``* in ``docs/rydberg-model.md``, whose
  statements about the pulse are made for a π pulse:

  - *Pulse*: the single-atom feature is ``sin²(ΩT s/2)/s²``, not
    ``f(s) = sin²(π s/2)/s²``, and so is arm B's closed form at ``γ = 0``
    ("What ``A − B`` measures" above).  ``f`` falling strictly from 1 at
    ``Δ = 0`` to 0 at ``Δ_max`` holds at π alone.  Below π the feature still
    falls strictly over ``s ∈ [1, 2]``, so the control stays injective, but
    from ``sin²(ΩT/2) < 1`` and not to 0 (0.0245 to 0.0239 at ``0.1π``).
    Above π it vanishes at some ``s = 2mπ/ΩT < 2`` (``m`` an integer) and is
    not monotone, so two inputs give one feature and the injectivity is
    lost: at ``ΩT = kπ`` with an integer ``k >= 2`` it vanishes wherever
    ``k s`` is even, at ``s = 1`` and ``s = 2`` for ``k = 2`` and inside
    ``(1, 2)`` for ``k >= 3``.  *Why
    ``Δ_max = √3 Ω``* (``s = 2`` the first zero of ``f``), *Why ``ΩT = π``*
    and the flat ends ``f ≈ 1 − (Δ/Ω)²`` and ``(3π²/64)(√3 − Δ/Ω)²`` are
    statements about ``π`` as well.
  - *Noise*: ``⟨n⟩ ≈ 1 − πγ/(8Ω)`` after the π pulse is the π pulse's, and
    so are the control's range under dephasing (0.72 to 0.21 at ``γ = Ω``)
    and its observed strict decrease in ``Δ_i`` at every rate checked.  The
    neglect of decay needs ``T ≪ τ_r``; ``T`` grows with ``ΩT``, and
    ``T <= τ_r/100 = 1.5`` µs holds for ``Ω >= 2.1 · ΩT/π`` rad/µs, at the
    reference Ω up to ``ΩT = 6π``, instead of ``Ω >= 2.1`` rad/µs.
  - *Readout*: says the same of the injectivity and the decay.  *Hardware
    realism*: Aquila's 4 µs bound the whole pulse, so under ``--device
    aquila`` at the reference Ω ``ΩT <= Ω (4 − t_ramp) = 49.63`` rad,
    about ``15.8π``, refused before any dataset is loaded above it; the
    ratio ``T/τ_r`` of its *No decay* row grows as ``ΩT/π``.  The ``T =
    0.25`` µs of its *Pulse bounds* row is the π pulse's at the reference Ω
    (``T = ΩT/Ω``, 1.25 µs at ``5π``), and so is the ``T`` of which the
    0.05 µs edge of its *Constant pulse* row is "about a fifth".  "The
    slowest π pulse within 4 µs, ``Ω = π/4`` rad/µs" of its *Dephasing
    rate* row is a π pulse as well: the slowest pulse of area ``ΩT``
    within 4 µs is ``Ω = ΩT/4`` rad/µs, so the ``γ/Ω`` of 0.22 to 0.68 read
    there and the lowest ``V/Ω`` a row of 6 atoms reaches, 0.6, both
    ``∝ 1/Ω``, fall as ``π/ΩT``.  *Quantum reservoir learning*: "the pulse
    is ``ΩT = π``, the area of one of the paper's MNIST steps" describes the
    default; ``--omega-t 15.707963267948966`` (``5π``) with five readout
    times is #804's grid of five such steps.

  The statements that do not involve ``T`` (the Hamiltonian, the
  dephasing's rate, the strong-dephasing limit, the readout and the
  detection error) hold at any ``ΩT``.
* *Records.*  The times are part of the map's ``get_config()``, so of every
  A and B line's ``feature_map``, of its cache key and, with shots, of its
  shot stream; ``settings`` records them on every line.  Without the option
  neither holds the key (the map's ``get_config()`` leaves it out at
  ``None``, and so does :meth:`Settings.as_dict`): a run writes the lines,
  features, cache keys and shot streams of a run before #805.  The pulse's
  own duration as the one time gives the same features bit for bit, under a
  config and cache entries of its own.
* *Arm B keeps its reuse* (*The grid*): without interactions each block is
  still the single-atom solution, now at ``t_k`` (#804), a function of its
  own atom's input alone (a pair column of ``--correlations``, of its two
  atoms' inputs; "Pair correlations").
* *Arms C and D* read no Rydberg map: their features, width ``N``, do not
  change with the option, and their heads keep their parameter counts
  (*Arms*).  No count is matched (decided in #805): A − B, the difference
  the benchmark is for, compares heads of the same count at any ``n_t``,
  and C's or D's lines would otherwise change with an option their
  ``feature_map`` does not record.
* *Device limits.*  Under ``--device`` every program is checked against the
  device's limits as the pulse is, and a run with a program that breaks one
  is refused before any dataset is loaded, naming its time; the programs
  are settings of the run, the same at every grid point.  A program
  differs from the pulse only in a shorter plateau, ``t_k − 2 t_ramp``, so
  the one bound it can break where the pulse keeps it is the 0.05 µs
  between two waveform points (#836): at the reference Ω a time ``t_k``
  with ``0.1 < t_k < 0.15`` µs is refused, while ``t_k = 0.1`` µs, the two
  edges without a plateau, is not (#807; ``0.1006 < t_k < 0.1506`` µs with
  the edge of ``Ω/250`` before #838).  A device runs each program as the
  SDK's ``discretize`` rounds its times to Aquila's 1 ns ``timeResolution``,
  so a program that keeps the bound is also checked on Ω's points as
  :func:`~hqnn_forge.rydberg.to_braket_ahs` exports them, rounded so, and
  refused when two of them are then less than 0.05 µs apart, naming that
  step (decided in #853, ``Settings._check_programs``): a time whose
  falling edge has both ends half way between two ns can lose 1 ns there,
  0.1505 µs among them (49 ns), while 0.151 µs, on the grid, is kept.  Other
  times off the grid are not refused for being off it.  The pulse itself
  is checked so too, whatever the readout times (#857, *The Aquila
  preset*).  A line's ``device_violations`` stay the pulse's.
* *Steps and cost.*  With dephasing each piece between two times takes
  ``ceil(n_steps / 2^p)`` steps, ``p`` measured against ``T``, so no step is
  longer than ``T / n_steps`` at any time, as with one readout (#804).  The
  square pulse is evolved once and read at the times, the cost of its longest
  program; a ramped drive adds a falling edge per time.  ``feature_seconds``
  (and ``tuning["feature_seconds"]``) is the time of the whole matrix, every
  time included.  Measured with ``--quick`` (#805), five times against one:
  arms A and B's fold matrices took 0.08 s against 0.03 s on the square
  pulse, and 3.8 s against 1.3 s under ``--device aquila --levels 8
  --jitter-samples 2`` (its 32 segments per edge, so 4 more falling edges).
* *Not pooled.*  :func:`summarise` and ``examples/summarise_rydberg_benchmark.py``
  refuse a row whose lines differ in their readout times
  (:func:`feature_readout`), as they refuse lines of different device models,
  and one whose lines differ in the pulse, ``(omega_t, T)``
  (:func:`feature_pulse`, #810): two runs that differ only in ``--omega-t``
  pass every other guard.  A line without ``omega_t`` has ``ΩT = π``.

Pair correlations
-----------------
By default every map of arms A and B reads ``⟨n_i⟩``, ``N`` features per
readout.  ``--correlations`` (``Settings.correlations``, #820) passes
``correlations=True`` to both, and each readout then also holds the pair
correlations ``⟨n_i n_j⟩``, ``i < j``, after the atoms, in the order
``(0, 1), (0, 2), …, (0, N−1), (1, 2), …, (N−2, N−1)`` of
:class:`~hqnn_forge.rydberg.RydbergFeatureMap` (*Readout and its order* in
:mod:`hqnn_forge.rydberg.feature_map`).  A readout is then
``w = N + N(N−1)/2`` features, 10 at ``N = 4``, and pair ``(i, j)`` is its
entry ``N + iN − i(i+1)/2 + (j − i − 1)``: the ``N`` atoms, then the
``Σ_{r<i} (N − 1 − r) = iN − i(i+1)/2`` pairs of the rows before ``i``, then
``j − i − 1`` pairs of row ``i``.  With ``n_t`` readout times the blocks of
the times stand side by side, time-major as in "Readout times": column
``k · w + c`` is entry ``c`` at ``t_(k+1)``, and a line's ``feature_dim`` is
``n_t · (N + N(N−1)/2)``.  The heads are built on that width (their counts
are under *Arms*).  The readout of Kornjača, Hu et al. (arXiv:2407.02553),
``⟨Z_j⟩`` and ``⟨Z_j Z_k⟩`` of every pair of its chains, is an invertible
affine map of these features at each time (*Quantum reservoir learning* in
``docs/rydberg-model.md``); with ``--omega-t 15.707963267948966
--readout-times 0.25 0.5 0.75 1 1.25 --correlations`` a run reads both at
#804's grid of five π pulses.

* *Arm B's pairs are products.*  Without interactions the state is a
  product of single-atom states at every time (*Arm B keeps its
  definition* under "Device realism"), so ``⟨n_i n_j⟩ = ⟨n_i⟩⟨n_j⟩``,
  through the detection error too: the map's ``p01² + p01 c (⟨n_i⟩ +
  ⟨n_j⟩) + c² ⟨n_i n_j⟩`` is then ``(p01 + c⟨n_i⟩)(p01 + c⟨n_j⟩)``, the
  product of the two atoms' features read.  With ``--shots`` the pair is
  the mean of ``b_i b_j``, unbiased for that product.  Each of B's pair
  columns thus depends on inputs ``i`` and ``j``, but only through two of
  its own single-atom features, while A's also carry the part
  ``⟨n_i n_j⟩ − ⟨n_i⟩⟨n_j⟩`` that the interactions make.
* *The positive control.*  Its argument for the ``linear`` head (*Data*
  below) rests on every feature of B being a function of one input, which
  B's pair columns are not: the label is the sign of a sum of products over
  the bonds, and ``⟨n_i⟩⟨n_j⟩`` of a bond follows that product.  On 2000
  samples of the chain's control at ``N = 4``, with the inputs of step 2
  fitted on all of them and B's features at ``γ = 0`` and ``ΩT = π``, the
  class means of B's pair ``(0, 1)`` were 0.31 and 0.15, of ``(1, 2)`` and
  ``(2, 3)`` 0.28 and 0.17, 0.29 and 0.15, against differences below 0.04
  for its atoms and below 0.002 for the pair ``(0, 2)``, which is no bond.
  With ``--correlations``, ``A − B`` on the control is therefore no check
  of the pipeline for the linear head either, as it is not for the MLP.
* *Arm B keeps its reuse* (*The grid*): pair ``(i, j)`` depends on inputs
  ``i`` and ``j``, which sit on atoms ``i`` and ``j`` in every geometry and
  at every ``V/Ω``, and on nothing else of the register.
* *Records.*  The map's ``get_config()`` records ``correlations`` always,
  ``false`` without the option, as on every line before it, so the option
  is in every A and B line's ``feature_map``, its cache key and, with
  shots, its shot stream; ``settings`` records ``correlations: true`` with
  the option and leaves the key out without it (:meth:`Settings.as_dict`).
  Without the option a run writes the lines, features, cache keys and shot
  streams of a run before #820.  The atoms of each block are the features
  without the option bit for bit; only the pairs are added.
* *Arms C and D* read no Rydberg map: their features, width ``N``, and
  their heads do not change with the option, and no count is matched, as
  decided for the readout times on #809 (*Arms C and D* under "Readout
  times").
* *Device limits.*  Under ``--device`` nothing new is checked.  A device
  reads every atom of every shot, and the pairs are means of products of
  those same bits, so the programs, the ``S`` shots per sample and time and
  the register are those of the run without the option, and so are a
  line's ``device_violations`` and ``register_violations``.
* *Cost.*  The evolution, the part that takes the time, is the same; the
  readout sums ``N(N−1)/2`` more columns over the diagonal of each state or
  over the counts of the bitstrings.
* *Not pooled.*  :func:`summarise` and ``examples/summarise_rydberg_benchmark.py``
  refuse a row whose lines differ in ``correlations``
  (:func:`feature_correlations`): two runs that differ only in the option
  pass every other guard.
* *What holds for the atoms only.*  Each statement elsewhere in this
  docstring that an arm-B feature depends on its own atom's input alone,
  or that follows from it, is about the ``⟨n_i⟩`` and gives the pair
  columns' case in place: *What ``A − B`` measures*, *The grid*, *Arm B
  keeps its definition* ("Device realism"), *Arm B keeps its reuse*
  ("Readout times"), the positive control under "Data" and
  :func:`positive_control`.  So does each one made of the ``⟨n_i⟩``
  alone: the detection error that step 4 removes and the shot error of
  *Step counts* ("Device realism"), the column ``k · N + i`` and width
  ``n_t · N`` of "Readout times", and the width ``n_t · N`` of A's
  features under *Arms* and of ``feature_dim`` under "What a line
  records".  A statement about arm B's features, the width of A's and
  B's, or what ``A − B`` checks that is added elsewhere belongs on this
  list.

Trained pulses
--------------
``A-hybrid`` and ``B-hybrid`` (#891, ``--arms … A-hybrid B-hybrid``) ask what
training the pulse adds over arm A's fixed π pulse at the same geometry, and
what the interactions add once the pulse is trained.  Each is
``HybridBinaryClassifier(N, N, K, use_classical_encoder=False,
encoding_type="analog", device_name="default.qubit", diff_method="backprop")``
with the layer options of the grid point (#899, #902; :func:`build_model`):
an :class:`~hqnn_forge.encoding.AnalogRydbergLayer` (#420, with the dephasing
of #699), whose ``K`` piecewise-constant segments each train a Rabi frequency
``Ω_k``, a global detuning ``Δ_k`` and a phase ``φ_k``, and a linear head on
its ``⟨Z_i⟩``, trained together,
``z(x) = Σ_i w_i ⟨Z_i⟩(x) + b`` with ``3K + N + 1`` parameters.  Without an
encoder the inputs enter the layer as given, there is no dropout, and
``init_seed`` sets the classifier's initialisation: the raw pulse at 0, the
layer's own start, Xavier-uniform head weights and a zero bias, with the
global RNG left as it was.  The data enter as in arm A: input ``x_i``
sets the local detuning ``√3 Ω σ(x_i)`` of atom ``i`` in every segment.

*The layer at a grid point* (:func:`trained_pulse`, which derives each
value).  At ``(V/Ω, γ/Ω)`` of a geometry the layer gets arm A's register
(:func:`atom_register`, nearest neighbours at ``a = R_b (V/Ω)^(−1/6)`` µm),
``C6`` and dephasing rate ``γ = (γ/Ω) Ω``, and these settings:

``n_segments``: ``K = circuit_layers`` (default 2)
    The ``n_layers`` of ``D-hybrid``'s classifier, which
    ``HybridBinaryClassifier(encoding_type="analog")`` reads as its segment
    count: the two trained classifiers get the same depth argument.  At
    ``K = 2`` the pulse has ``3K = 6`` parameters, of which 5 can change an
    output (a common shift of every ``φ_k`` changes none, *Only phase
    differences matter* in :mod:`hqnn_forge.encoding.analog_rydberg`), and
    one phase difference is trainable, which ``K = 1`` would not have.  The
    cost grows with ``K`` (each segment is a propagator, or a splitting
    run, per sample): one epoch of 150 rows of the ``--quick`` grid point
    took 0.61, 0.76, 1.05 and 1.62 s at ``K`` = 1, 2, 4 and 8 under
    dephasing (0.02 to 0.08 s without).
``segment_duration``: ``τ = T/K``
    So the pulse lasts ``Kτ = T = ΩT/Ω``, arm A's pulse.
``omega_max``: ``Ω_max = 2Ω`` (:data:`PULSE_OMEGA_MAX_RATIO`)
    The layer starts every segment at ``Ω_max σ(0) = Ω_max/2``, so at ``2Ω``
    it starts at arm A's Ω, with as much room above it as below.  At ``Ω``
    the bound would be open (``Ω_k < Ω_max``), arm A's pulse unreachable and
    the start ``Ω/2``.
``detuning_max``: ``√3 Ω_max = 2√3 Ω``
    The layer's own rule for its ``omega_max``.  It holds ``−δ_max``, so a
    global detuning can bring any atom's local detuning
    ``δ ∈ (0, √3 Ω)`` to resonance, ``Δ_k + δ = 0``.
``local_detuning_max``: ``δ_max = √3 Ω``
    Arm A's ``Δ_max``, so an input sets the same detuning as in arm A.  The
    layer's own default, ``√3 Ω_max``, would not.
``n_steps``: ``ceil(n_steps/K)`` per segment with ``γ > 0``
    No splitting step is longer than arm A's ``T/n_steps``, and with ``K``
    dividing ``n_steps`` (the default 200 and ``--quick``'s 40 at ``K = 2``)
    every step is arm A's: the error figures of ``--n-steps`` above hold at
    the untrained pulse.  Training moves ``Ω_k`` up to ``2Ω`` and ``|Δ_k|`` up
    to ``2√3 Ω``, which widens the spectrum the step has to resolve;
    :meth:`~hqnn_forge.encoding.AnalogRydbergLayer.step_count` gives a count
    for a tolerance at trained weights.  ``None`` at ``γ = 0``, where each
    segment is exact.
Inputs: not standardised
    ``D-hybrid``'s rule (step 4): the inputs are the arguments of the
    encoding the model trains, here ``σ(x_i)`` in the local detuning, and
    they are arm A's inputs.

**The untrained layer is arm A's map.**  Its raw pulse starts at 0:
``Ω_k = Ω``, ``Δ_k = 0`` and ``φ_k = 0``, so every segment's Hamiltonian is
arm A's, the ``K`` segments compose to arm A's evolution (with ``γ > 0``
step for step, ``K`` dividing ``n_steps``), and its readout is
``⟨Z_i⟩ = 1 − 2⟨n_i⟩`` of arm A's features (B's for ``B-hybrid``): on 32
random inputs at four grid points, ``γ/Ω`` from 0 to 10 and each geometry,
it agreed within 1e-12.  Training starts there.

*What the comparisons measure.*  Both arms use the fold's rows, validation
split, SMOTE rows and seeds (``init_seed`` of the head, ``batch_seed``,
``tune_seed``) and the same tuning budget, as ``D-hybrid`` does, and like
``D-hybrid`` they train their feature map, and their head is the
classifier's own:

* ``A-hybrid − B-hybrid`` **is like for like**: the same model, parameter
  count (``3K + N + 1``), seeds and start but for the interaction term (B's
  map against A's), at every grid point.  It measures what the
  interactions add once the pulse is trained.  As for ``A − B``, ``B-hybrid``
  is a classical model: each of its ``⟨Z_i⟩`` is a function of ``x_i`` and
  the shared pulse alone (*What* ``A − B`` *measures*).
* ``A-hybrid − A`` with A's ``linear`` head pairs the same register, Ω,
  ``C6``, γ, inputs and starting map, each read by a linear head on ``N``
  values.  It is **not** like for like: ``A-hybrid`` trains ``3K`` more
  parameters, its head reads ``⟨Z_i⟩`` unstandardised where A's reads its
  standardised ``⟨n_i⟩``, and pulse and head are trained together.  It
  measures what training the pulse adds over the fixed π pulse, with
  those differences.  Against A's ``mlp`` head, B, C, D and ``D-hybrid``
  the trained arms are compared as ``D-hybrid`` is, not like for like.
* The trained arms are the idealised model of ``docs/rydberg-model.md``,
  exact and read once at the end of their pulse, at the nominal register:
  ``--shots``, the options of "Device realism", ``--readout-times`` and
  ``--correlations`` do not reach them, as they do not reach ``D-hybrid``.
  With any of those, ``A-hybrid − A`` also holds the difference in
  measurement and model.  Nor are they checked against a device:
  ``Ω_max = 2Ω`` is 25.1 rad/µs at the reference Ω, above Aquila's 15.8.

*The library's classifier, and lines from before #902.*  The arms are
built with ``HybridBinaryClassifier`` itself, as ``D-hybrid`` is, since its
analog encoding takes the register, ``C6``, ``interactions`` and bounds of
its layer (#899): ``trained_pulse``'s ``register`` is its ``atom_register``,
``n_segments`` its ``n_layers``, and the other options keep their names.
When the arms were added (#891) it built its layer on
:func:`hqnn_forge.circuits.rydberg_chain` at the layer's defaults, so the
script had its own class, ``AnalogHybridClassifier``: the same layer and
head with the same initialisation from ``init_seed``.  Lines written then
record ``"model": {"class": "AnalogHybridClassifier", "config": {"layer":
…, "init_seed": …}}``, ``layer`` being the line's ``feature_map["config"]``;
lines written since record ``"class": "HybridBinaryClassifier"`` and its
``get_config()``.  Every other field is the same: a ``--quick --arms A B C D
A-hybrid B-hybrid`` run before and after the change wrote the same lines
but for ``model`` and the timings, scores and tuning included.

*Reuse, cache and records.*  ``B-hybrid`` is trained once per ``γ/Ω`` and
fold and reused at every other ``V/Ω`` and geometry, as arm B is (*The
grid*): its layer's Hamiltonian has no interaction term, so the positions
do not enter, and a layer at another spacing gives the same outputs and
gradients bit for bit.  A reused line records ``reused_from_v_over_omega``
and ``reused_from_geometry`` and zero seconds, and its ``model`` is the
source's, its ``atom_register`` included.  **The feature cache does not
apply**: a trained arm has no fixed map, so, as for ``D-hybrid``, nothing
is stored or read (``feature_cache_hit`` false, ``feature_environment``
null, ``feature_seconds`` 0), and its ``separation`` is of the inputs.  A line
records the layer's settings as ``feature_map`` (:func:`pulse_config`,
``"feature_map": "AnalogRydbergLayer"``), ``evolution_time_us`` as ``Kτ``,
``n_steps`` as the steps over the whole pulse, ``K · ceil(n_steps/K)``, and
``n_parameters_split``, ``{"pulse": 3K, "head": N + 1}``, counted on the
model's two parts, its ``quantum_layer`` and ``head``
(:func:`parameter_split`).

*Cost.*  The layer trains through
:func:`~hqnn_forge.rydberg.evolve` on every minibatch, and under dephasing
through the Lindblad solver, on the whole minibatch at once since #925
(before it, one sample at a time through ``default.mixed``, which does not
batch its state preparation).  Before #925, ``--quick`` (one fold at
``γ = 0.1 Ω``, 40 steps, 6 epochs, 2 trials on 2 tuning folds) took 33 to
37 s of wall time with them against 4.2 s without (#891, 16 cores), almost
all of it each trained arm's final fit, 3.5 to 4.0 s, and its tuning, 12 to
13 s, against 0.13 and 0.41 s for ``D-hybrid``.  A default run has 21 grid points with
dephasing, 5 times the steps, about 4 times the rows and up to 100 epochs,
per fold, hence the arms run only when named.

Feature cache
-------------
A fixed map has nothing to fit, so its features are a function of the input
matrix, the map's settings and the code that computes them.  (The trained
arms, ``D-hybrid``, ``A-hybrid`` and ``B-hybrid``, have no fixed map and no
entries.)  They are
computed once and stored under ``--cache-dir``, keyed by the SHA-256
(:func:`cache_key`) of five parts:

* ``data``: the data fingerprint, :func:`hqnn_forge.benchmark.fingerprint`
  of the input matrix handed to the map and its labels;
* ``config``: the map's ``get_config()``, with the number of shots and the
  shot seed (with shots also ``"shot_stream"``, "Measurement" above), and
  for a ring or a grid the geometry (``"geometry"``, and
  ``"grid_shape"`` as ``[rows, cols]``).  A chain's config has no such entry
  and is exactly the config from before ``--geometry`` existed, so its
  entries are still hit; a ring and a chain at the same grid point never
  share one, even where their positions could coincide;
* ``environment``: the entries of :func:`hqnn_forge.experiment.environment`
  that :func:`hqnn_forge.experiment.compare_environment` compares, i.e. the
  Python version and implementation, the version of ``hqnn_forge`` and those
  of PennyLane, pennylane-lightning, torch, NumPy, scikit-learn and SciPy
  (:func:`key_environment`), read once while this script is imported, after
  its imports (:data:`ENVIRONMENT`, #874);
* ``code``: a SHA-256 over the name and content of every ``*.py`` file of
  the installed ``hqnn_forge`` package and of this script
  (:func:`code_fingerprint`);
* ``distributions``: the name and version of every installed distribution
  (:func:`installed_distributions`, #542), read when the environment is
  (:data:`DISTRIBUTIONS`), and also before the imports
  (:data:`DISTRIBUTIONS_BEFORE_IMPORTS`, #887).

A later request with the same inputs and settings under the same versions
and code (another head, another tuning trial, a repeated run) reads the
file; a change in any part of the key is a miss.  A fix in
``hqnn_forge.rydberg`` or in arm D's circuit and a dependency upgrade
therefore compute anew, also between two commits of one development
version, in a working tree with uncommitted edits and without git.  The
digest does not tell which module a feature depends on: an edit anywhere in
the package or in this script, a comment included, is a miss.  Nor do the
distributions tell which of them a feature is computed with: an upgrade of
any of them is a miss, of a dependency of PennyLane that ``environment()``
does not record (autoray, through which ``default.qubit`` computes for arm
D) as of one that computes nothing (ruff, say).  The files
are read while this script is imported, twice: before the imports of numpy,
torch and ``hqnn_forge``, which follow the standard-library ones
(:data:`CODE_SHA256_BEFORE_IMPORTS`, the package found with
:func:`importlib.util.find_spec`, which does not execute it), and after them
(:data:`CODE_SHA256`, the digest in the key).  An edit made while the
datasets load or the features are computed does not rename the entries of
the code the run has loaded.  One saved while the imports run (the package
is read while PennyLane is imported) makes the two digests differ, and a
directory is refused with a message that names ``--no-cache``;
``--prune-cache`` stops with one that says why (#574).  What is left is an
edit of this script between Python reading it and the first digest: both
digests then hash the new script while the process runs the old one.  So is
an edit undone before the second digest (a checkout of another branch and
back while the imports run): both digests hash the files as they were, the
process may have read the other version.  In a
process that imported ``hqnn_forge`` before this script (as the tests do),
the package was read before either digest too.  The versions and the
distributions are read once after the imports, beside the second digest
(:data:`ENVIRONMENT`, :data:`DISTRIBUTIONS`): an upgrade installed while the
datasets load or the features are computed does not rename the entries of
the modules the process has imported (#874).  The distributions are also
read before the imports, beside the first digest
(:data:`DISTRIBUTIONS_BEFORE_IMPORTS`; the versions of the environment are
among them).  An upgrade installed while the imports run makes the two
readings differ, and a directory is refused with a message that names the
distributions and ``--no-cache``; ``--prune-cache`` stops with one that says
why (#887).  The imports do not change ``sys.path``, so the two readings
look in the same places.  A module imported only during the run is loaded
from the version installed when the run imports it: those of sympy, mpmath
and triton, distributions none of whose modules is imported when the
versions are read (#542), and 331 of torch 2.15, ``torch._dynamo`` among
them, on top of the torch imported with this script.  The first optimiser
of a head imports all of them (below torch 2.4,
``hqnn_forge.rydberg.lindblad`` imports ``torch._dynamo``, and with it sympy
and mpmath, with this script).  So before :meth:`FeatureCache.fetch` stores an entry, it
reads the distributions again (on the same ``sys.path`` entries,
:data:`DISTRIBUTIONS_PATH`) when a module was imported since its last look,
and where the distribution of a module imported since that look (the first
time, since the import of this script) differs from :data:`DISTRIBUTIONS`,
it stores nothing and stops the
run with a message that names it and ``--no-cache`` (#887, #892); the lines
and entries written before stay.  A module counts by its full name, and
belongs to the distributions of its top-level name.  An upgrade of a
distribution none of whose modules is imported after the reading (one that
is not imported, or one whose modules were all imported with this script)
is not refused.  In a ``--quick`` run every module imported after the
script's import comes in between arm A's last entry and arm B's first, so a
torch upgrade installed before arm B's first entry is refused there, and
one installed later is not.  A package without source
files, or with a module that is not source, cannot be fingerprinted and is
refused; ``--no-cache`` runs there.  Entries of other versions or code stay
in the directory under their own names until pruned.  ``--prune-cache``
(:meth:`FeatureCache.prune`) removes stale entries whose stored ``code_sha256``,
key environment or distributions differ from the running process (and entries
from before #542, which store none), reports the files and
bytes removed, and exits without running the benchmark; files it cannot read as
an entry (such as ``*.part`` files or entries from before #543) are listed and
left untouched (#575).  A ``--cache-dir`` that is not an existing directory is
refused, and stale entries that cannot be removed are listed separately
(:attr:`PruneReport.not_removed`) and left in place (#634).

A power loss shortly after ``os.replace`` can still leave the final ``.npz`` entry empty or
partially written.  On the next request, ``fetch`` treats an unreadable entry as a cache
miss, warns, and recomputes the features, replacing the damaged entry.  This costs
recomputation but does not return a false cache hit.  Calling ``fsync`` on every
temporary file and the cache directory would add overhead to every write to guard
against this rare failure, so the cache does not do so.

An entry with a member that does not decode (a damaged deflate, LZMA or Zstandard
stream, an encrypted member) is unreadable too, for ``fetch`` as for ``--prune-cache``;
the cache writes uncompressed entries, so only a file placed there by something else has
one (#800).

An entry that reads but whose ``features`` cannot be the request's is a miss
too: ``fetch`` warns, recomputes and replaces it when they are not a matrix,
have another number of rows than the input matrix, or hold a NaN or an
infinity.  The key makes such an entry unlikely (it has to be copied in,
edited by hand or written by a buggy version), but one with extra rows would
otherwise pass silently, the heads indexing it with the split's rows.  The
number of columns is not checked: it is known only once the map has run
(#640).  ``--prune-cache`` does not read the features: whether they fit
depends on the rows of a request, which it does not have, and only
``fetch`` hands them on.  It removes such an entry when it is stale, keeps
it when it is current, and does not list it as unreadable.

The features a map returns are held to the same rule before they are
stored: ``fetch`` refuses them with a ``ValueError`` that names the map's
config, and writes no entry, so a map that returns a NaN or the wrong
number of rows stops the run instead of leaving an entry that every later
request rejects and computes again (#799).  It does so with ``--no-cache``
too, so the heads never see such features, standardised or not.

What the key does not see: the platform string (as ``compare_environment``);
a library that is not installed as a distribution, such as a system BLAS
that a NumPy or torch built from source links against (the wheels bundle
theirs, which therefore changes with their versions); a change of a
distribution that keeps its version string (an editable or git install of a
development version); an upgrade undone before the second reading or
before :meth:`FeatureCache.fetch` looks again (installed and uninstalled
while the imports run, say), which the readings do not tell from no upgrade;
one of a distribution whose modules were imported before the first reading
(by a ``.pth`` file at start-up, or in a process that imported them before
this script, as the tests do); a file of a distribution that the run loads
other than as a new entry of ``sys.modules`` (a data file, a shared library
opened with :mod:`ctypes`, a module imported again after its removal from
``sys.modules``), after an upgrade of that distribution; and a distribution
on a ``sys.path`` entry added after the import.  Every
entry therefore also stores the full ``environment()`` it was computed in, and
each line of an arm with a fixed map records it as ``feature_environment``,
beside the ``environment`` of the run that wrote the line.  The two differ
only on a hit from another platform.  The distributions are not on the
line: those of a hit are the running process's, since they are in the key.
The experiment records of ``run_benchmark`` do not hold them either
(``load_record`` compares the versions ``environment()`` records and no
others; ``docs/methodology.md``, "Reproducibility").

The inputs are fitted per fold (step 2), so each fold has its own entries:
"once" is once per grid point and input matrix.  An entry holds the
features as the map returns them; the standardisation of step 4 is applied
after it is read, so the key does not hold ``standardise`` and a run with
``--no-standardise`` reads the entries of one without it.  The recorded
``feature_seconds`` is the simulation time measured when the features were
computed, also on a cache hit; on a reused arm B line it is 0.  The tuning
folds' matrices are entries of their own, and ``tuning["feature_seconds"]``
records their times the same way, one per tuning fold (#785).  Each holds
the training part of the fold, so together they have about
``--inner-folds`` times the rows of the fold's own matrix, and the
simulation time behind a line is ``feature_seconds`` plus their sum
(:func:`total_feature_seconds`), not ``feature_seconds`` alone.

Tuning
------
Every arm and head gets the same random-search budget: the same
``--trials`` configurations, drawn once per fold from one search space of
training settings (``lr``, ``batch_size``) by
:func:`hqnn_forge.benchmark.sample_configs`, the draw of ``run_benchmark``'s
``Tuning``, with the fold's ``tune_seed``, each scored by the mean MCC
over the same ``--inner-folds`` stratified folds of the fold's training
part.  Inside an inner fold everything is refitted on its fitting rows
(standardisation, PCA, SMOTE, and the feature standardisation of step 4 on
its real fitting rows), as ``run_benchmark``'s ``Tuning`` does, and
the outer test rows are never used.  The budget is counted in trials, not
seconds.  The architecture is not tuned.

Data
----
``positive-control`` (:func:`positive_control`)
    A synthetic task whose label is the sign of
    ``Σ_{(j, k)} z_j z_k`` over the bonds of the run's geometry
    (:func:`control_bonds`; ``Σ_i z_i z_{i+1}`` on the chain), a sum of
    products of latent variables that end up on neighbouring atoms.  On the
    chain, a grid and a ring of even ``N`` no single input carries any
    information about the label, so the class means of arm B's ``⟨n_i⟩``
    (and of the inputs) coincide, while those of arm A's features do not,
    nor, with ``--correlations``, those of B's pair columns of a bond
    ("Pair correlations"): arm A can in principle beat arm B there.  On a ring of odd ``N`` only
    the class means of the inputs are sure to coincide, and the classes are
    unbalanced: a weaker check (:func:`positive_control`).  The control
    tells a null result on real data ("interactions do not help") from a
    pipeline that could not have shown an effect.  That holds for the
    ``linear`` head.  An ``mlp`` head can form products of its inputs
    itself, on arm B's features as on the inputs, so its ``A − B`` on this
    task is no check of the pipeline; nor is the linear head's with
    ``--correlations``, whose pair columns hand B such products ("Pair
    correlations").
    It has ``2^N − 1`` raw columns, so ``N`` is at most
    :data:`POSITIVE_CONTROL_MAX_ATOMS` (12) on it with any arms: each PCA
    fit of a fold takes their covariance, about 0.7 GiB at 12 atoms and
    2.6 GiB at 13.
``iranian-churn``, ``taiwanese-bankruptcy``, ``cervical-cancer-risk``
    The UCI loaders of :mod:`hqnn_forge.data`, read from ``--data-path``
    (``--download`` fetches a missing file).  The Iranian Churn file repeats
    300 earlier rows exactly (:func:`~hqnn_forge.data.load_iranian_churn`).
    By default they are kept, 3,150 rows, so one customer record can sit in
    both the training and the test rows of a fold, which inflates the
    absolute scores.  Paired differences between arms are less affected,
    since every arm is scored on the same folds.  ``--drop-duplicates``
    (``settings.drop_duplicates``) keeps the first of each, 2,850 rows, and
    the line's ``data_sha256`` and ``n_samples`` change with it.  The default
    stays as it was, so lines written before the option existed, such as
    those of ``docs/results/rydberg-features-benchmark.md``, compare with
    default runs, not with runs with the option.  The other datasets have no
    such option, and it leaves them unchanged.

What a line records
-------------------
``arm``, ``head``, ``representation``, ``feature_map_trained``; the grid
point (``geometry``, ``grid_shape`` as ``[rows, cols]`` for a grid and
``null`` otherwise, ``v_over_omega``, ``gamma_over_omega``, ``spacing_um``,
``omega``, ``omega_t``, ``evolution_time_us`` (the whole pulse, ``T`` or
``T + t_ramp``), ``n_steps``; all ``null`` for arms C, D and ``D-hybrid``;
for ``A-hybrid`` and ``B-hybrid`` their layer's, "Trained pulses")
and the map's ``get_config()`` (``feature_map``, for a global drive with its
``device_violations`` and ``register_violations``, "Device realism",
with ``--readout-times`` its ``readout_times``, "Readout times", and its
``correlations``, ``true`` with ``--correlations``, "Pair correlations");
``reused_from_v_over_omega`` and ``reused_from_geometry``
(identifying the interaction-grid value and the geometry from which an arm B
record was reused across the grid, both ``null`` if the record was computed
rather than reused; for reused
records, ``feature_seconds``, ``train_seconds``, and ``tuning_seconds`` are
all zero, and ``feature_cache_hit``, ``feature_environment``,
``shot_stream_seed`` and the ``feature_cache_hits``,
``feature_environments``, ``feature_seconds`` and ``shot_stream_seeds`` of
``tuning`` are those of the record it was reused from: they say how the
features both lines rest on were obtained when that record was computed.
So ``tuning["feature_seconds"]`` of a reused line is not zero, and a total
over lines leaves the reused ones out, as :func:`summarise` does.  Nothing
is fetched for a reused line, and the cache holds no entry under its own
``feature_map``, so its ``feature_cache_hit`` is ``false`` on a cold cache
and ``true`` on a warm one, as its source line's is); ``measurement``,
``shots`` and ``shot_stream_seed`` (the seed of the fold's matrix,
"Measurement" above; ``null`` without shots, for arm C and ``D-hybrid``,
and absent from lines written before #523); the fold (``fold``, ``n_splits``,
``train_idx``, ``val_idx``, ``test_idx`` as sorted row indices into the
dataset, ``n_synthetic``); ``pca``, the degeneracy of the fold's PCA fit
of step 2 (:func:`pca_degeneracy`: the relative eigenvalue gaps among the
retained components and at the cutoff, the smallest of them, the
threshold and the flag ``degenerate``; a degenerate fit makes the
assignment of components to atoms, and with it ``A − B``, arbitrary);
every seed (``seeds``, with jitter also ``jitter_seed``); ``feature_dim``
(``n_t · N`` for arms A and B with ``n_t`` readout times,
``n_t · (N + N(N−1)/2)`` with ``--correlations``),
``raw_constant_columns`` (raw column indices only centred in step 2 despite
nonzero computed variance) and ``feature_constant_columns`` (the analogous
indices for step 4, empty when that standardisation is off);
``n_parameters`` (trainable) and ``n_frozen_parameters``, and for
``A-hybrid`` and ``B-hybrid`` also ``n_parameters_split`` (``pulse`` and
``head``, "Trained pulses"), a field the other arms' lines do not have; the
model's class and config; the chosen ``hyperparameters`` and the ``tuning`` candidates
with their scores, the analogous ``raw_constant_columns`` and
``feature_constant_columns`` per tuning fold, its ``pca`` per tuning fold
(the tuning folds' fits give the inputs every trial is trained and scored
on, so a degenerate one can change which candidate is chosen, but not the
inputs of the fold itself), and whether its features were a cache hit,
the ``environment()`` they were computed in and the seconds their
simulation took (``feature_cache_hits``, ``feature_environments``,
``feature_seconds``, one per tuning fold in the order of ``pca``, like the
fields of the fold below; ``0.0`` for arm C and ``D-hybrid``; lines written
before #785 have no ``feature_seconds`` there) and the seeds of their
matrices' shot streams (``shot_stream_seeds``, like ``shot_stream_seed``);
``mcc``, ``pr_auc``, ``threshold`` and ``epochs``;
``feature_seconds`` (the actual computation time simulating the fold's
features, or 0.0 for reused records), ``feature_cache_hit`` and
``feature_environment`` (the ``environment()`` the fold's features were
computed in, read from the cache entry on a hit; ``null`` for arm C and
``D-hybrid``, which have no fixed map), ``train_seconds`` (the final fit)
and ``tuning_seconds``;
``separation``, the measures of
:func:`hqnn_forge.diagnostics.separation_measures` on the features as the
map returns them, before the standardisation of step 4 (for arm C the
inputs), for the real rows of the training part (``train``) and for the
test rows (``test``).  The distances are then in the units of the
features: excitation probabilities for arms A and B, as
``docs/rydberg-model.md`` documents them, to hold against the shot error;
Pauli expectation values in ``[−1, 1]`` for arm D; and for arm C the
inputs, angles in ``(−π, π)``.  They record a collapse that the
standardised scores do not show.  The Fisher ratio does not change under
an invertible affine map of the columns, so it is the same on either
matrix unless a direction falls below its rounding cutoff on one matrix
only: the cutoff scales with the Frobenius norm of the whole matrix, not
of each column, so a column far smaller than the others can be dropped
from the raw matrix and kept in the standardised one.  The effective rank
and the alignment do change.  On a training or test partition exceeding
``--max-separation-rows`` (default 2000), the measures are computed on a
class-stratified subsample drawn with ``--separation-seed`` (default 0)
to bound memory.  Train and test partitions are subsampled independently
with the same seed, so on a large dataset the two parts can rest on
different bases (e.g. train subsampled, test in full).  A limit of ``0``
is no limit, and 1, 2 or a negative value is refused.  The subsample keeps
each class's share of the part, and at least one row of it, so a small
class can be left with a single row (5 positives among 1000 rows keep one
at a limit of 20), which the line does not show; the Notes of
:func:`hqnn_forge.diagnostics.separation_measures` say what that does to
the measures.
``separation[part]['n_samples']`` records the actual number of rows used;
the dataset's size and SHA-256 (``data_sha256``, over the inputs and the
labels); ``label_bonds``, the bonds ``[j, k]`` the positive control's label
was drawn with (:func:`control_bonds`; ``null`` for a UCI dataset).  The
control's ``data_seed`` is the seed of its latents and inputs and is the
same for every geometry, so ``label_bonds`` is what says which label a
line was trained on; a control line written before the field existed used
the chain's.  ``settings`` and ``environment``.

**The file is strict JSON.**  A NaN is written as ``null`` (as
:mod:`hqnn_forge.experiment` does) and an infinity as the string ``"inf"``
or ``"-inf"``; both occur in ``separation``, where a ratio is ``inf`` for
perfectly separated features and NaN when it is ``0/0``.
:func:`read_records` turns them back into floats there, and a ``null`` in
``pr_auc`` (probabilities that are not finite) back into NaN.

Usage
-----
::

    python examples/benchmark_rydberg_features.py --quick
    python examples/benchmark_rydberg_features.py \\
        --dataset positive-control iranian-churn --data-path data/raw --download
    python examples/benchmark_rydberg_features.py --quick --arms A B C D A-hybrid B-hybrid

``--quick`` runs the predefined QUICK smoke-test configuration (one fold,
one small grid point) on the positive control, explicitly selecting
``positive-control`` and ignoring conflicting grid, model, dataset-selection,
and training options; only ``--out``, ``--cache-dir``, ``--no-cache``,
``--seed``, ``--standardise``/``--no-standardise``, ``--max-separation-rows``,
``--separation-seed``, ``--geometry``, ``--grid-cols``, the device options
of "Device realism", ``--omega-t``, ``--readout-times``, ``--correlations``
and ``--arms`` still apply; the last example adds the trained analog arms
to the four of :data:`DEFAULT_ARMS`.  With several
geometries it runs the control once per geometry, as above.  ``--quick
--device aquila --levels L --jitter-samples K`` is one fold of the preset, to
time a run under it, and ``--quick --readout-times …`` one of several
readout times.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import importlib
import importlib.metadata
import importlib.util
import itertools
import json
import lzma
import math
import numbers
import os
import re
import stat
import sys
import tempfile
import time
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple, TextIO

# The code digest is taken twice, once here, before the imports of numpy, torch
# and hqnn_forge below (whose modules import PennyLane), and once after them
# (CODE_SHA256).  So the functions that take it stand between the
# standard-library imports and the others.  An edit saved while those imports
# run gives two digests, and FeatureCache refuses a directory (#574).  The
# installed distributions are read here and after the imports too
# (DISTRIBUTIONS), for an upgrade installed while they run (#887).

#: Suffixes of modules Python imports without source: their code does not enter
#: :func:`code_fingerprint`, so a package that holds one is refused.
COMPILED_SUFFIXES: Final = frozenset({".pyc", ".pyo", ".so", ".pyd"})


def source_package(origin: str | None) -> Path:
    """
    The directory of the package ``hqnn_forge`` whose ``__init__`` is ``origin``.

    Raises
    ------
    RuntimeError
        If ``origin`` is not a ``*.py`` file (compiled files only, a zip
        archive, no origin): the package's code cannot be fingerprinted.
    """
    path = Path(origin or "")
    if path.suffix != ".py" or not path.is_file():
        raise RuntimeError(
            f"hqnn_forge was not imported from Python source files ({path}), so the "
            f"feature cache cannot tell which code computed its entries; run with "
            f"--no-cache (cache_dir=None)."
        )
    return path.parent


def code_files(package: Path | None = None, script: Path | None = None) -> dict[str, Path]:
    """
    The source files whose content enters the cache key, by name.

    Parameters
    ----------
    package:
        A package directory.  Default: the directory of the imported
        ``hqnn_forge``, wherever it is installed.
    script:
        A script.  Default: this file.

    Returns
    -------
    dict
        ``"<package directory name>/<path below it, with />"`` → path, for
        every ``*.py`` file below ``package`` at any depth, and
        ``"<file name of the script>"`` → ``script``.  Names do not depend
        on where the package or the script is installed.

    Raises
    ------
    RuntimeError
        If the default package was not imported from a ``*.py`` file below
        its directory (compiled files only, a zip archive), or if the
        package holds a module that is not source (a ``*.pyc`` outside
        ``__pycache__``, an extension module): its code cannot be
        fingerprinted.
    """
    if package is None:
        package = source_package(hqnn_forge.__file__)
    compiled = sorted(
        path
        for path in package.rglob("*")
        if path.suffix in COMPILED_SUFFIXES
        and "__pycache__" not in path.relative_to(package).parts
        and path.is_file()
    )
    if compiled:
        raise RuntimeError(
            f"{package} holds modules that are not Python source ({compiled[0]}), so the "
            f"feature cache cannot tell which code computed its entries; run with "
            f"--no-cache (cache_dir=None)."
        )
    script = Path(__file__) if script is None else script
    files = {
        f"{package.name}/{path.relative_to(package).as_posix()}": path
        for path in package.rglob("*.py")
        if path.is_file()
    }
    files[script.name] = script
    return files


def code_fingerprint(files: Mapping[str, Path] | None = None) -> str:
    """
    SHA-256 over the names and contents of the files that compute features.

    ::

        code = sha256(json({name: sha256(bytes of the file) as hex, ...}))

    with ``json`` the canonical form of :func:`cache_key` (keys sorted, so
    the files enter in the order of their names, whatever order they are
    read in) and the names those of :func:`code_files`, the default for
    ``files``.  A changed byte, a new, removed, renamed or moved file each
    give another digest.  No attempt is made to find the modules a feature
    map really uses; the whole package and the script enter.
    """
    files = code_files() if files is None else files
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _code_before_imports() -> str | None:
    """
    :func:`code_fingerprint` of the package ``import hqnn_forge`` is about to
    load and of this script, or ``None`` where it cannot be had.

    The package is found with :func:`importlib.util.find_spec`, which locates
    it without executing it; where ``hqnn_forge`` is imported already (a
    process that imports this script after it, as the tests do), it returns
    the spec of that module.
    """
    try:
        spec = importlib.util.find_spec("hqnn_forge")
        if spec is None:
            return None
        return code_fingerprint(code_files(source_package(spec.origin)))
    except (RuntimeError, OSError, ValueError):
        return None


#: The code digest before the imports of numpy, torch and ``hqnn_forge``
#: (:func:`_code_before_imports`), the first of the two that
#: :data:`CODE_SHA256` is compared with (#574).  ``None`` where the code
#: cannot be fingerprinted.
CODE_SHA256_BEFORE_IMPORTS: str | None = _code_before_imports()


def _distribution_name(name: str) -> str:
    """``name`` normalised as PEP 503: lowercase, every run of ``-``, ``_`` and ``.`` one ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_distributions(path: Sequence[str] | None = None) -> dict[str, str]:
    """
    The name and version of every installed distribution, the
    ``distributions`` part of the cache key (#542).

    Parameters
    ----------
    path:
        Where to look.  Default: ``sys.path``, the distributions this
        process can import.

    Returns
    -------
    dict
        Normalised name (:func:`_distribution_name`) → version, sorted by
        name, for every distribution :func:`importlib.metadata.distributions`
        finds.  Where one name is installed twice, the first on the path
        counts, as for :func:`importlib.metadata.version`; a distribution
        without a name in its metadata is left out.  Unlike :func:`key_environment`, nothing
        is selected: the distributions a feature is computed with are not
        known in advance (PennyLane computes through autoray; sympy and
        triton are imported only during a run), so all of them enter, and an
        upgrade of one that computes nothing (ruff, say) is a miss too.
    """
    found = (
        importlib.metadata.distributions()
        if path is None
        else importlib.metadata.distributions(path=list(path))
    )
    versions: dict[str, str] = {}
    for dist in found:
        name = dist.metadata.get("Name")
        if name:
            versions.setdefault(_distribution_name(name), dist.version)
    return dict(sorted(versions.items()))


#: :func:`installed_distributions` before the imports of numpy, torch and
#: ``hqnn_forge``, the first of the two readings that :data:`DISTRIBUTIONS`
#: is compared with, as :data:`CODE_SHA256_BEFORE_IMPORTS` is for the code
#: (#887).
DISTRIBUTIONS_BEFORE_IMPORTS: Final[dict[str, str]] = installed_distributions()


import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

import hqnn_forge
from hqnn_forge.benchmark import fingerprint, fit_and_predict, sample_configs
from hqnn_forge.data import (
    load_cervical_cancer_risk,
    load_iranian_churn,
    load_taiwanese_bankruptcy,
)
from hqnn_forge.diagnostics import separation_measures
from hqnn_forge.encoding import (
    AUTO_BACKPROP_MAX_QUBITS,
    QuantumEncodingLayer,
)
from hqnn_forge.evaluation import pr_auc
from hqnn_forge.experiment import COMPARED_VERSIONS, environment, plain_data
from hqnn_forge.models import (
    BinaryClassifierBase,
    ClassicalBaseline,
    HybridBinaryClassifier,
    LinearClassifier,
)
from hqnn_forge.noise import apply_readout_error, validate_readout_error
from hqnn_forge.preprocessing import (
    EIGENVALUE_GAP_WARN,
    PCANormalizer,
    smote,
    standardise_features,
    standardise_with_centred_columns,
    stratified_kfold,
)
from hqnn_forge.rydberg import (
    AQUILA_LIMITS,
    DEFAULT_C6,
    MAX_ATOMS,
    AtomRegister,
    DeviceLimits,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
    shortest_drive_step,
)
from hqnn_forge.utils import FocalLoss

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
RowArray = npt.NDArray[np.intp]

#: The trained analog arms (#891): the pulse of arm A's and of arm B's map trained end to end
#: with a linear head, at every grid point ("Arms" and *Trained pulses* in the module docstring).
TRAINED_PULSE_ARMS: tuple[str, ...] = ("A-hybrid", "B-hybrid")
#: Arms that can be selected with ``--arms``; ``D`` includes the ``D-hybrid`` row.
ARMS: tuple[str, ...] = ("A", "B", "C", "D", *TRAINED_PULSE_ARMS)
#: The arms of a run without ``--arms``: those of every run before #891.  The trained analog
#: arms run only when named (*Trained pulses*, "Cost").
DEFAULT_ARMS: tuple[str, ...] = ("A", "B", "C", "D")
#: Arms that build an atom register at every grid point, and with it a Hamiltonian of
#: :data:`~hqnn_forge.rydberg.MAX_ATOMS` atoms at most.
REGISTER_ARMS: frozenset[str] = frozenset({"A", "B", *TRAINED_PULSE_ARMS})
#: Arms without interactions, whose lines do not depend on ``V/Ω`` or the geometry: computed once
#: per ``γ/Ω`` and fold and reused at every other ``V/Ω`` and geometry ("The grid").
NONINTERACTING_ARMS: tuple[str, ...] = ("B", "B-hybrid")
#: ``Ω_max/Ω`` of a trained pulse: its untrained segments, at ``Ω_max/2``, are arm A's Ω
#: (*Trained pulses* in the module docstring).
PULSE_OMEGA_MAX_RATIO: Final = 2.0
#: The two heads of every fixed representation.
HEADS: tuple[str, ...] = ("linear", "mlp")
#: Datasets by name; the position seeds the dataset's folds, so it is fixed.
DATASETS: tuple[str, ...] = (
    "positive-control",
    "iranian-churn",
    "taiwanese-bankruptcy",
    "cervical-cancer-risk",
)
#: Shapes of the atom array that ``--geometry`` can select ("Geometry" in the module docstring).
GEOMETRIES: tuple[str, ...] = ("chain", "ring", "grid")
#: Losses by name.  ``bce`` makes the linear head on the inputs a logistic regression.
LOSSES: dict[str, Callable[[], nn.Module]] = {"bce": nn.BCEWithLogitsLoss, "focal": FocalLoss}


#: Fewest rows the separation measures accept as a subsample limit (``max_rows`` of
#: :func:`~hqnn_forge.diagnostics.separation_measures`).
MIN_SEPARATION_ROWS = 3


def _positive_integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and not value < 1


def _integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _positive_real(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and not value <= 0
    )


#: Validation predicate and shared bound wording for each tunable training setting.
TRAINING_SETTING_RULES: dict[str, tuple[Callable[[Any], bool], str]] = {
    "lr": (_positive_real, "finite and > 0"),
    "max_epochs": (_positive_integer, ">= 1"),
    "batch_size": (_positive_integer, ">= 1"),
    "patience": (
        lambda value: value is None or _positive_integer(value),
        ">= 1 or None",
    ),
}

#: Training settings the shared search space may vary, as in ``hqnn_forge.benchmark``.
TUNABLE: frozenset[str] = frozenset(TRAINING_SETTING_RULES)

#: Rows a frozen circuit evaluates at a time.
_CIRCUIT_CHUNK = 1024
#: Axis of arm D's embedding rotation; the layer does not keep it, so its config reads it here.
_CIRCUIT_ROTATION: Final = "X"
#: Second entry of the seed sequence of the seeds that belong to the run, not to a fold.
_RUN_STREAM = 1 << 16
#: How a sampled matrix's stream is seeded, recorded as ``"shot_stream"`` in the config of
#: every map with shots: :func:`shot_stream_seed` ("Measurement" in the module docstring, #523).
SHOT_STREAM: Final = "per-matrix"
#: Pulse encodings that ``--encoding`` can select ("Device realism" in the module docstring).
ENCODINGS: tuple[str, ...] = ("square", "global-drive")
#: The ``levels`` of a continuous pattern, ``h_i = σ(x_i)``: the library's ``levels=None``.
#: Spelled out because ``levels`` has no default, so ``None`` in :class:`Settings` means
#: "not stated", which the global drive refuses.
CONTINUOUS: Final = "continuous"
#: Devices that ``--device`` can select, with the limits of their preset (:func:`device_preset`):
#: the pulse's and the register's.
DEVICES: dict[str, DeviceLimits] = {"aquila": AQUILA_LIMITS}
#: Aquila's detection error ``(p01, p10)``: *Hardware realism* in ``docs/rydberg-model.md``.
AQUILA_READOUT_ERROR: Final = (0.01, 0.08)
#: Aquila's shot-to-shot position spread in µm: *Hardware realism* in ``docs/rydberg-model.md``.
AQUILA_POSITION_JITTER: Final = 0.2
#: Aquila's RMS shot-to-shot variance in the detuning, in rad/µs (Wurtz et al. 2023, §1.5):
#: *Hardware realism* in ``docs/rydberg-model.md`` (#889).
AQUILA_DETUNING_JITTER: Final = 0.18
#: Aquila's RMS relative Rabi frequency inhomogeneity over the user region (Wurtz et al. 2023,
#: §1.5), a static pattern: *Hardware realism* in ``docs/rydberg-model.md`` (#889).
AQUILA_RABI_SPREAD: Final = 0.02
#: Aquila's RMS relative shot-to-shot variance in the Rabi frequency (Wurtz et al. 2023, §1.5),
#: a fluctuation of the global Ω: *Hardware realism* in ``docs/rydberg-model.md`` (#896).
AQUILA_GLOBAL_RABI_JITTER: Final = 0.008
#: Aquila's RMS detuning inhomogeneity over the user region, in rad/µs (Wurtz et al. 2023,
#: §1.5), a static pattern: *Hardware realism* in ``docs/rydberg-model.md`` (#897).
AQUILA_DETUNING_SPREAD: Final = 0.37
#: Shots per sample of the Aquila preset: "about 100 shots are typical" (*Hardware realism*).
AQUILA_SHOTS: Final = 100
#: Segments per edge of the Aquila preset's ramp ("Device realism", *Step counts*): the
#: smallest power of two whose segmentation error was at most ``1e-4`` on the default grid.
AQUILA_RAMP_SEGMENTS: Final = 32
#: A preset's edge at the slew bound is a whole number of ``1/10⁴`` µs: the 0.0503 µs that
#: ``docs/rydberg-model.md`` gives for the datasheet's slew bound at the reference Ω
#: (:func:`ramp_at_slew_bound`).
RAMP_STEPS_PER_US: Final = 10_000


def ramp_at_slew_bound(omega: float, slew: float) -> float:
    """
    The shortest edge, in µs, whose slope ``Ω / t_ramp`` is at most ``slew``.

    ``t_ramp = k / 10⁴`` with the smallest integer ``k`` such that
    ``Ω / t_ramp <= slew``: ``k = ceil(10⁴ Ω / slew)``, raised by one where
    the division, rounded in ``float64``, would still put ``Ω / t_ramp``
    above ``slew`` (``Ω = 4.325``: ``Ω / 0.0173`` rounds to just above 250),
    and lowered by one where the product rounded up past a whole ``k``
    (``Ω = 3.05 + 1 ulp``: ``10⁴ Ω / 250`` rounds to ``122.00000000000001``,
    and ``Ω / 0.0122`` is ``250``), with the comparison ``device_violations``
    makes.  Rounding up, never to the nearest, so that the edge
    does not break the bound it is set to.  At the reference
    ``Ω = 4π`` rad/µs and Aquila's ``400`` rad/µs² this is ``0.0315`` µs
    (``Ω/400 = 0.031416`` µs), a slope of ``398.93`` rad/µs², shorter than
    the 0.05 µs the preset takes instead (:func:`device_preset`); at the
    datasheet's ``250`` rad/µs², the preset's bound before #838, it is
    ``0.0503`` µs (``Ω/250 = 0.050265`` µs), a slope of ``249.83`` rad/µs².

    Parameters
    ----------
    omega:
        Peak Rabi frequency Ω in rad/µs, finite and ``> 0``.
    slew:
        Largest ``|dΩ/dt|`` in rad/µs², finite and ``> 0``.
    """
    k = math.ceil(RAMP_STEPS_PER_US * omega / slew)
    while omega / (k / RAMP_STEPS_PER_US) > slew:
        k += 1
    while k > 1 and omega / ((k - 1) / RAMP_STEPS_PER_US) <= slew:
        k -= 1
    return k / RAMP_STEPS_PER_US


def omega_t_to_read(time: float, omega: float, t_ramp: float = 0.0) -> float:
    """
    The smallest pulse area ``ΩT``, in rad, whose pulse lasts until ``time`` µs (#810).

    A readout time ``t`` is read when it is at most the pulse's duration,
    ``t <= ΩT/Ω + t_ramp`` (``t_ramp = 0`` for the square pulse), the sum
    :class:`Settings` and the map compare, in ``float64``.  In exact
    arithmetic the bound is ``ΩT >= Ω (t − t_ramp)``.  Each operation rounds,
    though: at ``Ω = 4π`` rad/µs, ``(Ω t)/Ω`` is one ulp below ``t`` for 10 of
    the 200 times ``0.05, 0.10, …, 10`` µs (2.75 µs among them), and a
    suggestion of ``Ω t`` would be refused again.  So the value starts at the
    rounded ``Ω (t − t_ramp)``, steps up one double at a time while the bound,
    evaluated as the check evaluates it, still fails, and down while the
    double below it still passes.  ``ΩT/Ω`` and the sum round monotonically,
    so every ``ΩT`` at or above the result passes too.

    Parameters
    ----------
    time:
        The last readout time in µs, ``> t_ramp``.
    omega:
        Rabi frequency Ω in rad/µs, finite and ``> 0``.
    t_ramp:
        Edge of a ramped drive in µs, ``0`` for the square pulse.
    """

    def reads(area: float) -> bool:
        return not time > area / omega + t_ramp

    area = omega * (time - t_ramp)
    while not reads(area):
        area = math.nextafter(area, math.inf)
    while reads(below := math.nextafter(area, 0.0)) and below > 0:
        area = below
    return area


def device_preset(device: str, omega: float) -> dict[str, Any]:
    """
    The :class:`Settings` fields ``--device`` sets, for a run at Rabi frequency ``omega``.

    ``"aquila"``, from *Hardware realism* in ``docs/rydberg-model.md``:

    * ``readout_error``: ``(0.01, 0.08)``, ground read as excited and
      excited read as ground;
    * ``position_jitter``: ``0.2`` µm;
    * ``detuning_jitter``: ``0.18`` rad/µs, the "RMS shot-to-shot variance
      in the detuning" of Aquila's datasheet, and ``rabi_spread``: ``0.02``,
      its "RMS relative Rabi frequency inhomogeneity over the user region"
      (Wurtz et al. 2023, §1.5; #889, see "Device realism" in the module
      docstring for why the preset sets them);
    * ``global_rabi_jitter``: ``0.008``, its "RMS relative shot-to-shot
      variance in the Rabi frequency" (§1.5; #896), a fluctuation of the
      global Ω;
    * ``detuning_spread``: ``0.37`` rad/µs, its "RMS detuning inhomogeneity
      over the user region" (§1.5; #897), a static pattern;
    * ``global_detuning_jitter``: ``0.0`` (#905): no source splits the
      0.18 rad/µs between the laser and the atoms, so all of it is drawn per
      atom, and setting it makes ``--global-detuning-jitter`` refused beside
      the preset; the map neither draws for it nor records it at ``0.0``,
      so the preset's configs and cache keys are those of before;
    * ``global_detuning_offset``: ``0.0`` (#906): the "Systematic error in
      global detuning from specified value", 0.63 rad/µs (§1.5), is given
      without a sign, so the preset sets no ``δ``, and setting it to ``0.0``
      makes ``--global-detuning-offset`` refused beside the preset; the map
      does not record it at ``0.0``, so the preset's configs and cache keys
      are those of before;
    * ``encoding``: ``"global-drive"`` with ``t_ramp`` the longer of the
      edge at the slew bound, :func:`ramp_at_slew_bound` of Ω and
      ``omega_slew_max`` = 400 rad/µs², and ``min_time_step``, the 0.05 µs
      between two waveform points (#836): an edge is one linear segment
      between two points, so it lasts at least that whatever the slope.
      ``Ω/400 <= 15.8/400 = 0.0395`` µs, so the step binds and the edge is
      ``0.05`` µs at every ``Ω <= 15.8`` rad/µs, the reference Ω among
      them (#838).  Earlier preset runs used ``Ω/250`` rounded up, the
      datasheet's slew bound (#824): ``0.0503`` µs at the reference Ω and
      ``0.0632`` µs at ``Ω = 15.8``, and from #836 on at least ``0.05`` µs.
      :data:`AQUILA_RAMP_SEGMENTS` (32) segments per edge;
    * ``shots``: ``100``.

    It does not set ``levels`` or ``jitter_samples``: the resolution of the
    device's pattern was never verified, and the number of displaced
    registers is a Monte Carlo choice, not a device value, so a run states
    both, as without the preset ("Device realism" in the module docstring).
    Nor does it set ``n_steps``, whose default it was checked against
    (*Step counts* there).

    Raises
    ------
    ValueError
        For a ``device`` not in :data:`DEVICES`.
    """
    if device not in DEVICES:
        raise ValueError(f"device must be one of {list(DEVICES)}; got {device!r}.")
    limits = DEVICES[device]
    return {
        "readout_error": AQUILA_READOUT_ERROR,
        "position_jitter": AQUILA_POSITION_JITTER,
        "detuning_jitter": AQUILA_DETUNING_JITTER,
        "rabi_spread": AQUILA_RABI_SPREAD,
        "global_rabi_jitter": AQUILA_GLOBAL_RABI_JITTER,
        "detuning_spread": AQUILA_DETUNING_SPREAD,
        "global_detuning_jitter": 0.0,
        "global_detuning_offset": 0.0,
        "encoding": "global-drive",
        "t_ramp": max(ramp_at_slew_bound(omega, limits.omega_slew_max), limits.min_time_step),
        "n_ramp_segments": AQUILA_RAMP_SEGMENTS,
        "shots": AQUILA_SHOTS,
    }


@dataclass(frozen=True)
class Settings:
    """
    Every setting of a run; recorded in each line as ``settings``.

    The counts (``n_atoms``, ``n_steps``, ``shots``, ``hidden``,
    ``circuit_layers``, ``n_splits``, ``max_folds``, ``validation_folds``,
    ``max_epochs``, ``batch_size``, ``patience``, ``n_trials``,
    ``inner_folds``, ``n_samples`` and ``max_separation_rows``) and the seeds
    (``random_state``, ``separation_seed``) are each a
    :class:`numbers.Integral` other than ``bool`` (a NumPy integer is stored
    as given), or ``None`` where stated, within the bound given below.  A
    count whose bound binds only with an arm or with tuning must still be an
    integer without it (#638); a field used only with some settings, such as
    ``n_steps`` (``γ > 0``) or ``n_samples`` (the positive control), is
    checked without them too (#871).

    Attributes
    ----------
    n_atoms:
        Atoms ``N >= 1`` of the array: the number of PCA components, of inputs
        and of qubits of arm D.  At most :data:`~hqnn_forge.rydberg.MAX_ATOMS`
        (10) with arm A, B, ``A-hybrid`` or ``B-hybrid``, the limit of the
        Rydberg maps and of :class:`~hqnn_forge.encoding.AnalogRydbergLayer`,
        and at most
        :data:`~hqnn_forge.encoding.AUTO_BACKPROP_MAX_QUBITS` (12) with arm
        D: both of its circuits run on ``default.qubit`` with backprop, and
        12 qubits is where the library stops choosing that pair for memory.
        The frozen circuit evaluates ``1024`` rows at a time, each a state of
        ``2^N`` ``complex128`` amplitudes, so ``1024 · 16 · 2^N`` bytes per
        copy of the batch: 64 MiB at 12 qubits, doubling with each further
        one (1 GiB at 16); ``D-hybrid`` trains through backprop, measured at
        more than 1 GB for a batch of 64 at 14 qubits.  The positive control
        has a bound of its own, :data:`POSITIVE_CONTROL_MAX_ATOMS` (12) with
        every arm, checked by :func:`positive_control` when it is loaded:
        each PCA fit takes the covariance of its ``2^N − 1`` columns.
    omega:
        Rabi frequency Ω in rad/µs, a finite number ``> 0`` (no ``bool``),
        as the pulse encodings take it and as :func:`ramp_at_slew_bound`
        needs it for the edge of :func:`device_preset`.  Default: the
        reference ``4π``.
    omega_t:
        Pulse area ``ΩT`` in rad, the same at every grid point, a finite
        number ``> 0`` (no ``bool``), stored as a float; ``--omega-t``.
        Default π.  ``T = omega_t / omega``; a longer pulse reads later
        (``readout_times``) but at the same ``n_steps`` takes longer steps,
        and some statements of ``docs/rydberg-model.md`` hold for ``π`` only
        (*A longer pulse* and the items after it under "Readout times" in the
        module docstring, #810).
    c6:
        ``C6`` in rad/µs · µm⁶, a finite number ``> 0`` (no ``bool``).
        Default :data:`~hqnn_forge.rydberg.DEFAULT_C6`.  The feature map
        takes any finite ``C6``, but every register's spacing is a multiple
        of the blockade radius ``(C6/Ω)^(1/6)`` (:func:`spacing`), which
        needs ``C6 > 0``.
    v_over_omega, gamma_over_omega:
        The values whose product is the grid, each finite; ``V/Ω > 0``,
        ``γ/Ω >= 0``.
    geometries:
        A non-empty tuple of distinct :data:`GEOMETRIES`, each run over the
        whole grid.  Default ``("chain",)``.  With arm A or B, ``"ring"``
        needs ``n_atoms >= 3`` and ``"grid"`` a shape :func:`grid_shape`
        accepts.
    grid_cols:
        Columns of the grid geometry, ``None`` for the default shape of
        :func:`grid_shape`; only with ``"grid"`` in ``geometries``.
    n_steps:
        Solver steps of every map with ``γ > 0``, ``>= 1``: the square
        pulse's count over the whole pulse ``T``, which a global drive's
        plateau keeps and its short edge segments scale down (*Step counts*
        in the module docstring).  Not scaled with ``omega_t``:
        ``200 · omega_t/π`` keeps the step of the default (#810).
    shots:
        ``None`` for exact features, or the bitstrings per sample (``>= 1``),
        each feature matrix drawn from a stream of its own ("Measurement" in the
        module docstring).
    readout_error:
        ``None`` (default) for a readout without error, or the detection
        error ``(p01, p10)`` of every atom of arms A and B and every qubit of
        arm D: ``p01`` = P(read 1 | state 0), ``p10`` = P(read 0 | state 1),
        each a number in ``[0, 1]`` (the rule of
        :func:`hqnn_forge.noise.validate_readout_error`), stored as a tuple of
        two floats.  "Device realism" in the module docstring.
    position_jitter, jitter_samples:
        ``σ`` in µm, a finite number ``>= 0`` (default ``0.0``: fixed
        positions), and ``K``, the number of realisations, an integer
        ``>= 1``, required with ``σ > 0``, ``detuning_jitter > 0``,
        ``global_rabi_jitter > 0`` or ``global_detuning_jitter > 0`` and
        refused without any, as by
        :class:`~hqnn_forge.rydberg.RydbergFeatureMap`.  The displacements
        are drawn from :func:`jitter_seed`.
    detuning_jitter, rabi_spread:
        ``σ_Δ`` in rad/µs and ``s`` (dimensionless), each a finite number
        ``>= 0`` (default ``0.0``: off), the map's options of the same names
        (#889): an offset ``σ_Δ w_ki`` of each atom's detuning in each of the
        ``K`` realisations, and one static pattern ``Ω (1 + s u_i)`` of the
        atoms' Rabi frequencies, both drawn from :func:`jitter_seed`.
    global_rabi_jitter:
        ``s_g`` (dimensionless), a finite number ``>= 0`` (default ``0.0``:
        off), the map's option of the same name (#896): every atom of
        realisation ``k`` driven at ``Ω (1 + s u_i)(1 + s_g g_k)``, one
        ``g_k`` for the array, drawn from :func:`jitter_seed` and averaged
        over the same ``K`` realisations.
    detuning_spread:
        ``σ_s`` in rad/µs, a finite number ``>= 0`` (default ``0.0``: off),
        the map's option of the same name (#897): one static pattern
        ``Δ_i + σ_s v_i`` of the atoms' detunings, drawn from
        :func:`jitter_seed` right after the Rabi-frequency pattern, and not
        averaged.
    global_detuning_jitter:
        ``σ_c`` in rad/µs, a finite number ``>= 0`` (default ``0.0``: off),
        the map's option of the same name (#905): every atom of realisation
        ``k`` detuned by ``Δ_i + σ_Δ w_ki + σ_c c_k``, one ``c_k`` for the
        array, drawn from :func:`jitter_seed` and averaged over the same
        ``K`` realisations.  ``--device aquila`` sets it to ``0.0``.
    global_detuning_offset:
        ``δ`` in rad/µs, a finite number of either sign (no ``bool``;
        default ``0.0``: off), the map's option of the same name (#906):
        every atom detuned by ``Δ_i + δ``, one fixed ``δ`` for the array and
        the run, drawn from nothing, so it needs no ``jitter_samples``.
        ``--device aquila`` sets it to ``0.0``.
    encoding:
        A value of :data:`ENCODINGS`: ``"square"`` (default,
        :class:`~hqnn_forge.rydberg.PulseEncoding`) or ``"global-drive"``
        (:class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding`), built by
        :func:`pulse_encoding`.
    levels, t_ramp, n_ramp_segments:
        The global drive's pattern resolution ``L``, an integer ``>= 2`` or
        :data:`CONTINUOUS` (``h_i = σ(x_i)``, the library's ``levels=None``);
        its edge in µs, a finite number in ``[0, T]`` with
        ``T = omega_t / omega``; and its segments per edge, an integer
        ``>= 1``, required with ``t_ramp > 0`` and refused with
        ``t_ramp = 0``.  ``levels`` and ``t_ramp`` have no default and are
        required with ``"global-drive"``; all three are refused with
        ``"square"``.  ``None`` means not given.
    device:
        ``None`` (default) or a key of :data:`DEVICES`.  The preset's fields
        (:func:`device_preset`) must hold its values, and the pulse must
        keep the device's limits: a violation of any of them, named by
        :meth:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding.device_violations`,
        is refused.  With arm A or B, so must the nominal register of every
        geometry and ``V/Ω``: a violation of ``min_spacing``, ``region`` or
        ``min_row_spacing``,
        named by :meth:`~hqnn_forge.rydberg.AtomRegister.device_violations`
        with its grid point, is refused too.  So must every program of
        ``readout_times`` (:meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`),
        also once the SDK's ``discretize`` has rounded its times to Aquila's
        1 ns ``timeResolution`` (#853), and so must the pulse (#857).
    readout_times:
        ``None`` (default): every map of arms A and B reads once, at the
        end of its pulse.  Or ``n_t >= 1`` strictly increasing times in µs
        from the start of the drive, each a finite number ``>= 0`` (no
        ``bool``), at most the duration of the pulse (``T = omega_t / omega``,
        ``T + t_ramp`` with a ramped drive) and, with a ramp, at least
        ``2 t_ramp``: the form and the bounds of
        :class:`~hqnn_forge.rydberg.RydbergFeatureMap`'s ``readout_times``
        (#804), stored as a tuple of floats.  The maps then read at each, and
        their features are ``n_t`` blocks of ``N`` (of ``N + N(N−1)/2`` with
        ``correlations``), time-major ("Readout times" in the module
        docstring).  The times never change the pulse: a later time needs a
        larger ``omega_t`` (#805).
    correlations:
        ``False`` (default): every map of arms A and B reads ``⟨n_i⟩``.
        ``True`` (``--correlations``, #820): each readout also holds the pair
        correlations ``⟨n_i n_j⟩``, ``i < j``, the map's ``correlations``, so
        a block of ``N + N(N−1)/2`` ("Pair correlations" in the module
        docstring).  A ``bool``, as the map takes it.
    arms:
        A non-empty subset of :data:`ARMS`.  Default :data:`DEFAULT_ARMS`,
        ``("A", "B", "C", "D")``: the trained analog arms ``A-hybrid`` and
        ``B-hybrid`` run only when named (*Trained pulses* in the module
        docstring).
    hidden:
        Hidden width of the MLP head, ``>= 1``.
    standardise:
        Whether every head except those of ``D-hybrid``, ``A-hybrid`` and
        ``B-hybrid`` sees its features standardised on the fold's real
        training rows (step 4 of the module docstring) or as the map returns
        them.  Default ``True``.
    circuit_layers:
        Variational layers of arm D's circuit, ``>= 1`` with arm D, and the
        pulse segments ``K`` of ``A-hybrid`` and ``B-hybrid``, ``>= 1`` with
        them: the ``n_layers`` of ``D-hybrid``'s classifier, which
        ``HybridBinaryClassifier(encoding_type="analog")`` reads as its
        segments (*Trained pulses* in the module docstring).
    n_splits, max_folds:
        Outer folds, ``>= 2``, and how many of them are run, in
        ``[1, n_splits]`` (``None``: all).
    validation_folds:
        One ``validation_folds``-th of a training part is the validation
        split, ``>= 2``.
    loss:
        A key of :data:`LOSSES`.
    lr, max_epochs, batch_size, patience:
        Adam learning rate (finite and ``> 0``) and the ``train_model`` settings
        (``max_epochs``, ``batch_size`` and ``patience`` ``>= 1``, ``patience``
        also ``None``), unless tuned.  ``patience=None`` is no early
        stopping: every model trains for ``max_epochs`` epochs
        (``--patience 0``, recorded as ``null``; a negative ``--patience`` is a
        command-line error).
    n_trials, inner_folds, search_space:
        The tuning budget, ``>= 0`` (0 trials: no tuning), its inner folds,
        ``>= 2`` with ``n_trials >= 1``, and its search space; its values are
        held to the bounds above.
    n_samples:
        Samples of the positive control, ``>= 1``.
    drop_duplicates:
        Load Iranian Churn without the 300 rows that repeat an earlier one
        (``Data`` in the module docstring).  No effect on the other
        datasets.  Default ``False``, the file as published.
    random_state:
        Root seed of every split, draw, initialisation and batch order,
        ``>= 0``, as :class:`numpy.random.SeedSequence` takes it.
    max_separation_rows:
        Maximum rows used to compute separation measures (pairwise distances
        and linear kernel), an integer ``>= 3``, or ``None`` to use all rows.
        Default 2000.  ``--max-separation-rows 0`` is ``None``.
    separation_seed:
        Seed for the class-stratified subsample draw when eligible rows
        exceed ``max_separation_rows``, ``>= 0``, as
        :func:`numpy.random.default_rng` takes it. Default 0.
    """

    n_atoms: int = 4
    omega: float = 4.0 * math.pi
    omega_t: float = math.pi
    c6: float = DEFAULT_C6
    v_over_omega: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
    gamma_over_omega: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0)
    geometries: tuple[str, ...] = ("chain",)
    grid_cols: int | None = None
    n_steps: int = 200
    shots: int | None = None
    readout_error: tuple[float, float] | None = None
    position_jitter: float = 0.0
    jitter_samples: int | None = None
    detuning_jitter: float = 0.0
    rabi_spread: float = 0.0
    global_rabi_jitter: float = 0.0
    detuning_spread: float = 0.0
    global_detuning_jitter: float = 0.0
    global_detuning_offset: float = 0.0
    encoding: str = "square"
    levels: int | str | None = None
    t_ramp: float | None = None
    n_ramp_segments: int | None = None
    device: str | None = None
    readout_times: tuple[float, ...] | None = None
    correlations: bool = False
    arms: tuple[str, ...] = DEFAULT_ARMS
    hidden: int = 8
    standardise: bool = True
    circuit_layers: int = 2
    n_splits: int = 10
    max_folds: int | None = None
    validation_folds: int = 5
    loss: str = "bce"
    lr: float = 0.01
    max_epochs: int = 100
    batch_size: int = 64
    patience: int | None = 10
    n_trials: int = 4
    inner_folds: int = 3
    search_space: Mapping[str, Sequence[Any]] = field(
        default_factory=lambda: {"lr": (0.003, 0.01, 0.03), "batch_size": (32, 128)}
    )
    n_samples: int = 600
    drop_duplicates: bool = False
    random_state: int = 0
    max_separation_rows: int | None = 2000
    separation_seed: int = 0

    def __post_init__(self) -> None:
        # First: T = omega_t / omega enters the checks of the ramp and the readout times, and
        # omega the device preset's edge (#871).
        if not _positive_real(self.omega_t):
            raise ValueError(
                f"omega_t, the pulse area ΩT, must be a finite number > 0 (rad); "
                f"got {self.omega_t!r}."
            )
        object.__setattr__(self, "omega_t", float(self.omega_t))
        if not _positive_real(self.omega):
            raise ValueError(
                f"omega, the Rabi frequency Ω, must be a finite number > 0 (rad/µs); "
                f"got {self.omega!r}."
            )
        # > 0, not only finite as the feature map takes it: every register's spacing is the
        # blockade radius (C6/Ω)^(1/6) scaled by (V/Ω)^(-1/6) (spacing), which needs C6 > 0.
        if not _positive_real(self.c6):
            raise ValueError(
                f"c6, the coefficient C6, must be a finite number > 0 (rad/µs · µm⁶); "
                f"got {self.c6!r}."
            )
        # The limit of the Rydberg maps, arm D's register and arm D's depth bind only where
        # those arms run.
        bounds = [MAX_ATOMS] if REGISTER_ARMS & set(self.arms) else []
        if "D" in self.arms:
            bounds.append(AUTO_BACKPROP_MAX_QUBITS)
        # A count is a numbers.Integral, not a bool (#638): NaN and floats fail the type check,
        # where a comparison with the bound would let NaN through.  A bound that binds only with
        # an arm or with tuning leaves the type check in place.
        if not _positive_integer(self.n_atoms) or (bounds and self.n_atoms > min(bounds)):
            raise ValueError(
                f"n_atoms must be >= 1, <= {MAX_ATOMS} with arm A or B (or A-hybrid or "
                f"B-hybrid) and <= {AUTO_BACKPROP_MAX_QUBITS} with arm D; got {self.n_atoms!r}."
            )
        if self.shots is not None and not _positive_integer(self.shots):
            raise ValueError(f"shots must be >= 1 or None; got {self.shots!r}.")
        # Also without a grid point of γ > 0, where the feature map would check it (#871).
        if not _positive_integer(self.n_steps):
            raise ValueError(f"n_steps must be >= 1; got {self.n_steps!r}.")
        if not isinstance(self.correlations, bool):
            # A TypeError, as the map raises it; named before any dataset is loaded.
            raise TypeError(f"correlations must be a bool; got {self.correlations!r}.")
        if not _positive_integer(self.hidden):
            raise ValueError(f"hidden must be >= 1; got {self.hidden!r}.")
        # Arm D's depth, and the pulse segments of the trained analog arms (Trained pulses).
        layers = self.circuit_layers
        if not _integer(layers) or ({"D", *TRAINED_PULSE_ARMS} & set(self.arms) and layers < 1):
            raise ValueError(
                f"circuit_layers must be an integer, >= 1 with arm D, A-hybrid or B-hybrid; "
                f"got {layers!r}."
            )
        # Also where tuning overrides them: a refused default should not depend on --trials.
        defaults = self.defaults
        for key, (predicate, bound) in TRAINING_SETTING_RULES.items():
            value = defaults[key]
            if not predicate(value):
                raise ValueError(f"{key} must be {bound}; got {value!r}.")
        # isfinite first: a comparison with NaN is false, so NaN would pass either bound.
        if not self.v_over_omega or not all(math.isfinite(v) and v > 0 for v in self.v_over_omega):
            raise ValueError(f"v_over_omega needs finite values > 0; got {self.v_over_omega}.")
        if not self.gamma_over_omega or not all(
            math.isfinite(g) and g >= 0 for g in self.gamma_over_omega
        ):
            raise ValueError(
                f"gamma_over_omega needs finite values >= 0; got {self.gamma_over_omega}."
            )
        unknown = sorted(set(self.arms) - set(ARMS))
        if unknown or not self.arms:
            raise ValueError(f"arms must be a non-empty subset of {list(ARMS)}; got {self.arms}.")
        geometries = tuple(self.geometries)
        if (
            not geometries
            or not set(geometries) <= set(GEOMETRIES)
            or len(set(geometries)) != len(geometries)
        ):
            raise ValueError(
                f"geometries must be distinct values of {list(GEOMETRIES)}, at least one; "
                f"got {self.geometries}."
            )
        if self.grid_cols is not None and "grid" not in geometries:
            raise ValueError(
                f"grid_cols is the shape of the grid geometry; got grid_cols={self.grid_cols} "
                f"with geometries {self.geometries}."
            )
        # Like the atom limits, the shapes bind only where a register is built.
        if REGISTER_ARMS & set(self.arms):
            if "ring" in geometries and self.n_atoms < 3:
                raise ValueError(
                    f"the ring geometry needs n_atoms >= 3 (a ring of {self.n_atoms} is a "
                    f"chain); got {self.n_atoms}."
                )
            if "grid" in geometries:
                grid_shape(self.n_atoms, self.grid_cols)
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {sorted(LOSSES)}; got {self.loss!r}.")
        for name, folds in (
            ("n_splits", self.n_splits),
            ("validation_folds", self.validation_folds),
        ):
            if not (_integer(folds) and folds >= 2):
                raise ValueError(f"{name} must be >= 2; got {folds!r}.")
        max_folds = self.max_folds
        if max_folds is not None and not (
            _positive_integer(max_folds) and max_folds <= self.n_splits
        ):
            raise ValueError(
                f"max_folds must lie in [1, {self.n_splits}] or be None; got {max_folds!r}."
            )
        if not (_integer(self.n_trials) and self.n_trials >= 0):
            raise ValueError(f"n_trials must be >= 0; got {self.n_trials!r}.")
        inner = self.inner_folds
        if not _integer(inner) or (self.n_trials and inner < 2):
            raise ValueError(
                f"inner_folds must be an integer, >= 2 with n_trials >= 1; got {inner!r}."
            )
        untunable = sorted(set(self.search_space) - TUNABLE)
        if untunable:
            raise ValueError(f"{untunable} cannot be tuned; choose from {sorted(TUNABLE)}.")
        empty = sorted(k for k, values in self.search_space.items() if len(values) == 0)
        if empty:
            raise ValueError(f"no values to draw from for {empty}.")

        for key, values in self.search_space.items():
            predicate, bound = TRAINING_SETTING_RULES[key]
            if not all(predicate(value) for value in values):
                raise ValueError(
                    f"search_space['{key}'] values must be {bound}; got {list(values)!r}."
                )

        rows = self.max_separation_rows
        if rows is not None and not (_positive_integer(rows) and rows >= MIN_SEPARATION_ROWS):
            raise ValueError(
                f"max_separation_rows must be an integer >= {MIN_SEPARATION_ROWS} or None; "
                f"got {rows!r}."
            )
        # Each is otherwise checked only where it is used (#871): n_samples when the positive
        # control is drawn, a seed where a SeedSequence or a generator is made from it.
        if not _positive_integer(self.n_samples):
            raise ValueError(f"n_samples must be >= 1; got {self.n_samples!r}.")
        for name, seed in (
            ("random_state", self.random_state),
            ("separation_seed", self.separation_seed),
        ):
            if not (_integer(seed) and seed >= 0):
                raise ValueError(f"{name} must be an integer >= 0; got {seed!r}.")
        self._check_realism()

    def _check_realism(self) -> None:
        """
        The detection error, the jitter, the encoding and the device ("Device realism").

        Each value as :class:`~hqnn_forge.rydberg.RydbergFeatureMap` and its
        encodings would take it, checked here so that a refused run names
        the field before any dataset is loaded; then the combinations: ``K``
        only with jitter, the global drive's settings only with it, and a
        device's preset values and limits.  ``readout_error`` is stored as a
        tuple of two floats.
        """
        object.__setattr__(self, "readout_error", validate_readout_error(self.readout_error))
        for name, unit in (
            ("position_jitter", "µm"),
            ("detuning_jitter", "rad/µs"),
            ("rabi_spread", "dimensionless"),
            ("global_rabi_jitter", "dimensionless"),
            ("detuning_spread", "rad/µs"),
            ("global_detuning_jitter", "rad/µs"),
        ):
            value = getattr(self, name)
            if not (
                isinstance(value, numbers.Real)
                and not isinstance(value, bool)
                and math.isfinite(value)
                and float(value) >= 0
            ):
                raise ValueError(f"{name} must be a finite number >= 0 ({unit}); got {value!r}.")
        # Either sign (#906): a fixed error of the global detuning whose sign no source gives.
        offset = self.global_detuning_offset
        if not (
            isinstance(offset, numbers.Real)
            and not isinstance(offset, bool)
            and math.isfinite(offset)
        ):
            raise ValueError(
                f"global_detuning_offset must be a finite number (rad/µs); got {offset!r}."
            )
        sigma = self.position_jitter
        delta_sigma = self.detuning_jitter
        fluctuation = self.global_rabi_jitter
        common = self.global_detuning_jitter
        count = self.jitter_samples
        averaged = [
            name
            for name, value in (
                ("position_jitter", sigma),
                ("detuning_jitter", delta_sigma),
                ("global_rabi_jitter", fluctuation),
                ("global_detuning_jitter", common),
            )
            if value > 0
        ]
        if not averaged and count is not None:
            raise ValueError(
                f"jitter_samples is the number of realisations of the position jitter, the "
                f"detuning jitter, the global Rabi-frequency jitter and the global detuning "
                f"jitter; got jitter_samples={count!r} with position_jitter={sigma!r}, "
                f"detuning_jitter={delta_sigma!r}, global_rabi_jitter={fluctuation!r} and "
                f"global_detuning_jitter={common!r}."
            )
        if averaged and count is None:
            option = averaged[0]
            raise ValueError(
                f"jitter_samples is required with {option} > 0: no number of realisations is "
                f"assumed; got {option}={getattr(self, option)!r} without it."
            )
        if count is not None and not _positive_integer(count):
            raise ValueError(f"jitter_samples must be an integer >= 1; got {count!r}.")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {list(ENCODINGS)}; got {self.encoding!r}.")
        drive = {
            "levels": self.levels,
            "t_ramp": self.t_ramp,
            "n_ramp_segments": self.n_ramp_segments,
        }
        if self.encoding == "square":
            for name, value in drive.items():
                if value is not None:
                    raise ValueError(
                        f"{name} is a setting of the global-drive encoding; got {name}={value!r} "
                        f"with encoding='square'."
                    )
        else:
            self._check_global_drive()
        self._check_readout_times()
        if self.device is not None:
            self._check_device()

    def _check_readout_times(self) -> None:
        """
        ``readout_times`` as :class:`~hqnn_forge.rydberg.RydbergFeatureMap` takes them (#804).

        A tuple or a list of finite numbers ``>= 0``, at least one, strictly
        increasing, each at most the duration of the pulse, ``T + t_ramp``
        (``t_ramp = 0`` for the square pulse), the same sum as the maps'
        ``evolution_time`` and the line's ``evolution_time_us``, and with a
        ramp at least ``2 t_ramp``, the program of both edges without a
        plateau; stored as a tuple of floats.  Checked here, after the
        encoding, so that a refused run names the field and the index before
        any dataset is loaded.

        A time after the pulse is refused naming ``--omega-t`` and
        :func:`omega_t_to_read` of the last time, ``ΩT_min``.  Under a
        ``device`` of :data:`DEVICES` the refusal also says when the pulse of
        ``ΩT_min`` breaks the device's ``duration_max`` (#819), which
        :meth:`_check_device` would refuse next: its whole duration is
        ``ΩT_min/Ω + t_ramp`` µs, the same ``float64`` operations as ``T +
        t_ramp`` of the encoding (``t = ΩT/Ω``) that
        :meth:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding.device_violations`
        compares, and the message is that method's.  ``ΩT/Ω + t_ramp`` rounds
        monotonically in ``ΩT``, and ``ΩT_min`` is the smallest area that
        reads the time, so every area that reads it lasts at least as long:
        when ``ΩT_min``'s pulse exceeds the bound, no ``--omega-t`` reads the
        time on that device.  ``ΩT`` changes no other bound of the pulse, nor
        the register.
        """
        times = self.readout_times
        if times is None:
            return
        if not isinstance(times, (tuple, list)):
            # A TypeError, as the map raises it.
            raise TypeError(
                f"readout_times must be None or a tuple or list of times in µs; got {times!r}."
            )
        if not times:
            raise ValueError(
                "readout_times must hold at least one time; leave it out (None) to read once, "
                "at the end of the pulse."
            )
        for k, t in enumerate(times):
            if not (
                isinstance(t, numbers.Real)
                and not isinstance(t, bool)
                and math.isfinite(t)
                and t >= 0
            ):
                raise ValueError(
                    f"readout_times[{k}] must be a finite number >= 0 (µs); got {t!r}."
                )
        for k in range(1, len(times)):
            if times[k] <= times[k - 1]:
                raise ValueError(
                    f"readout_times must be strictly increasing; got readout_times[{k - 1}]="
                    f"{times[k - 1]!r} and readout_times[{k}]={times[k]!r}."
                )
        # None with the square pulse, which _check_realism has already required.
        t_ramp = 0.0 if self.t_ramp is None else float(self.t_ramp)
        duration = self.evolution_time + t_ramp
        for k, t in enumerate(times):
            if t > duration:
                last = len(times) - 1
                needed = omega_t_to_read(float(times[last]), self.omega, t_ramp)
                device = self.device
                limits = DEVICES.get(device) if isinstance(device, str) else None
                bound = ""
                # The whole pulse of ``needed``, as the encoding's ``T + t_ramp`` is computed.
                longer = needed / self.omega + t_ramp
                if limits is not None and longer > limits.duration_max:
                    bound = (
                        f"  device={device!r} refuses that pulse (duration_max: T + t_ramp = "
                        f"{longer:.6g} µs exceeds {limits.duration_max:.6g} µs), and every "
                        f"larger omega_t lasts at least as long: no --omega-t reads until "
                        f"readout_times[{last}] under device={device!r}."
                    )
                raise ValueError(
                    f"readout_times[{k}] must be at most the duration of the pulse, "
                    f"{duration!r} µs (T = omega_t / omega = {self.evolution_time!r}, plus "
                    f"t_ramp with a ramp); got {t!r}.  The readout times never change the "
                    f"pulse: a later time needs a longer one, --omega-t (Settings.omega_t) of "
                    f"at least {needed!r} to read until readout_times[{last}] = "
                    f"{times[last]!r} µs.{bound}"
                )
            if t < 2 * t_ramp:
                raise ValueError(
                    f"readout_times[{k}] must be at least 2 * t_ramp = {2 * t_ramp!r} µs, the "
                    f"program of both edges without a plateau; got {t!r}."
                )
        object.__setattr__(self, "readout_times", tuple(float(t) for t in times))

    def _check_global_drive(self) -> None:
        """``levels``, ``t_ramp`` and ``n_ramp_segments`` of ``encoding="global-drive"``."""
        levels = self.levels
        if levels is None:
            raise ValueError(
                "levels is required with encoding='global-drive', without a default: the "
                "resolution of a device's pattern was never verified (docs/rydberg-model.md), "
                f"so a run states it, an integer >= 2 or {CONTINUOUS!r}."
            )
        if levels != CONTINUOUS and not (_integer(levels) and int(levels) >= 2):
            raise ValueError(f"levels must be an integer >= 2 or {CONTINUOUS!r}; got {levels!r}.")
        t_ramp = self.t_ramp
        if t_ramp is None:
            raise ValueError(
                "t_ramp is required with encoding='global-drive', without a default (0 is the "
                "square pulse)."
            )
        T = self.evolution_time
        if not (
            isinstance(t_ramp, numbers.Real)
            and not isinstance(t_ramp, bool)
            and math.isfinite(t_ramp)
            and 0 <= t_ramp <= T
        ):
            raise ValueError(
                f"t_ramp must be a finite number in [0, T] µs, T = omega_t / omega = {T!r}, so "
                f"that the pulse keeps its area; got {t_ramp!r}."
            )
        segments = self.n_ramp_segments
        if t_ramp == 0 and segments is not None:
            raise ValueError(
                f"n_ramp_segments is used only with t_ramp > 0; got "
                f"n_ramp_segments={segments!r} with t_ramp={t_ramp!r}."
            )
        if t_ramp > 0 and segments is None:
            raise ValueError(
                f"n_ramp_segments is required with t_ramp > 0: each edge is evolved as that many "
                f"constant segments, and no count is assumed; got t_ramp={t_ramp!r} without it."
            )
        if segments is not None and not _positive_integer(segments):
            raise ValueError(f"n_ramp_segments must be an integer >= 1; got {segments!r}.")

    def _check_device(self) -> None:
        """
        A device's preset values (:func:`device_preset`), then its limits.

        On the pulse, and with arm A or B on the programs of the readout
        times (:meth:`_check_programs`) and on the register of every grid point.

        The pulse is checked with its own
        :meth:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding.device_violations`,
        and, when it passes, also as the device runs it (#857), as
        :meth:`_check_programs` checks a program (#853): Ω's points as
        :func:`~hqnn_forge.rydberg.to_braket_ahs` exports them, each time
        rounded as the SDK's ``discretize`` rounds it to Aquila's 1 ns
        ``timeResolution``, :func:`~hqnn_forge.rydberg.shortest_drive_step`
        (in µs, compared with ``min_time_step`` exactly, as its docstring
        derives).  The run is refused when two points of Ω are then less than
        ``min_time_step`` apart, naming Ω, exact, and that step.  The preset's
        edge is 0.05 µs, so the pulse's points are on the grid when ``T`` is
        (``T + t_ramp = 0.3`` µs at the reference Ω), but ``T = ΩT/Ω`` is
        another duration at every Ω: at ``Ω = π/0.2035`` rad/µs (``ΩT = π``,
        ``T = 0.2035`` µs) the falling edge, from ``0.051 + 0.2035`` to
        ``0.051 + 0.2535`` µs, has both ends half way between two ns and
        becomes 49 ns.  This is checked whatever the readout times and arms,
        as the pulse's other bounds are; it is the pulse a run without
        readout times reads.
        """
        device = self.device
        if device not in DEVICES:
            raise ValueError(f"device must be None or one of {list(DEVICES)}; got {device!r}.")
        for name, value in device_preset(device, self.omega).items():
            if getattr(self, name) != value:
                raise ValueError(
                    f"device={device!r} sets {name}={value!r}; got {name}={getattr(self, name)!r}."
                )
        encoding = pulse_encoding(self)
        assert isinstance(encoding, GlobalDrivePulseEncoding)
        limits = DEVICES[device]
        violations = encoding.device_violations(limits)
        if not violations and (step := shortest_drive_step(encoding)) < limits.min_time_step:
            violations = [
                (
                    f"min_time_step: at Ω = {self.omega!r} rad/µs, two points of Ω are {step:g} "
                    "µs apart once the SDK's discretize rounds the exported pulse's times to "
                    f"Aquila's 1 ns timeResolution, below {limits.min_time_step:.6g} µs"
                )
            ]
        if violations:
            raise ValueError(
                f"device={device!r} refuses the pulse of every grid point (Ω, T and t_ramp are "
                f"settings of the run, the same at each): {'; '.join(violations)}."
            )
        # The register changes with the geometry and V/Ω (not γ/Ω), and is built only where
        # arm A or B runs, as the shapes above are checked; so are the readout programs.
        if not {"A", "B"} & set(self.arms):
            return
        self._check_programs(device)
        refused = [
            f"{geometry} at V/Ω = {v:g}: {'; '.join(found)}"
            for geometry in self.geometries
            for v in self.v_over_omega
            if (found := atom_register(self, geometry, v).device_violations(DEVICES[device]))
        ]
        if refused:
            points = "grid point" if len(refused) == 1 else "grid points"
            raise ValueError(
                f"device={device!r} refuses the register of {len(refused)} {points}, at its "
                f"nominal positions (the position jitter is the device's own spread about "
                f"them, not a setting): {'; '.join(refused)}."
            )

    def _check_programs(self, device: str) -> None:
        """
        Every program of ``readout_times`` against the device's limits (#805).

        A device reads destructively, so time ``t_k`` is a run of its own,
        the program of :meth:`~hqnn_forge.rydberg.RydbergFeatureMap.programs`
        (#804): the ramped drive with both edges kept and the plateau
        shortened to last ``t_k``.  Each is checked with its own
        :meth:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding.device_violations`,
        and the run is refused naming the time of every program that breaks a
        bound.  The programs depend on Ω, ``T``, ``t_ramp`` and the times
        alone, settings of the run, so they are the same at every grid point,
        as the pulse is: they are read off the map of the first one.  A
        program differs from the pulse only in a shorter plateau, so after the
        pulse's own check the one bound of :data:`DEVICES` it can break is
        ``min_time_step``, by a plateau ``t_k − 2 t_ramp`` between 0 and
        0.05 µs (#836).

        A device runs a program as the SDK's ``discretize`` rounds it, each
        time of Ω to Aquila's 1 ns ``timeResolution`` on its own, which can
        take 1 ns off a step whose two ends lie half way between two ns
        (*The drive on the device's grid* in
        :mod:`hqnn_forge.rydberg.braket_ahs`, #842).  So a program that
        passes ``device_violations`` is also checked as
        :func:`~hqnn_forge.rydberg.to_braket_ahs` exports it and the device
        rounds it, :func:`~hqnn_forge.rydberg.shortest_drive_step` (in µs,
        and compared with ``min_time_step`` exactly, as its docstring
        derives), and refused when two points of its Ω are then less than
        ``min_time_step`` apart, naming that step (#853): read at 0.1505 µs
        at the reference Ω, the falling edge from ``0.051 + 0.1005`` to
        ``0.051 + 0.1505`` µs becomes 49 ns.  Only that bound: a step of at
        least ``min_time_step − 1`` ns at ``Ω <= omega_max`` has a slope of
        at most ``15.8/0.049 = 322 <= 400`` rad/µs², and no two points of
        different Ω, the ends of an edge of 0.05 µs, round to one ns.
        Readout times off the 1 ns grid are not refused as such: the device
        runs most of them as written (372 of the 400 times ``0.15 + 0.0005 k``
        µs at the reference Ω).
        """
        if self.readout_times is None:
            return
        programs = feature_map(
            self,
            self.v_over_omega[0],
            self.gamma_over_omega[0],
            interactions=False,
            geometry=self.geometries[0],
        ).programs()
        limits = DEVICES[device]
        refused = []
        for k, (t, program) in enumerate(zip(self.readout_times, programs, strict=True)):
            assert isinstance(program, GlobalDrivePulseEncoding)
            found = program.device_violations(limits)
            if not found and (step := shortest_drive_step(program)) < limits.min_time_step:
                found = [
                    (
                        f"min_time_step: two points of Ω are {step:g} µs apart "
                        "once the SDK's discretize rounds the exported program's times to "
                        f"Aquila's 1 ns timeResolution, below {limits.min_time_step:.6g} µs"
                    )
                ]
            if found:
                refused.append(f"readout_times[{k}] = {t:g} µs: {'; '.join(found)}")
        if refused:
            times = "readout time" if len(refused) == 1 else "readout times"
            raise ValueError(
                f"device={device!r} refuses the programs of {len(refused)} {times} at every "
                f"grid point (Ω, T, t_ramp and the readout times are settings of the run, the "
                f"same at each): {'; '.join(refused)}."
            )

    @property
    def grid_shape(self) -> tuple[int, int] | None:
        """``(rows, cols)`` of the grid geometry (:func:`grid_shape`), ``None`` without it."""
        if "grid" not in self.geometries:
            return None
        return grid_shape(self.n_atoms, self.grid_cols)

    @property
    def evolution_time(self) -> float:
        """The pulse duration ``T = ΩT / Ω`` in µs."""
        return self.omega_t / self.omega

    @property
    def defaults(self) -> dict[str, Any]:
        """The training settings a tuning trial overrides."""
        return {
            "lr": self.lr,
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
        }

    def as_dict(self) -> dict[str, Any]:
        """
        Every field as plain data; ``readout_times`` only when given, ``correlations`` only when on.

        Without readout times the record is that of a run before #805, as the
        map's ``get_config()`` leaves the key out then (#804); without
        correlations that of a run before #820.
        """
        plain: dict[str, Any] = dataclasses.asdict(self)
        plain["search_space"] = {k: list(v) for k, v in self.search_space.items()}
        plain["geometries"] = list(self.geometries)
        if self.readout_error is not None:
            plain["readout_error"] = list(self.readout_error)
        if self.readout_times is None:
            del plain["readout_times"]
        else:
            plain["readout_times"] = list(self.readout_times)
        if not self.correlations:
            del plain["correlations"]
        return plain


#: ``--quick``: one fold of one small grid point, with dephasing so that the
#: solver's stepping runs, on a small positive control.
QUICK = Settings(
    v_over_omega=(1.0,),
    gamma_over_omega=(0.1,),
    n_steps=40,
    hidden=4,
    n_splits=4,
    max_folds=1,
    validation_folds=4,
    max_epochs=6,
    batch_size=32,
    patience=None,
    n_trials=2,
    inner_folds=2,
    search_space={"lr": (0.01, 0.05)},
    n_samples=160,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

#: Largest ``n_atoms`` of :func:`positive_control`, whatever the arms (#540).  The control
#: has ``2^N − 1`` raw columns, and every :func:`preprocess` fits a :class:`PCANormalizer`
#: on them: an ``np.cov`` of ``8 · (2^N − 1)²`` bytes (128 MiB at ``N = 12``, 512 MiB at
#: 13), then its ``eigh`` and a sorted copy of the eigenvectors, the same size again each,
#: plus LAPACK's workspace, whatever the number of samples.  Measured per fit (peak resident
#: memory above the import, wall time; the training rows of one default fold of 600
#: samples, and of ``--quick``'s 160): 0.05 to 0.07 GiB and at most 0.4 s at ``N = 10``,
#: 0.7 GiB and 10 to 13 s at 12, 2.6 to 2.7 GiB and about 75 s at 13; a run fits
#: ``n_splits · (1 + inner_folds)`` times with tuning (40 at the defaults).  12 is therefore
#: the largest ``N`` whose fit stays under 1 GiB at these sample counts, the scale at which
#: :data:`~hqnn_forge.encoding.AUTO_BACKPROP_MAX_QUBITS` switches away from backprop to
#: bound memory, and it is arm D's own limit, so arms C and D run on the control at their
#: largest register.  The raw matrix, ``8 · n_samples · (2^N − 1)`` bytes, is the smaller
#: term (19 MiB at ``N = 12`` and 600 samples); ``--samples`` scales it and the rank check's
#: SVD, not the covariance.
POSITIVE_CONTROL_MAX_ATOMS: Final = 12


class PositiveControl(NamedTuple):
    """
    Attributes
    ----------
    X:
        Raw features, shape ``(n_samples, 2^N − 1)``, float64.
    y:
        Labels, shape ``(n_samples,)``, int64.
    latent:
        The latent variables ``z``, shape ``(n_samples, N)``: column ``i``
        is the one that ends up on atom ``i``.
    """

    X: FloatArray
    y: IntArray
    latent: FloatArray


def product_labels(
    latent: npt.ArrayLike, bonds: Sequence[Sequence[int]] | None = None
) -> IntArray:
    """
    ``y = 1`` where ``S = Σ_{(j, k) ∈ bonds} z_j z_k > 0``, else 0.

    Each term is the product of the latent variables of two atoms that are
    nearest neighbours.  Without ``bonds``, the bonds of an open chain,
    ``S = Σ_{i=0}^{N−2} z_i z_{i+1}``, computed as before ``bonds`` existed;
    :func:`nearest_neighbour_bonds` ``(N, "chain")`` gives the same labels,
    sample by sample.

    Parameters
    ----------
    latent:
        Shape ``(n_samples, N)`` with ``N >= 2``; column ``i`` belongs to
        atom ``i``.
    bonds:
        Pairs ``(j, k)`` of distinct atoms in ``[0, N)``, at least one, for
        instance :func:`nearest_neighbour_bonds` of a geometry.  The sum
        runs over them in the order given.
    """
    z = np.asarray(latent, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError(f"latent must have shape (n_samples, N >= 2); got {z.shape}.")
    if bonds is None:
        total: FloatArray = (z[:, :-1] * z[:, 1:]).sum(axis=1)
        return (total > 0).astype(np.int64)
    n = z.shape[1]
    pairs = [tuple(bond) for bond in bonds]
    if not pairs:
        raise ValueError("bonds must hold at least one bond.")
    if not all(
        len(pair) == 2 and all(_integer(j) and 0 <= j < n for j in pair) and pair[0] != pair[1]
        for pair in pairs
    ):
        raise ValueError(f"bonds must be pairs of distinct atoms in [0, {n}); got {pairs}.")
    first = [int(pair[0]) for pair in pairs]
    second = [int(pair[1]) for pair in pairs]
    total = (z[:, first] * z[:, second]).sum(axis=1)
    return (total > 0).astype(np.int64)


def positive_control(
    n_atoms: int,
    n_samples: int,
    seed: int,
    *,
    noise: float = 0.1,
    bonds: Sequence[Sequence[int]] | None = None,
) -> PositiveControl:
    """
    A task that needs products of inputs on neighbouring atoms.

    Construction
    ------------
    ``z`` holds ``N`` independent standard normal latent variables per
    sample, and the label is :func:`product_labels` of them over ``bonds``:
    the sign of ``S = Σ_{(j, k)} z_j z_k``.  Without ``bonds``, those of the
    open chain, ``(i, i + 1)``, and the control is the one from before
    ``bonds`` existed, bit for bit.  The latents, the raw features and so
    the inputs do not depend on ``bonds``: only the label does.  The raw
    features are noisy copies: latent ``i`` appears in ``m_i = 2^(N−1−i)``
    columns, each ``z_i + noise · ε`` with its own standard normal ε.  The
    columns are in the order of the latents (``m_0`` copies of ``z_0``
    first), ``2^N − 1`` in total.

    Why latent ``i`` ends up on atom ``i``
    --------------------------------------
    The pipeline standardises the columns and keeps the first ``N``
    principal components, in order of decreasing variance.  Two copies of
    the same latent correlate with ``ρ = 1/(1 + noise²)`` and copies of
    different latents not at all, so the correlation matrix is block
    diagonal, and block ``i`` has the leading eigenvalue

    ::

        λ_i = 1 + (m_i − 1) ρ

    with a constant eigenvector (every other eigenvalue is ``1 − ρ``).
    ``m_i`` halves from one latent to the next, so ``λ_0 > λ_1 > …``:
    component ``i`` is the mean of the copies of latent ``i``, with a
    positive sign (``PCANormalizer`` makes the largest entry of a component
    positive).  Input ``i`` is ``π · tanh`` of that standardised mean, a
    strictly increasing function of ``z_i`` up to the noise, and it sets the
    detuning of atom ``i``.  On a finite sample the components are these up
    to sampling error.

    Why a single input says nothing about the label
    -----------------------------------------------
    This holds where the bonds are **bipartite**: where the atoms can be
    coloured with two colours so that every bond joins one atom of each.
    The bonds of :func:`nearest_neighbour_bonds` are: on the chain and on a
    ring of even ``N``, colour by the parity of the index (the ring's
    closing bond ``(N − 1, 0)`` joins an odd and an even index when ``N`` is
    even); on a grid, atom ``k = r · cols + c`` by the parity of ``r + c``,
    since a bond changes ``r`` or ``c`` by one.  (Not by the parity of
    ``k``: with an even ``cols`` the column bond ``(k, k + cols)`` joins two
    indices of one parity.)  A ring of odd ``N`` is not bipartite (below).

    Fix an atom ``i`` and flip the sign of every latent of the other colour
    than ``i``'s.  Every product ``z_j z_k`` changes sign, so ``S → −S``
    and the label flips (``S = 0`` has probability 0), while ``z_i`` is
    unchanged and the distribution of ``z``, independent and symmetric, is
    the same.  Hence ``P(y = 1 | z_i) = ½`` for every ``i``: the label is
    independent of each single latent, and so of each single input.  In
    particular ``P(y = 1) = ½``.  For any functions ``g_i``,

    ::

        Cov( y, Σ_i g_i(x_i) ) = 0

    Arm B's features are each a function of one input (without
    ``--correlations``; its pair columns are products of two, "Pair
    correlations" in the module docstring), so their class means
    coincide, as those of the inputs do: the Fisher discriminant ratio of
    either is 0 in the population (on ``M`` samples it sits at its
    no-information level, about ``d · M/(n0 n1)`` for ``d`` features), and
    no logit of the form ``Σ_i g_i(x_i)`` correlates with the label.  That
    is less than "at chance": a decision ``w · x > t`` is not a sum of
    single-input functions, and a half-space far from the centre can isolate
    a corner in which two neighbouring inputs share a sign, so a linear head
    on such features can still score above zero.  The interactions of arm A
    make feature ``i`` depend on the inputs of its neighbours as well
    (``x_{i−1}`` and ``x_{i+1}`` on the chain), and the class means of its
    features differ.  The classes are balanced, so SMOTE adds at most a few
    rows.

    A ring of odd ``N``
    -------------------
    Going round the ring, the colours of a bipartite colouring would have to
    alternate ``N`` times and end where they started, which an odd ``N``
    does not allow: every choice of signs keeps the sign of at least one
    bond, and no flip turns ``S`` around.  What holds and what does not:

    * **Odd functions of one input are still blind.**  The global flip
      ``z → −z`` keeps every product and so every label, and maps ``z_i`` to
      ``−z_i``: ``P(y = 1 | z_i = t) = P(y = 1 | z_i = −t)``, and
      ``Cov(y, g(z_i)) = 0`` for every odd ``g``.  In the population input
      ``i`` is an odd function of ``z_i`` (``π tanh`` of a centred mean of
      copies with symmetric noise), so **the class means of every input
      still coincide**, on any bonds.
    * **Other functions of one input are not.**  At ``z_i = 0`` the two
      bonds of atom ``i`` vanish, ``S`` is the sum over the open chain of
      the other ``N − 1`` atoms, which is bipartite, and
      ``P(y = 1 | z_i = 0) = ½``.  But ``P(y = 1) ≠ ½``: ``S = ½ zᵀ A z``
      with ``A`` the ring's adjacency matrix, whose eigenvalues
      ``2 cos(2πk/N)`` are not symmetric about 0 for odd ``N`` (2 is one,
      −2 is not), so ``S`` and ``−S`` are not equally distributed.  For
      ``N = 3`` (eigenvalues 2, −1, −1), ``S = w_1² − (w_2² + w_3²)/2`` with
      independent standard normal ``w``, and ``w_2² + w_3²`` is exponential
      with mean 2, so

      ::

          P(y = 1) = P(w_2² + w_3² < 2 w_1²) = 1 − E[e^{−w_1²}] = 1 − 1/√3 ≈ 0.423

      and Imhof's formula gives 0.516, 0.4965, 0.5008 and 0.4998 for
      ``N = 5, 7, 9, 11``.  As ``P(y = 1)`` is the mean of
      ``P(y = 1 | z_i)``, which is ½ at ``z_i = 0``, ``P(y = 1 | z_i)`` is
      not constant: on the triangle it is 0.397 at ``|z_0| = 0.5`` and
      0.438 at 2.  A function of one input that is not odd can therefore
      correlate with the label, arm B's features (functions of
      ``σ(x_i)``) among them, and their class means need not coincide.
      ``z_i²`` happens to be blind as well: ``S`` is quadratic, so the label
      depends only on the direction ``z/|z|``, which is independent of
      ``|z|`` for a standard normal ``z``, and by the ring's rotation
      symmetry ``E[z_i² | y] = E[|z|²]/N = 1`` in both classes.

    The leak shrinks with ``N`` as ``P(y = 1)`` tends to ½, and the classes
    are not balanced either (42 % positives at ``N = 3``, so SMOTE adds more
    rows there).  On an odd ring the control is therefore a weaker check of
    the pipeline than on the bipartite geometries.

    Parameters
    ----------
    n_atoms:
        ``2 <= N <=`` :data:`POSITIVE_CONTROL_MAX_ATOMS` (12), whatever the
        arms: the covariance of the ``2^N − 1`` columns is the bound.
    n_samples:
        Number of samples.
    seed:
        Seed of the generator the latents and the noise are drawn from.
    noise:
        Standard deviation of the noise on each copy, ``> 0``.
    bonds:
        The bonds of the label (:func:`product_labels`), for instance
        :func:`nearest_neighbour_bonds` of a geometry; ``None`` for the
        open chain's.

    Returns
    -------
    PositiveControl
    """
    check_positive_control_atoms(n_atoms)
    if noise <= 0:
        raise ValueError(f"noise must be > 0; got {noise}.")
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n_samples, n_atoms))
    copies = [2 ** (n_atoms - 1 - i) for i in range(n_atoms)]
    owner = np.repeat(np.arange(n_atoms), copies)
    X = latent[:, owner] + noise * rng.standard_normal((n_samples, owner.size))
    return PositiveControl(np.ascontiguousarray(X), product_labels(latent, bonds), latent)


def check_positive_control_atoms(n_atoms: int) -> None:
    """
    Refuse an ``n_atoms`` :func:`positive_control` cannot be drawn with.

    Called by :func:`positive_control`, and by :func:`main` before any
    dataset is loaded, so that a UCI dataset listed before the control is
    not read, or downloaded, for a run that is refused anyway.
    """
    if n_atoms < 2:
        raise ValueError(f"n_atoms must be >= 2 for a chain with a bond; got {n_atoms}.")
    if n_atoms > POSITIVE_CONTROL_MAX_ATOMS:
        raise ValueError(
            f"n_atoms must be <= {POSITIVE_CONTROL_MAX_ATOMS} with the positive control "
            f"(2^N - 1 raw columns); got {n_atoms}."
        )


def load_dataset(
    name: str,
    settings: Settings,
    *,
    path: str | os.PathLike[str] | None = None,
    download: bool = False,
) -> tuple[FloatArray, IntArray, int | None]:
    """
    ``(X, y, data_seed)`` of a dataset in :data:`DATASETS`.

    ``data_seed`` is the seed the positive control was drawn with, derived
    from ``settings.random_state``, and ``None`` for a UCI dataset, which is
    read from ``path`` as its loader documents.  The control's label is over
    :func:`control_bonds` of ``settings``, the bonds of its first geometry;
    with several geometries, :func:`run` draws the other labels itself from
    ``data_seed``.
    ``settings.drop_duplicates`` reaches the Iranian Churn loader only.
    """
    if name == "positive-control":
        bonds = control_bonds(settings)
        data_seed = run_seeds(settings.random_state)["data_seed"]
        control = positive_control(settings.n_atoms, settings.n_samples, data_seed, bonds=bonds)
        return control.X, control.y, data_seed
    loaders = {
        "iranian-churn": load_iranian_churn,
        "taiwanese-bankruptcy": load_taiwanese_bankruptcy,
        "cervical-cancer-risk": load_cervical_cancer_risk,
    }
    if name not in loaders:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}.")
    if name == "iranian-churn":
        data = load_iranian_churn(
            path, download=download, drop_duplicates=settings.drop_duplicates
        )
    else:
        data = loaders[name](path, download=download)
    return data.X, data.y, None


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def _draw(root: np.random.SeedSequence, n: int) -> list[int]:
    return [int(child.generate_state(1)[0]) for child in root.spawn(n)]


def run_seeds(random_state: int) -> dict[str, int]:
    """The seeds that belong to the run: positive control, shots, arm D's circuit."""
    data_seed, shot_seed, circuit_seed = _draw(
        np.random.SeedSequence([random_state, _RUN_STREAM]), 3
    )
    return {"data_seed": data_seed, "shot_seed": shot_seed, "circuit_seed": circuit_seed}


def jitter_seed(random_state: int) -> int:
    """
    The seed of the map's draws (displacements, detuning offsets, Rabi-frequency
    pattern, global Rabi-frequency factors, detuning pattern, common detuning offsets): a
    fourth seed of the run.

    The fourth child of the seed sequence ``[random_state, 2^16]`` whose first
    three children are :func:`run_seeds`: ``spawn`` numbers its children
    ``0, 1, 2, 3`` in order, so spawning a fourth leaves the first three, and
    every seed a run records without jitter, as they are.  Its first 32-bit
    word, ``0 <= seed < 2³²``, as for the other seeds.

    One seed per run, not per grid point, geometry or fold: arm B is computed
    once per ``γ/Ω`` and fold and reused at every ``V/Ω`` and geometry (*The
    grid*), so a seed that changed with them would give a reused B line
    another ``jitter_seed`` than the A line it is paired with; and the map
    must be a function of its config for the feature cache (#731).  Every
    map of the run therefore displaces its atoms by the same ``K`` patterns
    ``z_k`` (scaled by σ, at each grid point's own positions), and every fold
    reads the same ``K`` realisations: the Monte Carlo error of ``ρ̄``, of
    order ``1/√K``, is common to the folds and the grid points of a run, and
    the fold spread does not contain it ("Device realism" in the module
    docstring).
    """
    return _draw(np.random.SeedSequence([random_state, _RUN_STREAM]), 4)[3]


def inputs_sha256(inputs: npt.ArrayLike) -> str:
    """
    SHA-256 over the shape and bytes of ``inputs`` as C-ordered float64, in hexadecimal.

    The half of :func:`hqnn_forge.benchmark.fingerprint` that covers ``X``,
    without the labels: ``sha256(repr(shape) ‖ bytes)``, the bytes in rows
    as given and in the machine's byte order, as there.
    """
    contiguous = np.ascontiguousarray(inputs, dtype=np.float64)
    digest = hashlib.sha256(repr(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def shot_stream_seed(config: Mapping[str, Any], inputs: npt.ArrayLike) -> int:
    """
    The seed of the shot stream of one feature matrix (#523).

    ::

        seed = int.from_bytes(sha256(json({"config": config,
                                           "inputs": inputs_sha256(inputs)}))[:4], "big")

    with ``json`` the canonical JSON text of :func:`cache_key` (keys sorted
    at every level, Python's default separators, no NaN), UTF-8 encoded,
    and the first four bytes of the digest read as a big-endian unsigned
    integer: ``0 <= seed < 2³²``.

    Parameters
    ----------
    config:
        The matrix's ``Representation.config``: the map's settings, the
        number of shots, the run's ``shot_seed`` and ``"shot_stream"``.
    inputs:
        The input matrix handed to the map (:func:`inputs_sha256`).

    Raises
    ------
    ValueError
        If ``config`` has no number of shots or no integer ``shot_seed``:
        exact features draw nothing.
    """
    if config.get("shots") is None or not _integer(config.get("shot_seed")):
        raise ValueError(
            f"a shot stream needs a config with shots and an integer shot_seed; got "
            f"shots={config.get('shots')!r}, shot_seed={config.get('shot_seed')!r}."
        )
    text = json.dumps(
        {"config": plain_data(config), "inputs": inputs_sha256(inputs)},
        sort_keys=True,
        allow_nan=False,
    )
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def fold_seeds(random_state: int, dataset: str, n_splits: int) -> tuple[int, list[dict[str, int]]]:
    """
    The outer split seed of a dataset and, per fold, the seeds every arm shares.

    As in ``run_benchmark``: one seed sequence per dataset, from the root
    seed and the dataset's position in :data:`DATASETS`; its first child
    seeds the outer split, and each further child one fold's validation
    split (``inner_seed``), SMOTE draw, initialisation, batch order and
    tuning.  A name outside :data:`DATASETS` has no position and is refused.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {list(DATASETS)}.")
    root = np.random.SeedSequence([random_state, DATASETS.index(dataset)])
    split_root, *fold_roots = root.spawn(n_splits + 1)
    names = ("inner_seed", "smote_seed", "init_seed", "batch_seed", "tune_seed")
    per_fold = [dict(zip(names, _draw(fold_root, len(names)))) for fold_root in fold_roots]
    return int(split_root.generate_state(1)[0]), per_fold


# ---------------------------------------------------------------------------
# Inputs: one fold's rows, preprocessed and oversampled
# ---------------------------------------------------------------------------


def preprocess(X: FloatArray, fit_rows: RowArray, n_components: int) -> FloatArray:
    """
    The bounded inputs of every row of ``X``, fitted on ``fit_rows`` only.

    The inputs of :func:`fit_inputs`, without the record of the PCA fit.
    """
    return fit_inputs(X, fit_rows, n_components)[0]


def pca_degeneracy(normalizer: PCANormalizer) -> dict[str, Any]:
    """
    Whether a fitted :class:`PCANormalizer` is degenerate, as a line records it (``pca``).

    Read off :attr:`PCANormalizer.eigenvalue_gaps_`, never from the text of
    the warning :meth:`PCANormalizer.fit` emits on the same condition.  With
    ``λ_0 ≥ λ_1 ≥ …`` the eigenvalues of the fit's covariance and ``N`` the
    number of components:

    * ``relative_gaps``: ``(λ_i − λ_{i+1}) / λ_0`` for ``i = 0 … N − 1``,
      dimensionless and ``≥ 0`` (the eigenvalues are sorted); entries
      ``0 … N − 2`` are among the retained components (entry ``i`` is the
      pair of inputs ``i`` and ``i + 1``, on atoms ``i`` and ``i + 1``),
      and entry ``N − 1`` is the gap at the cutoff to the first excluded
      eigenvalue.  Data with exactly ``N`` raw columns has no cutoff, and
      the list then ends at ``N − 2``.
    * ``min_relative_gap``: the smallest of them.
    * ``gap_threshold``: :data:`~hqnn_forge.preprocessing.EIGENVALUE_GAP_WARN`
      (``1e-12``), the bound below which the warning is issued.
    * ``degenerate``: ``min_relative_gap < gap_threshold``.  The components
      of a degenerate pair are then any rotation within their eigenspace,
      chosen by the LAPACK build, and at the cutoff which component is kept
      at all: **which input, and so which atom, a direction of the data
      drives is arbitrary**, and with it ``A − B``.
    """
    gaps = np.asarray(normalizer.eigenvalue_gaps_, dtype=np.float64)
    return {
        "relative_gaps": [float(g) for g in gaps],
        "min_relative_gap": float(gaps.min()),
        "gap_threshold": EIGENVALUE_GAP_WARN,
        "degenerate": bool(gaps.min() < EIGENVALUE_GAP_WARN),
    }


def fit_inputs(
    X: FloatArray, fit_rows: RowArray, n_components: int
) -> tuple[FloatArray, dict[str, Any]]:
    """
    The bounded inputs of every row of ``X``, fitted on ``fit_rows`` only,
    and the degeneracy of that fit (:func:`pca_degeneracy`).

    Each raw column is standardised by :func:`standardise_features` with
    ``fit_rows``: centred and divided by its population standard deviation
    on ``X[fit_rows]``.  A column constant on those rows, which by the rule
    of :func:`standardise_features` ("Constant columns") includes a computed
    variance at or below its rounding bound and not only ``σ = 0``, is only
    centred, so its rounding noise stays at that size and takes no
    principal component (#580).  Steps 2 and 4 of the module docstring
    therefore share one constant rule.  A :class:`PCANormalizer` fitted on
    the fitting rows of the result projects onto their first
    ``n_components`` principal components, standardises each and squashes it
    with ``π · tanh``.

    Returns
    -------
    inputs : numpy.ndarray
        Shape ``(n_samples, n_components)``, float64, in ``(−π, π)`` (at
        the float32 precision ``PCANormalizer`` returns).  Column ``i`` is
        component ``i``, in order of decreasing variance.
    pca : dict
        :func:`pca_degeneracy` of the fitted normaliser.  The fit's
        ``RuntimeWarning`` on a degenerate fit is issued as well, not hidden.

    Raises
    ------
    ValueError
        As :func:`standardise_features` (a value on ``fit_rows`` that is not
        finite, say) and :meth:`PCANormalizer.fit`.
    """
    inputs, pca, _ = _preprocess(X, fit_rows, n_components)
    return inputs, pca


def _preprocess(
    X: FloatArray, fit_rows: RowArray, n_components: int
) -> tuple[FloatArray, dict[str, Any], list[int]]:
    """
    :func:`fit_inputs`, and the raw columns its standardisation only centred.

    The list is that of :func:`standardise_with_centred_columns` for the call
    that scaled ``X``, so it names the columns of the standardisation actually
    applied.
    """
    scaled, centred = standardise_with_centred_columns(X, fit_rows)
    normalizer = PCANormalizer(n_components=n_components, scale_to_pi=True)
    normalizer.fit(scaled[fit_rows])
    inputs: FloatArray = normalizer.transform(scaled).double().numpy()
    return inputs, pca_degeneracy(normalizer), centred


@dataclass(frozen=True)
class Split:
    """
    The inputs of one fold, stacked: training rows, validation rows, test rows.

    Attributes
    ----------
    inputs:
        Shape ``(n_train + n_val + n_test, N)``.  The training block holds
        the real training rows in their order, then the ``n_synthetic``
        SMOTE rows.
    labels:
        The label of each row of ``inputs``, int64.
    n_train, n_synthetic, n_val, n_test:
        Block sizes; ``n_train`` includes the synthetic rows.  With
        ``n_test = 0`` (a tuning fold) the validation rows are scored.
    pca:
        The degeneracy of the PCA fit behind ``inputs``
        (:func:`pca_degeneracy`); ``None`` for a split not made by
        :func:`make_split`.
    raw_constant_columns:
        The raw columns (indices into the columns of ``X``) that the
        standardisation of step 2 only centred although their computed
        variance on the fitting rows is nonzero, in increasing order: those
        of the :func:`standardise_features` call :func:`make_split` prepared
        the inputs with, recorded as a line's ``raw_constant_columns``.
    """

    inputs: FloatArray
    labels: IntArray
    n_train: int
    n_synthetic: int
    n_val: int
    n_test: int
    pca: Mapping[str, Any] | None = None
    raw_constant_columns: tuple[int, ...] = ()

    @property
    def train(self) -> slice:
        return slice(0, self.n_train)

    @property
    def val(self) -> slice:
        return slice(self.n_train, self.n_train + self.n_val)

    @property
    def test(self) -> slice:
        """The rows that are scored: the test block, or the validation block without one."""
        if self.n_test == 0:
            return self.val
        return slice(self.n_train + self.n_val, self.n_train + self.n_val + self.n_test)

    @property
    def real_train(self) -> RowArray:
        """Positions of the real training rows: the training block without its synthetic rows."""
        return np.arange(self.n_train - self.n_synthetic)

    @property
    def real(self) -> RowArray:
        """Positions of the real rows of the training part: training rows, then validation."""
        return np.concatenate(
            [
                self.real_train,
                np.arange(self.n_train, self.n_train + self.n_val),
            ]
        )


def make_split(
    X: FloatArray,
    y: IntArray,
    fit_rows: RowArray,
    train_rows: RowArray,
    val_rows: RowArray,
    test_rows: RowArray | None,
    *,
    n_components: int,
    smote_seed: int,
) -> Split:
    """
    Steps 2 and 3 of the module docstring for one set of rows.

    The inputs are fitted on ``fit_rows`` (:func:`fit_inputs`, whose record
    of the fit is kept as :attr:`Split.pca`) and the training rows
    oversampled with :func:`smote` in input space.  An outer fold passes
    its training part as ``fit_rows``; a tuning fold passes its fitting
    rows as both ``fit_rows`` and ``train_rows`` and no test rows.
    The raw columns only centred on ``fit_rows`` are kept with the split
    (:attr:`Split.raw_constant_columns`).
    """
    inputs, pca, raw_constant_columns = _preprocess(X, fit_rows, n_components)
    oversampled = smote(inputs[train_rows], y[train_rows], random_state=smote_seed)
    blocks = [oversampled.X, inputs[val_rows]]
    labels = [np.asarray(oversampled.y, dtype=np.int64), y[val_rows]]
    if test_rows is not None:
        blocks.append(inputs[test_rows])
        labels.append(y[test_rows])
    return Split(
        inputs=np.ascontiguousarray(np.concatenate(blocks)),
        labels=np.concatenate(labels).astype(np.int64),
        n_train=int(oversampled.X.shape[0]),
        n_synthetic=int(oversampled.sources.shape[0]),
        n_val=int(val_rows.size),
        n_test=0 if test_rows is None else int(test_rows.size),
        pca=pca,
        raw_constant_columns=tuple(raw_constant_columns),
    )


# ---------------------------------------------------------------------------
# The grid and the feature maps
# ---------------------------------------------------------------------------


def spacing(v_over_omega: float, omega: float, c6: float) -> float:
    """
    The chain spacing ``a`` in µm with nearest-neighbour interaction ``V = (V/Ω) · Ω``.

    ``V = C6/a⁶`` and ``R_b = (C6/Ω)^(1/6)`` give ``V/Ω = (R_b/a)⁶``, so
    ``a = R_b · (V/Ω)^(−1/6)``.  At the reference ``Ω = 4π`` rad/µs and the
    default ``C6``, ``V/Ω = 1`` is ``a = R_b = 8.69`` µm and ``V/Ω = 10`` is
    5.92 µm.

    Parameters
    ----------
    v_over_omega:
        ``V/Ω > 0``, dimensionless.
    omega:
        Ω in rad/µs.
    c6:
        ``C6`` in rad/µs · µm⁶, positive.
    """
    if v_over_omega <= 0:
        raise ValueError(f"v_over_omega must be > 0; got {v_over_omega}.")
    return AtomRegister.blockade_radius(c6, omega) * v_over_omega ** (-1.0 / 6.0)


def grid_shape(n_atoms: int, cols: int | None = None) -> tuple[int, int]:
    """
    ``(rows, cols)`` of the grid geometry of ``n_atoms`` atoms.

    With ``cols`` given, ``rows = n_atoms / cols``.  Without, the most nearly
    square shape with ``rows <= cols``: ``cols`` is the smallest divisor of
    ``n_atoms`` with ``cols² >= n_atoms``, so 4 atoms are ``2 × 2``, 6 are
    ``2 × 3``, 8 are ``2 × 4``, 9 are ``3 × 3`` and 12 are ``3 × 4``.

    Raises
    ------
    ValueError
        If ``cols`` is not an integer ``>= 1`` or does not divide
        ``n_atoms``, or if the shape has a single row or column: that is the
        chain, which ``"chain"`` already runs.  A prime ``n_atoms`` has no
        other shape.
    """
    if cols is None:
        cols = next(d for d in range(1, n_atoms + 1) if n_atoms % d == 0 and d * d >= n_atoms)
    elif not _positive_integer(cols):
        raise ValueError(f"grid_cols must be an integer >= 1; got {cols!r}.")
    if n_atoms % cols:
        raise ValueError(f"grid_cols={cols} does not divide n_atoms={n_atoms}.")
    rows = n_atoms // cols
    if rows < 2 or cols < 2:
        raise ValueError(
            f"a grid of {rows} × {cols} atoms is a chain; the grid geometry needs at least "
            f"two rows and two columns (n_atoms={n_atoms}, grid_cols={cols})."
        )
    return rows, int(cols)


def atom_register(settings: Settings, geometry: str, v_over_omega: float) -> AtomRegister:
    """
    The register of ``geometry`` with nearest neighbours at :func:`spacing`.

    ``chain`` is ``AtomRegister.chain(N, a)``, ``ring`` is
    ``AtomRegister.ring(N, a)`` and ``grid`` is
    ``AtomRegister.grid(rows, cols, a)`` with ``settings.grid_shape``, so
    atom ``i``, and with it component ``i``, is atom ``i`` of the
    constructor; "Geometry" in the module docstring says where each sits.
    Every constructor puts its nearest neighbours exactly ``a`` apart and no
    pair closer, so ``max_ij V_ij / Ω = (R_b/a)⁶ = V/Ω`` in each.
    """
    a = spacing(v_over_omega, settings.omega, settings.c6)
    return _register(settings.n_atoms, geometry, a, settings.grid_cols)


def _register(n_atoms: int, geometry: str, a: float, grid_cols: int | None) -> AtomRegister:
    """``n_atoms`` atoms of ``geometry`` with nearest neighbours ``a`` µm apart."""
    if geometry == "chain":
        return AtomRegister.chain(n_atoms, a)
    if geometry == "ring":
        return AtomRegister.ring(n_atoms, a)
    if geometry == "grid":
        rows, cols = grid_shape(n_atoms, grid_cols)
        return AtomRegister.grid(rows, cols, a)
    raise ValueError(f"unknown geometry {geometry!r}; choose from {list(GEOMETRIES)}.")


#: Radius of :func:`nearest_neighbour_bonds` in units of the spacing ``a``: halfway
#: between ``a`` and ``√2 a``, the closest any other pair of every geometry gets.
_BOND_RADIUS: Final = (1.0 + math.sqrt(2.0)) / 2.0


def nearest_neighbour_bonds(
    n_atoms: int, geometry: str, grid_cols: int | None = None
) -> list[tuple[int, int]]:
    """
    The nearest-neighbour pairs ``(j, k)``, ``j < k``, of ``geometry``.

    The edges of :meth:`~hqnn_forge.rydberg.AtomRegister.interaction_graph`
    of the register of :func:`atom_register` at spacing ``a = 1``, at the
    radius ``(1 + √2)/2 ≈ 1.21``, sorted lexicographically, with atom ``i``
    in the order of the constructor ("Geometry" in the module docstring).
    The radius lies between the nearest-neighbour distance ``a`` and the
    smallest other distance of every geometry, ``√2 a``: ``2a`` and more on
    the chain, the diagonal ``√2 a`` on a grid, and on a ring of ``N >= 4``
    the next-nearest chord ``2a cos(π/N) >= 2a cos(π/4) = √2 a`` (on a ring
    of 3 every pair is a nearest neighbour).  The distances are fixed
    multiples of ``a``, so the pairs are those of every ``V/Ω``:

    * ``chain``: ``(i, i + 1)``, ``N − 1`` bonds, the order of
      :func:`product_labels` without ``bonds``;
    * ``ring``: those and the closing bond ``(0, N − 1)``, ``N`` bonds;
    * ``grid`` of ``rows × cols`` (:func:`grid_shape` with ``grid_cols``):
      ``(k, k + 1)`` within a row and ``(k, k + cols)`` within a column,
      ``rows (cols − 1) + (rows − 1) cols`` bonds.

    Raises
    ------
    ValueError
        For an unknown geometry, a ring of fewer than 3 atoms (a chain), or a
        shape :func:`grid_shape` refuses.
    """
    if geometry == "ring" and n_atoms < 3:
        raise ValueError(
            f"the ring geometry needs n_atoms >= 3 (a ring of {n_atoms} is a chain); "
            f"got {n_atoms}."
        )
    return _register(n_atoms, geometry, 1.0, grid_cols).interaction_graph(_BOND_RADIUS)


def control_bonds(settings: Settings) -> list[tuple[int, int]]:
    """
    The bonds of the positive control's label in a run of ``settings``.

    :func:`nearest_neighbour_bonds` of the run's first geometry (with
    ``settings.grid_cols`` for a grid): ``(i, i + 1)`` on the chain, whose
    label is therefore the one from before ``--geometry`` existed.  A run of
    several geometries labels the control once per geometry, each over the
    bonds of :func:`geometry_settings` of that geometry (:func:`run`).
    """
    return nearest_neighbour_bonds(settings.n_atoms, settings.geometries[0], settings.grid_cols)


def geometry_settings(settings: Settings, geometry: str) -> Settings:
    """
    ``settings`` of a run of ``geometry`` alone: the run with that one geometry.

    ``grid_cols`` is kept for the grid and ``None`` otherwise, since it is
    refused without the grid; every other field is that of ``settings``.
    """
    grid_cols = settings.grid_cols if geometry == "grid" else None
    return dataclasses.replace(settings, geometries=(geometry,), grid_cols=grid_cols)


def feature_map(
    settings: Settings,
    v_over_omega: float,
    gamma_over_omega: float,
    *,
    interactions: bool,
    geometry: str = "chain",
) -> RydbergFeatureMap:
    """
    The map of one grid point: arm A with ``interactions=True``, arm B without.

    ``n_atoms`` atoms of ``geometry`` (:func:`atom_register`, by default the
    open chain) at :func:`spacing`, the pulse of :func:`pulse_encoding`
    (``ΩT = settings.omega_t``, detuning bound ``√3 Ω``), and
    ``γ = (γ/Ω) · Ω``.  ``n_steps`` is passed only with ``γ > 0``.  With
    ``settings.readout_error`` the map reads through it, and with
    ``settings.position_jitter`` it averages ``settings.jitter_samples``
    displaced registers drawn from :func:`jitter_seed` of the run, with
    ``settings.detuning_jitter`` the same number of detuning offsets (the
    same realisations), and with ``settings.rabi_spread`` it drives the atoms
    at one static pattern of Rabi frequencies, from the same seed (#889);
    with ``settings.global_rabi_jitter`` it scales the Ω of every atom of
    each of the same realisations by ``1 + s_g g_k`` (#896); with
    ``settings.detuning_spread`` it offsets the atoms' detunings by one static
    pattern ``σ_s v_i``, from the same seed (#897); with
    ``settings.global_detuning_jitter`` it offsets the detuning of every atom
    of each of the same realisations by ``σ_c c_k`` (#905); with
    ``settings.global_detuning_offset`` it adds the fixed ``δ`` to every
    atom's detuning, which draws nothing and so is passed without the seed
    when it is the only option (#906); without them the map is the one of
    every run before #775, argument for argument (a map without the options
    of #889, #896, #897, #905 and #906 is passed none of them).
    With ``settings.readout_times`` it reads at each of them (#804); without,
    ``readout_times=None``, which its ``get_config()`` leaves out, is the map
    of before #805.  ``correlations`` is ``settings.correlations`` (#820),
    which its ``get_config()`` records always: ``False`` is the map of
    before, which passed none.  The two arms differ in the ``interactions``
    flag and in nothing else: the same encoding, detection error, jitter,
    readout times and correlations, the jitter seed included.
    """
    gamma = gamma_over_omega * settings.omega
    jitter: dict[str, Any] = {}
    if settings.position_jitter > 0:
        jitter["position_jitter"] = settings.position_jitter
    if settings.detuning_jitter > 0:
        jitter["detuning_jitter"] = settings.detuning_jitter
    if settings.rabi_spread > 0:
        jitter["rabi_spread"] = settings.rabi_spread
    if settings.global_rabi_jitter > 0:
        jitter["global_rabi_jitter"] = settings.global_rabi_jitter
    if settings.detuning_spread > 0:
        jitter["detuning_spread"] = settings.detuning_spread
    if settings.global_detuning_jitter > 0:
        jitter["global_detuning_jitter"] = settings.global_detuning_jitter
    if jitter:
        jitter["jitter_samples"] = settings.jitter_samples
        jitter["jitter_seed"] = jitter_seed(settings.random_state)
    # After the seed: the offset draws nothing, and the map refuses a seed with it alone.
    if settings.global_detuning_offset != 0:
        jitter["global_detuning_offset"] = settings.global_detuning_offset
    return RydbergFeatureMap(
        atom_register(settings, geometry, v_over_omega),
        pulse_encoding(settings),
        c6=settings.c6,
        gamma=gamma,
        n_steps=settings.n_steps if gamma > 0 else None,
        interactions=interactions,
        correlations=settings.correlations,
        readout_error=settings.readout_error,
        readout_times=settings.readout_times,
        **jitter,
    )


def pulse_encoding(settings: Settings) -> PulseEncoding | GlobalDrivePulseEncoding:
    """
    The encoding of every Rydberg map of a run: the same at each grid point, for A and B.

    ``"square"``: ``PulseEncoding(N, omega=Ω, t=T)`` with ``T = ΩT/Ω`` and the
    default bound ``Δ_max = √3 Ω``, the encoding of every run before #775.
    ``"global-drive"``: ``GlobalDrivePulseEncoding(N, omega=Ω,
    levels=L, t_ramp=…, n_ramp_segments=…, t=T)`` with the default
    ``Δ_local = √3 Ω``, so ``Δ_i = Δ_local · h_i`` with
    ``h_i = round(σ(x_i)(L − 1))/(L − 1)`` (``h_i = σ(x_i)`` for
    ``levels="continuous"``, passed as ``levels=None``), under a trapezoid of
    edges ``t_ramp`` that keeps the pulse area ``ΩT`` over ``T + t_ramp``
    (*Encoding* and *Pulse* in ``docs/rydberg-model.md``).  With
    ``levels="continuous"`` and ``t_ramp = 0`` its features are those of the
    square pulse bit for bit (the library's guarantee).
    """
    if settings.encoding == "square":
        return PulseEncoding(settings.n_atoms, omega=settings.omega, t=settings.evolution_time)
    assert settings.t_ramp is not None
    levels = None if settings.levels == CONTINUOUS else int(settings.levels)  # type: ignore[arg-type]
    return GlobalDrivePulseEncoding(
        settings.n_atoms,
        omega=settings.omega,
        levels=levels,
        t_ramp=settings.t_ramp,
        n_ramp_segments=settings.n_ramp_segments,
        t=settings.evolution_time,
    )


def grid(settings: Settings) -> list[tuple[float, float]]:
    """The grid points ``(V/Ω, γ/Ω)``: the product of the two lists, γ varying fastest."""
    return list(itertools.product(settings.v_over_omega, settings.gamma_over_omega))


def frozen_circuit(
    settings: Settings, circuit_seed: int, shot_seed: int | None = None
) -> QuantumEncodingLayer:
    """
    Arm D's fixed gate-based feature map.

    A :class:`~hqnn_forge.encoding.QuantumEncodingLayer` of ``n_atoms``
    qubits: input ``i`` is the angle of an ``RX`` rotation on qubit ``i``
    (it lies in ``(−π, π)``, the range the layer expects), followed by
    ``circuit_layers`` layers of the ring ansatz and a ``⟨Z_i⟩`` readout of
    every qubit, so feature ``i`` belongs to qubit ``i``, in ``[−1, 1]``.

    The rotation angles of the ansatz are drawn once from ``U(−π, π)`` with
    a generator seeded by ``circuit_seed`` and frozen.  The full range, not
    the small-angle initialisation of the trainable models: near the
    identity the circuit would hardly mix the inputs, and this arm is the
    gate-based counterpart of a map that does.  With ``settings.shots`` the
    readout is estimated from that many shots by a device seeded with
    ``shot_seed``, which is then required: arm D passes the seed of the
    matrix (:func:`shot_stream_seed`).  The first matrix a circuit evaluates
    is drawn from the start of that stream and a later one from where the
    stream then stands, which is why arm D builds a circuit per feature
    matrix.  Without shots ``shot_seed`` is not used.
    """
    if settings.shots is not None and shot_seed is None:
        raise ValueError("a frozen circuit with shots needs the shot_seed of its device.")
    sampling: dict[str, Any] = (
        {"diff_method": "backprop"}
        if settings.shots is None
        else {"shots": settings.shots, "seed": shot_seed}
    )
    layer = QuantumEncodingLayer(
        settings.n_atoms,
        settings.circuit_layers,
        rotation=_CIRCUIT_ROTATION,
        device_name="default.qubit",
        entangler="ring",
        readout="all",
        **sampling,
    )
    weights = layer.qlayer.weights
    generator = torch.Generator().manual_seed(circuit_seed)
    with torch.no_grad():
        draw = torch.rand(weights.shape, generator=generator, dtype=torch.float64)
        weights.copy_((2.0 * draw - 1.0) * math.pi)
    layer.requires_grad_(False)
    layer.eval()
    return layer


def trained_pulse(
    settings: Settings,
    v_over_omega: float,
    gamma_over_omega: float,
    *,
    interactions: bool,
    geometry: str = "chain",
) -> dict[str, Any]:
    """
    The :class:`~hqnn_forge.encoding.AnalogRydbergLayer` of a trained analog arm at a grid point.

    ``A-hybrid`` with ``interactions=True``, ``B-hybrid`` without (#891),
    whose model :func:`build_model` builds as ``HybridBinaryClassifier`` with
    ``encoding_type="analog"`` and these settings (#902).  Units: ħ = 1, Ω,
    Δ, γ and ``C6/r⁶`` in rad/µs, lengths in µm, times in µs.  Arm A's map
    at the grid point (:func:`feature_map`, the square pulse of
    :func:`pulse_encoding`) evolves for ``T = ΩT/Ω`` under::

        H(x) = Ω/2 Σ_i X_i − Σ_i Δ_max σ(x_i) n_i + Σ_{i<j} V_ij n_i n_j,
        V_ij = C6/|r_i − r_j|⁶,        Δ_max = √3 Ω

    and the layer's segment ``k`` of ``K``, each lasting τ, under::

        H_k(x) = Ω_k/2 Σ_i (cos φ_k X_i − sin φ_k Y_i) − Σ_i (Δ_k + δ_max σ(x_i)) n_i
                 + Σ_{i<j} V_ij n_i n_j,
        Ω_k = Ω_max σ(u_k),        Δ_k = Δ_glob,max tanh(v_k),        φ_k = w_k

    with the same sign conventions (``−Δ n``: a positive detuning lowers
    ``|r⟩``; ``docs/rydberg-model.md``) and the raw pulse ``(u_k, v_k, w_k)``
    trained.  The arguments, each from the quantity arm A's map is built
    from at the grid point:

    * ``register``: :func:`atom_register` of ``geometry`` and ``V/Ω``, arm
      A's, nearest neighbours ``a = R_b (V/Ω)^(−1/6)`` µm apart with
      ``R_b = (C6/Ω)^(1/6)`` (:func:`spacing`);
    * ``c6``: ``settings.c6``, rad/µs · µm⁶, arm A's;
    * ``gamma``: ``γ = (γ/Ω) · Ω`` rad/µs, arm A's dephasing rate of every
      atom (``L_i = √γ n_i``);
    * ``local_detuning_max``: ``δ_max = Δ_max = √3 Ω`` rad/µs, the bound of
      arm A's square pulse (``PulseEncoding.delta_max``), so that input
      ``x_i`` sets the same detuning ``δ_max σ(x_i)`` of atom ``i`` as in arm
      A; the inputs are those of arm A, not standardised (as ``D-hybrid``'s);
    * ``n_segments``: ``K = settings.circuit_layers``, the ``n_layers`` of
      ``D-hybrid``'s classifier;
    * ``segment_duration``: ``τ = T/K`` µs, so the pulse lasts ``Kτ = T``,
      arm A's;
    * ``omega_max``: ``Ω_max = 2Ω`` rad/µs (:data:`PULSE_OMEGA_MAX_RATIO`);
    * ``detuning_max``: ``Δ_glob,max = √3 Ω_max = 2√3 Ω`` rad/µs, the layer's
      own rule for its ``omega_max``;
    * ``n_steps``: with ``γ > 0``, ``ceil(n_steps/K)`` splitting steps per
      segment, so no step is longer than arm A's ``T/n_steps``; ``None`` at
      ``γ = 0``, where the evolution is exact.

    **The untrained layer is arm A's map.**  Its raw pulse starts at 0 (the
    classifier's start for the analog encoding, whatever ``init_seed``):
    ``Ω_k = Ω_max σ(0) = Ω``,
    ``Δ_k = 0`` and ``φ_k = 0``, so ``H_k(x) = H(x)`` in every segment.  At
    ``γ = 0`` the ``K`` propagators then compose to
    ``(e^(−iHτ))^K = e^(−iHT)``, arm A's; with ``γ > 0`` and ``K`` dividing
    ``n_steps`` each segment takes ``n_steps/K`` steps of
    ``τ/(n_steps/K) = T/n_steps``, arm A's step, and chaining the segments
    through ``rho0`` repeats arm A's splitting step for step.  Its readout is
    ``⟨Z_i⟩ = 1 − 2 ⟨n_i⟩``, with ``⟨n_i⟩`` arm A's feature ``i``.  Training
    starts from arm A's map; without interactions, from arm B's.

    Returns
    -------
    dict
        The keyword arguments of ``AnalogRydbergLayer``, ``register`` an
        :class:`~hqnn_forge.rydberg.AtomRegister`; :func:`pulse_config` gives
        them as plain data.  ``HybridBinaryClassifier`` takes them under the
        same names but ``register`` (its ``atom_register``) and ``n_segments``
        (its ``n_layers``), and builds the layer of ``n_qubits`` atoms from
        its own ``n_qubits``.
    """
    square = PulseEncoding(settings.n_atoms, omega=settings.omega, t=settings.evolution_time)
    segments = settings.circuit_layers
    omega_max = PULSE_OMEGA_MAX_RATIO * settings.omega
    gamma = gamma_over_omega * settings.omega  # the expression of feature_map
    return {
        "n_qubits": settings.n_atoms,
        "n_segments": segments,
        "register": atom_register(settings, geometry, v_over_omega),
        "c6": settings.c6,
        "interactions": interactions,
        "omega_max": omega_max,
        "detuning_max": math.sqrt(3.0) * omega_max,
        "local_detuning_max": square.delta_max,
        "segment_duration": square.t / segments,
        "gamma": gamma,
        "n_steps": math.ceil(settings.n_steps / segments) if gamma > 0 else None,
    }


def pulse_config(options: Mapping[str, Any]) -> dict[str, Any]:
    """
    :func:`trained_pulse` as plain data: the register as its positions, ``[x, y]`` per atom in µm.

    Recorded as ``feature_map["config"]`` of the lines of ``A-hybrid`` and
    ``B-hybrid``, with ``readout`` ``"all"``.
    """
    return {
        **options,
        "register": options["register"].positions.tolist(),
        "readout": "all",
    }


def parameter_split(model: HybridBinaryClassifier) -> dict[str, int]:
    """
    The trainable parameters of a trained arm's model by part: ``{"pulse": 3K, "head": N + 1}``.

    Counted on the classifier's two parts, ``quantum_layer`` (the raw pulse
    ``(u_k, v_k, w_k)`` of each of the ``K`` segments) and ``head`` (``N``
    weights and a bias); without a classical encoder their sum is
    :meth:`~hqnn_forge.models.HybridBinaryClassifier.count_parameters`, which
    is checked.  Recorded as a line's ``n_parameters_split`` (*Trained
    pulses* in the module docstring).
    """
    split = {
        "pulse": sum(p.numel() for p in model.quantum_layer.parameters() if p.requires_grad),
        "head": sum(p.numel() for p in model.head.parameters() if p.requires_grad),
    }
    if sum(split.values()) != model.count_parameters():
        raise ValueError(
            f"the model has {model.count_parameters()} trainable parameters, "
            f"{sum(split.values())} of them in its quantum layer and head; "
            "a trained arm's model has no others."
        )
    return split


@dataclass(frozen=True)
class Representation:
    """
    What one arm hands to its heads.

    Attributes
    ----------
    arm, kind:
        ``"A"``/``"rydberg"``, ``"B"``/``"rydberg-noninteracting"``,
        ``"C"``/``"inputs"``, ``"D"``/``"frozen-circuit"``,
        ``"D-hybrid"``/``"inputs"``, or ``"A-hybrid"``/``"inputs"`` and
        ``"B-hybrid"``/``"inputs"``: a trained arm's model takes the inputs.
    heads:
        The models trained on it.
    v_over_omega, gamma_over_omega:
        The grid point, ``None`` for the arms without one.
    geometry, grid_shape:
        The geometry of the grid point and, for ``"grid"``, its
        ``(rows, cols)``; ``None`` for the arms without a grid point.
    config:
        The settings the features are cached under: the map's
        ``get_config()`` (or arm D's circuit settings) with the shots, and
        with shots the run's ``shot_seed`` and ``"shot_stream"``, from which
        each matrix's stream is seeded (:func:`shot_stream_seed`).  ``None``
        for the inputs themselves.  For ``A-hybrid`` and ``B-hybrid`` the
        layer's settings (:func:`pulse_config`), which nothing is cached
        under: they have no ``compute``.
    compute:
        Inputs ``(n, N)`` to features ``(n, d)``, float64; ``None`` for the
        inputs themselves.
    n_frozen_parameters:
        Parameters of the map that are fixed and never trained.
    standardise:
        Whether the heads see the features standardised (step 4 of the
        module docstring) when ``Settings.standardise`` is on.  ``False``
        for ``D-hybrid``, whose inputs are its circuit's rotation angles,
        and for ``A-hybrid`` and ``B-hybrid``, whose inputs set the local
        detunings as in arm A.
    layer:
        The :func:`trained_pulse` of ``A-hybrid`` and ``B-hybrid``, from
        which :func:`build_model` builds their ``HybridBinaryClassifier``;
        ``None`` for the other arms.
    """

    arm: str
    kind: str
    heads: tuple[str, ...]
    v_over_omega: float | None = None
    gamma_over_omega: float | None = None
    geometry: str | None = None
    grid_shape: tuple[int, int] | None = None
    config: dict[str, Any] | None = None
    compute: Callable[[FloatArray], FloatArray] | None = None
    n_frozen_parameters: int = 0
    standardise: bool = True
    layer: Mapping[str, Any] | None = None


def _rydberg_representation(
    settings: Settings, arm: str, v: float, gamma: float, shot_seed: int, geometry: str = "chain"
) -> Representation:
    fmap = feature_map(settings, v, gamma, interactions=arm == "A", geometry=geometry)
    shots = settings.shots
    shape = settings.grid_shape if geometry == "grid" else None
    # The chain's config is the one from before #733, so that its cache entries are still hit.
    shape_config: dict[str, Any] = (
        {}
        if geometry == "chain"
        else {"geometry": geometry, **({} if shape is None else {"grid_shape": list(shape)})}
    )

    # Every map of a global drive is checked against Aquila's limits and records the list
    # (empty when compatible); a square pulse records none ("Device realism": as the drive
    # with continuous levels and t_ramp = 0 it always breaks the slew bound), so its config,
    # and with it a default run's cache keys and shot streams, is the one from before #775.
    # The register's list goes next to it, from the nominal positions (#783).
    encoding = fmap.encoding
    violations: dict[str, Any] = (
        {
            "device_violations": encoding.device_violations(AQUILA_LIMITS),
            "register_violations": fmap.register.device_violations(AQUILA_LIMITS),
        }
        if isinstance(encoding, GlobalDrivePulseEncoding)
        else {}
    )
    config: dict[str, Any] = {
        "feature_map": "RydbergFeatureMap",
        "config": fmap.get_config(),
        "shots": shots,
        "shot_seed": None if shots is None else shot_seed,
        **({} if shots is None else {"shot_stream": SHOT_STREAM}),
        **shape_config,
        **violations,
    }

    def compute(inputs: FloatArray) -> FloatArray:
        # Each matrix its own stream, from its config and its inputs (#523).
        generator = (
            None
            if shots is None
            else torch.Generator().manual_seed(shot_stream_seed(config, inputs))
        )
        features = fmap.transform(torch.from_numpy(inputs), shots=shots, generator=generator)
        result: FloatArray = features.numpy()
        return result

    return Representation(
        arm=arm,
        kind="rydberg" if arm == "A" else "rydberg-noninteracting",
        heads=HEADS,
        v_over_omega=v,
        gamma_over_omega=gamma,
        geometry=geometry,
        grid_shape=shape,
        config=config,
        compute=compute,
    )


def _circuit_representation(
    settings: Settings, circuit_seed: int, shot_seed: int
) -> Representation:
    # Exact: the layer the features are computed with without shots, and the one the
    # config and the frozen parameters are read off with them (it evaluates nothing then).
    # device=None as well: a preset sets the shots, and the circuit reads only n_atoms,
    # circuit_layers and shots.
    exact = dataclasses.replace(settings, shots=None, device=None)
    layer = frozen_circuit(exact, circuit_seed)
    error = settings.readout_error
    config: dict[str, Any] = {
        "feature_map": "QuantumEncodingLayer",
        "config": {
            "n_qubits": layer.n_qubits,
            "n_layers": layer.n_layers,
            "rotation": _CIRCUIT_ROTATION,
            "entangler": layer.entangler,
            "readout": layer.readout,
            "device_name": "default.qubit",
            "weights": "uniform(-pi, pi)",
            "circuit_seed": circuit_seed,
            # Only with the option: without it the config is the one from before #775.
            **({} if error is None else {"readout_error": list(error)}),
        },
        "shots": settings.shots,
        "shot_seed": None if settings.shots is None else shot_seed,
        **({} if settings.shots is None else {"shot_stream": SHOT_STREAM}),
    }

    def compute(inputs: FloatArray) -> FloatArray:
        # A sampling device draws from one stream that runs on from call to
        # call.  A circuit built anew, seeded with this matrix's seed (#523),
        # starts that stream again, so the features depend on the inputs and
        # the config alone, as their cache key says, and not on how many
        # matrices were sampled before.
        circuit = (
            layer
            if settings.shots is None
            else frozen_circuit(settings, circuit_seed, shot_stream_seed(config, inputs))
        )
        x = torch.from_numpy(inputs)
        # The detection error of arms A and B on every qubit ("Device realism"): exactly
        # (1 − p01 − p10) ⟨Z⟩ + (p10 − p01) without shots, each shot flipped with them.
        reading = (
            contextlib.nullcontext() if error is None else apply_readout_error(circuit, *error)
        )
        with torch.no_grad(), reading:
            chunks = [
                circuit(x[start : start + _CIRCUIT_CHUNK])
                for start in range(0, x.shape[0], _CIRCUIT_CHUNK)
            ]
        result: FloatArray = torch.cat(chunks).to(torch.float64).numpy()
        return result

    return Representation(
        arm="D",
        kind="frozen-circuit",
        heads=HEADS,
        config=config,
        compute=compute,
        n_frozen_parameters=int(layer.qlayer.weights.numel()),
    )


def _pulse_representation(
    settings: Settings, arm: str, v: float, gamma: float, geometry: str = "chain"
) -> Representation:
    """``A-hybrid`` or ``B-hybrid`` at one grid point: :func:`trained_pulse`, nothing to cache."""
    layer = trained_pulse(settings, v, gamma, interactions=arm == "A-hybrid", geometry=geometry)
    return Representation(
        arm=arm,
        kind="inputs",
        heads=("hybrid",),
        v_over_omega=v,
        gamma_over_omega=gamma,
        geometry=geometry,
        grid_shape=settings.grid_shape if geometry == "grid" else None,
        config={"feature_map": "AnalogRydbergLayer", "config": pulse_config(layer)},
        standardise=False,
        layer=layer,
    )


def representations(settings: Settings) -> list[Representation]:
    """
    Every representation of a run, in output order: A and B at each grid
    point of each geometry (geometry varying slowest), then C, D and
    D-hybrid, then ``A-hybrid`` and ``B-hybrid`` at each grid point of each
    geometry, as far as ``settings.arms`` selects them.  The trained analog
    arms come last, so the lines of the other arms keep their order.
    """
    seeds = run_seeds(settings.random_state)
    result: list[Representation] = []
    for geometry in settings.geometries:
        for v, gamma in grid(settings):
            for arm in ("A", "B"):
                if arm in settings.arms:
                    result.append(
                        _rydberg_representation(
                            settings, arm, v, gamma, seeds["shot_seed"], geometry
                        )
                    )
    if "C" in settings.arms:
        result.append(Representation(arm="C", kind="inputs", heads=HEADS))
    if "D" in settings.arms:
        result.append(_circuit_representation(settings, seeds["circuit_seed"], seeds["shot_seed"]))
        result.append(
            Representation(arm="D-hybrid", kind="inputs", heads=("hybrid",), standardise=False)
        )
    for geometry in settings.geometries:
        for v, gamma in grid(settings):
            for arm in TRAINED_PULSE_ARMS:
                if arm in settings.arms:
                    result.append(_pulse_representation(settings, arm, v, gamma, geometry))
    return result


# ---------------------------------------------------------------------------
# The feature cache
# ---------------------------------------------------------------------------


def key_environment(env: Mapping[str, Any]) -> dict[str, Any]:
    """
    The entries of an :func:`hqnn_forge.experiment.environment` that enter
    the cache key: :data:`hqnn_forge.experiment.COMPARED_VERSIONS`
    (``python``, ``implementation``, ``hqnn_forge``) and ``packages``, the
    ones :func:`hqnn_forge.experiment.compare_environment` compares, read
    from the same constant.  The ``platform`` string is left out, as it is
    there.
    """
    return {key: env[key] for key in (*COMPARED_VERSIONS, "packages")}


def _code_at_import() -> str | None:
    """:func:`code_fingerprint` of the files as they are now, or ``None`` where it cannot be had."""
    try:
        return code_fingerprint()
    except (RuntimeError, OSError):
        return None


#: The code digest of this process: :func:`code_fingerprint`, read once while
#: this script is imported, after the imports.  A file that changes later,
#: while the datasets load or during the run, is not the code this process
#: computes with and must not name its entries.  A file that changes during
#: the imports makes it differ from :data:`CODE_SHA256_BEFORE_IMPORTS`, and
#: :class:`FeatureCache` then refuses a directory (#574), as it does where
#: this is ``None``: the code cannot be fingerprinted.
CODE_SHA256: str | None = _code_at_import()

#: The :func:`hqnn_forge.experiment.environment` of this process, read once
#: while this script is imported, after the imports and beside
#: :data:`CODE_SHA256`: the versions of the modules the process has imported
#: and computes with.  :mod:`importlib.metadata` reads the ``*.dist-info`` on
#: disk at the time of the call, so a reading when the cache is built would
#: see an upgrade installed in between (while the datasets load) and name the
#: entries of the old modules after the new versions (#874).
ENVIRONMENT: Final[dict[str, Any]] = plain_data(environment())

#: The entries of ``sys.path`` that :data:`DISTRIBUTIONS` is read on: those
#: of this process after the imports.  A later reading for the comparison of
#: :meth:`FeatureCache.fetch` looks there again, not on entries added since
#: (``import setuptools`` adds the directory of the distributions it vendors).
DISTRIBUTIONS_PATH: Final[tuple[str, ...]] = tuple(sys.path)

#: :func:`installed_distributions` of this process, read once while this
#: script is imported, beside :data:`ENVIRONMENT` and for the same reason
#: (#874).  An upgrade installed while the imports run makes it differ from
#: :data:`DISTRIBUTIONS_BEFORE_IMPORTS`, and :class:`FeatureCache` then
#: refuses a directory (#887).  The versions of :data:`ENVIRONMENT` are among
#: these (``hqnn_forge``'s is that of the distribution ``hqnn-forge``, read
#: when the package is imported), so the comparison covers them too.
DISTRIBUTIONS: Final[dict[str, str]] = installed_distributions(DISTRIBUTIONS_PATH)

#: The full names of the modules imported when :data:`DISTRIBUTIONS` is read,
#: submodules included (``torch.nn`` as well as ``torch``).  A module not
#: among them is imported, if at all, during the run, after the versions were
#: read: those of sympy, mpmath and triton, and 331 of torch 2.15,
#: ``torch._dynamo`` among them, by the first optimiser of a head (below
#: torch 2.4, ``hqnn_forge.rydberg.lindblad`` imports ``torch._dynamo``, and
#: with it sympy and mpmath, with this script).  :meth:`FeatureCache.fetch`
#: refuses to store features where such a module was imported since its last
#: check and its distribution differs from :data:`DISTRIBUTIONS` (#887), also
#: where the distribution was imported with the script (#892).
MODULES_AT_IMPORT: Final[frozenset[str]] = frozenset(sys.modules.copy())


def _version_changes(
    before: Mapping[str, str],
    after: Mapping[str, str],
    names: Iterable[str],
    when: tuple[str, str],
) -> str:
    """
    ``"<name>: <version> <when[0]>, <version> <when[1]>"`` for each of
    ``names`` in sorted order, joined by ``"; "``; a version missing from
    ``before`` or ``after`` reads ``not installed``.
    """

    def text(version: str | None) -> str:
        return "not installed" if version is None else version

    return "; ".join(
        f"{name}: {text(before.get(name))} {when[0]}, {text(after.get(name))} {when[1]}"
        for name in sorted(names)
    )


def _changed(before: Mapping[str, str], after: Mapping[str, str]) -> set[str]:
    """The names whose version differs between two readings, or that only one of them has."""
    return {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}


def cache_key(
    data_sha256: str,
    config: Mapping[str, Any],
    env: Mapping[str, Any],
    code_sha256: str,
    distributions: Mapping[str, str] | None = None,
) -> str:
    """
    The name of a cache entry.

    ::

        key = sha256(json({"data": data_sha256, "config": config,
                           "environment": key_environment(env),
                           "code": code_sha256,
                           "distributions": distributions}))

    with ``json`` the canonical JSON text (keys sorted at every level,
    Python's default separators, no NaN), UTF-8 encoded, and the digest in
    hexadecimal.  With ``distributions=None`` the part is left out: the key
    of the four parts from before #542, which :class:`FeatureCache` no
    longer writes or reads, since it always gives its distributions.

    Parameters
    ----------
    data_sha256:
        :func:`hqnn_forge.benchmark.fingerprint` of the inputs and labels.
    config:
        The feature map's settings (``Representation.config``).
    env:
        An :func:`hqnn_forge.experiment.environment`; its
        :func:`key_environment` enters.
    code_sha256:
        :func:`code_fingerprint`.
    distributions:
        :func:`installed_distributions`, or ``None``.
    """
    parts: dict[str, Any] = {
        "data": data_sha256,
        "config": plain_data(config),
        "environment": plain_data(key_environment(env)),
        "code": code_sha256,
    }
    if distributions is not None:
        parts["distributions"] = plain_data(distributions)
    text = json.dumps(parts, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class CachedFeatures(NamedTuple):
    """
    Features, the seconds their computation took, whether they were read
    from disk, and the :func:`hqnn_forge.experiment.environment` they were
    computed in (``None`` for inputs handed on as they are).
    """

    features: FloatArray
    seconds: float
    hit: bool
    environment: dict[str, Any] | None = None


class PruneReport(NamedTuple):
    """
    The outcome of pruning a :class:`FeatureCache`.

    Parameters
    ----------
    files:
        Number of stale cache entries removed.
    bytes:
        Total bytes of the removed entries.
    unreadable:
        Files in the cache directory that could not be read as a valid
        entry (leftover ``*.part`` files, legacy entries from before #543,
        or corrupt files), left untouched.  Not an entry whose ``features``
        :meth:`FeatureCache.fetch` would reject: pruning does not read them.
    not_removed:
        Stale entries whose removal failed (a read-only mount, another
        owner), each with the error, left in place.
    """

    files: int
    bytes: int
    unreadable: tuple[Path, ...]
    not_removed: tuple[tuple[Path, str], ...] = ()


_ENTRY_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
)

#: What reading a damaged compressed, encrypted or unsupported ``.npz`` member
#: raises beyond :data:`_ENTRY_ERRORS`: a corrupt deflate, LZMA or (3.14+)
#: Zstandard stream, an encrypted member, an unknown compression method.  bz2
#: raises ``OSError``, already in :data:`_ENTRY_ERRORS`.
_MEMBER_DECODE_ERRORS: tuple[type[Exception], ...] = (
    zlib.error,
    lzma.LZMAError,
    RuntimeError,
    NotImplementedError,
)
try:
    _MEMBER_DECODE_ERRORS += (importlib.import_module("compression.zstd").ZstdError,)
except ImportError:  # compression.zstd is new in Python 3.14
    pass

#: What :meth:`FeatureCache.prune` and :meth:`FeatureCache.fetch` treat as an
#: unreadable entry (#800).
_PRUNE_READ_ERRORS: tuple[type[Exception], ...] = (*_ENTRY_ERRORS, *_MEMBER_DECODE_ERRORS)


def _stored_environment(stored: Mapping[str, Any]) -> dict[str, Any]:
    environment = json.loads(str(stored["environment"]))
    if not isinstance(environment, dict):
        raise TypeError("the stored environment is not a JSON object")
    return environment


def _stored_distributions(stored: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``distributions`` of an entry, or ``None`` for an entry from before #542."""
    if "distributions" not in stored:
        return None
    distributions = json.loads(str(stored["distributions"]))
    if not isinstance(distributions, dict):
        raise TypeError("the stored distributions are not a JSON object")
    return distributions


class _InvalidFeatures(ValueError):
    """An entry whose fields read, but whose ``features`` cannot be those of the request."""


def _stored_features(stored: Mapping[str, Any], rows: int) -> FloatArray:
    """
    The ``features`` of an entry, as float64, if they can be the features of ``rows`` inputs.

    :func:`_valid_features` of the stored array.

    Raises
    ------
    _InvalidFeatures
        As :func:`_valid_features`.
    OSError, EOFError, zipfile.BadZipFile, KeyError, ValueError, TypeError
        If there is no ``features`` field, its member fails the CRC check
        or ends early (a stored entry as well as a compressed one), or it
        cannot be read as float64 (the errors :data:`_ENTRY_ERRORS` holds).
    zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError
        If the ``features`` member does not decode: a damaged compressed
        stream, an encrypted member, an unknown compression method
        (:data:`_MEMBER_DECODE_ERRORS`, with ``ZstdError`` on 3.14+, #800).
    """
    return _valid_features(stored["features"], rows)


def _valid_features(features: npt.ArrayLike, rows: int) -> FloatArray:
    """
    ``features`` as float64, if they can be the features of ``rows`` inputs.

    :func:`features_of` hands the heads the features row for row: row ``r``
    is input row ``r``, and :func:`head_features` indexes them with the
    split's row indices.  So the array must be a matrix of shape
    ``(rows, d)`` with every value finite.  ``d`` is not checked: it is
    known only once ``compute`` has run, and any ``d ≥ 0`` is accepted.
    :meth:`FeatureCache.fetch` applies this one rule to a stored entry
    (:func:`_stored_features`, #640) and to the features ``compute``
    returns before it stores them (#799).

    Raises
    ------
    _InvalidFeatures
        If the array is not two-dimensional, has another number of rows
        than ``rows``, or holds a NaN or an infinity; checked in that
        order, and the message names the first that fails.
    ValueError, TypeError
        If ``features`` cannot be read as float64.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise _InvalidFeatures(f"an array of shape {features.shape}, not a matrix")
    if features.shape[0] != rows:
        raise _InvalidFeatures(f"{features.shape[0]} rows for {rows} input rows")
    non_finite = int(np.count_nonzero(~np.isfinite(features)))
    if non_finite:
        raise _InvalidFeatures(f"{non_finite} non-finite value{'' if non_finite == 1 else 's'}")
    return features


class FeatureCache:
    """
    Features on disk, one ``.npz`` file per input matrix, feature-map
    config, set of versions and state of the code.

    The file name is :func:`cache_key` of
    :func:`hqnn_forge.benchmark.fingerprint` of the inputs and their labels,
    of the config, of the environment, of the code digest and of the
    installed distributions.  A file holds the features, the seconds their
    computation took, the full environment they were computed in (JSON),
    the code digest and the distributions (JSON); it is written to a
    temporary name and renamed, so an interrupted run leaves no partial
    entry.  With ``directory=None`` nothing is stored and every request
    computes.  :meth:`prune` removes the entries of other code or versions.

    Parameters
    ----------
    directory:
        Where the entries are; created if missing.
    env:
        The environment of the features computed through this cache.
        Default: :data:`ENVIRONMENT`, read once when this script was
        imported: the process computes with the modules it has imported,
        whatever is installed afterwards (#874).
    distributions:
        The installed distributions, name → version.  Default:
        :data:`DISTRIBUTIONS`, read once when this script was imported, as
        ``env`` is.  Where either default is taken, the versions read at the
        import are checked: here against :data:`DISTRIBUTIONS_BEFORE_IMPORTS`,
        and by :meth:`fetch` against those installed when it stores an entry.
    code_sha256:
        The code digest.  Default: :data:`CODE_SHA256`, read once when this
        script was imported: the process computes with the code it has
        imported, whatever happens to the files afterwards.  Not needed
        without a directory.

    Raises
    ------
    RuntimeError
        With a directory, if the package has no source files to fingerprint
        (:func:`code_files`), if they cannot be read, or if they could not
        be read when this script was imported (:data:`CODE_SHA256` is
        ``None``) and can be now: a digest read that late is not used.  Also
        if they changed while the script imported its dependencies
        (:data:`CODE_SHA256_BEFORE_IMPORTS` differs from :data:`CODE_SHA256`,
        #574).  None of these applies to a ``code_sha256`` given here.  Also
        with a directory, if a distribution was installed, upgraded or removed
        while the script imported its dependencies
        (:data:`DISTRIBUTIONS_BEFORE_IMPORTS` differs from
        :data:`DISTRIBUTIONS`, #887): the process may compute with either
        version.  The message names each such distribution with both versions.
        This does not apply where ``env`` and ``distributions`` are both given.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str] | None,
        *,
        env: Mapping[str, Any] | None = None,
        distributions: Mapping[str, str] | None = None,
        code_sha256: str | None = None,
    ) -> None:
        self.directory = None if directory is None else Path(directory)
        self.environment: dict[str, Any] = plain_data(ENVIRONMENT if env is None else env)
        self.distributions: dict[str, Any] = plain_data(
            DISTRIBUTIONS if distributions is None else distributions
        )
        self.code_sha256 = code_sha256
        # the versions read at the import name the entries: they are checked (#887)
        self._read_at_import = env is None or distributions is None
        # modules whose distributions fetch has found unchanged since the import
        self._checked_modules: set[str] = set(MODULES_AT_IMPORT)
        if self.directory is not None:
            if self.code_sha256 is None:
                if CODE_SHA256 is None:
                    # no digest from the import: read again, only for the message that says
                    # why.  A digest that can be had now is of the files as they are now, not
                    # of the code this process has loaded, and is not used.
                    try:
                        code_fingerprint()
                    except OSError as exc:
                        raise RuntimeError(
                            f"the source files of hqnn_forge and of this script cannot be "
                            f"read ({exc}), so the feature cache cannot tell which code "
                            f"computed its entries; run with --no-cache (cache_dir=None)."
                        ) from exc
                    raise RuntimeError(
                        "the source files of hqnn_forge and of this script could not be read "
                        "when the script was imported but can be now, so the feature cache "
                        "cannot tell which code this process computes with; run again, or "
                        "with --no-cache (cache_dir=None)."
                    )
                if CODE_SHA256_BEFORE_IMPORTS != CODE_SHA256:
                    # an edit saved while the imports ran: the process may compute with the
                    # code of either digest, so neither names its entries.
                    raise RuntimeError(
                        "the source files of hqnn_forge or of this script changed while the "
                        "script imported its dependencies (their digest before the imports "
                        "is not the one after them), so the feature cache cannot tell which "
                        "code this process computes with; run again, or with --no-cache "
                        "(cache_dir=None)."
                    )
                self.code_sha256 = CODE_SHA256
            if self._read_at_import and DISTRIBUTIONS_BEFORE_IMPORTS != DISTRIBUTIONS:
                # an upgrade installed while the imports ran: the process may compute with
                # the modules of either version, so neither names its entries.
                changes = _version_changes(
                    DISTRIBUTIONS_BEFORE_IMPORTS,
                    DISTRIBUTIONS,
                    _changed(DISTRIBUTIONS_BEFORE_IMPORTS, DISTRIBUTIONS),
                    ("before the imports", "after them"),
                )
                raise RuntimeError(
                    f"the installed distributions changed while the script imported its "
                    f"dependencies ({changes}), so the feature cache cannot tell which "
                    f"versions this process computes with; run again, or with --no-cache "
                    f"(cache_dir=None)."
                )
            self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, inputs: FloatArray, labels: IntArray, config: Mapping[str, Any]) -> Path | None:
        """Where the features of these inputs under this config, versions and code are stored."""
        if self.directory is None or self.code_sha256 is None:
            return None
        key = cache_key(
            fingerprint(inputs, labels),
            config,
            self.environment,
            self.code_sha256,
            self.distributions,
        )
        return self.directory / f"{key}.npz"

    def fetch(
        self,
        inputs: FloatArray,
        labels: IntArray,
        config: Mapping[str, Any],
        compute: Callable[[FloatArray], FloatArray],
    ) -> CachedFeatures:
        """
        The stored features with the environment stored beside them, or
        ``compute(inputs)``, timed and stored with this cache's environment.

        An entry that cannot be read (#621, #800), or whose features are not a
        finite matrix with ``inputs.shape[0]`` rows (:func:`_stored_features`,
        #640), is a miss: it warns naming the file, and the features computed
        instead replace it.

        The features ``compute`` returns are held to the same rule
        (:func:`_valid_features`) before they are stored or returned, with
        or without a directory (#799).

        Raises
        ------
        ValueError
            If ``compute(inputs)`` is not a finite matrix with
            ``inputs.shape[0]`` rows.  The message names ``config`` and the
            first check that fails; no entry and no ``.part`` file is written.
        RuntimeError
            Before an entry is stored, where the cache keys by the versions
            read at the import, if a distribution of which the process
            imported a module only after them, and since the last such check,
            differs from :data:`DISTRIBUTIONS` now
            (:meth:`_check_imported_since`, #887, #892).  The message names each
            such distribution with both versions; no entry and no ``.part``
            file is written.
        """
        path = self.path(inputs, labels, config)
        if path is not None:
            try:
                with np.load(path, allow_pickle=False) as stored:
                    return CachedFeatures(
                        _stored_features(stored, inputs.shape[0]),
                        float(stored["seconds"]),
                        True,
                        _stored_environment(stored),
                    )
            except FileNotFoundError:
                pass
            except _InvalidFeatures as error:
                warnings.warn(
                    f"feature cache entry {path} holds invalid features ({error}); recomputing",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except _PRUNE_READ_ERRORS as error:
                warnings.warn(
                    f"feature cache entry {path} is unreadable ({error!r}); recomputing",
                    RuntimeWarning,
                    stacklevel=2,
                )

        start = time.perf_counter()
        features = np.ascontiguousarray(compute(inputs), dtype=np.float64)
        seconds = time.perf_counter() - start
        try:
            _valid_features(features, inputs.shape[0])
        except _InvalidFeatures as error:
            raise ValueError(
                f"the feature map {json.dumps(plain_data(config), sort_keys=True)} returned "
                f"invalid features for {inputs.shape[0]} input rows ({error}); nothing was stored"
            ) from error
        if path is not None:
            if self._read_at_import:
                self._check_imported_since()
            partial = path.with_name(f"{path.stem}.{os.getpid()}.part")
            with partial.open("wb") as fh:
                np.savez(
                    fh,
                    features=features,
                    seconds=np.float64(seconds),
                    environment=np.array(json.dumps(self.environment, sort_keys=True)),
                    code_sha256=np.array(self.code_sha256),
                    distributions=np.array(json.dumps(self.distributions, sort_keys=True)),
                )
            os.replace(partial, path)
        return CachedFeatures(features, seconds, False, self.environment)

    def _check_imported_since(self) -> None:
        """
        Refuse to store features computed with a module imported after the
        versions in the key were read, of a distribution installed in another
        version since (#887, #892).

        A module is imported after the reading if its full name is in
        ``sys.modules`` and not in :data:`MODULES_AT_IMPORT`.  It belongs to
        the distributions that provide its top-level name (by
        :func:`importlib.metadata.packages_distributions`), so a submodule
        such as ``torch._dynamo`` belongs to torch, which was imported with
        the script, and a module of a namespace package that several
        distributions share (``nvidia.*``, say) to each of them.  It was
        loaded from the files installed when it was imported, some time
        between the reading and now.  If its distribution has the version
        :data:`DISTRIBUTIONS` holds, both at the reading and now
        (:func:`installed_distributions` on :data:`DISTRIBUTIONS_PATH`), the
        key names it; otherwise the process may compute with the other, on
        top of the modules of the version imported with the script, and the
        features are not stored under either name.  A distribution none of
        whose modules was imported since computes with the modules loaded
        before the reading (#874), or with none, so an upgrade of it is not
        refused.

        The installed distributions are read again only when a module was
        imported since the last check: modules checked once (and those of
        :data:`MODULES_AT_IMPORT`) are not checked again.

        Raises
        ------
        RuntimeError
            Naming each such distribution, its version at the import and now.
        """
        imported = set(sys.modules.copy())  # a snapshot: another thread may import meanwhile
        new = imported - self._checked_modules
        if not new:
            return
        now = installed_distributions(DISTRIBUTIONS_PATH)
        changed = _changed(DISTRIBUTIONS, now)
        if changed:
            providers = importlib.metadata.packages_distributions()
            owners = {
                _distribution_name(dist)
                for name in new
                for dist in providers.get(name.partition(".")[0], ())
            }
            since = changed & owners
            if since:
                changes = _version_changes(
                    DISTRIBUTIONS, now, since, ("at the script's import", "now")
                )
                raise RuntimeError(
                    f"this process imported modules after the script's import whose "
                    f"distributions changed since then ({changes}), so the feature cache "
                    f"cannot tell which versions computed these features, and nothing was "
                    f"stored; run again, or with --no-cache (cache_dir=None)."
                )
        self._checked_modules |= new

    def prune(self) -> PruneReport:
        """
        Remove entries of other code or versions from this cache directory.

        Inspects every file in :attr:`directory`.  An entry is removed if its
        stored ``code_sha256``, :func:`key_environment` or ``distributions``
        differs from this cache; an entry without ``distributions`` (written
        before #542, whose key no request builds any more) is removed too.
        Entries with matching code, key environment and distributions are
        kept.
        Files that cannot be read as a valid entry (leftover ``*.part``
        files, entries from before #543, or corrupt files) are not removed
        and are listed in :attr:`PruneReport.unreadable`; stale entries that
        cannot be removed are listed in :attr:`PruneReport.not_removed`.

        The stored ``features`` are not read.  Whether they fit depends on the
        number of input rows of a request, which is not known here, and
        :meth:`fetch`, the one reader that hands them on, checks them
        (:func:`_stored_features`) and replaces an entry they do not fit
        (#640).  So an entry with features that are not a finite matrix is
        removed if it is stale and otherwise kept, not listed as unreadable.

        Returns
        -------
        PruneReport
            Number of removed files, total bytes removed, unreadable files and
            stale entries that could not be removed.
        """
        if self.directory is None or not self.directory.exists():
            return PruneReport(files=0, bytes=0, unreadable=())
        assert self.code_sha256 is not None, "cache directory exists but code_sha256 is None"
        removed_files = 0
        removed_bytes = 0
        unreadable: list[Path] = []
        not_removed: list[tuple[Path, str]] = []
        current_key_env = key_environment(self.environment)

        for path in sorted(self.directory.iterdir()):
            if not path.is_file():
                continue
            if path.suffix != ".npz":
                unreadable.append(path)
                continue

            is_stale = False
            try:
                with np.load(path, allow_pickle=False) as stored:
                    if "code_sha256" not in stored:
                        unreadable.append(path)
                        continue
                    entry_code = str(stored["code_sha256"])
                    if entry_code != self.code_sha256:
                        is_stale = True
                    else:
                        raw_env = _stored_environment(stored)
                        entry_key_env = key_environment(raw_env)
                        is_stale = (
                            entry_key_env != current_key_env
                            or _stored_distributions(stored) != self.distributions
                        )
            except FileNotFoundError:
                # Removed meanwhile by another prune, or by hand: there is
                # nothing to report.
                continue
            # One damaged member, in a file placed by something else, must not
            # abort the whole prune.
            except _PRUNE_READ_ERRORS:
                unreadable.append(path)
                continue

            if is_stale:
                try:
                    size = path.stat().st_size
                    path.unlink()
                    removed_files += 1
                    removed_bytes += size
                except FileNotFoundError:
                    # Removed meanwhile by another prune, or by hand: nothing is
                    # left to report, and this process removed nothing.
                    continue
                except OSError as exc:
                    # strerror only: str(exc) repeats the full path.
                    not_removed.append((path, exc.strerror or str(exc)))

        return PruneReport(
            files=removed_files,
            bytes=removed_bytes,
            unreadable=tuple(unreadable),
            not_removed=tuple(not_removed),
        )


def matrix_shot_seed(rep: Representation, split: Split) -> int | None:
    """
    The :func:`shot_stream_seed` of ``rep``'s features for the rows of
    ``split``, as :func:`features_of` draws them; ``None`` for a
    representation that draws nothing (exact features, arm C, ``D-hybrid``).
    """
    if rep.compute is None or rep.config is None or rep.config.get("shots") is None:
        return None
    return shot_stream_seed(rep.config, split.inputs)


def features_of(rep: Representation, split: Split, cache: FeatureCache) -> CachedFeatures:
    """
    The features of ``rep`` for the rows of ``split``, row for row, as the map returns them.

    The heads receive them through :func:`head_features`.
    """
    if rep.compute is None or rep.config is None:
        return CachedFeatures(split.inputs, 0.0, False, None)
    return cache.fetch(split.inputs, split.labels, rep.config, rep.compute)


def head_features(features: FloatArray, split: Split, standardise: bool) -> FloatArray:
    """
    The matrix a head is trained, stopped and scored on (step 4 of the module docstring).

    ``features`` standardised on ``split``'s real training rows
    (:func:`standardise_features` with :attr:`Split.real_train`), or
    ``features`` itself if ``standardise`` is false.
    """
    return standardise_features(features, split.real_train) if standardise else features


def _head_features(
    features: FloatArray, split: Split, standardise: bool
) -> tuple[FloatArray, list[int]]:
    """
    :func:`head_features`, and the feature columns its standardisation only centred.

    The list is that of :func:`standardise_with_centred_columns` for the call
    that produced the matrix, recorded as a line's ``feature_constant_columns``;
    empty if ``standardise`` is false.
    """
    if not standardise:
        return features, []
    return standardise_with_centred_columns(features, split.real_train)


# ---------------------------------------------------------------------------
# Models, training, tuning
# ---------------------------------------------------------------------------


def build_model(
    head: str,
    n_features: int,
    settings: Settings,
    init_seed: int,
    *,
    layer: Mapping[str, Any] | None = None,
) -> BinaryClassifierBase:
    """
    A fresh model for ``n_features`` columns, initialised from ``init_seed``.

    ``linear``
        ``LinearClassifier(n_features)``: ``n_features + 1`` parameters.
    ``mlp``
        ``ClassicalBaseline(n_features, [hidden])``, one ReLU hidden layer:
        ``hidden · (n_features + 2) + 1`` parameters.
    ``hybrid``
        ``HybridBinaryClassifier`` with ``n_features`` qubits and
        ``circuit_layers`` layers, without a classical encoder (the inputs
        already lie in ``(−π, π)``), on ``default.qubit`` with backprop:
        ``3 · circuit_layers · n_features`` rotation angles and a linear
        head of ``n_features + 1``.  With ``layer``, the
        :func:`trained_pulse` of ``A-hybrid`` or ``B-hybrid``, the same
        classifier with ``encoding_type="analog"`` and that pulse's layer
        (#899, #902): ``layer["register"]`` as its ``atom_register``,
        ``layer["n_segments"]`` (``K = circuit_layers``) as its ``n_layers``,
        and ``c6``, ``interactions``, ``omega_max``, ``detuning_max``,
        ``local_detuning_max``, ``segment_duration``, ``gamma`` and
        ``n_steps`` under their own names; ``3K`` raw pulse values, which
        start at 0, and the same head (*Trained pulses* in the module
        docstring, :func:`parameter_split`).
    """
    if layer is not None:
        if head != "hybrid" or n_features != layer["n_qubits"]:
            raise ValueError(
                f"a trained pulse is the model of head 'hybrid' on its {layer['n_qubits']} "
                f"inputs; got head {head!r} on {n_features}."
            )
        return HybridBinaryClassifier(
            n_features,
            n_features,
            layer["n_segments"],
            use_classical_encoder=False,
            encoding_type="analog",
            device_name="default.qubit",
            diff_method="backprop",
            atom_register=layer["register"],
            c6=layer["c6"],
            interactions=layer["interactions"],
            omega_max=layer["omega_max"],
            detuning_max=layer["detuning_max"],
            local_detuning_max=layer["local_detuning_max"],
            segment_duration=layer["segment_duration"],
            gamma=layer["gamma"],
            n_steps=layer["n_steps"],
            init_seed=init_seed,
        )
    if head == "linear":
        return LinearClassifier(n_features, init_seed=init_seed)
    if head == "mlp":
        return ClassicalBaseline(n_features, [settings.hidden], init_seed=init_seed)
    if head == "hybrid":
        return HybridBinaryClassifier(
            n_features,
            n_features,
            settings.circuit_layers,
            use_classical_encoder=False,
            device_name="default.qubit",
            diff_method="backprop",
            init_seed=init_seed,
        )
    raise ValueError(f"unknown head {head!r}.")


class Fit(NamedTuple):
    """One trained model scored on the scored rows of its split."""

    mcc: float
    pr_auc: float
    threshold: float
    seconds: float
    epochs: int


def fit_and_score(
    model: BinaryClassifierBase,
    features: FloatArray,
    split: Split,
    config: Mapping[str, Any],
    *,
    loss: str,
    batch_seed: int,
) -> Fit:
    """
    Train on the training block, stop and choose the threshold on the
    validation block, score the test block.

    :func:`hqnn_forge.benchmark.fit_and_predict`, the training, threshold
    and labelling of every model ``run_benchmark`` trains, on the blocks of
    ``split``: ``features[split.train]`` with ``split.labels[split.train]``
    (the synthetic rows included), ``split.val`` and ``split.test`` likewise.
    ``features`` has one row per row of ``split.inputs``.  The settings are
    those of ``config`` (``lr``, ``max_epochs``, ``batch_size``,
    ``patience``), the loss is ``LOSSES[loss]``, and the batch order is
    seeded with ``batch_seed``.  The threshold is the one that maximises MCC
    on the validation rows at the best epoch (0.5 if none was recorded) and
    is applied unchanged to the scored rows.  ``seconds`` is that of
    ``fit_and_predict``: the float32 cast of the training and validation
    blocks and the training itself.

    What this adds: the call runs inside :func:`torch.random.fork_rng`
    with the global seed set to ``batch_seed``, so it neither reads nor
    moves the caller's RNG, and ``pr_auc`` of the scored rows, NaN if the
    model's probabilities are not finite (``FitPrediction.finite``).
    """
    labels = split.labels
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(batch_seed)
        fit = fit_and_predict(
            model,
            LOSSES[loss],
            features[split.train],
            labels[split.train],
            features[split.val],
            labels[split.val],
            features[split.test],
            labels[split.test],
            lr=config["lr"],
            max_epochs=config["max_epochs"],
            batch_size=config["batch_size"],
            patience=config["patience"],
            batch_seed=batch_seed,
        )
    return Fit(
        mcc=fit.mcc,
        pr_auc=pr_auc(labels[split.test], fit.probability) if fit.finite else math.nan,
        threshold=fit.threshold,
        seconds=fit.seconds,
        epochs=fit.epochs,
    )


def inner_splits(
    X: FloatArray, y: IntArray, train_part: RowArray, settings: Settings, tune_seed: int
) -> list[Split]:
    """
    The tuning folds of one outer fold: stratified folds of its training part.

    Each is prepared from its fitting rows alone (:func:`make_split` with no
    test rows), so a trial is trained on the fitting rows and scored on the
    held-out rows of the training part.  Rows outside ``train_part`` are
    never indexed.
    """
    folds = stratified_kfold(y[train_part], settings.inner_folds, random_state=tune_seed)
    return [
        make_split(
            X,
            y,
            train_part[fit],
            train_part[fit],
            train_part[held_out],
            None,
            n_components=settings.n_atoms,
            smote_seed=tune_seed,
        )
        for fit, held_out in folds
    ]


def tune(
    head: str,
    splits: Sequence[Split],
    features: Sequence[FloatArray],
    candidates: Sequence[Mapping[str, Any]],
    settings: Settings,
    tune_seed: int,
    *,
    layer: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """
    The candidate with the best mean MCC over the tuning folds (the first, on ties).

    Returns the chosen configuration and every candidate's score, in order.
    Each trial builds a fresh model from ``tune_seed`` (:func:`build_model`,
    with ``layer`` for a trained analog arm).
    """
    scores: list[float] = []
    for candidate in candidates:
        config = {**settings.defaults, **candidate}
        scores.append(
            float(
                np.mean(
                    [
                        fit_and_score(
                            build_model(head, matrix.shape[1], settings, tune_seed, layer=layer),
                            matrix,
                            split,
                            config,
                            loss=settings.loss,
                            batch_seed=tune_seed,
                        ).mcc
                        for split, matrix in zip(splits, features, strict=True)
                    ]
                )
            )
        )
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return dict(candidates[best]), scores


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _strict(value: Any) -> Any:
    """``value`` with every infinite float replaced by the string ``"inf"`` or ``"-inf"``."""
    if isinstance(value, float | np.floating) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, Mapping):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_strict(item) for item in value]
    return value


def to_json_line(record: Mapping[str, Any]) -> str:
    """
    One record as a line of strict JSON.

    NumPy values become Python ones and NaN becomes ``null`` through
    :func:`hqnn_forge.experiment.plain_data`, as in that module's records;
    ``+inf`` and ``−inf``, which strict JSON refuses, become the strings
    ``"inf"`` and ``"-inf"`` first.
    """
    return json.dumps(plain_data(_strict(record)), allow_nan=False)


def _restore(value: Any) -> float:
    if value is None:
        return math.nan
    if value in ("inf", "-inf"):
        return math.inf if value == "inf" else -math.inf
    return float(value)


@contextlib.contextmanager
def _open_text(path: str | os.PathLike[str]) -> Iterator[TextIO]:
    """``path`` opened for reading as UTF-8 text, through :func:`lzma.open` if it ends in ``.xz``."""
    if os.fspath(path).endswith(".xz"):
        with lzma.open(path, "rt", encoding="utf-8") as fh:
            yield fh
    else:
        with open(path, encoding="utf-8") as fh:
            yield fh


def read_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """
    The records of a file written by this script, one dict per line.

    In ``separation`` the two float mappings of :func:`to_json_line` are
    undone: ``null`` is NaN and ``"inf"`` is infinity (the two integer
    fields stay integers).  A ``null`` in ``pr_auc`` is NaN as well, as
    :func:`fit_and_score` records it for probabilities that are not finite.
    Elsewhere a ``null`` stays ``None``, because there it also stands for
    "does not apply" (the grid fields of arm C).

    A path ending in ``.xz`` is read through :func:`lzma.open`: the same
    lines, xz-compressed, as ``docs/results/rydberg_features_benchmark.jsonl.xz``
    stores them to stay under the repository's file-size limit (#502).
    """
    records: list[dict[str, Any]] = []
    with _open_text(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            record["pr_auc"] = _restore(record["pr_auc"])
            for measures in record["separation"].values():
                for key, value in measures.items():
                    if key not in ("n_samples", "n_features"):
                        measures[key] = _restore(value)
            records.append(record)
    return records


def _grid_fields(rep: Representation, settings: Settings) -> dict[str, Any]:
    """
    The physical settings of a line; ``None`` throughout for an arm without a grid point.

    For ``A-hybrid`` and ``B-hybrid`` the layer's: ``evolution_time_us`` is
    its ``K τ`` and ``n_steps`` its steps over the whole pulse,
    ``K · ceil(n_steps/K)`` (*Trained pulses* in the module docstring).
    """
    if rep.v_over_omega is None or rep.gamma_over_omega is None or rep.config is None:
        return dict.fromkeys(
            (
                "geometry",
                "grid_shape",
                "v_over_omega",
                "gamma_over_omega",
                "spacing_um",
                "omega",
                "omega_t",
                "evolution_time_us",
                "n_steps",
            )
        )
    if rep.layer is not None:
        # A trained pulse (Trained pulses): K segments of τ, and its splitting steps over the
        # whole pulse, K · ceil(n_steps / K) (n_steps when K divides it); None at γ = 0.
        segments, steps = rep.layer["n_segments"], rep.layer["n_steps"]
        duration = segments * rep.layer["segment_duration"]
        n_steps = None if steps is None else segments * steps
    else:
        # The whole pulse: T, or T + t_ramp with the ramped edges of a global drive.
        encoding = rep.config["config"]["encoding"]
        duration = settings.evolution_time + encoding.get("t_ramp", 0.0)
        n_steps = rep.config["config"]["n_steps"]
    return {
        "geometry": rep.geometry,
        "grid_shape": None if rep.grid_shape is None else list(rep.grid_shape),
        "v_over_omega": rep.v_over_omega,
        "gamma_over_omega": rep.gamma_over_omega,
        "spacing_um": spacing(rep.v_over_omega, settings.omega, settings.c6),
        "omega": settings.omega,
        "omega_t": settings.omega_t,
        "evolution_time_us": duration,
        "n_steps": n_steps,
    }


def run_dataset(
    name: str,
    X: FloatArray,
    y: IntArray,
    settings: Settings,
    cache: FeatureCache,
    *,
    data_seed: int | None = None,
    label_bonds: Sequence[Sequence[int]] | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Every record of one dataset: per fold, each representation and head.

    Parameters
    ----------
    name:
        A name in :data:`DATASETS`; it selects the dataset's seeds.  Another
        name raises ``ValueError`` (:func:`fold_seeds`).
    X, y:
        Raw features ``(n_samples, n_features)`` and binary labels.
    settings, cache:
        The run's settings and feature cache.
    data_seed:
        The seed the data was generated with, recorded with the other seeds.
    label_bonds:
        The bonds the labels were drawn over (:func:`control_bonds`),
        recorded as ``label_bonds``; ``None`` for data without them.

    Yields
    ------
    dict
        One record per arm, head, grid point and fold, in that nesting from
        the inside out; see the module docstring for its fields.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    labels = np.asarray(y)
    # Checked before the cast to integers, which would turn a soft label of 0.9 into class 0.
    if X.ndim != 2 or labels.shape != (X.shape[0],) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{name}: X must be (n_samples, n_features) and y binary 0/1.")
    y = labels.astype(np.int64)
    if X.shape[1] < settings.n_atoms:
        raise ValueError(
            f"{name}: {X.shape[1]} features cannot be reduced to n_atoms={settings.n_atoms}."
        )
    data_info = {
        "dataset": name,
        "data_sha256": fingerprint(X, y),
        "label_bonds": None if label_bonds is None else [[int(j), int(k)] for j, k in label_bonds],
        "n_samples": int(y.size),
        "n_positives": int(y.sum()),
        "n_raw_features": int(X.shape[1]),
    }
    env = cache.environment
    run = run_seeds(settings.random_state)
    # Recorded only with an option that draws from it: other runs keep their seeds.
    drawing = (
        settings.position_jitter,
        settings.detuning_jitter,
        settings.rabi_spread,
        settings.global_rabi_jitter,
        settings.detuning_spread,
        settings.global_detuning_jitter,
    )
    if any(value > 0 for value in drawing):
        run["jitter_seed"] = jitter_seed(settings.random_state)
    split_seed, per_fold = fold_seeds(settings.random_state, name, settings.n_splits)
    outer = stratified_kfold(y, settings.n_splits, random_state=split_seed)
    reps = representations(settings)
    n_folds = settings.n_splits if settings.max_folds is None else settings.max_folds

    for k in range(n_folds):
        train_part, test_idx = outer[k]
        seeds = per_fold[k]
        inner_train, inner_val = stratified_kfold(
            y[train_part], settings.validation_folds, random_state=seeds["inner_seed"]
        )[0]
        train_idx, val_idx = train_part[inner_train], train_part[inner_val]
        split = make_split(
            X,
            y,
            train_part,
            train_idx,
            val_idx,
            test_idx,
            n_components=settings.n_atoms,
            smote_seed=seeds["smote_seed"],
        )
        tuning_splits: list[Split] = []
        candidates: list[dict[str, Any]] = []
        if settings.n_trials:
            tuning_splits = inner_splits(X, y, train_part, settings, seeds["tune_seed"])
            candidates = sample_configs(
                settings.search_space, settings.n_trials, seeds["tune_seed"]
            )
        fold_info = {
            "fold": k,
            "n_splits": settings.n_splits,
            "train_idx": np.sort(train_idx),
            "val_idx": np.sort(val_idx),
            "test_idx": np.sort(test_idx),
            "n_synthetic": split.n_synthetic,
            "pca": split.pca,
            "raw_constant_columns": list(split.raw_constant_columns),
            "seeds": {
                "random_state": settings.random_state,
                "split_seed": split_seed,
                **seeds,
                **run,
                "data_seed": data_seed,
            },
        }

        # The lines of B and B-hybrid by arm and γ/Ω, reused at every other V/Ω and geometry.
        arm_b_cache: dict[tuple[str, float], list[dict[str, Any]]] = {}
        for rep in reps:
            if (
                rep.arm in NONINTERACTING_ARMS
                and rep.gamma_over_omega is not None
                and (rep.arm, rep.gamma_over_omega) in arm_b_cache
            ):
                for cached_record in arm_b_cache[(rep.arm, rep.gamma_over_omega)]:
                    yield {
                        **cached_record,
                        **_grid_fields(rep, settings),
                        "feature_map": rep.config,
                        "reused_from_v_over_omega": cached_record["v_over_omega"],
                        "reused_from_geometry": cached_record["geometry"],
                        "feature_seconds": 0.0,
                        "train_seconds": 0.0,
                        "tuning_seconds": 0.0,
                    }
                continue

            cached = features_of(rep, split, cache)
            # As the map returns them: for the separation measures and the feature dimension.
            matrix = cached.features
            standardise = settings.standardise and rep.standardise
            head_matrix, feature_constant_columns = _head_features(matrix, split, standardise)
            separation = {
                "train": separation_measures(
                    matrix[split.real],
                    split.labels[split.real],
                    max_rows=settings.max_separation_rows,
                    seed=settings.separation_seed,
                ).to_dict(),
                "test": separation_measures(
                    matrix[split.test],
                    split.labels[split.test],
                    max_rows=settings.max_separation_rows,
                    seed=settings.separation_seed,
                ).to_dict(),
            }
            tuning_cached = [features_of(rep, s, cache) for s in tuning_splits]
            tuning_standardised = [
                _head_features(c.features, s, standardise)
                for c, s in zip(tuning_cached, tuning_splits, strict=True)
            ]
            tuning_features = [features for features, _ in tuning_standardised]
            tuning_feature_constant_columns = [centred for _, centred in tuning_standardised]
            arm_b_records: list[dict[str, Any]] = []
            for head in rep.heads:
                chosen: dict[str, Any] = {}
                tuning: dict[str, Any] | None = None
                tuning_seconds = 0.0
                if candidates:
                    start = time.perf_counter()
                    chosen, scores = tune(
                        head,
                        tuning_splits,
                        tuning_features,
                        candidates,
                        settings,
                        seeds["tune_seed"],
                        layer=rep.layer,
                    )
                    tuning_seconds = time.perf_counter() - start
                    tuning = {
                        "n_trials": len(candidates),
                        "inner_folds": settings.inner_folds,
                        "candidates": candidates,
                        "scores": scores,
                        "raw_constant_columns": [
                            list(s.raw_constant_columns) for s in tuning_splits
                        ],
                        "pca": [s.pca for s in tuning_splits],
                        "feature_constant_columns": tuning_feature_constant_columns,
                        "feature_cache_hits": [c.hit for c in tuning_cached],
                        "feature_environments": [c.environment for c in tuning_cached],
                        "feature_seconds": [c.seconds for c in tuning_cached],
                        "shot_stream_seeds": [matrix_shot_seed(rep, s) for s in tuning_splits],
                    }
                hyperparameters = {**settings.defaults, **chosen}
                model = build_model(
                    head, head_matrix.shape[1], settings, seeds["init_seed"], layer=rep.layer
                )
                fit = fit_and_score(
                    model,
                    head_matrix,
                    split,
                    hyperparameters,
                    loss=settings.loss,
                    batch_seed=seeds["batch_seed"],
                )
                sampled = settings.shots is not None and rep.arm in ("A", "B", "D")
                record = {
                    **data_info,
                    "arm": rep.arm,
                    "head": head,
                    "representation": rep.kind,
                    "feature_map_trained": head == "hybrid",
                    **_grid_fields(rep, settings),
                    "feature_map": rep.config,
                    "reused_from_v_over_omega": None,
                    "reused_from_geometry": None,
                    "measurement": "shots" if sampled else "exact",
                    "shots": settings.shots if sampled else None,
                    "shot_stream_seed": matrix_shot_seed(rep, split),
                    **fold_info,
                    "feature_dim": int(matrix.shape[1]),
                    "feature_constant_columns": feature_constant_columns,
                    "n_parameters": model.count_parameters(),
                    # A trained pulse's count by part, 3K + N + 1; the other arms' lines as before.
                    **(
                        {"n_parameters_split": parameter_split(model)}
                        if rep.layer is not None and isinstance(model, HybridBinaryClassifier)
                        else {}
                    ),
                    "n_frozen_parameters": rep.n_frozen_parameters,
                    "model": {"class": type(model).__name__, "config": model.get_config()},
                    "hyperparameters": hyperparameters,
                    "tuning": tuning,
                    "mcc": fit.mcc,
                    "pr_auc": fit.pr_auc,
                    "threshold": fit.threshold,
                    "epochs": fit.epochs,
                    "feature_seconds": cached.seconds,
                    "feature_cache_hit": cached.hit,
                    "feature_environment": cached.environment,
                    "train_seconds": fit.seconds,
                    "tuning_seconds": tuning_seconds,
                    "separation": separation,
                    "settings": settings.as_dict(),
                    "environment": env,
                }
                yield record
                if rep.arm in NONINTERACTING_ARMS:
                    arm_b_records.append(record)
            if rep.arm in NONINTERACTING_ARMS and rep.gamma_over_omega is not None:
                arm_b_cache[(rep.arm, rep.gamma_over_omega)] = arm_b_records


def _mean_seconds(rows: Sequence[Mapping[str, Any]], name: str, width: int) -> str:
    """The mean of ``name`` over ``rows`` as a column of ``width``, or ``-`` without a row."""
    if not rows:
        return format("-", f">{width}s")
    return format(float(np.mean([r[name] for r in rows])), f"{width}.2f")


def _times_tuning(record: Mapping[str, Any]) -> bool:
    """Whether a line records the seconds of its tuning folds' features (#785)."""
    tuning = record.get("tuning")
    return isinstance(tuning, Mapping) and "feature_seconds" in tuning


def total_feature_seconds(record: Mapping[str, Any]) -> float | None:
    """
    The seconds of feature simulation behind a line: its fold's matrix and its tuning folds'.

    ``T = feature_seconds + Σ_j tuning["feature_seconds"][j]``, in seconds,
    with ``j`` over the tuning folds (#785), each term the time measured
    when that matrix was computed, also on a cache hit ("Feature cache").
    A line without tuning (``tuning`` ``null`` or absent: a run without
    trials) simulated no tuning matrix, so ``T = feature_seconds``.  A line
    whose ``tuning`` does not record the field was written before #785: its
    tuning matrices were simulated but their time was not recorded, and
    ``T`` is ``None``.  The heads of one arm share its matrices, so each of
    their lines records the same ``T``.  On a reused arm B line it is the
    tuning time of its source alone, its own ``feature_seconds`` being 0.
    """
    tuning = record.get("tuning")
    if tuning is None:
        return float(record["feature_seconds"])
    if not _times_tuning(record):
        return None
    return float(record["feature_seconds"]) + float(sum(tuning["feature_seconds"]))


def _mean_total(rows: Sequence[Mapping[str, Any]], width: int) -> str:
    """
    The mean :func:`total_feature_seconds` of ``rows`` as a column of ``width``.

    ``-`` without a row, or if one of them does not record it.
    """
    totals = [total_feature_seconds(r) for r in rows]
    if not totals or any(t is None for t in totals):
        return format("-", f">{width}s")
    return format(float(np.mean([t for t in totals if t is not None])), f"{width}.2f")


def geometry_label(record: Mapping[str, Any]) -> str | None:
    """
    The geometry of a line as one word: ``chain``, ``ring`` or ``grid-RxC``.

    ``None`` for the arms without a grid point (C, D, ``D-hybrid``).  A line
    of arm A or B without the field was written before ``--geometry``
    existed, on the chain.
    """
    geometry = record.get("geometry", "chain" if record["arm"] in ("A", "B") else None)
    if geometry == "grid" and record.get("grid_shape") is not None:
        rows, cols = record["grid_shape"]
        return f"grid-{rows}x{cols}"
    return None if geometry is None else str(geometry)


def _degenerate_folds(rows: Sequence[Mapping[str, Any]], tuning: bool, width: int) -> str:
    """
    How many of ``rows`` (one per fold) have a degenerate PCA fit, as a column of ``width``.

    With ``tuning`` false the fold's own fit (``pca``), else any of its
    tuning folds (``tuning["pca"]``).  Lines that do not record it (an
    older file, or no tuning) are not counted; ``-`` if none does.
    """
    if tuning:
        recorded = [r["tuning"]["pca"] for r in rows if r.get("tuning") and r["tuning"].get("pca")]
        count = sum(any(fit["degenerate"] for fit in fits) for fits in recorded)
    else:
        recorded = [r["pca"] for r in rows if r.get("pca") is not None]
        count = sum(bool(fit["degenerate"]) for fit in recorded)
    return format(str(count) if recorded else "-", f">{width}s")


def _label_key(record: Mapping[str, Any]) -> tuple[tuple[int, int], ...] | None:
    """``label_bonds`` of a line as a hashable key; ``None`` without them."""
    bonds = record.get("label_bonds")
    return None if bonds is None else tuple((int(j), int(k)) for j, k in bonds)


def label_geometry(record: Mapping[str, Any]) -> str | None:
    """
    The geometry of the run's ``settings`` whose bonds are the line's ``label_bonds``.

    As one word, as :func:`geometry_label` writes it: the
    :func:`nearest_neighbour_bonds` (with ``grid_cols`` for a grid) of each geometry of
    the line's ``settings``, compared with ``label_bonds``.  ``None`` for a
    line without ``label_bonds`` or ``settings``, or with bonds of none.
    """
    bonds, settings = _label_key(record), record.get("settings")
    if bonds is None or settings is None:
        return None
    n_atoms, grid_cols = settings["n_atoms"], settings.get("grid_cols")
    for geometry in settings.get("geometries", ["chain"]):
        cols = grid_cols if geometry == "grid" else None
        if tuple(nearest_neighbour_bonds(n_atoms, geometry, cols)) == bonds:
            if geometry == "grid":
                rows, cols = grid_shape(n_atoms, cols)
                return f"grid-{rows}x{cols}"
            return str(geometry)
    return None


def feature_measurement(record: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """
    How a line's features were measured: ``(measurement, shots, shot_stream)``.

    ``measurement`` and ``shots`` as the line records them ("What a line
    records"); ``shot_stream`` that of its ``feature_map``: ``"per-matrix"``
    on a shots line since #523, absent on a shots line written before it and
    on an exact line ("Measurement").  ``None`` stands for a field the line
    does not record (missing or ``null``; arm C and ``D-hybrid`` record
    ``feature_map`` as ``null``).
    """
    config = record.get("feature_map") or {}
    return record.get("measurement"), record.get("shots"), config.get("shot_stream")


def _check_one_measurement(rows: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]]) -> None:
    """
    Refuse ``rows`` unless the lines of each were measured alike.

    ``rows`` maps the key of a row of :func:`summarise`, ``(dataset,
    label_bonds, geometry, V/Ω, γ/Ω, arm, head)``, to its lines, in the order
    printed.  Every line of a row must have the same
    :func:`feature_measurement`; otherwise the ``ValueError`` names the
    dataset, its label bonds, the first such row (``arm/head``, its
    geometry and its grid point) and each value found there with its number
    of lines, in the order first seen, and how many rows have more than
    one.  A field a line does not record counts as one more value, ``not
    recorded``.  Per row, not per dataset: in one shots run arm C and
    ``D-hybrid`` are exact while A, B and D are sampled.
    """
    per_row: dict[tuple[Any, ...], dict[tuple[Any, Any, Any], int]] = {}
    for key, lines in rows.items():
        found = per_row[key] = {}
        for record in lines:
            value = feature_measurement(record)
            found[value] = found.get(value, 0) + 1
    mixed = [key for key, found in per_row.items() if len(found) > 1]
    if not mixed:
        return
    dataset, bonds, geometry, v, gamma, arm, head = mixed[0]
    first = per_row[mixed[0]]
    names = ("measurement", "shots", "shot_stream")
    found_text = "; ".join(
        ", ".join(
            f"{name} {'not recorded' if field is None else field}"
            for name, field in zip(names, value, strict=True)
        )
        + f" ({count} lines)"
        for value, count in first.items()
    )
    label = "" if bonds is None else f" (label_bonds {[list(pair) for pair in bonds]})"
    row = f"{arm}/{head}" + ("" if geometry is None else f" {geometry}")
    row += "" if v is None else f" V/Ω={v:g}"
    row += "" if gamma is None else f" γ/Ω={gamma:g}"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} feature measurements "
        f"(measurement, shots, shot_stream) in row {row}: {found_text} (rows with more than "
        f"one: {len(mixed)} of {len(per_row)}).  Its mean and spread would pool lines whose "
        "features were measured differently; summarise each run's lines on their own."
    )


#: :func:`feature_realism`: ``(readout_error, position_jitter, jitter_samples, encoding,
#: detuning_jitter, rabi_spread, global_rabi_jitter, detuning_spread, global_detuning_jitter,
#: global_detuning_offset)``.
Realism = tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]


def feature_realism(record: Mapping[str, Any]) -> Realism:
    """
    The device model of a line's features: ``(readout_error, position_jitter, jitter_samples,
    encoding, detuning_jitter, rabi_spread, global_rabi_jitter, detuning_spread,
    global_detuning_jitter, global_detuning_offset)``.

    Read from the map's settings in the line's ``feature_map``
    (``feature_map["config"]``, the map's ``get_config()`` or arm D's
    circuit settings), as the line records them since #775:

    * ``readout_error``: ``(p01, p10)``, or ``None`` without detection error;
    * ``position_jitter``, ``jitter_samples``: ``σ`` in µm and ``K``, or
      ``0.0`` and ``None`` without jitter;
    * ``encoding``: ``"square"`` for a :class:`~hqnn_forge.rydberg.PulseEncoding`,
      ``("global-drive", levels, t_ramp, n_ramp_segments)`` for a
      :class:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding` (``levels``
      ``None`` for the continuous pattern), and ``None`` for a line with no
      pulse (arms C, D and ``D-hybrid``);
    * ``detuning_jitter``, ``rabi_spread``: ``σ_Δ`` in rad/µs and ``s``, or
      ``0.0`` each without them (#889); appended after the first four, so
      those are the entries of before;
    * ``global_rabi_jitter``: ``s_g``, or ``0.0`` without it (#896);
    * ``detuning_spread``: ``σ_s`` in rad/µs, or ``0.0`` without it (#897);
    * ``global_detuning_jitter``: ``σ_c`` in rad/µs, or ``0.0`` without it
      (#905).  Lines that split one variance differently between
      ``detuning_jitter`` and it are other models;
    * ``global_detuning_offset``: ``δ`` in rad/µs, of either sign, or ``0.0``
      without it (#906), appended last.  ``+δ`` and ``−δ`` are two models.

    **A key the line does not have is the model without the option**, unlike
    the ``not recorded`` of :func:`feature_measurement`: a line written
    before the map had the option (``readout_error`` #730, the jitter #731,
    the global drive #732, the detuning jitter and Rabi-frequency spread
    #889, the global Rabi-frequency jitter #896, the detuning spread #897,
    the global detuning jitter #905, the global detuning offset #906) was
    computed without it, arm D records ``readout_error`` only with one, and
    the map records the options of #889, #896, #897, #905 and #906 only when
    they are on.
    So a line without the keys and a line with their defaults have the same
    value.  The jitter's seed is left out:
    another ``--seed`` draws other displacements of the same model, as it
    draws other folds of the same data.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    error = config.get("readout_error")
    encoding = config.get("encoding")
    pulse: Any = None
    if encoding is not None:
        pulse = (
            (
                "global-drive",
                encoding.get("levels"),
                encoding.get("t_ramp"),
                encoding.get("n_ramp_segments"),
            )
            if "t_ramp" in encoding
            else "square"
        )
    return (
        None if error is None else tuple(error),
        config.get("position_jitter", 0.0),
        config.get("jitter_samples"),
        pulse,
        config.get("detuning_jitter", 0.0),
        config.get("rabi_spread", 0.0),
        config.get("global_rabi_jitter", 0.0),
        config.get("detuning_spread", 0.0),
        config.get("global_detuning_jitter", 0.0),
        config.get("global_detuning_offset", 0.0),
    )


def realism_text(value: Realism) -> str:
    """
    A :func:`feature_realism` in words, for a refusal.

    ``readout_error [0.01, 0.08], position_jitter 0.2, jitter_samples 8,
    encoding global-drive levels 4 t_ramp 0.0503 n_ramp_segments 32,
    detuning_jitter 0.18, rabi_spread 0.02, global_rabi_jitter 0.008, detuning_spread
    0.37, global_detuning_jitter 0, global_detuning_offset 0``; ``none`` for a readout without
    error, a ``K`` not given or no pulse.
    """
    error, sigma, count, pulse, delta_sigma, spread, fluctuation, offsets, common, shift = value
    if isinstance(pulse, tuple):
        kind, levels, t_ramp, segments = pulse
        levels_text = CONTINUOUS if levels is None else levels
        pulse_text = (
            f"{kind} levels {levels_text} t_ramp {t_ramp:g} n_ramp_segments "
            f"{'none' if segments is None else segments}"
        )
    else:
        pulse_text = "none" if pulse is None else str(pulse)
    return (
        f"readout_error {'none' if error is None else list(error)}, position_jitter "
        f"{sigma:g}, jitter_samples {'none' if count is None else count}, encoding {pulse_text}, "
        f"detuning_jitter {delta_sigma:g}, rabi_spread {spread:g}, "
        f"global_rabi_jitter {fluctuation:g}, detuning_spread {offsets:g}, "
        f"global_detuning_jitter {common:g}, global_detuning_offset {shift:g}"
    )


def _check_one_realism(rows: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]]) -> None:
    """
    Refuse ``rows`` unless the lines of each were computed under one device model.

    As :func:`_check_one_measurement`, for :func:`feature_realism`: every
    line of a row of :func:`summarise` must have the same detection error,
    jitter and encoding; otherwise the ``ValueError`` names the dataset, its
    label bonds, the first such row and each value found there
    (:func:`realism_text`) with its number of lines, in the order first
    seen, and how many rows have more than one.  Per row, as there: the
    lines of arms C and ``D-hybrid`` have no device model, and those of one
    run all have the run's.
    """
    per_row: dict[tuple[Any, ...], dict[Realism, int]] = {}
    for key, lines in rows.items():
        found = per_row[key] = {}
        for record in lines:
            value = feature_realism(record)
            found[value] = found.get(value, 0) + 1
    mixed = [key for key, found in per_row.items() if len(found) > 1]
    if not mixed:
        return
    dataset, bonds, geometry, v, gamma, arm, head = mixed[0]
    first = per_row[mixed[0]]
    found_text = "; ".join(
        f"{realism_text(value)} ({count} lines)" for value, count in first.items()
    )
    label = "" if bonds is None else f" (label_bonds {[list(pair) for pair in bonds]})"
    row = f"{arm}/{head}" + ("" if geometry is None else f" {geometry}")
    row += "" if v is None else f" V/Ω={v:g}"
    row += "" if gamma is None else f" γ/Ω={gamma:g}"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} device models (readout_error, "
        f"position_jitter, jitter_samples, encoding, detuning_jitter, rabi_spread, "
        "global_rabi_jitter, detuning_spread, global_detuning_jitter, global_detuning_offset) "
        f"in row {row}: "
        f"{found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  "
        "Its mean and spread would pool lines whose features come from different models; "
        "summarise each run's lines on their own."
    )


def feature_readout(record: Mapping[str, Any]) -> tuple[float, ...] | None:
    """
    The readout times of a line's features, in µs, or ``None`` for one readout at the end.

    Read from the map's settings in the line's ``feature_map``
    (``feature_map["config"]["readout_times"]``, which the map's
    ``get_config()`` records only when given, #804).  **A key the line does
    not have is one readout at the end of the pulse**, as for
    :func:`feature_realism`: a line written before #805, or by a run without
    ``--readout-times``, read there, and so do the lines of arms C, D and
    ``D-hybrid``, which read no Rydberg map.  The times are compared as
    recorded: ``(T,)`` is kept apart from ``None`` although its features are
    the same bit for bit, as the drive with continuous levels and
    ``t_ramp = 0`` is kept apart from the square pulse (#775).
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    times = config.get("readout_times")
    return None if times is None else tuple(float(t) for t in times)


def readout_text(value: tuple[float, ...] | None) -> str:
    """
    A :func:`feature_readout` in words, for a refusal.

    ``readout_times [0.125, 0.25] µs``, or ``readout_times none, once at the
    end of the pulse``.
    """
    if value is None:
        return "readout_times none, once at the end of the pulse"
    return f"readout_times [{', '.join(format(t, 'g') for t in value)}] µs"


def _check_one_readout(rows: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]]) -> None:
    """
    Refuse ``rows`` unless the lines of each were read at the same times.

    As :func:`_check_one_measurement`, for :func:`feature_readout` (#805):
    every line of a row of :func:`summarise` must have the same readout
    times; otherwise the ``ValueError`` names the dataset, its label bonds,
    the first such row and each value found there (:func:`readout_text`)
    with its number of lines, in the order first seen, and how many rows
    have more than one.  Per row, as there: arms C, D and ``D-hybrid`` read
    no Rydberg map, and the lines of A and B of one run all have the run's
    times.
    """
    per_row: dict[tuple[Any, ...], dict[tuple[float, ...] | None, int]] = {}
    for key, lines in rows.items():
        found = per_row[key] = {}
        for record in lines:
            value = feature_readout(record)
            found[value] = found.get(value, 0) + 1
    mixed = [key for key, found in per_row.items() if len(found) > 1]
    if not mixed:
        return
    dataset, bonds, geometry, v, gamma, arm, head = mixed[0]
    first = per_row[mixed[0]]
    found_text = "; ".join(
        f"{readout_text(value)} ({count} lines)" for value, count in first.items()
    )
    label = "" if bonds is None else f" (label_bonds {[list(pair) for pair in bonds]})"
    row = f"{arm}/{head}" + ("" if geometry is None else f" {geometry}")
    row += "" if v is None else f" V/Ω={v:g}"
    row += "" if gamma is None else f" γ/Ω={gamma:g}"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} readouts (readout_times) in row "
        f"{row}: {found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  Its "
        "mean and spread would pool lines whose features were read at different times; "
        "summarise each run's lines on their own."
    )


def feature_pulse(record: Mapping[str, Any]) -> tuple[float, Any] | None:
    """
    The pulse of a line's features: ``(omega_t, T)``, or ``None`` for a line without a pulse.

    ``omega_t`` is the line's pulse area ``ΩT`` in rad and ``T`` the
    encoding's ``t`` in µs, read from the map's settings in the line's
    ``feature_map`` (``feature_map["config"]["encoding"]["t"]``).  Together
    they fix the pulse, ``Ω = ΩT/T``: two runs that differ only in
    ``--omega-t`` differ in both, and a ``Settings`` of another Ω at the same
    ``ΩT`` in ``T`` (#810).  For ``A-hybrid`` and ``B-hybrid`` (#891) ``T`` is
    their layer's whole pulse, ``n_segments · segment_duration``
    (:func:`trained_pulse`).  ``None`` for a line whose config has neither:
    arms C, D and ``D-hybrid``, which read no Rydberg map.  **A line without
    ``omega_t`` (missing or ``null``) has ``ΩT = π``**, as every run before
    #810 did, the command line having no option for it; so it joins a
    default line of today.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    encoding = config.get("encoding")
    omega_t = record.get("omega_t")
    area = math.pi if omega_t is None else float(omega_t)
    if encoding is None:
        if "segment_duration" in config:
            return (area, config["n_segments"] * config["segment_duration"])
        return None
    return (area, encoding.get("t"))


def pulse_text(value: tuple[float, Any] | None) -> str:
    """
    A :func:`feature_pulse` in words, for a refusal.

    ``omega_t 15.708 (ΩT/π = 5), T 1.25 µs``, or ``omega_t none, no pulse``.
    """
    if value is None:
        return "omega_t none, no pulse"
    omega_t, t = value
    duration = "not recorded" if t is None else f"{t:g} µs"
    return f"omega_t {omega_t:g} (ΩT/π = {omega_t / math.pi:g}), T {duration}"


def _check_one_pulse(rows: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]]) -> None:
    """
    Refuse ``rows`` unless the lines of each come from one pulse.

    As :func:`_check_one_measurement`, for :func:`feature_pulse` (#810):
    every line of a row of :func:`summarise` must have the same ``(omega_t,
    T)``; otherwise the ``ValueError`` names the dataset, its label bonds, the
    first such row and each value found there (:func:`pulse_text`) with its
    number of lines, in the order first seen, and how many rows have more
    than one.  :func:`feature_realism` compares the encoding's class, levels
    and ramp but not its ``t``, so without this check two runs that differ
    only in ``--omega-t`` would share a row.  Per row, as there: arms C, D and
    ``D-hybrid`` have no pulse, and the lines of A and B of one run all have
    the run's.
    """
    per_row: dict[tuple[Any, ...], dict[tuple[float, Any] | None, int]] = {}
    for key, lines in rows.items():
        found = per_row[key] = {}
        for record in lines:
            value = feature_pulse(record)
            found[value] = found.get(value, 0) + 1
    mixed = [key for key, found in per_row.items() if len(found) > 1]
    if not mixed:
        return
    dataset, bonds, geometry, v, gamma, arm, head = mixed[0]
    first = per_row[mixed[0]]
    found_text = "; ".join(
        f"{pulse_text(value)} ({count} lines)" for value, count in first.items()
    )
    label = "" if bonds is None else f" (label_bonds {[list(pair) for pair in bonds]})"
    row = f"{arm}/{head}" + ("" if geometry is None else f" {geometry}")
    row += "" if v is None else f" V/Ω={v:g}"
    row += "" if gamma is None else f" γ/Ω={gamma:g}"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} pulses (omega_t, T) in row "
        f"{row}: {found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  Its "
        "mean and spread would pool lines whose features come from pulses of different "
        "lengths; summarise each run's lines on their own."
    )


def feature_correlations(record: Mapping[str, Any]) -> bool:
    """
    Whether a line's features hold the pair correlations ``⟨n_i n_j⟩``, ``i < j`` (#820).

    Read from the map's settings in the line's ``feature_map``
    (``feature_map["config"]["correlations"]``, which the map's
    ``get_config()`` records always, ``false`` for every line written before
    ``--correlations``).  **A key the line does not have is no pairs**, as
    for :func:`feature_readout`: a line whose config predates the key, and
    the lines of arms C, D and ``D-hybrid``, which read no Rydberg map.
    """
    config = (record.get("feature_map") or {}).get("config") or {}
    return config.get("correlations") is True


def correlations_text(value: bool) -> str:
    """
    A :func:`feature_correlations` in words, for a refusal.

    ``correlations true, ⟨n_i⟩ and ⟨n_i n_j⟩, i < j``, or ``correlations
    false, ⟨n_i⟩ only``.
    """
    if value:
        return "correlations true, ⟨n_i⟩ and ⟨n_i n_j⟩, i < j"
    return "correlations false, ⟨n_i⟩ only"


def _check_one_correlations(rows: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]]) -> None:
    """
    Refuse ``rows`` unless the lines of each read the same observables.

    As :func:`_check_one_measurement`, for :func:`feature_correlations`
    (#820): every line of a row of :func:`summarise` must have the pairs or
    none have them; otherwise the ``ValueError`` names the dataset, its
    label bonds, the first such row and each value found there
    (:func:`correlations_text`) with its number of lines, in the order first
    seen, and how many rows have more than one.  Two runs that differ only
    in ``--correlations`` pass every other guard.  Per row, as there: arms
    C, D and ``D-hybrid`` read no Rydberg map, and the lines of A and B of
    one run all have the run's setting.
    """
    per_row: dict[tuple[Any, ...], dict[bool, int]] = {}
    for key, lines in rows.items():
        found = per_row[key] = {}
        for record in lines:
            value = feature_correlations(record)
            found[value] = found.get(value, 0) + 1
    mixed = [key for key, found in per_row.items() if len(found) > 1]
    if not mixed:
        return
    dataset, bonds, geometry, v, gamma, arm, head = mixed[0]
    first = per_row[mixed[0]]
    found_text = "; ".join(
        f"{correlations_text(value)} ({count} lines)" for value, count in first.items()
    )
    label = "" if bonds is None else f" (label_bonds {[list(pair) for pair in bonds]})"
    row = f"{arm}/{head}" + ("" if geometry is None else f" {geometry}")
    row += "" if v is None else f" V/Ω={v:g}"
    row += "" if gamma is None else f" γ/Ω={gamma:g}"
    raise ValueError(
        f"dataset {dataset!r}{label} has lines of {len(first)} feature sets (correlations) in "
        f"row {row}: {found_text} (rows with more than one: {len(mixed)} of {len(per_row)}).  "
        "Its mean and spread would pool lines whose features hold different observables; "
        "summarise each run's lines on their own."
    )


def summarise(records: Sequence[Mapping[str, Any]]) -> str:
    """
    Mean and fold spread of MCC and PR-AUC per dataset, label, geometry, arm, head and grid point.

    The geometry is :func:`geometry_label`, ``-`` for the arms without one.
    The label is ``label_bonds``: the positive control of a run of several
    geometries has one per geometry, each with its own rows, and there a
    row of an arm without a geometry (C, D, ``D-hybrid``) shows its label's
    geometry in parentheses, ``(ring)`` (:func:`label_geometry`).  A dataset
    of one label prints as before #741.
    ``feat s`` and ``fit s`` are the mean ``feature_seconds`` and
    ``train_seconds`` of the lines that were computed: a reused arm B line
    (``reused_from_v_over_omega`` not ``null``) has both at 0 and is left
    out, and a row whose lines are all reused shows ``-``.  The cost of arm B
    is therefore in the row of the geometry and ``V/Ω`` it was computed at:
    the first values given to ``--geometry`` and ``--v-over-omega``, which
    need not be the smallest.  ``feat s`` is the fold's own matrix only.
    When a line records the seconds of its tuning folds' features (#785),
    ``tot feat s`` beside it is the mean :func:`total_feature_seconds`, the
    fold's and the tuning folds' matrices together, over the same lines;
    ``-`` also when one of them does not record it (a line written before
    #785 in the same row).  Without such a line the table has no such
    column and prints as before.

    ``deg`` is the number of folds of the row whose PCA fit was degenerate
    (``pca["degenerate"]``, :func:`pca_degeneracy`): there the assignment of
    components to atoms, and ``A − B``, is arbitrary.  ``t-deg`` is the
    number of folds with at least one degenerate tuning fold
    (``tuning["pca"]``), whose choice of hyperparameters may then depend on
    the platform.  A line without the field is not counted, and ``-`` means
    no line of the row records it.

    Every line of a row must have measured its features alike (#763): the
    mean and spread of a row pooling exact lines with shots lines, or shots
    lines of a run from before #523 (one stream for every fold) with those
    of one since (a stream per matrix), would be of neither kind
    ("Measurement" in the module docstring).  Nor may a row pool lines of
    different device models (#775): another detection error, jitter or
    encoding gives other features ("Device realism"), nor lines read at
    different times (#805): their features are other blocks, and with
    ``--readout-times`` of another length another number of them ("Readout
    times"), nor lines of pulses of different lengths (#810): another
    ``--omega-t`` gives other features at every time, nor lines with and
    without the pair correlations (#820): their features hold other
    observables, and another number of them ("Pair correlations").

    Raises
    ------
    ValueError
        If the lines of one row differ in :func:`feature_measurement`,
        ``(measurement, shots, shot_stream)`` (:func:`_check_one_measurement`),
        in :func:`feature_realism`, ``(readout_error, position_jitter,
        jitter_samples, encoding, detuning_jitter, rabi_spread,
        global_rabi_jitter, detuning_spread, global_detuning_jitter,
        global_detuning_offset)`` (:func:`_check_one_realism`), in
        :func:`feature_readout`, ``readout_times`` (:func:`_check_one_readout`),
        in :func:`feature_pulse`, ``(omega_t, T)`` (:func:`_check_one_pulse`),
        or in :func:`feature_correlations`, ``correlations``
        (:func:`_check_one_correlations`), naming the dataset, its label
        bonds, the row and each value found with its number of lines.  Lines
        of one run never do.
    """
    labels: dict[str, set[Any]] = {}
    for record in records:
        labels.setdefault(record["dataset"], set()).add(_label_key(record))
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        geometry = geometry_label(record)
        if geometry is None and len(labels[record["dataset"]]) > 1:
            of_label = label_geometry(record)
            geometry = None if of_label is None else f"({of_label})"
        key = (
            record["dataset"],
            _label_key(record),
            geometry,
            record["v_over_omega"],
            record["gamma_over_omega"],
            record["arm"],
            record["head"],
        )
        groups.setdefault(key, []).append(record)
    _check_one_measurement(groups)
    _check_one_realism(groups)
    _check_one_readout(groups)
    _check_one_pulse(groups)
    _check_one_correlations(groups)
    total = any(_times_tuning(r) for r in records)
    header = (
        f"{'dataset':22s} {'geometry':10s} {'V/Ω':>6s} {'γ/Ω':>6s} {'arm':8s} {'head':6s} "
        f"{'MCC':>15s} {'PR-AUC':>7s} {'dim':>4s} {'params':>6s} {'deg':>4s} {'t-deg':>5s} "
        f"{'feat s':>7s} {'tot feat s ' if total else ''}{'fit s':>6s}  n"
    )
    lines = [header]
    for (dataset, _, geometry, v, gamma, arm, head), rows in groups.items():
        computed = [r for r in rows if r.get("reused_from_v_over_omega") is None]
        mcc = np.array([r["mcc"] for r in rows], dtype=np.float64)
        spread = mcc.std(ddof=1) if len(rows) > 1 else 0.0
        ap = float(np.mean([r["pr_auc"] for r in rows]))
        lines.append(
            f"{dataset:22s} {'-' if geometry is None else geometry:10s} "
            f"{'-' if v is None else format(v, 'g'):>6s} "
            f"{'-' if gamma is None else format(gamma, 'g'):>6s} {arm:8s} {head:6s} "
            f"{mcc.mean():7.3f} ± {spread:5.3f} {ap:7.3f} {rows[0]['feature_dim']:4d} "
            f"{rows[0]['n_parameters']:6d} "
            f"{_degenerate_folds(rows, False, 4)} {_degenerate_folds(rows, True, 5)} "
            f"{_mean_seconds(computed, 'feature_seconds', 7)} "
            f"{f'{_mean_total(computed, 10)} ' if total else ''}"
            f"{_mean_seconds(computed, 'train_seconds', 6)}  {len(rows)}"
        )
    return "\n".join(lines)


_WINDOWS = os.name == "nt"


def _filename_limit(directory: Path) -> int:
    """
    Return the longest filename ``directory``'s filesystem allows, or ``-1`` if unknown.

    The unit is that of :func:`_filename_length`.
    """
    try:
        return os.pathconf(directory, "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        # Windows has no pathconf; its filesystems allow 255 UTF-16 code units.
        return 255 if _WINDOWS else -1


def _filename_length(name: str) -> int:
    """Measure ``name`` in the filesystem's own unit: UTF-16 code units on Windows, else bytes."""
    if _WINDOWS:
        # "surrogatepass" keeps the unpaired surrogates that Windows filenames may hold.
        return len(name.encode("utf-16-le", "surrogatepass")) // 2
    return len(os.fsencode(name))


def check_writable(out: str | os.PathLike[str]) -> None:
    """
    Refuse an ``out`` that cannot be written, and change nothing.

    An existing regular file is opened for appending and closed without a
    write, so its content stays as it is.  FIFOs and character or block
    devices are checked with ``os.access`` without opening them, using effective
    IDs where supported: opening a FIFO would interfere with its reader.
    Other existing targets are probed by opening them for appending too.
    For a new file a temporary file is created in its directory and removed,
    keeping the output basename in the probe's prefix unless it would exceed
    the filename limit with the eight random characters appended.  The limit
    is ``PC_NAME_MAX`` where the platform provides it, and 255 UTF-16 code
    units on Windows, which has no ``os.pathconf``; names are measured in
    bytes, or in UTF-16 code units on Windows.  The output basename is checked
    against that limit; where no limit is available it is ignored.  Errors
    become a ``ValueError`` naming ``out``: a missing directory, a directory in
    its place, no write permission, or a name that is too long.

    Checked up front rather than by writing to a temporary file renamed over
    ``out`` at the end: :func:`run` writes each record as it comes, so that
    a run which fails late keeps the records written until then in ``out``,
    and a rename would move them elsewhere.  The check holds for the moment
    it is made; a directory removed during the run still fails at the first
    record.
    """
    path = Path(out)
    try:
        try:
            mode = os.stat(path).st_mode
        except FileNotFoundError:
            mode = None
        if mode is not None and stat.S_ISDIR(mode):
            raise IsADirectoryError(
                errno.EISDIR,
                os.strerror(errno.EISDIR),
                str(path),
            )
        if mode is not None and (stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode)):
            if not os.access(path, os.W_OK, effective_ids=os.access in os.supports_effective_ids):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        # A broken symlink counts as existing: opening it fails here, not at the first record.
        elif mode is not None or path.is_symlink():
            with open(path, "a", encoding="utf-8"):
                pass
        else:
            name_max = _filename_limit(path.parent)
            if name_max > 0 and _filename_length(path.name) > name_max:
                raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(path))
            prefix = f".{path.name}."
            if name_max > 0 and _filename_length(prefix) + 8 > name_max:
                prefix = ".out."
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=prefix):
                pass
    except OSError as error:
        reason = error.strerror or str(error)
        raise ValueError(f"out {str(path)!r} cannot be written: {reason}.") from error


Label = tuple[IntArray, Settings, list[tuple[int, int]] | None]


def labels_of(
    name: str, X: FloatArray, y: IntArray, data_seed: int | None, settings: Settings
) -> list[Label]:
    """
    The labels :func:`run` trains a dataset on: ``(y, settings, label_bonds)`` per label.

    A UCI dataset, or any entry without a ``data_seed``, has one label, its
    ``y``, run with ``settings`` and no bonds; its arm B is computed once
    across the geometries (:func:`run_dataset`).  ``positive-control`` with
    a ``data_seed`` is the control :func:`load_dataset` draws for
    ``settings``.  With one geometry its label is ``y``, over
    :func:`control_bonds`, as before #741.  With several it has one label
    per geometry ``g``, in ``settings.geometries`` order: the label of
    :func:`positive_control` at ``data_seed`` over :func:`control_bonds` of
    ``geometry_settings(settings, g)``, run with those settings, so each
    label is run as a run of ``g`` alone would run it.  The inputs of
    :func:`positive_control` do not depend on the bonds, so all labels share
    ``X``.

    Raises
    ------
    ValueError
        With several geometries, if ``X`` is not the control's inputs at
        ``data_seed`` or ``y`` not its label over the first geometry: the
        other labels are drawn from ``data_seed``, and would not belong to
        this ``X``.
    """
    if name != "positive-control" or data_seed is None:
        return [(y, settings, None)]
    if len(settings.geometries) == 1:
        return [(y, settings, control_bonds(settings))]
    labels: list[Label] = []
    for geometry in settings.geometries:
        alone = geometry_settings(settings, geometry)
        bonds = control_bonds(alone)
        control = positive_control(settings.n_atoms, settings.n_samples, data_seed, bonds=bonds)
        if not labels and not (np.array_equal(X, control.X) and np.array_equal(y, control.y)):
            raise ValueError(
                f"{name}: with several geometries the labels are drawn from data_seed="
                f"{data_seed}, so (X, y) must be load_dataset's control for these settings."
            )
        labels.append((control.y, alone, bonds))
    return labels


def run(
    datasets: Mapping[str, tuple[FloatArray, IntArray, int | None]],
    settings: Settings,
    out: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run every dataset and write one JSON line per record to ``out``.

    Parameters
    ----------
    datasets:
        Name → ``(X, y, data_seed)``, as :func:`load_dataset` returns them.
        Each dataset is run once per label of :func:`labels_of`:
        ``positive-control`` with a ``data_seed`` once per geometry, every
        other dataset once.  A label's lines record its bonds as
        ``label_bonds`` and the run's ``settings``, so a label of a run of
        several geometries writes the lines of a run of its geometry alone
        but for ``settings``.
    settings:
        The run's settings.
    out:
        The JSON-lines file; overwritten.  It is checked before the first
        dataset (:func:`check_writable`) and opened with the first record,
        so a run that fails before one (an ``out`` that cannot be written,
        a setting or a dataset that a map, the splits or the training
        refuse) leaves an earlier file as it is.
    cache_dir:
        Directory of the feature cache; ``None`` computes without storing.

    Returns
    -------
    list of dict
        The records as written, before the JSON mapping.
    """
    check_writable(out)
    # Every label before the first record, so an entry labels_of refuses leaves `out` as it is.
    plan = [
        (name, X, data_seed, labels_of(name, X, y, data_seed, settings))
        for name, (X, y, data_seed) in datasets.items()
    ]
    cache = FeatureCache(cache_dir)
    recorded = settings.as_dict()
    records: list[dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        fh: TextIO | None = None
        for name, X, data_seed, labels in plan:
            for labels_y, label_settings, bonds in labels:
                for record in run_dataset(
                    name,
                    X,
                    labels_y,
                    label_settings,
                    cache,
                    data_seed=data_seed,
                    label_bonds=bonds,
                ):
                    if label_settings is not settings:
                        record = {**record, "settings": recorded}
                    if fh is None:
                        fh = stack.enter_context(open(out, "w", encoding="utf-8"))
                    records.append(record)
                    fh.write(to_json_line(record) + "\n")
                    fh.flush()
    return records


def _levels_argument(text: str) -> int | str:
    """``--levels``: :data:`CONTINUOUS`, or an integer (its range is checked by :class:`Settings`)."""
    if text == CONTINUOUS:
        return CONTINUOUS
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be an integer >= 2 or {CONTINUOUS!r}; got {text!r}"
        ) from None


def _realism(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """
    The :class:`Settings` fields of the device options, with ``--device``'s preset filled in.

    An option the preset sets is refused beside ``--device``, even with the
    preset's own value: the run takes the preset whole, and a line's
    ``device`` then always means its values.
    """
    fields: dict[str, Any] = {
        "readout_error": None if args.readout_error is None else tuple(args.readout_error),
        "position_jitter": 0.0 if args.position_jitter is None else args.position_jitter,
        "jitter_samples": args.jitter_samples,
        "detuning_jitter": 0.0 if args.detuning_jitter is None else args.detuning_jitter,
        "rabi_spread": 0.0 if args.rabi_spread is None else args.rabi_spread,
        "global_rabi_jitter": (
            0.0 if args.global_rabi_jitter is None else args.global_rabi_jitter
        ),
        "detuning_spread": 0.0 if args.detuning_spread is None else args.detuning_spread,
        "global_detuning_jitter": (
            0.0 if args.global_detuning_jitter is None else args.global_detuning_jitter
        ),
        "global_detuning_offset": (
            0.0 if args.global_detuning_offset is None else args.global_detuning_offset
        ),
        "encoding": "square" if args.encoding is None else args.encoding,
        "levels": args.levels,
        "t_ramp": args.t_ramp,
        "n_ramp_segments": args.n_ramp_segments,
    }
    if args.device is None:
        return fields
    preset = device_preset(args.device, Settings().omega)
    given = {
        "readout_error": args.readout_error,
        "position_jitter": args.position_jitter,
        "detuning_jitter": args.detuning_jitter,
        "rabi_spread": args.rabi_spread,
        "global_rabi_jitter": args.global_rabi_jitter,
        "detuning_spread": args.detuning_spread,
        "global_detuning_jitter": args.global_detuning_jitter,
        "global_detuning_offset": args.global_detuning_offset,
        "encoding": args.encoding,
        "t_ramp": args.t_ramp,
        "n_ramp_segments": args.n_ramp_segments,
        "shots": args.shots,
    }
    for name, value in given.items():
        if value is not None:
            parser.error(
                f"argument --{name.replace('_', '-')}: --device {args.device} sets it to "
                f"{preset[name]!r}; leave it out"
            )
    return {**fields, **preset, "device": args.device}


def _parser() -> argparse.ArgumentParser:
    default = Settings()
    paragraphs = (__doc__ or "").split("\n\n")  # no docstring under ``python -OO``
    parser = argparse.ArgumentParser(
        description=paragraphs[1] if len(paragraphs) > 1 else None,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rydberg_features_benchmark.jsonl"),
        help=(
            "JSON-lines output file; refused before any data is loaded if it cannot be "
            "written, replaced once the first record is written"
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "smoke test: run QUICK (one fold, one small grid point) on the positive control, "
            "ignoring conflicting grid, model, dataset-selection, and training options; "
            "only --out, --cache-dir, --no-cache, --seed, --standardise/--no-standardise, "
            "--max-separation-rows, --separation-seed, --geometry, --grid-cols, the device "
            "options (--readout-error, --position-jitter, --jitter-samples, "
            "--detuning-jitter, --rabi-spread, --global-rabi-jitter, --detuning-spread, "
            "--global-detuning-jitter, --global-detuning-offset, --encoding, "
            "--levels, --t-ramp, --n-ramp-segments, --device), --omega-t, --readout-times, "
            "--correlations and --arms (to add A-hybrid and B-hybrid) still apply"
        ),
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=DATASETS,
        default=["positive-control"],
        help="datasets to run",
    )
    parser.add_argument("--data-path", type=Path, default=None, help="file or directory (UCI)")
    parser.add_argument("--download", action="store_true", help="fetch a missing UCI file")
    parser.add_argument(
        "--drop-duplicates",
        action="store_true",
        help=(
            "load iranian-churn without the 300 rows that repeat an earlier one "
            "(2,850 rows instead of 3,150); no effect on the other datasets"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("rydberg_features_cache"),
        help="directory for the feature cache; disabled by --no-cache",
    )
    parser.add_argument("--no-cache", action="store_true", help="do not store features")
    parser.add_argument(
        "--prune-cache",
        action="store_true",
        help=(
            "remove stale feature cache entries, report the outcome, and exit "
            "without running the benchmark"
        ),
    )
    parser.add_argument(
        "--n-atoms",
        type=int,
        default=default.n_atoms,
        help=(
            "atoms N: PCA components, inputs, and arm-D qubits; "
            "also shapes the positive-control dataset; "
            f"at most {MAX_ATOMS} with arm A or B, {AUTO_BACKPROP_MAX_QUBITS} with arm D "
            f"and {POSITIVE_CONTROL_MAX_ATOMS} on positive-control"
        ),
    )
    parser.add_argument(
        "--v-over-omega",
        type=float,
        nargs="+",
        default=list(default.v_over_omega),
        help="V/Omega grid values (nearest-neighbour interaction / Rabi frequency)",
    )
    parser.add_argument(
        "--gamma-over-omega",
        type=float,
        nargs="+",
        default=list(default.gamma_over_omega),
        help="gamma/Omega grid values (dephasing rate / Rabi frequency); 0 = no dephasing",
    )
    parser.add_argument(
        "--geometry",
        nargs="+",
        choices=GEOMETRIES,
        default=list(default.geometries),
        help=(
            "atom arrays to run, each over the whole grid, with V/Omega the nearest-neighbour "
            "interaction in each; arm B is computed once for all of them on a UCI dataset. The "
            "positive control's label follows the geometry, so it (and --quick) runs once per "
            "geometry"
        ),
    )
    parser.add_argument(
        "--grid-cols",
        type=int,
        default=None,
        help=(
            "columns of the grid geometry, dividing --n-atoms; omit for the most nearly "
            "square shape with rows <= columns (2 x 2 for 4 atoms, 2 x 3 for 6)"
        ),
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=default.n_steps,
        help="Lindblad solver steps per map when gamma > 0",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help=(
            "bitstrings per sample for arms A, B and D, each feature matrix drawn from a shot "
            "stream of its own (module docstring, Measurement); omit for exact expectation values"
        ),
    )
    parser.add_argument(
        "--readout-error",
        type=float,
        nargs=2,
        metavar=("P01", "P10"),
        default=None,
        help=(
            "detection error of every atom of arms A and B and every qubit of arm D: "
            "P01 = P(read 1 | ground), P10 = P(read 0 | excited), each in [0, 1] (module "
            "docstring, Device realism); omit for a readout without error"
        ),
    )
    parser.add_argument(
        "--position-jitter",
        type=float,
        default=None,
        metavar="SIGMA",
        help=(
            "standard deviation in µm of each coordinate of each atom, over --jitter-samples "
            "displaced registers drawn from the run's seed; omit for fixed positions (0)"
        ),
    )
    parser.add_argument(
        "--jitter-samples",
        type=int,
        default=None,
        metavar="K",
        help=(
            "realisations K of --position-jitter, --detuning-jitter, --global-rabi-jitter and "
            "--global-detuning-jitter, an integer >= 1; only with one of them"
        ),
    )
    parser.add_argument(
        "--detuning-jitter",
        type=float,
        default=None,
        metavar="SIGMA_DELTA",
        help=(
            "standard deviation in rad/µs of an offset of each atom's detuning, drawn for "
            "each of the --jitter-samples realisations from the run's seed (Doppler shifts, "
            "random from shot to shot); omit for none (0)"
        ),
    )
    parser.add_argument(
        "--rabi-spread",
        type=float,
        default=None,
        metavar="S",
        help=(
            "relative standard deviation of the atoms' Rabi frequencies, one static pattern "
            "Omega (1 + S u_i) drawn from the run's seed and the same in every shot; omit for "
            "a uniform Omega (0)"
        ),
    )
    parser.add_argument(
        "--global-rabi-jitter",
        type=float,
        default=None,
        metavar="S_G",
        help=(
            "relative standard deviation of the global Rabi frequency, one factor "
            "(1 + S_G g_k) for every atom of each of the --jitter-samples realisations, drawn "
            "from the run's seed (laser intensity, random from shot to shot); omit for none (0)"
        ),
    )
    parser.add_argument(
        "--detuning-spread",
        type=float,
        default=None,
        metavar="SIGMA_S",
        help=(
            "standard deviation in rad/µs of the atoms' detuning offsets, one static pattern "
            "Delta_i + SIGMA_S v_i drawn from the run's seed right after the Rabi-frequency "
            "pattern and the same in every shot; omit for none (0)"
        ),
    )
    parser.add_argument(
        "--global-detuning-jitter",
        type=float,
        default=None,
        metavar="SIGMA_C",
        help=(
            "standard deviation in rad/µs of a detuning offset common to the atoms, one "
            "offset SIGMA_C c_k for every atom of each of the --jitter-samples realisations, "
            "drawn from the run's seed (the laser's share of the shot-to-shot detuning, beside "
            "--detuning-jitter's share of each atom); omit for none (0)"
        ),
    )
    parser.add_argument(
        "--global-detuning-offset",
        type=float,
        default=None,
        metavar="DELTA",
        help=(
            "fixed offset in rad/µs of every atom's detuning, either sign, the same in every "
            "shot (the systematic error of the global detuning, 0.63 with no sign given on "
            "Aquila: bracket it with 0.63 and -0.63); draws nothing; omit for none (0)"
        ),
    )
    parser.add_argument(
        "--encoding",
        choices=ENCODINGS,
        default=None,
        help=(
            "pulse of arms A and B: square (PulseEncoding, when omitted) or global-drive "
            "(GlobalDrivePulseEncoding: quantised pattern under a ramped global drive, which "
            "needs --levels and --t-ramp)"
        ),
    )
    parser.add_argument(
        "--levels",
        type=_levels_argument,
        default=None,
        help=(
            f"values of the global drive's detuning pattern, an integer >= 2, or {CONTINUOUS} "
            "for h = sigmoid(x); no default, as the device's resolution was never verified"
        ),
    )
    parser.add_argument(
        "--t-ramp",
        type=float,
        default=None,
        help=(
            "duration in µs of each edge of the global drive, in [0, T]; the pulse lasts "
            "T + t_ramp and keeps its area; 0 is the square pulse"
        ),
    )
    parser.add_argument(
        "--n-ramp-segments",
        type=int,
        default=None,
        help="constant segments per edge of the global drive, an integer >= 1; with --t-ramp > 0",
    )
    parser.add_argument(
        "--device",
        choices=sorted(DEVICES),
        default=None,
        help=(
            "preset of a device's documented values: aquila sets --readout-error 0.01 0.08, "
            "--position-jitter 0.2, --detuning-jitter 0.18, --rabi-spread 0.02, "
            "--global-rabi-jitter 0.008, --detuning-spread 0.37, --global-detuning-jitter 0 "
            "(the 0.18 all per atom), --global-detuning-offset 0, --encoding "
            "global-drive with --t-ramp the longer of the "
            "slew bound (Omega/400, rounded up to 1e-4 µs) and the 0.05 µs between two "
            "waveform points, which is 0.05 µs at every Omega <= 15.8 (Omega/250 before "
            f"#838), and --n-ramp-segments {AQUILA_RAMP_SEGMENTS}, "
            f"and --shots {AQUILA_SHOTS}, which may not be given with it; --levels and "
            "--jitter-samples are still required, and a pulse or a grid point's register "
            "(spacing, region, rows) outside the device's limits is refused"
        ),
    )
    parser.add_argument(
        "--omega-t",
        type=float,
        default=default.omega_t,
        help=(
            "pulse area ΩT in rad of arms A and B, finite and > 0, the same at every grid "
            "point; T = omega_t / omega, 0.25 µs at the default π and the reference Ω; "
            "--readout-times end at T (plus t_ramp), and --n-steps counts the steps over the "
            "whole pulse, so a longer pulse at the same count takes longer steps (module "
            "docstring, Readout times)"
        ),
    )
    parser.add_argument(
        "--readout-times",
        type=float,
        nargs="+",
        default=None,
        metavar="T",
        help=(
            "times in µs from the start of the drive at which arms A and B read, strictly "
            "increasing, each at most the duration of the pulse (omega_t / omega, plus t_ramp "
            "with a ramp) and at least 2 t_ramp; their features are one block per time, of N "
            "(N + N(N-1)/2 with --correlations), time-major, each time a program of its own "
            "(module docstring, Readout times); "
            "omit to read once, at the end of the pulse"
        ),
    )
    parser.add_argument(
        "--correlations",
        action="store_true",
        help=(
            "arms A and B also read the pair correlations <n_i n_j>, i < j, from the same "
            "bitstrings: N + N(N-1)/2 features per readout time instead of N; arms C and D "
            "keep theirs (module docstring, Pair correlations)"
        ),
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARMS,
        default=None,
        help=(
            f"arms to run (D also runs D-hybrid); omit for {' '.join(DEFAULT_ARMS)}. A-hybrid "
            "and B-hybrid, the trained analog pulses at arm A's and arm B's grid points, run "
            "only when named (module docstring, Trained pulses)"
        ),
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=default.hidden,
        help="hidden-layer width of the MLP head",
    )
    parser.add_argument(
        "--standardise",
        action=argparse.BooleanOptionalAction,
        default=default.standardise,
        help="standardise each head's features on the fold's real training rows",
    )
    parser.add_argument(
        "--circuit-layers",
        type=int,
        default=default.circuit_layers,
        help=(
            "variational layers of arm D's gate-based circuit, both when frozen and in "
            "D-hybrid, and pulse segments of A-hybrid and B-hybrid"
        ),
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=default.n_splits,
        help="number of outer cross-validation folds",
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="run only this many of the outer folds; omit to run all",
    )
    parser.add_argument(
        "--validation-folds",
        type=int,
        default=default.validation_folds,
        help=(
            "1/k of the training portion is held out for early stopping and "
            "threshold selection, where k is this option's value"
        ),
    )
    parser.add_argument("--trials", type=int, default=default.n_trials, help="0: no tuning")
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=default.inner_folds,
        help="stratified folds used inside each tuning trial",
    )
    parser.add_argument(
        "--loss",
        choices=sorted(LOSSES),
        default=default.loss,
        help="training loss function",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=default.lr,
        help="Adam learning rate, finite and > 0 (overridden by tuning when --trials > 0)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=default.max_epochs,
        help="maximum training epochs per model",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=default.batch_size,
        help="mini-batch size, an integer >= 1 (overridden by tuning when --trials > 0)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=default.patience,
        help=(
            "early-stopping patience in epochs: an integer >= 1, or 0 for no early stopping "
            "(recorded as null)"
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=default.n_samples,
        help="samples of the positive-control dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=default.random_state,
        help=(
            "root seed for splits, draws, initialisation and batch order; "
            "also shapes the positive-control dataset"
        ),
    )
    parser.add_argument(
        "--max-separation-rows",
        type=int,
        default=default.max_separation_rows,
        help=(
            "rows of a training or test part above which its separation measures are computed "
            "on a class-stratified subsample of that many rows: an integer "
            f">= {MIN_SEPARATION_ROWS}, or 0 for no limit"
        ),
    )
    parser.add_argument(
        "--separation-seed",
        type=int,
        default=default.separation_seed,
        help="seed for separation measure subsampling",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """
    Parse the command line, run, print the summary and return the records.

    ``--quick`` runs the predefined :data:`QUICK` smoke-test configuration
    (one fold, one small grid point) and explicitly selects the
    ``positive-control`` dataset, ignoring conflicting grid, model,
    dataset-selection, and training options; only ``--out``, ``--cache-dir``,
    ``--no-cache``, ``--seed``, ``--standardise``/``--no-standardise``,
    ``--max-separation-rows``, ``--separation-seed``, ``--geometry``,
    ``--grid-cols``, the device options of "Device realism", ``--omega-t``,
    ``--readout-times``, ``--correlations`` and ``--arms`` still apply (so
    ``--quick --device aquila`` times a preset run, ``--quick --readout-times
    …`` a run of ``K`` times, and ``--quick --arms A B C D A-hybrid B-hybrid``
    one with the trained analog arms).  Without ``--arms`` the arms are
    :data:`DEFAULT_ARMS`, with ``--quick`` too.  With
    ``positive-control`` among the datasets and several geometries, the
    control is run once per geometry (:func:`labels_of`).

    ``--device`` fills in its preset (:func:`device_preset`) and refuses an
    option the preset sets (``--shots`` among them) given beside it.

    ``--prune-cache`` prunes the existing ``--cache-dir`` and exits; every
    other option, ``--quick`` and ``--out`` included, is ignored.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.prune_cache:
        if args.no_cache:
            parser.error("--prune-cache cannot be used with --no-cache")
        # Checked before FeatureCache, which creates a missing directory: a
        # mistyped path must not look like an already-clean cache.
        if not args.cache_dir.is_dir():
            parser.error(
                f"argument --cache-dir: {args.cache_dir} is not an existing directory, "
                "so there is no cache to prune"
            )
        if CODE_SHA256 is None:
            # Read again only to say why; a digest of the files as they are now is not used.
            try:
                code_fingerprint()
            except RuntimeError:
                reason = (
                    "hqnn_forge is not imported from Python source files, or holds "
                    "modules that are not Python source"
                )
            except OSError as exc:
                reason = f"its source files cannot be read ({exc})"
            else:
                reason = (
                    "its source files could not be read when this script was imported; "
                    "run it again"
                )
            parser.error(f"--prune-cache cannot tell stale entries from current ones: {reason}")
        if CODE_SHA256_BEFORE_IMPORTS != CODE_SHA256:
            parser.error(
                "--prune-cache cannot tell stale entries from current ones: the source files "
                "of hqnn_forge or of this script changed while the script imported its "
                "dependencies; run it again"
            )
        if DISTRIBUTIONS_BEFORE_IMPORTS != DISTRIBUTIONS:
            changes = _version_changes(
                DISTRIBUTIONS_BEFORE_IMPORTS,
                DISTRIBUTIONS,
                _changed(DISTRIBUTIONS_BEFORE_IMPORTS, DISTRIBUTIONS),
                ("before the imports", "after them"),
            )
            parser.error(
                "--prune-cache cannot tell stale entries from current ones: the installed "
                f"distributions changed while the script imported its dependencies ({changes}); "
                "run it again"
            )
        cache = FeatureCache(args.cache_dir)
        report = cache.prune()
        print(
            f"pruned cache ({args.cache_dir}): removed {report.files} file"
            f"{'' if report.files == 1 else 's'} ({report.bytes} bytes)"
        )
        if report.unreadable:
            print(
                f"unreadable cache files (not removed): {', '.join(p.name for p in report.unreadable)}"
            )
        if report.not_removed:
            failed = ", ".join(f"{p.name} ({err})" for p, err in report.not_removed)
            print(f"stale cache files that could not be removed: {failed}")
        return []
    # 0 is the one spelling of "no early stopping": a negative value is a typo, not a second one.
    if args.patience < 0:
        parser.error(
            "argument --patience: must be 0 (no early stopping) or an integer >= 1; "
            f"got {args.patience}"
        )
    # 0 is the one spelling of "no limit": a negative value is a typo, not a second one.
    if args.max_separation_rows < 0 or 0 < args.max_separation_rows < MIN_SEPARATION_ROWS:
        parser.error(
            "argument --max-separation-rows: must be 0 (no limit) or an integer "
            f">= {MIN_SEPARATION_ROWS}; got {args.max_separation_rows}"
        )
    max_sep = args.max_separation_rows or None
    geometries = tuple(dict.fromkeys(args.geometry))
    realism = _realism(args, parser)
    readout_times = None if args.readout_times is None else tuple(args.readout_times)
    if args.quick:
        settings = dataclasses.replace(
            QUICK,
            geometries=geometries,
            grid_cols=args.grid_cols,
            random_state=args.seed,
            standardise=args.standardise,
            max_separation_rows=max_sep,
            separation_seed=args.separation_seed,
            omega_t=args.omega_t,
            readout_times=readout_times,
            correlations=args.correlations,
            arms=QUICK.arms if args.arms is None else tuple(args.arms),
            **realism,
        )
        names = ["positive-control"]
    else:
        settings = Settings(
            n_atoms=args.n_atoms,
            omega_t=args.omega_t,
            v_over_omega=tuple(args.v_over_omega),
            gamma_over_omega=tuple(args.gamma_over_omega),
            geometries=geometries,
            grid_cols=args.grid_cols,
            n_steps=args.n_steps,
            **{"shots": args.shots, **realism},
            readout_times=readout_times,
            correlations=args.correlations,
            arms=DEFAULT_ARMS if args.arms is None else tuple(args.arms),
            hidden=args.hidden,
            standardise=args.standardise,
            circuit_layers=args.circuit_layers,
            n_splits=args.folds,
            max_folds=args.max_folds,
            validation_folds=args.validation_folds,
            loss=args.loss,
            lr=args.lr,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience or None,
            n_trials=args.trials,
            inner_folds=args.inner_folds,
            n_samples=args.samples,
            drop_duplicates=args.drop_duplicates,
            random_state=args.seed,
            max_separation_rows=max_sep,
            separation_seed=args.separation_seed,
        )
        names = list(dict.fromkeys(args.dataset))
    if "positive-control" in names:
        check_positive_control_atoms(settings.n_atoms)
    check_writable(args.out)
    datasets = {
        name: load_dataset(name, settings, path=args.data_path, download=args.download)
        for name in names
    }
    # No warning of the run is hidden: a device fallback is issued once per process, and NumPy's
    # overflow and invalid-value notes or PCANormalizer's degenerate eigenvalues (which component
    # sets which atom is then arbitrary) say that a number in the records is suspect.
    records = run(
        datasets, settings, args.out, cache_dir=None if args.no_cache else args.cache_dir
    )
    print(summarise(records))
    print(f"wrote {len(records)} records to {args.out}")
    return records


if __name__ == "__main__":
    main()
