# Does what the interactions add change with the number of atoms?

The run of [the Rydberg features benchmark](rydberg-features-benchmark.md) (#502) repeated on
a chain of **six** atoms, behind #890. Every published Rydberg run uses four atoms, and #502's
*Limits* lists "more than four atoms" as not tried. This note asks whether the A − B
differences (what the interaction-induced mixing of the inputs adds) grow, shrink or vanish
when the chain grows from four to six atoms. It reports records, intervals and Holm-corrected
paired tests, as #502's note does, and the reader is assumed to know that note. It makes no
claim of advantage.

**Timed first, then run at six atoms only.** #890 asks for the timing first and for eight
atoms "if the budget allows". The run at six atoms is estimated at about 8.1 hours of this
machine, inside the budget of about 10 hours of these runs (#821, and the Decision on PR
#924), and the run at eight atoms at about 160 hours, or about 8.5 hours at `γ/Ω = 0` alone,
which with the six-atom run is also above it (*Cost*). So eight atoms were not run. The run
took 7.6 hours. In short, within the limits stated below:

- **Iranian Churn:** no A − B difference changed significantly from four atoms to six
  (`[A₆ − B₆] − [A₄ − B₄]` between −0.045 and +0.127, Holm p ≥ 0.0889). At six atoms the
  interactions still add nothing a head could use there: one significant A − B cell, a loss
  (−0.099). Six atoms raise the MLP rows of arms A and B alike (+0.066 to +0.125).
- **Positive control:** at six atoms it still detects the effect it is built for, with the
  linear head at `V/Ω = 1` (+0.339 and +0.316, won in all 13 folds), as at four.

## Scope

- **Run:** arms A, B, C and D (with `D-hybrid`) on a chain of six atoms, the positive control
  and Iranian Churn, 13 folds with #502's data and split seed, #502's `V/Ω` list, heads and
  tuning budget, at `γ/Ω` 0 and 0.1.
- **Not run: eight atoms.** At `γ/Ω = 0.1` a matrix of arm A at eight atoms costs about 32
  times one at six (*Cost*). The whole run at eight atoms (about 160 hours), or its `γ/Ω = 0`
  half (about 8.5 hours, so about 16.5 with the six-atom run), does not fit the budget.
- **The comparison with four atoms.** On Iranian Churn fold `k` holds the same rows at six
  atoms as at four (*Setup*), so the six-atom lines are paired by fold with #502's four-atom
  lines, per grid point, and the question is asked of the differences of A − B. The features
  differ in dimension (six against four), so nothing compares feature vectors. On the
  positive control that pairing does not exist: its label and data follow the number of
  atoms (*Setup*), so its six-atom run is a check of the pipeline at six atoms, set beside
  the four-atom check as a record, not a test.

## Setup

Everything not listed here is as in #502's *Setup*: model and units, encoding, readout, noise
model, heads, tuning budget, splits and seeds.

- **Script:** `examples/benchmark_rydberg_features.py` as of commit `1829b35`, with
  `--n-atoms 6`. Every option is at its default except those of *Reproduce*; each line
  records them as `settings`. Against #502's lines the settings differ in `n_atoms` (6 for 4)
  and `gamma_over_omega` (0 and 0.1 for 0, 0.1, 1 and 10), and in the options added since,
  which are at their defaults (no device model, the square pulse, the chain).
- **Geometry:** an open chain of six atoms with the full `1/r⁶` tail, spaced as in #502, so
  `V/Ω` is the nearest-neighbour interaction at every point of the grid (`a` = 12.76 µm at
  `V/Ω = 0.1` down to 4.03 µm at 100). The next-nearest pairs are `2a` apart (`V/64`) as on
  the four-atom chain; the longest pair is `5a` (`V/15,625`) against `3a` (`V/729`).
- **What grows with `N` besides the array:**

    | | 4 atoms (#502) | 6 atoms (this run) |
    |---|---|---|
    | Hilbert space of arm A and B, density matrix | `2^4 = 16`, `16 × 16` | `2^6 = 64`, `64 × 64` |
    | inputs: principal components, one per atom | 4 | 6 |
    | feature dimension of arms A, B, C and D (`dim`) | 4 | 6 |
    | linear head, `N + 1` parameters | 5 | 7 |
    | MLP head `ClassicalBaseline(N, [8])`, `8 · (N + 2) + 1` parameters | 49 | 65 |
    | arm D: qubits of the frozen angle-embedding circuit (2 layers) | 4 | 6 |
    | `D-hybrid` (`HybridBinaryClassifier`), trainable parameters | 29 | 43 |
    | positive control: latents, raw columns `2^N − 1`, label bonds | 4, 15, 3 | 6, 63, 5 |

    The tuning budget (4 trials over the same search space, 3 inner folds) and the training
    recipe do not grow, so the larger heads are tuned with the same number of trials.
- **Inputs on Iranian Churn:** its 13 columns, standardised, reduced to their first six
  principal components instead of four. The first four inputs are #502's four, since the
  components are the leading eigenvectors of the same covariance (on the training rows of
  fold 0 the two fits' first four inputs agree exactly), and two more are added, on atoms 4
  and 5.
- **Data and folds:**
    - **Iranian Churn: the same rows as #502.** The raw data and the label do not depend on
      `N`, and the folds are stratified on the label with #502's split seed (`--seed 0`).
      Checked line by line: each line's `data_sha256`, `n_splits`, `train_idx`, `val_idx`,
      `test_idx`, `seeds` and `n_synthetic` equal those of #502's line of the same arm,
      head, grid point and fold (793 of 793 lines, *Results*).
      The summariser's `--against` guard (#784) checks it again before it pairs anything:
      the same `data_sha256` and `n_splits` in both files and, per fold, the same `test_idx`.
    - **Positive control: other data, not the same rows.** `positive_control(N, …)` draws
      `N` latents per sample and labels the sign of `Σ_i z_i z_{i+1}` over the chain's
      `N − 1` bonds, so at six atoms the same `data_seed` gives other samples, 63 raw columns
      and another label (`label_bonds` `[[0, 1], …, [4, 5]]`). The folds, stratified on that
      label with the same split seed, are other rows: on every line of this run the
      `data_sha256`, `train_idx`, `val_idx` and `test_idx` differ from those of #737's
      four-atom chain control, and only `n_splits` and `seeds` are equal. The summariser
      refuses the two files with `--against` (no `label_bonds` in common). As for the
      geometries of #737 ([rydberg-geometries-benchmark.md](rydberg-geometries-benchmark.md),
      *Setup*), the controls of four and six atoms are two different tasks, and a control
      score of one is not comparable with the other's.
- **The four-atom lines:** for Iranian Churn #502's `rydberg_features_benchmark.jsonl.xz`,
  for the positive control #737's `rydberg_features_geometries_control_chain.jsonl.xz`, which
  equals #502's control line for line in `mcc`, `pr_auc` and `data_sha256` and records the
  chain's `label_bonds`. Neither file is changed.
- **Environment:** Python 3.14.7, hqnn-forge 0.1.0, PennyLane 0.45.1, pennylane-lightning
  0.45.0, torch 2.16.0, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, Linux 7.3.8 (glibc
  2.44) on the laptop of #502 (one AMD Ryzen 7 250 CPU, 16 threads). #502 ran on Python
  3.13.15 and torch 2.14.1. The environment of the trained-pulse run
  ([its note](rydberg-trained-pulses-benchmark.md), *Setup*, #924, at the same commit) gives
  #502's four-atom lines on Iranian Churn except 11 MLP-head lines, in folds 1, 6, 8 and 11,
  which differ by −0.036 to +0.023 in MCC; every linear-head line there is equal. So in the
  paired comparison with four atoms an MLP row's difference can hold a part of the
  environment in those folds, and a linear row's cannot (*Limits*).

### Statistics

As in #502: the exact two-sided Wilcoxon signed-rank test on test MCC over the 13 outer
folds, Holm's correction at α = 0.05, and 95 % t-intervals over the folds. The families are
those `examples/summarise_rydberg_benchmark.py` forms and prints:

- **Each file's own summary,** one family per dataset:
    - A against B per head and grid point: 2 × 14 = 28;
    - every arm row against each of the two classical baselines: A 28, B 2 × 2 = 4, D 2,
      `D-hybrid` 1, so 35 × 2 = 70;
    - m = **98**, `α/m = 5.10e-4`.
- **Six atoms against four on Iranian Churn** (`--against`), its own family, not pooled with
  either file's: every row in both files, A 28, B 4, C 2, D 2, `D-hybrid` 1, and every A − B
  difference of differences, `[A₆ − B₆] − [A₄ − B₄]` per head and grid point, 28: m = **65**,
  `α/m = 7.69e-4`. #502's rows at `γ/Ω` 1 and 10 are rows of one file only and are not
  compared.
- **13 folds suffice for both.** With `n` untied folds the smallest exact two-sided p is
  `2/2^n`, `2/8192 = 2.44e-4` at 13, below both first thresholds. A comparison won or lost in
  all 13 folds has Holm p at most `98 · 2.44e-4 = 0.0239` in a summary's family and
  `65 · 2.44e-4 = 0.0159` in the paired one. The next possible p, `4/8192 = 4.88e-4` (12 of
  13 folds, the other one the smallest difference), adjusts to at most `0.0478` and `0.0317`,
  so it can be significant too; `6/8192 = 7.32e-4` adjusts to at most `0.0718` and `0.0476`.
- **The question and the comparisons that answer it:** *does what the interactions add
  change from four to six atoms?* is the A − B table of the paired comparison on Iranian
  Churn, `[A₆ − B₆] − [A₄ − B₄]`. Its rows (`A₆ − A₄`, `B₆ − B₄`, `C₆ − C₄`, …) are printed
  in the same family as context: they mix the interactions with the two added inputs and
  the larger heads, which arm B and arm C have as well. On the positive control, *does the
  pipeline still detect the effect it is built for at six atoms?* is the linear head's A − B
  of its own summary.
- **Reading rules:**
    - A cell is called significant only at Holm p ≤ 0.05 in its own family, as printed. A ✓
      of one family is not compared with one of another, nor with #502's family of 190.
    - The 95 % t-intervals are a guide to the fold spread, not a test (#502's
      *Statistics*). The separation measures and their rank correlations are printed by each
      summary and are not corrected for multiplicity. Fold counts and the side-by-side
      control values are records, not tests.
    - No option was changed and no run repeated after the results were seen.
    - No statement about computational or quantum advantage; a result where six atoms
      change nothing is reported as it is.

### Reproduce

```bash
run="uv run --frozen --all-extras python examples/benchmark_rydberg_features.py"
common="--folds 13 --n-atoms 6 --gamma-over-omega 0 0.1"
churn="--dataset iranian-churn --data-path data/raw --download"
$run --dataset positive-control $common --cache-dir cache-control --out control-n6.jsonl
$run $churn $common --cache-dir cache-churn --out churn-n6.jsonl
d=docs/results/rydberg_array_size
xz -9e -k -c control-n6.jsonl > ${d}_control_n6.jsonl.xz
xz -9e -k -c churn-n6.jsonl > ${d}_churn_n6.jsonl.xz
s="uv run --frozen --all-extras python examples/summarise_rydberg_benchmark.py"
$s ${d}_control_n6.jsonl.xz
$s ${d}_churn_n6.jsonl.xz
$s ${d}_churn_n6.jsonl.xz --against docs/results/rydberg_features_benchmark.jsonl.xz
```

The two runs are run one at a time, each with a cache directory of its own that starts
empty. `--long` on the summariser prints every comparison with its pairs, exact p-value,
floor and rank-biserial effect, and gives the fold counts quoted below.

## Cost

Measured on the laptop of *Setup*, one run at a time, at commit `1829b35`, wall time and peak
resident memory by `/usr/bin/time -v`, every run with `--no-cache`, before the run was chosen.

- **`--quick`-sized runs.** `--quick` runs its own settings at four atoms and ignores
  `--n-atoms` (runner docstring, *Usage*), and it fixes `γ/Ω = 0.1`, so its settings were
  spelled out (`--dataset positive-control --v-over-omega 1 --n-steps 40 --hidden 4 --folds 4
  --max-folds 1 --validation-folds 4 --epochs 6 --batch-size 32 --patience 0 --trials 2
  --inner-folds 2 --samples 160`, arms A to D), with `--n-atoms` 4, 6, 8 and
  `--gamma-over-omega` 0 and 0.1. Their search space is the default one (`--quick`'s is
  `lr` ∈ {0.01, 0.05}, which no option sets), as in the trained-pulse run
  ([its note](rydberg-trained-pulses-benchmark.md), *Cost*, #924).

    | atoms | wall time, `γ/Ω = 0` | wall time, `γ/Ω = 0.1` | arm A's matrices, `γ/Ω = 0` | arm A's matrices, `γ/Ω = 0.1` | peak memory |
    |---|---|---|---|---|---|
    | 4 | 4.6 s | 4.3 s | 0.013 s | 0.031 s | 0.97 GiB |
    | 6 | 4.6 s | 6.7 s | 0.25 s | 1.27 s | 0.98 GiB |
    | 8 | 10.5 s | 70.2 s | 2.98 s | 33.1 s | 1.04 GiB |

  Arm A's matrices are the fold's and its two tuning folds' (`feature_seconds` and
  `tuning["feature_seconds"]`). `--quick` itself, at four atoms, took 13.0 s, the first run in
  a new environment.
- **Memory at eight atoms under dephasing.** A density matrix of eight atoms is `256 × 256`
  complex numbers, 1 MiB. The map evolves the samples in chunks of `2^20/4^N` samples, 16 at
  eight atoms, so that each tensor of a chunk is 16 MiB whatever the number of samples
  (`RydbergFeatureMap.transform`, *Memory*). Measured: the full-settings fold below at eight
  atoms and `γ/Ω = 0.1` peaked at 1.00 GiB, about what the `--quick`-sized run at four atoms
  took (0.97 GiB, most of it the imports). Memory is not what limits eight atoms; time is.
- **One fold at full settings,** `--folds 13 --max-folds 1` with the options of *Reproduce*,
  or with those named:

    | run | wall time |
    |---|---|
    | positive control, 6 atoms, `γ/Ω` 0 and 0.1, every `V/Ω`, arms A to D | 297.3 s |
    | Iranian Churn, 6 atoms, the same | 1,933.1 s |
    | positive control, 8 atoms, `γ/Ω = 0` only, every `V/Ω`, arms A to D | 214.4 s |
    | positive control, 8 atoms, `γ/Ω = 0.1`, `V/Ω = 1`, arm A only | 885.5 s |

  At four atoms the first two took 82.3 s and 514.3 s
  ([the trained-pulse note](rydberg-trained-pulses-benchmark.md), *Cost*, R1). Most of the time
  is arm A's and B's matrices at `γ/Ω = 0.1`: per grid point the fold's and its three tuning
  folds' matrices took 27.6 s on the control and 139.5 s on Iranian Churn at six atoms, and
  879.6 s on the control at eight, 32 times six atoms' (a product of two dense
  `2^N × 2^N` matrices costs `8^N`, 64 times as much at eight atoms as at six). At `γ = 0` they took
  1.1 s (control) and 7.5 s (Iranian Churn) at six atoms and 16.9 s (control) at eight.
  `D-hybrid` took 25 s per fold on the control at six atoms, 51 s at eight, and 446 s on
  Iranian Churn at six.
- **Estimate of the full runs,** 13 folds each:

    | run | positive control | Iranian Churn | total |
    |---|---|---|---|
    | 6 atoms, `γ/Ω` 0 and 0.1 (the folds above × 13) | 1.07 h | 6.98 h | **8.05 h** |
    | 8 atoms, `γ/Ω = 0` only | 0.77 h | about 7.7 h | about 8.5 h |
    | 8 atoms, `γ/Ω` 0 and 0.1 | about 26 h | about 136 h | about 160 h |

  The eight-atom rows are extrapolated. The control at `γ = 0` is the measured fold × 13;
  each dephased grid point adds the measured 879.6 s, 8 per fold (7 `V/Ω` of arm A, 1 of
  arm B). On Iranian Churn a dephased grid point is taken as 879.6 s × 5.05, six atoms' ratio
  of Iranian Churn to the control (139.5 s / 27.6 s); its `γ = 0` matrices as six atoms' 7.5 s
  × 15.4, the control's ratio of eight to six atoms at `γ = 0` (16.9 s / 1.1 s); `D-hybrid` as
  six atoms' 446 s × 2 (the control's 51 s / 25 s); and the rest of the fold (training,
  tuning, arms C and D) as at six atoms. **Six atoms fit the budget of about 10 hours; eight
  atoms in either form, beside them, do not,** so eight atoms are not run (*Scope*).

## Results

- **Raw results:** two files in `docs/results/`, the runner's exact JSONL, xz-compressed, 793
  lines each (13 folds × 61 lines of arms A to D), written by the commands of *Reproduce* with
  the code of commit `1829b35`: `rydberg_array_size_control_n6.jsonl.xz` and
  `rydberg_array_size_churn_n6.jsonl.xz`. The published files are unchanged. *Scope*, *Setup*,
  *Statistics*, *Reproduce* and *Cost* were written before the run and committed (`8368db4`,
  this page and its nav entry only) four minutes after it started, before its first line was
  read; since then they changed only where they cite this section's counts.
- **Same rows:** on Iranian Churn all 793 lines equal #502's line of the same arm, head, grid
  point and fold in `data_sha256`, `n_splits`, `train_idx`, `val_idx`, `test_idx`, `seeds` and
  `n_synthetic`, and the summariser's `--against` guard passed. On the positive control all
  793 differ from #737's chain control in `data_sha256`, `train_idx`, `val_idx` and
  `test_idx` and equal it in `n_splits` and `seeds`, as *Setup* derives.
- **Deviations:** none in the design. Each run used the options of *Reproduce* with a cache
  directory of its own that started empty, and no line records a cache hit, in its fold or in
  a tuning fold. Iranian Churn was read from an existing local copy of `Customer Churn.csv`,
  so without `--download`; its lines record the `data_sha256` of #502's lines. In the first
  two folds of the Iranian Churn run, the summariser ran twice on the control's file (about
  19 s each) and short scripts read it (a few seconds in all), beside the run; nothing else
  ran beside a run, and neither run was repeated.
- **Run time,** wall time by `/usr/bin/time`: positive control 3,926 s, Iranian Churn
  23,589 s, in all 27,515 s, **7.6 hours**, against the estimate of 8.05.
- **The tables** are the output of `examples/summarise_rydberg_benchmark.py` for the three
  families of *Statistics*, unchanged except that each heading is moved down one level, each
  dataset heading names the run, and one part is left out: the section of the `--against`
  output that says #502's file also holds a positive control, "not compared". Columns and
  marks are those of #502's note: `n` folds, the 95 % t-interval, `dim` and `params`, the
  seconds of feature simulation and of the final fit, and per comparison the mean MCC
  difference with its Holm-adjusted p-value (✓: at most α = 0.05 in its own family). In the
  `--against` tables every difference is the six-atom file minus the four-atom file.

### Positive control, six atoms

Folds per row: [13].  Holm family: 98 comparisons at α = 0.05, first threshold α/m = 5.10e-04.

#### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 0.040 ± 0.119 | [-0.032, 0.112] | 0.493 ± 0.070 | [0.451, 0.535] | 6 | 7 | 0.34 | 1.12 | 0.03 |
| A | linear | 0.3 | 0 | 13 | 0.077 ± 0.179 | [-0.031, 0.185] | 0.513 ± 0.068 | [0.472, 0.554] | 6 | 7 | 0.28 | 1.07 | 0.03 |
| A | linear | 1 | 0 | 13 | 0.365 ± 0.079 | [0.317, 0.412] | 0.769 ± 0.078 | [0.722, 0.816] | 6 | 7 | 0.28 | 1.08 | 0.07 |
| A | linear | 3 | 0 | 13 | 0.090 ± 0.187 | [-0.023, 0.203] | 0.529 ± 0.086 | [0.477, 0.581] | 6 | 7 | 0.28 | 1.09 | 0.04 |
| A | linear | 10 | 0 | 13 | 0.279 ± 0.154 | [0.186, 0.372] | 0.692 ± 0.097 | [0.633, 0.751] | 6 | 7 | 0.28 | 1.09 | 0.07 |
| A | linear | 30 | 0 | 13 | 0.287 ± 0.159 | [0.191, 0.383] | 0.714 ± 0.071 | [0.671, 0.757] | 6 | 7 | 0.28 | 1.08 | 0.05 |
| A | linear | 100 | 0 | 13 | 0.105 ± 0.187 | [-0.008, 0.218] | 0.635 ± 0.092 | [0.579, 0.691] | 6 | 7 | 0.28 | 1.07 | 0.06 |
| A | linear | 0.1 | 0.1 | 13 | 0.055 ± 0.120 | [-0.017, 0.128] | 0.504 ± 0.068 | [0.463, 0.545] | 6 | 7 | 7.28 | 28.01 | 0.03 |
| A | linear | 0.3 | 0.1 | 13 | 0.059 ± 0.143 | [-0.028, 0.145] | 0.498 ± 0.058 | [0.463, 0.533] | 6 | 7 | 7.38 | 28.56 | 0.03 |
| A | linear | 1 | 0.1 | 13 | 0.342 ± 0.112 | [0.274, 0.409] | 0.738 ± 0.087 | [0.686, 0.791] | 6 | 7 | 7.36 | 28.46 | 0.05 |
| A | linear | 3 | 0.1 | 13 | 0.113 ± 0.120 | [0.041, 0.186] | 0.508 ± 0.082 | [0.458, 0.558] | 6 | 7 | 7.38 | 28.39 | 0.04 |
| A | linear | 10 | 0.1 | 13 | 0.250 ± 0.181 | [0.141, 0.359] | 0.701 ± 0.078 | [0.654, 0.748] | 6 | 7 | 7.38 | 28.41 | 0.05 |
| A | linear | 30 | 0.1 | 13 | 0.274 ± 0.146 | [0.186, 0.362] | 0.692 ± 0.100 | [0.632, 0.752] | 6 | 7 | 7.40 | 28.50 | 0.05 |
| A | linear | 100 | 0.1 | 13 | 0.150 ± 0.153 | [0.058, 0.243] | 0.635 ± 0.084 | [0.584, 0.686] | 6 | 7 | 7.40 | 28.50 | 0.05 |
| A | mlp | 0.1 | 0 | 13 | 0.634 ± 0.088 | [0.580, 0.687] | 0.923 ± 0.046 | [0.895, 0.950] | 6 | 65 | 0.34 | 1.12 | 0.10 |
| A | mlp | 0.3 | 0 | 13 | 0.639 ± 0.123 | [0.565, 0.713] | 0.914 ± 0.050 | [0.883, 0.944] | 6 | 65 | 0.28 | 1.07 | 0.12 |
| A | mlp | 1 | 0 | 13 | 0.371 ± 0.168 | [0.270, 0.473] | 0.777 ± 0.066 | [0.737, 0.817] | 6 | 65 | 0.28 | 1.08 | 0.09 |
| A | mlp | 3 | 0 | 13 | 0.335 ± 0.116 | [0.265, 0.405] | 0.759 ± 0.062 | [0.721, 0.796] | 6 | 65 | 0.28 | 1.09 | 0.11 |
| A | mlp | 10 | 0 | 13 | 0.598 ± 0.145 | [0.510, 0.686] | 0.872 ± 0.081 | [0.823, 0.921] | 6 | 65 | 0.28 | 1.09 | 0.15 |
| A | mlp | 30 | 0 | 13 | 0.584 ± 0.168 | [0.482, 0.685] | 0.886 ± 0.077 | [0.839, 0.932] | 6 | 65 | 0.28 | 1.08 | 0.13 |
| A | mlp | 100 | 0 | 13 | 0.391 ± 0.158 | [0.295, 0.486] | 0.784 ± 0.080 | [0.735, 0.832] | 6 | 65 | 0.28 | 1.07 | 0.13 |
| A | mlp | 0.1 | 0.1 | 13 | 0.677 ± 0.093 | [0.621, 0.733] | 0.928 ± 0.038 | [0.905, 0.950] | 6 | 65 | 7.28 | 28.01 | 0.10 |
| A | mlp | 0.3 | 0.1 | 13 | 0.672 ± 0.125 | [0.597, 0.748] | 0.914 ± 0.049 | [0.885, 0.943] | 6 | 65 | 7.38 | 28.56 | 0.11 |
| A | mlp | 1 | 0.1 | 13 | 0.388 ± 0.137 | [0.305, 0.471] | 0.762 ± 0.063 | [0.724, 0.800] | 6 | 65 | 7.36 | 28.46 | 0.08 |
| A | mlp | 3 | 0.1 | 13 | 0.350 ± 0.101 | [0.289, 0.411] | 0.754 ± 0.047 | [0.726, 0.783] | 6 | 65 | 7.38 | 28.39 | 0.11 |
| A | mlp | 10 | 0.1 | 13 | 0.579 ± 0.153 | [0.487, 0.671] | 0.888 ± 0.064 | [0.849, 0.926] | 6 | 65 | 7.38 | 28.41 | 0.13 |
| A | mlp | 30 | 0.1 | 13 | 0.603 ± 0.183 | [0.493, 0.714] | 0.903 ± 0.068 | [0.862, 0.944] | 6 | 65 | 7.40 | 28.50 | 0.16 |
| A | mlp | 100 | 0.1 | 13 | 0.417 ± 0.138 | [0.334, 0.500] | 0.799 ± 0.080 | [0.750, 0.848] | 6 | 65 | 7.40 | 28.50 | 0.11 |
| B | linear | – | 0 | 13 | 0.026 ± 0.108 | [-0.040, 0.091] | 0.506 ± 0.051 | [0.475, 0.537] | 6 | 7 | 0.28 | 1.07 | 0.03 |
| B | linear | – | 0.1 | 13 | 0.026 ± 0.108 | [-0.040, 0.091] | 0.506 ± 0.051 | [0.475, 0.537] | 6 | 7 | 7.36 | 28.21 | 0.04 |
| B | mlp | – | 0 | 13 | 0.679 ± 0.072 | [0.635, 0.722] | 0.932 ± 0.033 | [0.913, 0.952] | 6 | 65 | 0.28 | 1.07 | 0.10 |
| B | mlp | – | 0.1 | 13 | 0.704 ± 0.109 | [0.638, 0.770] | 0.931 ± 0.037 | [0.908, 0.953] | 6 | 65 | 7.36 | 28.21 | 0.11 |
| C | linear | – | – | 13 | 0.151 ± 0.110 | [0.085, 0.218] | 0.576 ± 0.046 | [0.548, 0.604] | 6 | 7 | 0.00 | 0.00 | 0.03 |
| C | mlp | – | – | 13 | 0.761 ± 0.107 | [0.696, 0.825] | 0.968 ± 0.019 | [0.957, 0.979] | 6 | 65 | 0.00 | 0.00 | 0.11 |
| D | linear | – | – | 13 | -0.018 ± 0.195 | [-0.136, 0.100] | 0.558 ± 0.084 | [0.507, 0.609] | 6 | 7 | 0.01 | 0.03 | 0.04 |
| D | mlp | – | – | 13 | 0.015 ± 0.152 | [-0.076, 0.107] | 0.565 ± 0.082 | [0.515, 0.614] | 6 | 65 | 0.01 | 0.03 | 0.05 |
| D-hybrid | hybrid | – | – | 13 | 0.118 ± 0.198 | [-0.002, 0.238] | 0.610 ± 0.092 | [0.554, 0.666] | 6 | 43 | 0.00 | 0.00 | 2.19 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

#### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.015 (1.0000) | +0.029 (1.0000) |
| 0.3 | +0.051 (1.0000) | +0.033 (1.0000) |
| 1 | +0.339 (0.0239 ✓) | +0.316 (0.0239 ✓) |
| 3 | +0.064 (1.0000) | +0.088 (1.0000) |
| 10 | +0.253 (0.0601) | +0.224 (0.1763) |
| 30 | +0.261 (0.0952) | +0.248 (0.0337 ✓) |
| 100 | +0.079 (1.0000) | +0.124 (0.7139) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.045 (1.0000) | -0.027 (1.0000) |
| 0.3 | -0.040 (1.0000) | -0.032 (1.0000) |
| 1 | -0.307 (0.0254 ✓) | -0.316 (0.0239 ✓) |
| 3 | -0.343 (0.0239 ✓) | -0.354 (0.0239 ✓) |
| 10 | -0.081 (1.0000) | -0.125 (0.8250) |
| 30 | -0.095 (1.0000) | -0.101 (1.0000) |
| 100 | -0.288 (0.0239 ✓) | -0.287 (0.0239 ✓) |

#### Every arm against the classical baselines (MCC, paired by fold)

Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α).

Arm A, head `linear`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.111 (0.5640) | -0.096 (1.0000) |
| 0.3 | -0.074 (1.0000) | -0.092 (1.0000) |
| 1 | +0.214 (0.0239 ✓) | +0.191 (0.0239 ✓) |
| 3 | -0.061 (1.0000) | -0.038 (1.0000) |
| 10 | +0.128 (1.0000) | +0.099 (1.0000) |
| 30 | +0.136 (1.0000) | +0.123 (1.0000) |
| 100 | -0.046 (1.0000) | -0.001 (1.0000) |

Arm A, head `linear`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.720 (0.0239 ✓) | -0.705 (0.0239 ✓) |
| 0.3 | -0.684 (0.0239 ✓) | -0.702 (0.0239 ✓) |
| 1 | -0.396 (0.0239 ✓) | -0.419 (0.0239 ✓) |
| 3 | -0.671 (0.0239 ✓) | -0.647 (0.0239 ✓) |
| 10 | -0.481 (0.0239 ✓) | -0.510 (0.0239 ✓) |
| 30 | -0.474 (0.0239 ✓) | -0.486 (0.0239 ✓) |
| 100 | -0.656 (0.0239 ✓) | -0.610 (0.0239 ✓) |

Arm A, head `mlp`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.483 (0.0239 ✓) | +0.526 (0.0239 ✓) |
| 0.3 | +0.488 (0.0239 ✓) | +0.521 (0.0239 ✓) |
| 1 | +0.220 (0.0525) | +0.237 (0.0254 ✓) |
| 3 | +0.184 (0.0239 ✓) | +0.199 (0.0337 ✓) |
| 10 | +0.447 (0.0239 ✓) | +0.428 (0.0239 ✓) |
| 30 | +0.433 (0.0239 ✓) | +0.452 (0.0239 ✓) |
| 100 | +0.240 (0.0254 ✓) | +0.266 (0.0254 ✓) |

Arm A, head `mlp`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.127 (0.0337 ✓) | -0.083 (0.1763) |
| 0.3 | -0.122 (0.0254 ✓) | -0.088 (1.0000) |
| 1 | -0.389 (0.0239 ✓) | -0.373 (0.0239 ✓) |
| 3 | -0.425 (0.0239 ✓) | -0.410 (0.0239 ✓) |
| 10 | -0.163 (0.0684) | -0.182 (0.0525) |
| 30 | -0.177 (0.0239 ✓) | -0.157 (0.0254 ✓) |
| 100 | -0.370 (0.0239 ✓) | -0.343 (0.0239 ✓) |

The other arms:

| arm | against C/linear | against C/mlp |
|---|---|---|
| B/linear γ/Ω=0 | -0.125 (0.8250) | -0.735 (0.0239 ✓) |
| B/linear γ/Ω=0.1 | -0.125 (0.8250) | -0.735 (0.0239 ✓) |
| B/mlp γ/Ω=0 | +0.528 (0.0239 ✓) | -0.082 (0.2900) |
| B/mlp γ/Ω=0.1 | +0.553 (0.0239 ✓) | -0.057 (0.8125) |
| D/linear | -0.169 (0.7139) | -0.779 (0.0239 ✓) |
| D/mlp | -0.136 (1.0000) | -0.745 (0.0239 ✓) |
| D-hybrid/hybrid | -0.033 (1.0000) | -0.643 (0.0239 ✓) |

#### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 1.008 | 1.008 | 0.012 | 0.012 | 5.987 | 5.989 | 0.001 | 0.001 |
| 0.3 | 0 | 1.008 | 1.008 | 0.012 | 0.012 | 5.948 | 5.989 | 0.001 | 0.001 |
| 1 | 0 | 1.022 | 1.008 | 1.094 | 0.012 | 4.235 | 5.989 | 0.035 | 0.001 |
| 3 | 0 | 1.005 | 1.008 | 0.034 | 0.012 | 4.473 | 5.989 | 0.003 | 0.001 |
| 10 | 0 | 1.018 | 1.008 | 0.444 | 0.012 | 4.925 | 5.989 | 0.018 | 0.001 |
| 30 | 0 | 1.019 | 1.008 | 0.459 | 0.012 | 5.003 | 5.989 | 0.020 | 0.001 |
| 100 | 0 | 1.010 | 1.008 | 0.174 | 0.012 | 5.074 | 5.989 | 0.012 | 0.001 |
| 0.1 | 0.1 | 1.008 | 1.008 | 0.012 | 0.012 | 5.987 | 5.989 | 0.001 | 0.001 |
| 0.3 | 0.1 | 1.008 | 1.008 | 0.012 | 0.012 | 5.950 | 5.989 | 0.001 | 0.001 |
| 1 | 0.1 | 1.020 | 1.008 | 0.982 | 0.012 | 4.237 | 5.989 | 0.032 | 0.001 |
| 3 | 0.1 | 1.004 | 1.008 | 0.025 | 0.012 | 4.299 | 5.989 | 0.002 | 0.001 |
| 10 | 0.1 | 1.017 | 1.008 | 0.401 | 0.012 | 4.942 | 5.989 | 0.016 | 0.001 |
| 30 | 0.1 | 1.018 | 1.008 | 0.427 | 0.012 | 4.987 | 5.989 | 0.018 | 0.001 |
| 100 | 0.1 | 1.011 | 1.008 | 0.206 | 0.012 | 4.912 | 5.989 | 0.011 | 0.001 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.82 | 14 | 6.00e-04 |
| linear | fisher_ratio | 0.98 | 14 | 1.00e-04 |
| linear | effective_rank | -0.74 | 14 | 0.0037 |
| linear | kernel_alignment | 0.97 | 14 | 1.00e-04 |
| mlp | distance_ratio | -0.10 | 14 | 0.7412 |
| mlp | fisher_ratio | -0.48 | 14 | 0.0860 |
| mlp | effective_rank | 0.85 | 14 | 3.00e-04 |
| mlp | kernel_alignment | -0.48 | 14 | 0.0827 |

### Iranian Churn, six atoms

Folds per row: [13].  Holm family: 98 comparisons at α = 0.05, first threshold α/m = 5.10e-04.

#### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 0.568 ± 0.048 | [0.539, 0.597] | 0.680 ± 0.064 | [0.641, 0.718] | 6 | 7 | 2.09 | 7.70 | 0.54 |
| A | linear | 0.3 | 0 | 13 | 0.563 ± 0.038 | [0.540, 0.586] | 0.680 ± 0.064 | [0.641, 0.719] | 6 | 7 | 2.07 | 7.70 | 0.45 |
| A | linear | 1 | 0 | 13 | 0.507 ± 0.048 | [0.478, 0.535] | 0.520 ± 0.048 | [0.491, 0.549] | 6 | 7 | 2.04 | 7.65 | 0.21 |
| A | linear | 3 | 0 | 13 | 0.564 ± 0.030 | [0.546, 0.582] | 0.679 ± 0.060 | [0.642, 0.715] | 6 | 7 | 2.04 | 7.60 | 0.40 |
| A | linear | 10 | 0 | 13 | 0.540 ± 0.064 | [0.501, 0.578] | 0.633 ± 0.069 | [0.592, 0.675] | 6 | 7 | 2.04 | 7.60 | 0.23 |
| A | linear | 30 | 0 | 13 | 0.557 ± 0.056 | [0.523, 0.591] | 0.656 ± 0.067 | [0.615, 0.697] | 6 | 7 | 2.05 | 7.63 | 0.27 |
| A | linear | 100 | 0 | 13 | 0.460 ± 0.070 | [0.418, 0.503] | 0.588 ± 0.052 | [0.556, 0.619] | 6 | 7 | 2.07 | 7.66 | 0.31 |
| A | linear | 0.1 | 0.1 | 13 | 0.576 ± 0.049 | [0.547, 0.606] | 0.671 ± 0.062 | [0.633, 0.708] | 6 | 7 | 39.40 | 147.48 | 0.45 |
| A | linear | 0.3 | 0.1 | 13 | 0.558 ± 0.039 | [0.534, 0.581] | 0.678 ± 0.064 | [0.640, 0.717] | 6 | 7 | 40.70 | 149.69 | 0.44 |
| A | linear | 1 | 0.1 | 13 | 0.481 ± 0.066 | [0.441, 0.521] | 0.531 ± 0.043 | [0.505, 0.557] | 6 | 7 | 39.28 | 144.69 | 0.24 |
| A | linear | 3 | 0.1 | 13 | 0.575 ± 0.036 | [0.553, 0.596] | 0.678 ± 0.060 | [0.642, 0.715] | 6 | 7 | 39.65 | 146.12 | 0.44 |
| A | linear | 10 | 0.1 | 13 | 0.545 ± 0.057 | [0.511, 0.580] | 0.639 ± 0.070 | [0.597, 0.681] | 6 | 7 | 39.39 | 145.01 | 0.31 |
| A | linear | 30 | 0.1 | 13 | 0.569 ± 0.053 | [0.537, 0.602] | 0.662 ± 0.068 | [0.621, 0.702] | 6 | 7 | 39.08 | 144.28 | 0.41 |
| A | linear | 100 | 0.1 | 13 | 0.487 ± 0.062 | [0.450, 0.524] | 0.596 ± 0.051 | [0.565, 0.627] | 6 | 7 | 39.41 | 145.79 | 0.41 |
| A | mlp | 0.1 | 0 | 13 | 0.655 ± 0.063 | [0.616, 0.693] | 0.812 ± 0.047 | [0.784, 0.840] | 6 | 65 | 2.09 | 7.70 | 0.83 |
| A | mlp | 0.3 | 0 | 13 | 0.650 ± 0.049 | [0.620, 0.680] | 0.801 ± 0.048 | [0.772, 0.830] | 6 | 65 | 2.07 | 7.70 | 0.56 |
| A | mlp | 1 | 0 | 13 | 0.588 ± 0.070 | [0.546, 0.630] | 0.748 ± 0.061 | [0.711, 0.784] | 6 | 65 | 2.04 | 7.65 | 0.50 |
| A | mlp | 3 | 0 | 13 | 0.645 ± 0.047 | [0.617, 0.674] | 0.775 ± 0.047 | [0.747, 0.803] | 6 | 65 | 2.04 | 7.60 | 0.91 |
| A | mlp | 10 | 0 | 13 | 0.679 ± 0.053 | [0.647, 0.711] | 0.821 ± 0.058 | [0.786, 0.856] | 6 | 65 | 2.04 | 7.60 | 0.96 |
| A | mlp | 30 | 0 | 13 | 0.669 ± 0.059 | [0.633, 0.705] | 0.811 ± 0.039 | [0.787, 0.835] | 6 | 65 | 2.05 | 7.63 | 0.72 |
| A | mlp | 100 | 0 | 13 | 0.602 ± 0.045 | [0.575, 0.630] | 0.752 ± 0.045 | [0.724, 0.779] | 6 | 65 | 2.07 | 7.66 | 0.73 |
| A | mlp | 0.1 | 0.1 | 13 | 0.668 ± 0.037 | [0.645, 0.691] | 0.818 ± 0.033 | [0.798, 0.838] | 6 | 65 | 39.40 | 147.48 | 0.70 |
| A | mlp | 0.3 | 0.1 | 13 | 0.651 ± 0.058 | [0.616, 0.686] | 0.801 ± 0.063 | [0.763, 0.839] | 6 | 65 | 40.70 | 149.69 | 0.69 |
| A | mlp | 1 | 0.1 | 13 | 0.583 ± 0.051 | [0.552, 0.614] | 0.755 ± 0.062 | [0.717, 0.793] | 6 | 65 | 39.28 | 144.69 | 0.49 |
| A | mlp | 3 | 0.1 | 13 | 0.651 ± 0.056 | [0.617, 0.685] | 0.775 ± 0.045 | [0.748, 0.803] | 6 | 65 | 39.65 | 146.12 | 0.92 |
| A | mlp | 10 | 0.1 | 13 | 0.670 ± 0.055 | [0.637, 0.703] | 0.812 ± 0.049 | [0.783, 0.842] | 6 | 65 | 39.39 | 145.01 | 1.03 |
| A | mlp | 30 | 0.1 | 13 | 0.661 ± 0.075 | [0.615, 0.706] | 0.799 ± 0.053 | [0.767, 0.831] | 6 | 65 | 39.08 | 144.28 | 0.80 |
| A | mlp | 100 | 0.1 | 13 | 0.634 ± 0.070 | [0.592, 0.676] | 0.781 ± 0.048 | [0.752, 0.810] | 6 | 65 | 39.41 | 145.79 | 0.70 |
| B | linear | – | 0 | 13 | 0.560 ± 0.067 | [0.519, 0.600] | 0.679 ± 0.058 | [0.644, 0.715] | 6 | 7 | 2.06 | 7.63 | 0.46 |
| B | linear | – | 0.1 | 13 | 0.560 ± 0.057 | [0.526, 0.594] | 0.677 ± 0.060 | [0.640, 0.713] | 6 | 7 | 40.59 | 149.34 | 0.51 |
| B | mlp | – | 0 | 13 | 0.660 ± 0.070 | [0.618, 0.702] | 0.811 ± 0.036 | [0.789, 0.833] | 6 | 65 | 2.06 | 7.63 | 1.02 |
| B | mlp | – | 0.1 | 13 | 0.647 ± 0.050 | [0.616, 0.677] | 0.808 ± 0.032 | [0.789, 0.827] | 6 | 65 | 40.59 | 149.34 | 0.72 |
| C | linear | – | – | 13 | 0.564 ± 0.051 | [0.533, 0.594] | 0.693 ± 0.052 | [0.661, 0.724] | 6 | 7 | 0.00 | 0.00 | 0.30 |
| C | mlp | – | – | 13 | 0.681 ± 0.072 | [0.638, 0.725] | 0.838 ± 0.046 | [0.810, 0.865] | 6 | 65 | 0.00 | 0.00 | 0.97 |
| D | linear | – | – | 13 | 0.208 ± 0.071 | [0.165, 0.251] | 0.273 ± 0.044 | [0.246, 0.299] | 6 | 7 | 0.05 | 0.19 | 0.33 |
| D | mlp | – | – | 13 | 0.343 ± 0.082 | [0.293, 0.392] | 0.444 ± 0.080 | [0.395, 0.492] | 6 | 65 | 0.05 | 0.19 | 0.93 |
| D-hybrid | hybrid | – | – | 13 | 0.548 ± 0.103 | [0.486, 0.610] | 0.679 ± 0.078 | [0.632, 0.726] | 6 | 43 | 0.00 | 0.00 | 20.98 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

#### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.008 (1.0000) | +0.016 (1.0000) |
| 0.3 | +0.003 (1.0000) | -0.002 (1.0000) |
| 1 | -0.053 (1.0000) | -0.079 (0.0549) |
| 3 | +0.005 (1.0000) | +0.015 (1.0000) |
| 10 | -0.020 (1.0000) | -0.015 (1.0000) |
| 30 | -0.002 (1.0000) | +0.010 (1.0000) |
| 100 | -0.099 (0.0410 ✓) | -0.073 (0.0891) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.006 (1.0000) | +0.021 (1.0000) |
| 0.3 | -0.010 (1.0000) | +0.004 (1.0000) |
| 1 | -0.072 (0.1042) | -0.064 (0.2598) |
| 3 | -0.015 (1.0000) | +0.004 (1.0000) |
| 10 | +0.019 (1.0000) | +0.023 (1.0000) |
| 30 | +0.009 (1.0000) | +0.014 (1.0000) |
| 100 | -0.058 (1.0000) | -0.013 (1.0000) |

#### Every arm against the classical baselines (MCC, paired by fold)

Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α).

Arm A, head `linear`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.004 (1.0000) | +0.013 (1.0000) |
| 0.3 | -0.001 (1.0000) | -0.006 (1.0000) |
| 1 | -0.057 (0.4351) | -0.083 (0.1416) |
| 3 | +0.001 (1.0000) | +0.011 (1.0000) |
| 10 | -0.024 (1.0000) | -0.019 (1.0000) |
| 30 | -0.006 (1.0000) | +0.006 (1.0000) |
| 100 | -0.103 (0.0549) | -0.077 (0.0891) |

Arm A, head `linear`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.113 (0.0891) | -0.105 (0.0891) |
| 0.3 | -0.118 (0.0239 ✓) | -0.124 (0.0239 ✓) |
| 1 | -0.175 (0.0239 ✓) | -0.200 (0.0239 ✓) |
| 3 | -0.117 (0.0410 ✓) | -0.107 (0.0410 ✓) |
| 10 | -0.142 (0.0410 ✓) | -0.136 (0.0410 ✓) |
| 30 | -0.124 (0.0410 ✓) | -0.112 (0.0410 ✓) |
| 100 | -0.221 (0.0239 ✓) | -0.194 (0.0239 ✓) |

Arm A, head `mlp`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.091 (0.0239 ✓) | +0.104 (0.0410 ✓) |
| 0.3 | +0.086 (0.0239 ✓) | +0.087 (0.1042) |
| 1 | +0.024 (1.0000) | +0.019 (1.0000) |
| 3 | +0.082 (0.0891) | +0.087 (0.0891) |
| 10 | +0.115 (0.0410 ✓) | +0.106 (0.0891) |
| 30 | +0.105 (0.0891) | +0.097 (0.1416) |
| 100 | +0.039 (1.0000) | +0.071 (0.5564) |

Arm A, head `mlp`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.027 (1.0000) | -0.013 (1.0000) |
| 0.3 | -0.031 (1.0000) | -0.030 (1.0000) |
| 1 | -0.093 (0.0239 ✓) | -0.098 (0.0239 ✓) |
| 3 | -0.036 (1.0000) | -0.030 (1.0000) |
| 10 | -0.002 (1.0000) | -0.011 (1.0000) |
| 30 | -0.012 (1.0000) | -0.021 (1.0000) |
| 100 | -0.079 (0.3357) | -0.047 (1.0000) |

The other arms:

| arm | against C/linear | against C/mlp |
|---|---|---|
| B/linear γ/Ω=0 | -0.004 (1.0000) | -0.121 (0.0891) |
| B/linear γ/Ω=0.1 | -0.004 (1.0000) | -0.121 (0.0891) |
| B/mlp γ/Ω=0 | +0.097 (0.1042) | -0.021 (1.0000) |
| B/mlp γ/Ω=0.1 | +0.083 (0.0891) | -0.034 (1.0000) |
| D/linear | -0.356 (0.0239 ✓) | -0.473 (0.0239 ✓) |
| D/mlp | -0.221 (0.0239 ✓) | -0.339 (0.0239 ✓) |
| D-hybrid/hybrid | -0.016 (1.0000) | -0.133 (0.0891) |

#### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 1.065 | 1.063 | 4.521 | 4.504 | 5.789 | 5.767 | 0.143 | 0.145 |
| 0.3 | 0 | 1.074 | 1.063 | 4.468 | 4.504 | 5.771 | 5.767 | 0.140 | 0.145 |
| 1 | 0 | 1.136 | 1.063 | 1.818 | 4.504 | 4.108 | 5.767 | 0.112 | 0.145 |
| 3 | 0 | 1.127 | 1.063 | 3.946 | 4.504 | 4.330 | 5.767 | 0.154 | 0.145 |
| 10 | 0 | 1.099 | 1.063 | 3.314 | 4.504 | 4.704 | 5.767 | 0.164 | 0.145 |
| 30 | 0 | 1.084 | 1.063 | 3.662 | 4.504 | 4.758 | 5.767 | 0.162 | 0.145 |
| 100 | 0 | 1.014 | 1.063 | 2.238 | 4.504 | 5.128 | 5.767 | 0.090 | 0.145 |
| 0.1 | 0.1 | 1.066 | 1.064 | 4.543 | 4.530 | 5.791 | 5.771 | 0.143 | 0.145 |
| 0.3 | 0.1 | 1.075 | 1.064 | 4.488 | 4.530 | 5.773 | 5.771 | 0.141 | 0.145 |
| 1 | 0.1 | 1.136 | 1.064 | 1.966 | 4.530 | 4.110 | 5.771 | 0.114 | 0.145 |
| 3 | 0.1 | 1.123 | 1.064 | 3.943 | 4.530 | 4.173 | 5.771 | 0.151 | 0.145 |
| 10 | 0.1 | 1.095 | 1.064 | 3.443 | 4.530 | 4.705 | 5.771 | 0.163 | 0.145 |
| 30 | 0.1 | 1.081 | 1.064 | 3.764 | 4.530 | 4.743 | 5.771 | 0.161 | 0.145 |
| 100 | 0.1 | 1.017 | 1.064 | 2.425 | 4.530 | 4.964 | 5.771 | 0.092 | 0.145 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | -0.04 | 14 | 0.9003 |
| linear | fisher_ratio | 0.84 | 14 | 6.00e-04 |
| linear | effective_rank | 0.31 | 14 | 0.2805 |
| linear | kernel_alignment | 0.45 | 14 | 0.1114 |
| mlp | distance_ratio | -0.16 | 14 | 0.5978 |
| mlp | fisher_ratio | 0.42 | 14 | 0.1279 |
| mlp | effective_rank | 0.27 | 14 | 0.3603 |
| mlp | kernel_alignment | 0.79 | 14 | 8.00e-04 |

### Iranian Churn, six atoms against four

Paired by fold: `docs/results/rydberg_array_size_churn_n6.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 65 comparisons at α = 0.05, first threshold α/m = 7.69e-04; its own, apart from the family of each file's summary.

Rows of one file only, not compared: in `docs/results/rydberg_array_size_churn_n6.jsonl.xz` none, in `docs/results/rydberg_features_benchmark.jsonl.xz` 32 (A/linear chain V/Ω=0.1 γ/Ω=1, A/linear chain V/Ω=0.3 γ/Ω=1, A/linear chain V/Ω=1 γ/Ω=1, A/linear chain V/Ω=3 γ/Ω=1, A/linear chain V/Ω=10 γ/Ω=1, A/linear chain V/Ω=30 γ/Ω=1, A/linear chain V/Ω=100 γ/Ω=1, A/linear chain V/Ω=0.1 γ/Ω=10, A/linear chain V/Ω=0.3 γ/Ω=10, A/linear chain V/Ω=1 γ/Ω=10, A/linear chain V/Ω=3 γ/Ω=10, A/linear chain V/Ω=10 γ/Ω=10, A/linear chain V/Ω=30 γ/Ω=10, A/linear chain V/Ω=100 γ/Ω=10, A/mlp chain V/Ω=0.1 γ/Ω=1, A/mlp chain V/Ω=0.3 γ/Ω=1, A/mlp chain V/Ω=1 γ/Ω=1, A/mlp chain V/Ω=3 γ/Ω=1, A/mlp chain V/Ω=10 γ/Ω=1, A/mlp chain V/Ω=30 γ/Ω=1, A/mlp chain V/Ω=100 γ/Ω=1, A/mlp chain V/Ω=0.1 γ/Ω=10, A/mlp chain V/Ω=0.3 γ/Ω=10, A/mlp chain V/Ω=1 γ/Ω=10, A/mlp chain V/Ω=3 γ/Ω=10, A/mlp chain V/Ω=10 γ/Ω=10, A/mlp chain V/Ω=30 γ/Ω=10, A/mlp chain V/Ω=100 γ/Ω=10, B/linear γ/Ω=1, B/linear γ/Ω=10, B/mlp γ/Ω=1, B/mlp γ/Ω=10).

#### Every row: `docs/results/rydberg_array_size_churn_n6.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_array_size_churn_n6.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=0.1 γ/Ω=0 | 13 | +0.005 | 13 | 1.0000 | 2.44e-04 | 1.0000 | -0.01 |
| A/linear chain V/Ω=0.3 γ/Ω=0 | 13 | +0.012 | 13 | 0.4973 | 2.44e-04 | 1.0000 | +0.23 |
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.129 | 13 | 4.88e-04 | 2.44e-04 | 0.0278 **✓** | +0.98 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.070 | 13 | 4.88e-04 | 2.44e-04 | 0.0278 **✓** | +0.98 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.032 | 13 | 0.0803 | 2.44e-04 | 1.0000 | +0.56 |
| A/linear chain V/Ω=30 γ/Ω=0 | 13 | +0.023 | 13 | 0.0681 | 2.44e-04 | 1.0000 | +0.58 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | -0.012 | 13 | 0.5879 | 2.44e-04 | 1.0000 | -0.19 |
| A/linear chain V/Ω=0.1 γ/Ω=0.1 | 13 | +0.015 | 13 | 0.2734 | 2.44e-04 | 1.0000 | +0.36 |
| A/linear chain V/Ω=0.3 γ/Ω=0.1 | 13 | +0.011 | 13 | 0.4143 | 2.44e-04 | 1.0000 | +0.27 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.101 | 13 | 0.0034 | 2.44e-04 | 0.1606 | +0.87 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.073 | 13 | 0.0017 | 2.44e-04 | 0.0889 | +0.91 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.029 | 13 | 0.0479 | 2.44e-04 | 1.0000 | +0.63 |
| A/linear chain V/Ω=30 γ/Ω=0.1 | 13 | +0.025 | 13 | 0.0398 | 2.44e-04 | 1.0000 | +0.65 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.018 | 13 | 1.0000 | 2.44e-04 | 1.0000 | -0.01 |
| A/mlp chain V/Ω=0.1 γ/Ω=0 | 13 | +0.112 | 13 | 4.88e-04 | 2.44e-04 | 0.0278 **✓** | +0.98 |
| A/mlp chain V/Ω=0.3 γ/Ω=0 | 13 | +0.118 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | +0.073 | 13 | 0.0017 | 2.44e-04 | 0.0889 | +0.91 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.072 | 13 | 7.32e-04 | 2.44e-04 | 0.0388 **✓** | +0.96 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.113 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| A/mlp chain V/Ω=30 γ/Ω=0 | 13 | +0.071 | 13 | 0.0081 | 2.44e-04 | 0.3545 | +0.80 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.066 | 13 | 0.0024 | 2.44e-04 | 0.1172 | +0.89 |
| A/mlp chain V/Ω=0.1 γ/Ω=0.1 | 13 | +0.125 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| A/mlp chain V/Ω=0.3 γ/Ω=0.1 | 13 | +0.115 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.081 | 13 | 0.0017 | 2.44e-04 | 0.0889 | +0.91 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.072 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.120 | 13 | 4.88e-04 | 2.44e-04 | 0.0278 **✓** | +0.98 |
| A/mlp chain V/Ω=30 γ/Ω=0.1 | 13 | +0.083 | 13 | 0.0061 | 2.44e-04 | 0.2808 | +0.82 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.108 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| B/linear γ/Ω=0 | 13 | +0.002 | 13 | 0.9460 | 2.44e-04 | 1.0000 | +0.03 |
| B/linear γ/Ω=0.1 | 13 | +0.001 | 13 | 0.8926 | 2.44e-04 | 1.0000 | -0.05 |
| B/mlp γ/Ω=0 | 13 | +0.092 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| B/mlp γ/Ω=0.1 | 13 | +0.117 | 13 | 2.44e-04 | 2.44e-04 | 0.0159 **✓** | +1.00 |
| C/linear | 13 | -0.010 | 13 | 0.6355 | 2.44e-04 | 1.0000 | -0.16 |
| C/mlp | 13 | +0.050 | 13 | 0.0061 | 2.44e-04 | 0.2808 | +0.82 |
| D/linear | 13 | -0.042 | 13 | 0.2163 | 2.44e-04 | 1.0000 | -0.41 |
| D/mlp | 13 | +0.004 | 13 | 0.9460 | 2.44e-04 | 1.0000 | +0.03 |
| D-hybrid/hybrid | 13 | +0.055 | 13 | 0.0479 | 2.44e-04 | 1.0000 | +0.63 |

#### A − B: `docs/results/rydberg_array_size_churn_n6.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_array_size_churn_n6.jsonl.xz`) − (A − B in `docs/results/rydberg_features_benchmark.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.003 (1.0000) | +0.014 (1.0000) |
| 0.3 | +0.010 (1.0000) | +0.010 (1.0000) |
| 1 | +0.127 (0.0889) | +0.100 (1.0000) |
| 3 | +0.068 (0.4514) | +0.071 (0.5640) |
| 10 | +0.030 (1.0000) | +0.028 (1.0000) |
| 30 | +0.021 (1.0000) | +0.024 (1.0000) |
| 100 | -0.014 (1.0000) | +0.017 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.020 (1.0000) | +0.008 (1.0000) |
| 0.3 | +0.026 (1.0000) | -0.002 (1.0000) |
| 1 | -0.019 (1.0000) | -0.036 (1.0000) |
| 3 | -0.020 (1.0000) | -0.045 (1.0000) |
| 10 | +0.021 (1.0000) | +0.003 (1.0000) |
| 30 | -0.021 (1.0000) | -0.034 (1.0000) |
| 100 | -0.026 (1.0000) | -0.010 (1.0000) |

### The positive control at four and at six atoms, side by side

Records, not a test: the two controls are different tasks on different rows (*Setup*). The
linear head's mean A − B of each file's own summary, with the folds A wins and loses (counted
from the lines; ties are neither). The four-atom values are those of #737's chain control,
equal to #502's; its Holm p-values are of #502's family of 190 and are not shown.

| V/Ω | γ/Ω | 4 atoms | 6 atoms |
|---|---|---|---|
| 0.1 | 0 | +0.052, 7 won, 5 lost | +0.015, 4 won, 1 lost |
| 0.3 | 0 | +0.139, 11 won, 2 lost | +0.051, 7 won, 4 lost |
| 1 | 0 | +0.376, 13 won | +0.339, 13 won |
| 3 | 0 | −0.023, 4 won, 9 lost | +0.064, 8 won, 4 lost |
| 10 | 0 | +0.202, 11 won, 2 lost | +0.253, 11 won, 1 lost |
| 30 | 0 | +0.287, 12 won, 1 lost | +0.261, 11 won, 2 lost |
| 100 | 0 | −0.041, 5 won, 8 lost | +0.079, 8 won, 4 lost |
| 0.1 | 0.1 | −0.020, 5 won, 5 lost | +0.029, 4 won, 2 lost |
| 0.3 | 0.1 | +0.121, 10 won, 3 lost | +0.033, 6 won, 4 lost |
| 1 | 0.1 | +0.360, 12 won, 1 lost | +0.316, 13 won |
| 3 | 0.1 | −0.011, 5 won, 8 lost | +0.088, 10 won, 3 lost |
| 10 | 0.1 | +0.189, 10 won, 3 lost | +0.224, 10 won, 3 lost |
| 30 | 0.1 | +0.260, 11 won, 2 lost | +0.248, 12 won, 1 lost |
| 100 | 0.1 | +0.024, 6 won, 7 lost | +0.124, 10 won, 2 lost |

### What the results show

Everything below holds for a chain of six atoms against one of four, the ideal model, exact
features, `γ/Ω` 0 and 0.1, the stated tuning budget and these two datasets only. Each Holm p
is of its own family: 98 for each file's own summary, 65 for six atoms against four on
Iranian Churn.

1. **On Iranian Churn six atoms change no A − B difference significantly** (the question,
   `[A₆ − B₆] − [A₄ − B₄]`). With the linear head the 14 differences lie between −0.014 and
   +0.127, with the MLP head between −0.045 and +0.026, and no Holm p is below 0.0889. The
   largest, +0.127 at `V/Ω = 1`, `γ = 0` (11 of 13 folds up; Holm 0.0889), is the cell of
   #502's one significant linear loss (−0.181): at six atoms the linear A − B there is −0.053
   (Holm 1.0000 in its own family), so the loss is smaller, but its change from four atoms is
   not significant. The MLP head's differences are within 0.045 of zero at every grid point.
2. **On Iranian Churn the interactions still add nothing a head could use at six atoms**
   (each file's A − B). The linear head's A − B lies between −0.099 and +0.016 over the 14
   grid points, with one Holm-significant cell, a loss: `V/Ω = 100`, `γ = 0`, −0.099 (12 of
   13 folds lost, Holm 0.0410). The MLP head's lies between −0.072 and +0.023, none
   significant. That is #502's result for Iranian Churn at four atoms (one significant gain
   and one significant loss among its 56, no gain above 0.053), here with no significant gain
   and one significant loss among 28.
3. **Six atoms raise the MLP rows on Iranian Churn, for A and B alike, and change the linear
   rows significantly at 2 of their 16** (the rows of the paired family). A/mlp gains +0.066
   to +0.125 over four atoms, significantly at 9 of its 14 grid points (Holm 0.0159 to 0.0388), and
   B/mlp +0.092 and +0.117 (Holm 0.0159 each). A/linear gains significantly at `V/Ω` 1 and 3
   with `γ = 0` (+0.129 and +0.070, Holm 0.0278 each), and elsewhere by −0.012 to +0.101
   (Holm ≥ 0.0889); B/linear changes by +0.002 and +0.001. Arm C, the inputs themselves,
   changes by −0.010 (linear) and +0.050 (MLP, Holm 0.2808). These rows mix the two added
   inputs with the larger heads (*Setup*); both arms get both, and A − B is what is left
   after them (item 1).
4. **On Iranian Churn no Rydberg row is above the MLP baseline, and A with the MLP head is
   above C/linear at 4 of 14 grid points.** C/mlp (MCC 0.681) is the best row of the
   table. No row of A or B is significantly above it; A/mlp is significantly below it at
   `V/Ω = 1` (−0.093 and −0.098, Holm 0.0239), and A/linear at 12 of its 14 grid points.
   Against C/linear (0.564) A/mlp gains significantly at `V/Ω` 0.1 (both rates), 0.3 and 10
   (`γ = 0`), +0.086 to +0.115 (Holm 0.0239 to 0.0410); B/mlp's +0.097 and +0.083 against
   C/linear are not significant (Holm 0.1042 and 0.0891). As in #502, a comparison of an MLP
   row with C/linear compares heads as well as features. No A/linear or B/linear row differs
   significantly from C/linear. At four atoms (#502) no row of A or B was significantly above
   either baseline.
5. **The positive control still detects the effect it is built for at six atoms.** At
   `V/Ω = 1` arm A with the linear head scores MCC 0.365 [0.317, 0.412] at `γ = 0`, against
   arm B's 0.026 [−0.040, 0.091]: A − B is +0.339, won in all 13 folds (exact p 2.44e-4, the
   design's floor; Holm 0.0239), and +0.316 at `γ/Ω = 0.1` (all 13 folds, Holm 0.0239).
   `V/Ω = 30`, `γ/Ω = 0.1` gains +0.248 (12 of 13 folds, Holm 0.0337); `V/Ω` 10 and 30 at
   `γ = 0` gain +0.253 and +0.261, not significant (Holm 0.0601 and 0.0952). B's linear
   head stays near its floor at both rates (MCC 0.026, equal at `γ/Ω` 0 and 0.1 in all 13
   folds), and B's Fisher ratio at its no-information level (0.012), while A's reaches 1.094
   at `V/Ω = 1`. At both sizes the largest gains are at `V/Ω` 1, 10 and 30 (+0.189 to +0.376
   at four atoms, +0.224 to +0.339 at six; the side-by-side table). At 3 and 100, where four
   atoms gained nothing (−0.041 to +0.024), six atoms gain +0.064 to +0.124, none of it
   significant (Holm ≥ 0.7139). So the Iranian Churn results above are null results about
   that dataset, with a pipeline that detects an effect at six atoms where one is built in.
6. **The control's MLP head loses against B at six atoms as at four.** A − B with the MLP head
   is significantly negative at `V/Ω` 1, 3 and 100 at both rates (−0.287 to −0.354, Holm
   0.0239 to 0.0254), never significantly positive; at four atoms it was at `V/Ω` 3 and 100
   (#502). The MLP can form the label's products
   from B's features itself, so this is no check of the pipeline (#502).
7. **Weak dephasing moves A − B by at most 0.046.** In each of the 28 pairs of A − B cells of
   the two files (dataset, head, `V/Ω`), the value at `γ/Ω = 0.1` lies within 0.046 of that at
   `γ = 0` (0.0454 at most, before rounding), as #502 found at four atoms (within 0.072
   and 0.043 there, PR #924's Decision).
8. **Mechanism.** On the control the linear head's A − B moves with the Fisher ratio's
   (ρ = 0.98) and the kernel alignment's (ρ = 0.97), the MLP head's with the effective
   rank's (ρ = 0.85); on Iranian Churn the linear head's with the Fisher ratio's (ρ = 0.84)
   and the MLP head's with the kernel alignment's (ρ = 0.79), each with permutation p ≤
   8.00e-04. These are over 14 dependent grid points and not corrected, so they rank the
   measures and test nothing.
9. **Cost.** Arm A's matrix of a fold took about 0.28 s on the control and 2.05 s on Iranian
   Churn at `γ = 0`, and 7.3 s and 39.1 to 40.7 s at `γ/Ω = 0.1`, against 0.02 s, 0.14 s,
   0.09 to 0.13 s and 2.05 to 2.09 s at four atoms (#502). Counting the tuning folds' matrices
   (`total feature s`), a dephased grid point of Iranian Churn cost about 145 s per fold,
   the largest part of the run.

## Limits

Any result of this run carries #502's *Limits* (one chain, one pulse, the two-level
approximation, the dephasing model, exact readout, the datasets, the fold intervals), and in
addition:

- **Six atoms, not eight, and two sizes are not a trend.** Eight atoms were timed and not run
  (*Cost*). Four against six cannot show how A − B depends on `N`, only whether it changed
  between them. Arm A is still a classical simulation of a 64-dimensional state (a
  `64 × 64` density matrix), so nothing here bears on computational advantage.
- **More atoms come with more inputs and larger heads.** On Iranian Churn the six-atom run
  adds principal components 5 and 6, on atoms 4 and 5, and its heads have 7 and 65
  parameters against 5 and 49 (*Setup*), under the same tuning budget in trials. Arm B gets
  the same inputs and heads, so A − B removes what they do alike to both arms, but the
  difference of differences does not separate "more atoms interacting" from "interactions
  among more inputs".
- **The positive control is another task at six atoms.** Its data, label and folds change
  with `N` (*Setup*), so the four- and six-atom controls are not paired, and the side-by-side
  table is a record. Each control is a check of the pipeline at its own size.
- **The four-atom lines come from another environment.** #502 ran on Python 3.13.15 and
  torch 2.14.1. In this environment 11 of #502's 793 Iranian Churn lines come out otherwise,
  all MLP heads ([the trained-pulse note](rydberg-trained-pulses-benchmark.md), *Setup*). As a
  check, the paired comparison was also run against that run's own four-atom lines, computed
  in this environment at the same commit (`rydberg_trained_pulses_churn.jsonl.xz` of
  [the trained-pulse note](rydberg-trained-pulses-benchmark.md), #924): every Holm-adjusted p
  and every ✓ of the 65 comparisons is the same, and the means differ by at most 0.002, all in
  MLP rows and MLP A − B cells.
- **Three families.** The Holm correction controls the error within each family as printed
  (98, 98 and 65), not across them, and a ✓ of one is not set against one of another or of
  #502's family of 190.
- **`γ/Ω` 0 and 0.1 only.** #502's stress rates 1 and 10 were not run, so their four-atom
  rows are rows of one file only.
- **Not tried:** eight atoms or more (the dense Hamiltonian stops at `MAX_ATOMS = 10`), another
  geometry at six atoms, the trained arms, more tuning trials for the larger heads, shots or
  device settings.
