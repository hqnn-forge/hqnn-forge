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
which with the six-atom run is also above it (*Cost*). So eight atoms were not run.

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
      head, grid point and fold (61 of 61 on the fold of *Cost*; the full run in *Results*).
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
  3.13.15 and torch 2.14.1. The environment of the trained-pulse run (PR #924, at the same
  commit) gives #502's four-atom lines on Iranian Churn except 11 MLP-head lines, in folds 1,
  6, 8 and 11, which differ by −0.036 to +0.023 in MCC; every linear-head line there is
  equal. So in the paired comparison with four atoms an MLP row's difference can hold a
  part of the environment in those folds, and a linear row's cannot (*Limits*).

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
  `lr` ∈ {0.01, 0.05}, which no option sets), as in PR #924.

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

  At four atoms the first two took 82.3 s and 514.3 s (PR #924, *Cost*, R1). Most of the time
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

The run is in progress; this section follows when it ends.
