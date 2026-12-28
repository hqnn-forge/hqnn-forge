# Does training the pulse add anything a head can use?

The run of [the Rydberg features benchmark](rydberg-features-benchmark.md) (#502) repeated with
the trained analog arms `A-hybrid` and `B-hybrid` of #891 (#900, built on
`HybridBinaryClassifier` since #902/#908), behind #918. The published notes measure what a
*fixed* pulse's interaction-induced mixing adds (A − B). This note asks two more questions:
does training the pulse change a fixed map's score (`A-hybrid − A`), and does training change
what the interactions add (`A-hybrid − B-hybrid` beside A − B)? It reports records, intervals
and Holm-corrected paired tests, as #502's note does, and the reader is assumed to know that
note. It makes no claim of advantage.

**Timed first, then run in a narrowed scope.** #918 asks for the timing first. The run it
specifies would take about 530 to 880 hours of this machine (*Cost*), more than 98 % of it
the two trained arms at `γ/Ω = 0.1`. The Decision on PR #924 ran the part that fits the
budget of about 10 hours of these runs (#821): arms A to D at `γ/Ω` 0 and 0.1 and the
trained arms **at `γ/Ω = 0` only** (*Scope*). The trained arms under dephasing are #926. The
run took 8.1 hours. In short, within the limits stated below:

- **Positive control:** training the pulse changed no cell significantly. The interactions
  added nothing significant to a trained pulse either, although `A-hybrid − B-hybrid` was
  +0.273 to +0.453 at every `V/Ω ≥ 1`, won in 10 to 12 of 13 folds.
- **Iranian Churn:** training the pulse gained at `V/Ω` 1 and 100 (+0.187 and +0.082, won in
  all 13 folds). These are the two `V/Ω` where the fixed pulse's linear head scores lowest.
  The interactions still added nothing a head could use (`A-hybrid − B-hybrid` between
  −0.013 and +0.009).
- **Cost in parameters:** per 1,000 parameters the trained arms score below arm A's linear
  head at 12 of the 14 grid points (*What the results show*).

## Scope

- **Run:** all six arms on the chain of four atoms, the positive control and Iranian Churn,
  13 folds of #502, #502's `V/Ω` list, heads and tuning budget; arms A, B, C and D (with
  `D-hybrid`) at `γ/Ω` 0 and 0.1, as in #502's lines, and `A-hybrid` and `B-hybrid` at
  `γ/Ω = 0`.
- **Not run: the trained arms at `γ/Ω = 0.1`.** At today's speed they cost about 520 to 870
  hours (*Cost*): under dephasing the layer runs its circuit once per sample
  (`default.mixed` does not broadcast a density-matrix preparation), and batching it is a
  `feat:` change, #925. #926 runs them after it, with the same options, and adds their lines
  to this note's files.
- **Why the parts can be joined.** A line does not depend on which other `γ/Ω` its invocation
  runs: the same `--quick`-sized settings (`--v-over-omega 1 --n-steps 40 --hidden 4 --folds 4
  --max-folds 1 --validation-folds 4 --epochs 6 --batch-size 32 --patience 0 --trials 2
  --inner-folds 2 --samples 160`, all six arms) run with `--gamma-over-omega 0` and with
  `0 0.1` wrote the same 11 lines at `γ/Ω = 0`, equal in every field but `settings` and the
  measured seconds. So the two invocations per dataset of *Reproduce* are concatenated into
  one file, as #502's two datasets were, and #926's lines can be added to them.

## Setup

Everything not listed here is as in #502's *Setup*: model and units, encoding, readout, noise
model, heads, tuning budget, data, splits and seeds.

- **Script:** `examples/benchmark_rydberg_features.py` as of commit `1829b35`, which has the
  trained arms (#900) built on `HybridBinaryClassifier` (#908). Their settings (`K = 2`
  segments, `Ω_max = 2Ω`, `Δ_max = 2√3 Ω`, `δ_max = √3 Ω`, `τ = T/K`, inputs not
  standardised) are derived in the runner's docstring, *Trained pulses*. Untrained, the layer
  is arm A's map (arm B's for `B-hybrid`): its pulse starts at `Ω_k = Ω = Ω_max/2`, `Δ_k = 0`,
  `φ_k = 0`. `A-hybrid` is trained at every `V/Ω`; `B-hybrid`, like arm B, once per fold and
  reused at every other `V/Ω`.
- **The model of a trained arm:** the layer's `⟨Z_i⟩` read by a linear head,
  `z(x) = Σ_i w_i ⟨Z_i⟩ + b`, pulse and head trained together, with the same folds,
  validation splits, SMOTE rows, seeds and tuning budget (4 trials, 3 inner folds) as
  `D-hybrid`. The feature cache does not apply to it.
- **Comparability** (runner docstring, *Trained pulses*): `A-hybrid − B-hybrid` is like for
  like (the same model, `3K + N + 1` parameters, seeds and start, but for the interaction
  term). `A-hybrid − A/linear` is not: the trained arm has `3K` more parameters, reads
  unstandardised `⟨Z_i⟩` where arm A's head reads standardised `⟨n_i⟩`, and trains its map
  with its head.
- **Parameters.** `A-hybrid` and `B-hybrid` have `3K + N + 1 = 11` trainable parameters, the
  `3K = 6` of their pulse and the `N + 1 = 5` of their linear head (`n_parameters_split`),
  against 5 for the linear head of A, B, C and D, 49 for the MLP head and 29 for `D-hybrid`.
  *Results* reports MCC per 1,000 parameters beside MCC
  (`hqnn_forge.evaluation.parameter_efficiency` over each line's `n_parameters`). The count
  is of every trainable parameter, the published convention of `parameter_efficiency`: one
  of the pulse's 6, a common shift of the phases, cannot change an output (runner
  docstring, *Trained pulses*).
- **Trained pulses.** The lines record a model's class and config, not its trained weights.
  `examples/refit_trained_pulses.py` (this note's script, outside the library) refits a
  line's final model from its recorded rows, seeds and `hyperparameters`, with the runner's
  own `build_model` and `fit_and_score`, and reads `quantum_layer.pulse()`. A refit counts
  only if its `mcc`, `threshold` and `epochs` equal the line's. It refits `A-hybrid` at
  `V/Ω` 1 and 10, the two `V/Ω` #918 names (both hold significant A − B cells of #502), and
  `B-hybrid`, on every fold of both datasets.
- **Environment:** Python 3.14.7, hqnn-forge 0.1.0, PennyLane 0.45.1, pennylane-lightning
  0.45.0, torch 2.16.0, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, Linux 7.3.8 (glibc 2.44)
  on the laptop of #502 (one AMD Ryzen 7 250 CPU, 16 threads). #502 ran on Python 3.13.15 and
  torch 2.14.1.
- **Against the published lines.** Each A, B, C, D and `D-hybrid` line of this run was
  compared with the line of the same arm, head, grid point and fold: the positive control with
  #737's chain control, `rydberg_features_geometries_control_chain.jsonl.xz`, which equals
  #502's control line for line in `mcc`, `pr_auc` and `data_sha256`; Iranian Churn with
  #502's `rydberg_features_benchmark.jsonl.xz`.
    - **Rows and seeds:** all 1,586 lines (793 per dataset) are equal in `data_sha256`,
      `train_idx`, `val_idx`, `test_idx`, `seeds`, `n_parameters` and `feature_dim`, so fold
      `k` holds the same rows as fold `k` of the published lines.
    - **Positive control:** all 793 are equal in `mcc`, `epochs` and `hyperparameters`;
      `pr_auc` on 792 (the other differs by `1.1e-16`), `threshold` on 457 (the others by at
      most `3.0e-7`, float32 rounding).
    - **Iranian Churn:** 782 of 793 are equal in `mcc`, 789 in `epochs`, 790 in
      `hyperparameters`. **The 11 that differ in `mcc` are all MLP heads**: A/mlp at
      `V/Ω = 3` (fold 1) and 10 (fold 1) with `γ = 0` and at `V/Ω = 0.1`, `γ/Ω = 0.1`
      (fold 8), B/mlp at `γ/Ω = 0.1` (fold 6, one line per `V/Ω`, so 7 lines), and D/mlp
      (fold 11), by `−0.036` to `+0.023`; one more A/mlp line (`V/Ω = 3`, `γ = 0`, fold 2)
      differs in `epochs` and `hyperparameters` but not in `mcc`. Every linear-head line is
      equal, and the separation measures, computed on the features, agree with #502's
      within a relative `5e-12` on every A, B and D line, so the features are the same; the
      difference is in the MLP head's training. A rerun of folds 0 and 1 at `V/Ω = 3`,
      `γ = 0` in this environment (`--arms A B`) gave all 8 lines equal to this run's, the
      A/mlp line of fold 1 included, so it is not one between two runs here. Nor is it one
      of the code since #502: for the review, #502's own commit `2024e49` was rerun with the
      same options in this environment, and its 8 lines equal this run's too (that A/mlp
      line 0.533, #502's 0.569). So it is one of the environment, which
      `docs/methodology.md` (*Reproducibility*) says can change results. Which part of it
      was not isolated: against #502, this run has torch 2.16.0 against 2.14.1, Python 3.14.7
      against 3.13.15, and another kernel and glibc; #737's 13 Iranian Churn folds, on torch
      2.15.0 and Python 3.13.15, equal #502's in `mcc` on all 1,521 chain lines. The tables
      below are this run's lines; where they differ from #502's note, it is in the A/mlp,
      B/mlp and D/mlp rows of Iranian Churn.

### Statistics

As in #502: the exact two-sided Wilcoxon signed-rank test on test MCC over the outer folds,
Holm's correction at α = 0.05 with all comparisons of one dataset in one family, and 95 %
t-intervals over the folds.

- **The family of this run,** per dataset, as `examples/summarise_rydberg_benchmark.py`
  counts and prints it (`Holm family: 128 comparisons`):
    - A against B per head and grid point: 2 × 14 = 28;
    - every arm row against each of the two classical baselines: A 2 × 14 = 28, B 2 × 2 = 4,
      D 2, `D-hybrid` 1, `A-hybrid` 7, `B-hybrid` 1 (keyed by `γ/Ω` alone, as B), so
      43 × 2 = 86;
    - the two trained comparisons of *Trained pulses*, `A-hybrid − A/linear` and
      `A-hybrid − B-hybrid`, 7 each: 14;
    - m = 28 + 86 + 14 = **128**.
- **Why 13 folds suffice.** Holm's first threshold is `α/m = 0.05/128 = 3.91e-4`. The
  smallest exact two-sided p-value over `n` untied folds is `2/2^n`: `2/4096 = 4.88e-4` at 12
  folds, above it, and `2/8192 = 2.44e-4` at 13, below it. So a comparison won or lost in all
  13 folds has Holm-adjusted p at most `128 · 2.44e-4 = 0.0312` and can be significant; the
  next possible p, `4/8192 = 4.88e-4` (12 of 13 folds, the other one the smallest
  difference), adjusts to at most `128 · 4.88e-4 = 0.0625`, and to less once enough
  comparisons have been rejected before it, since Holm's `i`-th multiplier is `m − i + 1`.
  In this run 49 of the positive control's 52 Holm-significant comparisons are won or lost in
  all 13 folds, and the other 3, each won or lost in 12 of 13, come after them and adjust to
  `79 · 4.88e-4 = 0.0386` (the linear A − B at `V/Ω = 1`, `γ/Ω = 0.1`, and A/linear against
  C/linear and against C/mlp at `V/Ω = 1`, `γ/Ω = 0`); all 22 of Iranian Churn's are won or
  lost in all 13 folds. The run as specified has m = 158 (the summariser on a two-fold run of
  the whole grid), `α/m = 3.16e-4`, also above the 13-fold floor (at most `0.0386`), so #926
  needs no more folds either. The 15 folds of #746 were for a family of 526, whose
  `α/m = 9.51e-5` lies below that floor.
- **Reading rules:**
    - A cell is called significant only at Holm p ≤ 0.05 in this run's family of its
      dataset, as printed. When #926 adds its lines, each family grows to 158, and a ✓ here
      is not one of that family.
    - The 95 % t-intervals over the folds are a guide to the fold spread, not a test (#502's
      *Statistics*). The separation measures and their rank correlations are printed by the
      summary and are not corrected for multiplicity. Fold counts of wins, MCC per 1,000
      parameters and the trained pulses are records, not tests.
    - No option was changed and no run repeated after the results were seen.
    - No statement about computational or quantum advantage; a result where training adds
      nothing is reported as it is.

### Reproduce

```bash
run="uv run --frozen --all-extras python examples/benchmark_rydberg_features.py"
fixed="--folds 13 --no-cache --arms A B C D --gamma-over-omega 0 0.1"
trained="--folds 13 --no-cache --arms A-hybrid B-hybrid --gamma-over-omega 0"
churn="--dataset iranian-churn --data-path data/raw --download"
$run --dataset positive-control $fixed --out control-fixed.jsonl
$run --dataset positive-control $trained --out control-trained.jsonl
$run $churn $fixed --out churn-fixed.jsonl
$run $churn $trained --out churn-trained.jsonl
d=docs/results/rydberg_trained_pulses
for ds in control churn; do
    cat $ds-fixed.jsonl $ds-trained.jsonl | xz -9e -c > ${d}_$ds.jsonl.xz
done
s="uv run --frozen --all-extras python examples/summarise_rydberg_benchmark.py"
$s ${d}_control.jsonl.xz
$s ${d}_churn.jsonl.xz
r="uv run --frozen --all-extras python examples/refit_trained_pulses.py"
$r refit ${d}_control.jsonl.xz ${d}_churn.jsonl.xz --v-over-omega 1 10 \
    --data-path data/raw --out ${d}_refits.jsonl
$r tables ${d}_control.jsonl.xz ${d}_churn.jsonl.xz --pulses ${d}_refits.jsonl
```

The four runs are run one at a time. `--no-cache` computes every feature anew; the arms
`A-hybrid` and `B-hybrid` never use the cache. The deferred part (#926) is
`--folds 13 --no-cache --arms A-hybrid B-hybrid --gamma-over-omega 0.1` on both datasets,
its lines appended to the two files.

## Cost

Measured on the laptop of *Setup*, one run at a time, at commit `1829b35`, wall time by
`/usr/bin/time`, every run with `--no-cache`, before the run was chosen.

- **`--quick`** (one fold of 4, `V/Ω = 1`, 40 steps, 160 samples, 6 epochs, 2 trials on 2
  tuning folds). `--quick` fixes its own `γ/Ω = 0.1`, so `γ/Ω = 0` was timed with the same
  settings spelled out (`--v-over-omega 1 --gamma-over-omega 0 --n-steps 40 --hidden 4 --folds 4
  --max-folds 1 --validation-folds 4 --epochs 6 --batch-size 32 --patience 0 --trials 2
  --inner-folds 2 --samples 160`), whose search space is the default one (`--quick`'s is
  `lr` ∈ {0.01, 0.05}, which no option sets):

    | run | arms A–D | all six arms |
    |---|---|---|
    | `--quick` (`γ/Ω = 0.1`) | 4.4 s | 39.4 s |
    | the same settings spelled out, `γ/Ω = 0.1` | – | 34.2 s |
    | the same settings spelled out, `γ/Ω = 0` | 4.0 s | 4.9 s |

  With dephasing each trained arm took 3.2 to 3.5 s of final fit and 11 to 12 s of tuning, as
  #900 measured; without, 0.08 s and 0.33 s. `--quick` has 160 samples, 6 epochs and 2
  trials where the run has 600 or 3,150 samples, at most 100 epochs and 4 trials, so the
  full settings were timed too.
- **One epoch of the final fit at full settings** (`--folds 13 --max-folds 1 --v-over-omega 1
  --arms A-hybrid --trials 0 --patience 0`, `--epochs 1` and `3`, the difference halved), at
  the default batch size of 64:

    | dataset (training and validation rows) | `γ/Ω = 0` | `γ/Ω = 0.1` | ratio |
    |---|---|---|---|
    | positive control (450 + 112) | 0.064 s | 7.17 s | 112 |
    | Iranian Churn (3,920 + 582) | 0.49 s | 64.3 s | 130 |

  Under dephasing that is 13 to 14 ms per row and epoch, on both datasets.
- **One fold at full settings,** `--folds 13 --max-folds 1` with the options of *Reproduce*:

    | run | positive control | Iranian Churn |
    |---|---|---|
    | R1: arms A–D, `γ/Ω` 0 and 0.1, every `V/Ω` | 82.3 s | 514.3 s |
    | R2: `A-hybrid` and `B-hybrid`, `γ/Ω = 0`, every `V/Ω` | 224.6 s | 1,575.3 s |
    | R3: `A-hybrid`, `V/Ω = 1`, `γ/Ω = 0.1` only | 4,622.5 s | not run |

  R2 has 8 trained models per fold (7 of `A-hybrid`, 1 of `B-hybrid`), which recorded 221.7 s
  (control) and 1,568.9 s (Iranian Churn) of training and tuning. R3's one model recorded
  342.2 s of final fit (48 epochs) and 4,277.3 s of tuning; the same cell at `γ/Ω = 0` in R2
  recorded 4.1 s and 53.3 s (46 epochs, the same chosen `lr = 0.03`, batch size 32), so
  dephasing multiplied that cell's cost by **80.5**. Iranian Churn at `γ/Ω = 0.1` was estimated,
  not run: one fold of it comes to about 35 to 57 hours (below).
- **Estimate of the run as specified,** 13 folds:

    | part | positive control | Iranian Churn |
    |---|---|---|
    | arms A–D (R1 × 13) | 0.30 h | 1.86 h |
    | trained arms, `γ/Ω = 0` (R2 × 13) | 0.81 h | 5.69 h |
    | trained arms, `γ/Ω = 0.1` | 64 to 133 h | 456 to 738 h |
    | total | 65 to 134 h | 464 to 745 h |

  **About 530 to 880 hours of this machine in all, 22 to 37 days,** of which 8.7 hours are
  everything but the trained arms at `γ/Ω = 0.1`. The `γ/Ω = 0.1` rows scale R2's trained
  cost by a factor: on the control from 80.5 (R3's ratio, applied to every grid point) to
  R3's own cost at each of the 8 trained grid points (`4,622.5 s · 8`, as if every point
  cost what `V/Ω = 1` did, the costliest point of R2's control fold); on Iranian Churn from
  80.5 to 130, its per-epoch ratio above. The trained arms' epochs and chosen learning rates
  vary with the grid point (11 to 59 epochs in R2), so the spread is not an interval.
- **Where the dephased cost is.** With `γ > 0` the layer's `qlayer` runs its QNode once per
  sample (`hqnn_forge/encoding/analog_rydberg.py`, `_SampleBySampleTorchLayer`). On one batch
  of 64 rows of `A-hybrid`'s layer at `V/Ω = 1`, `γ/Ω = 0.1`, forward and backward took
  0.770 s that way and 0.074 s through the layer's batched `density_matrices` with the
  readout in torch, the two `⟨Z_i⟩` within `2.9e-8`: one batch, not a training timing (#925).

## Results

- **Raw results:** two files in `docs/results/`, the runner's exact JSONL, xz-compressed,
  each the concatenation of its dataset's two runs: `rydberg_trained_pulses_control.jsonl.xz`
  and `rydberg_trained_pulses_churn.jsonl.xz`, 975 lines each (13 folds × 61 lines of arms
  A to D, then 13 × 14 of the trained arms, 6 of them reused `B-hybrid` lines per fold),
  written by the commands of *Reproduce* at commit `70269f1` (the code of `1829b35`; that
  commit added this page and its nav entry only). The refits are
  `docs/results/rydberg_trained_pulses_refits.jsonl`, 78 lines, written by the
  script's `refit`. The published files are unchanged.
- **Deviations:** the scope is that of the Decision on PR #924, chosen before the run
  (*Scope*). Iranian Churn was read from an existing local copy of `Customer Churn.csv`, so
  without `--download`; its lines record the `data_sha256` of #502's lines. Every run used
  the options of *Reproduce* and none was repeated. While the trained Iranian Churn run was
  going, the 74 s rerun of *Setup* (folds 0 and 1 at `V/Ω = 3`) ran beside it, during its
  fold 0, whose recorded seconds can be raised by it (1,604.8 s of training and tuning of the
  trained arms, against 1,197.7 to 2,044.7 s in the other 12 folds); nothing else ran beside
  a run.
- **Run time,** wall time by `/usr/bin/time`: positive control 866.4 s (arms A to D) and
  2,662.9 s (trained arms); Iranian Churn 5,995.9 s and 19,727.0 s. In all
  29,252.3 s, **8.1 hours**, against the estimate of 8.7.
- **The tables** are the output of `examples/summarise_rydberg_benchmark.py` on each file,
  unchanged except that each heading is moved down one level, and of
  `examples/refit_trained_pulses.py tables` on both files and the refits (*MCC per 1,000
  parameters* and the pulse tables), likewise; its heading *Trained pulses* is renamed
  *Trained pulses against the untrained start*, apart from the summariser's section of
  that name. Columns and marks are
  those of #502's note: `n` folds, the 95 % t-interval, `dim` and `params`, the seconds of
  feature simulation and of the final fit, and per comparison the mean MCC difference with
  its Holm-adjusted p-value (✓: at most α = 0.05 in the family of its dataset). In the pulse
  tables `Ω_k/Ω` and `Δ_k/Ω` are segment `k`'s amplitude and global detuning over the
  reference Ω, and `φ_2 − φ_1` the phase step between the two segments (the common phase
  does not reach the output); the bounds are `0 < Ω_k < 2Ω` and `|Δ_k| < 2√3 Ω`.

### Positive control

Folds per row: [13].  Holm family: 128 comparisons at α = 0.05, first threshold α/m = 3.91e-04.

#### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 0.187 ± 0.133 | [0.106, 0.267] | 0.557 ± 0.079 | [0.509, 0.605] | 4 | 5 | 0.02 | 0.06 | 0.06 |
| A | linear | 0.3 | 0 | 13 | 0.274 ± 0.138 | [0.191, 0.357] | 0.604 ± 0.070 | [0.562, 0.646] | 4 | 5 | 0.01 | 0.05 | 0.06 |
| A | linear | 1 | 0 | 13 | 0.511 ± 0.098 | [0.452, 0.570] | 0.845 ± 0.025 | [0.830, 0.860] | 4 | 5 | 0.01 | 0.06 | 0.06 |
| A | linear | 3 | 0 | 13 | 0.112 ± 0.150 | [0.022, 0.202] | 0.570 ± 0.084 | [0.519, 0.620] | 4 | 5 | 0.02 | 0.06 | 0.05 |
| A | linear | 10 | 0 | 13 | 0.337 ± 0.119 | [0.265, 0.409] | 0.737 ± 0.094 | [0.680, 0.794] | 4 | 5 | 0.01 | 0.05 | 0.05 |
| A | linear | 30 | 0 | 13 | 0.422 ± 0.130 | [0.344, 0.501] | 0.763 ± 0.075 | [0.718, 0.809] | 4 | 5 | 0.01 | 0.05 | 0.07 |
| A | linear | 100 | 0 | 13 | 0.095 ± 0.165 | [-0.005, 0.194] | 0.541 ± 0.054 | [0.509, 0.573] | 4 | 5 | 0.01 | 0.05 | 0.04 |
| A | linear | 0.1 | 0.1 | 13 | 0.108 ± 0.192 | [-0.008, 0.224] | 0.543 ± 0.091 | [0.488, 0.598] | 4 | 5 | 0.07 | 0.31 | 0.05 |
| A | linear | 0.3 | 0.1 | 13 | 0.250 ± 0.130 | [0.171, 0.328] | 0.600 ± 0.066 | [0.560, 0.640] | 4 | 5 | 0.07 | 0.30 | 0.06 |
| A | linear | 1 | 0.1 | 13 | 0.488 ± 0.083 | [0.438, 0.538] | 0.834 ± 0.040 | [0.810, 0.859] | 4 | 5 | 0.08 | 0.31 | 0.08 |
| A | linear | 3 | 0.1 | 13 | 0.117 ± 0.164 | [0.018, 0.216] | 0.567 ± 0.096 | [0.509, 0.625] | 4 | 5 | 0.08 | 0.31 | 0.05 |
| A | linear | 10 | 0.1 | 13 | 0.317 ± 0.136 | [0.235, 0.399] | 0.728 ± 0.092 | [0.672, 0.784] | 4 | 5 | 0.07 | 0.30 | 0.07 |
| A | linear | 30 | 0.1 | 13 | 0.388 ± 0.125 | [0.313, 0.464] | 0.760 ± 0.080 | [0.712, 0.809] | 4 | 5 | 0.07 | 0.30 | 0.07 |
| A | linear | 100 | 0.1 | 13 | 0.152 ± 0.165 | [0.053, 0.252] | 0.540 ± 0.070 | [0.498, 0.583] | 4 | 5 | 0.07 | 0.30 | 0.04 |
| A | mlp | 0.1 | 0 | 13 | 0.742 ± 0.091 | [0.687, 0.798] | 0.936 ± 0.049 | [0.906, 0.965] | 4 | 49 | 0.02 | 0.06 | 0.11 |
| A | mlp | 0.3 | 0 | 13 | 0.715 ± 0.098 | [0.655, 0.774] | 0.915 ± 0.056 | [0.882, 0.949] | 4 | 49 | 0.01 | 0.05 | 0.10 |
| A | mlp | 1 | 0 | 13 | 0.597 ± 0.120 | [0.525, 0.669] | 0.877 ± 0.045 | [0.849, 0.904] | 4 | 49 | 0.01 | 0.06 | 0.11 |
| A | mlp | 3 | 0 | 13 | 0.485 ± 0.124 | [0.410, 0.560] | 0.805 ± 0.067 | [0.764, 0.846] | 4 | 49 | 0.02 | 0.06 | 0.11 |
| A | mlp | 10 | 0 | 13 | 0.653 ± 0.072 | [0.609, 0.697] | 0.908 ± 0.040 | [0.884, 0.932] | 4 | 49 | 0.01 | 0.05 | 0.12 |
| A | mlp | 30 | 0 | 13 | 0.691 ± 0.090 | [0.637, 0.746] | 0.922 ± 0.043 | [0.896, 0.948] | 4 | 49 | 0.01 | 0.05 | 0.12 |
| A | mlp | 100 | 0 | 13 | 0.528 ± 0.123 | [0.454, 0.603] | 0.819 ± 0.067 | [0.778, 0.860] | 4 | 49 | 0.01 | 0.05 | 0.14 |
| A | mlp | 0.1 | 0.1 | 13 | 0.751 ± 0.101 | [0.690, 0.812] | 0.934 ± 0.052 | [0.903, 0.966] | 4 | 49 | 0.07 | 0.31 | 0.10 |
| A | mlp | 0.3 | 0.1 | 13 | 0.675 ± 0.111 | [0.608, 0.742] | 0.918 ± 0.055 | [0.884, 0.951] | 4 | 49 | 0.07 | 0.30 | 0.10 |
| A | mlp | 1 | 0.1 | 13 | 0.584 ± 0.109 | [0.518, 0.650] | 0.862 ± 0.055 | [0.829, 0.895] | 4 | 49 | 0.08 | 0.31 | 0.12 |
| A | mlp | 3 | 0.1 | 13 | 0.480 ± 0.184 | [0.368, 0.591] | 0.781 ± 0.081 | [0.733, 0.830] | 4 | 49 | 0.08 | 0.31 | 0.10 |
| A | mlp | 10 | 0.1 | 13 | 0.669 ± 0.129 | [0.591, 0.746] | 0.917 ± 0.035 | [0.895, 0.938] | 4 | 49 | 0.07 | 0.30 | 0.12 |
| A | mlp | 30 | 0.1 | 13 | 0.698 ± 0.096 | [0.640, 0.755] | 0.927 ± 0.040 | [0.903, 0.951] | 4 | 49 | 0.07 | 0.30 | 0.13 |
| A | mlp | 100 | 0.1 | 13 | 0.531 ± 0.123 | [0.456, 0.605] | 0.823 ± 0.062 | [0.785, 0.860] | 4 | 49 | 0.07 | 0.30 | 0.13 |
| A-hybrid | hybrid | 0.1 | 0 | 13 | 0.149 ± 0.184 | [0.037, 0.260] | 0.559 ± 0.090 | [0.505, 0.614] | 4 | 11 | 0.00 | 0.00 | 1.20 |
| A-hybrid | hybrid | 0.3 | 0 | 13 | 0.190 ± 0.197 | [0.071, 0.309] | 0.629 ± 0.141 | [0.544, 0.715] | 4 | 11 | 0.00 | 0.00 | 1.60 |
| A-hybrid | hybrid | 1 | 0 | 13 | 0.518 ± 0.176 | [0.412, 0.625] | 0.848 ± 0.106 | [0.784, 0.912] | 4 | 11 | 0.00 | 0.00 | 2.52 |
| A-hybrid | hybrid | 3 | 0 | 13 | 0.602 ± 0.245 | [0.453, 0.750] | 0.867 ± 0.136 | [0.784, 0.949] | 4 | 11 | 0.00 | 0.00 | 2.06 |
| A-hybrid | hybrid | 10 | 0 | 13 | 0.451 ± 0.274 | [0.286, 0.616] | 0.786 ± 0.158 | [0.690, 0.882] | 4 | 11 | 0.00 | 0.00 | 2.93 |
| A-hybrid | hybrid | 30 | 0 | 13 | 0.422 ± 0.290 | [0.247, 0.597] | 0.759 ± 0.179 | [0.651, 0.867] | 4 | 11 | 0.00 | 0.00 | 2.52 |
| A-hybrid | hybrid | 100 | 0 | 13 | 0.488 ± 0.183 | [0.378, 0.599] | 0.798 ± 0.129 | [0.720, 0.876] | 4 | 11 | 0.00 | 0.00 | 2.16 |
| B | linear | – | 0 | 13 | 0.135 ± 0.171 | [0.032, 0.239] | 0.536 ± 0.082 | [0.486, 0.585] | 4 | 5 | 0.01 | 0.05 | 0.05 |
| B | linear | – | 0.1 | 13 | 0.128 ± 0.197 | [0.009, 0.248] | 0.543 ± 0.078 | [0.496, 0.589] | 4 | 5 | 0.08 | 0.30 | 0.05 |
| B | mlp | – | 0 | 13 | 0.746 ± 0.097 | [0.687, 0.804] | 0.937 ± 0.041 | [0.913, 0.962] | 4 | 49 | 0.01 | 0.05 | 0.10 |
| B | mlp | – | 0.1 | 13 | 0.769 ± 0.074 | [0.725, 0.814] | 0.934 ± 0.047 | [0.906, 0.962] | 4 | 49 | 0.08 | 0.30 | 0.13 |
| B-hybrid | hybrid | – | 0 | 13 | 0.149 ± 0.137 | [0.066, 0.232] | 0.545 ± 0.102 | [0.483, 0.606] | 4 | 11 | 0.00 | 0.00 | 1.08 |
| C | linear | – | – | 13 | 0.215 ± 0.166 | [0.115, 0.316] | 0.573 ± 0.106 | [0.508, 0.637] | 4 | 5 | 0.00 | 0.00 | 0.04 |
| C | mlp | – | – | 13 | 0.791 ± 0.097 | [0.733, 0.850] | 0.966 ± 0.034 | [0.945, 0.986] | 4 | 49 | 0.00 | 0.00 | 0.13 |
| D | linear | – | – | 13 | 0.061 ± 0.117 | [-0.009, 0.132] | 0.565 ± 0.078 | [0.518, 0.612] | 4 | 5 | 0.00 | 0.02 | 0.05 |
| D | mlp | – | – | 13 | 0.006 ± 0.144 | [-0.081, 0.093] | 0.544 ± 0.080 | [0.496, 0.593] | 4 | 49 | 0.00 | 0.02 | 0.08 |
| D-hybrid | hybrid | – | – | 13 | 0.378 ± 0.114 | [0.309, 0.447] | 0.787 ± 0.077 | [0.740, 0.833] | 4 | 29 | 0.00 | 0.00 | 1.91 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

#### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.052 (1.0000) | -0.020 (1.0000) |
| 0.3 | +0.139 (1.0000) | +0.121 (0.9023) |
| 1 | +0.376 (0.0312 ✓) | +0.360 (0.0386 ✓) |
| 3 | -0.023 (1.0000) | -0.011 (1.0000) |
| 10 | +0.202 (0.5459) | +0.189 (1.0000) |
| 30 | +0.287 (0.0557) | +0.260 (0.1587) |
| 100 | -0.041 (1.0000) | +0.024 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.003 (1.0000) | -0.018 (1.0000) |
| 0.3 | -0.031 (1.0000) | -0.094 (0.3457) |
| 1 | -0.149 (0.1587) | -0.185 (0.0867) |
| 3 | -0.261 (0.0312 ✓) | -0.290 (0.0312 ✓) |
| 10 | -0.093 (0.6580) | -0.101 (1.0000) |
| 30 | -0.054 (1.0000) | -0.072 (1.0000) |
| 100 | -0.217 (0.0312 ✓) | -0.239 (0.0312 ✓) |

#### Trained pulses (MCC, paired by fold)

Mean ΔMCC = A-hybrid − A/linear (what training the pulse adds) and A-hybrid − B-hybrid (what the interactions add to a trained pulse) (Holm-adjusted p; ✓: at most α).

A-hybrid/hybrid against A/linear:

| V/Ω | γ/Ω = 0 |
|---|---|
| 0.1 | -0.038 (1.0000) |
| 0.3 | -0.084 (1.0000) |
| 1 | +0.007 (1.0000) |
| 3 | +0.490 (0.0557) |
| 10 | +0.114 (1.0000) |
| 30 | -0.001 (1.0000) |
| 100 | +0.394 (0.0557) |

A-hybrid/hybrid against B-hybrid/hybrid:

| V/Ω | γ/Ω = 0 |
|---|---|
| 0.1 | -0.000 (1.0000) |
| 0.3 | +0.041 (1.0000) |
| 1 | +0.370 (0.0557) |
| 3 | +0.453 (0.0867) |
| 10 | +0.302 (0.5459) |
| 30 | +0.273 (0.5459) |
| 100 | +0.340 (0.0557) |

#### Every arm against the classical baselines (MCC, paired by fold)

Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α).

Arm A, head `linear`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.028 (1.0000) | -0.107 (1.0000) |
| 0.3 | +0.059 (1.0000) | +0.034 (1.0000) |
| 1 | +0.296 (0.0386 ✓) | +0.273 (0.0312 ✓) |
| 3 | -0.103 (0.9023) | -0.098 (1.0000) |
| 10 | +0.122 (1.0000) | +0.102 (1.0000) |
| 30 | +0.207 (0.4512) | +0.173 (0.2830) |
| 100 | -0.121 (1.0000) | -0.063 (1.0000) |

Arm A, head `linear`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.605 (0.0312 ✓) | -0.683 (0.0312 ✓) |
| 0.3 | -0.517 (0.0312 ✓) | -0.542 (0.0312 ✓) |
| 1 | -0.280 (0.0386 ✓) | -0.303 (0.0312 ✓) |
| 3 | -0.679 (0.0312 ✓) | -0.674 (0.0312 ✓) |
| 10 | -0.454 (0.0312 ✓) | -0.474 (0.0312 ✓) |
| 30 | -0.369 (0.0312 ✓) | -0.403 (0.0312 ✓) |
| 100 | -0.697 (0.0312 ✓) | -0.639 (0.0312 ✓) |

Arm A, head `mlp`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.527 (0.0312 ✓) | +0.536 (0.0312 ✓) |
| 0.3 | +0.499 (0.0312 ✓) | +0.460 (0.0312 ✓) |
| 1 | +0.382 (0.0312 ✓) | +0.369 (0.0312 ✓) |
| 3 | +0.269 (0.0867) | +0.264 (0.2930) |
| 10 | +0.437 (0.0312 ✓) | +0.453 (0.0312 ✓) |
| 30 | +0.476 (0.0312 ✓) | +0.482 (0.0312 ✓) |
| 100 | +0.313 (0.0312 ✓) | +0.315 (0.0312 ✓) |

Arm A, head `mlp`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.049 (0.4512) | -0.040 (1.0000) |
| 0.3 | -0.077 (0.6680) | -0.116 (0.0867) |
| 1 | -0.194 (0.0312 ✓) | -0.207 (0.0312 ✓) |
| 3 | -0.307 (0.0312 ✓) | -0.312 (0.0312 ✓) |
| 10 | -0.139 (0.3540) | -0.123 (0.4512) |
| 30 | -0.100 (0.8032) | -0.094 (0.9023) |
| 100 | -0.263 (0.0312 ✓) | -0.261 (0.0312 ✓) |

The other arms:

| arm | against C/linear | against C/mlp |
|---|---|---|
| A-hybrid/hybrid V/Ω=0.1 γ/Ω=0 | -0.067 (1.0000) | -0.643 (0.0312 ✓) |
| A-hybrid/hybrid V/Ω=0.3 γ/Ω=0 | -0.025 (1.0000) | -0.601 (0.0312 ✓) |
| A-hybrid/hybrid V/Ω=1 γ/Ω=0 | +0.303 (0.1587) | -0.273 (0.0312 ✓) |
| A-hybrid/hybrid V/Ω=3 γ/Ω=0 | +0.386 (0.0867) | -0.190 (0.8032) |
| A-hybrid/hybrid V/Ω=10 γ/Ω=0 | +0.236 (1.0000) | -0.340 (0.1587) |
| A-hybrid/hybrid V/Ω=30 γ/Ω=0 | +0.207 (1.0000) | -0.370 (0.0867) |
| A-hybrid/hybrid V/Ω=100 γ/Ω=0 | +0.273 (0.4512) | -0.303 (0.0312 ✓) |
| B/linear γ/Ω=0 | -0.080 (1.0000) | -0.656 (0.0312 ✓) |
| B/linear γ/Ω=0.1 | -0.087 (1.0000) | -0.663 (0.0312 ✓) |
| B/mlp γ/Ω=0 | +0.530 (0.0312 ✓) | -0.046 (0.8032) |
| B/mlp γ/Ω=0.1 | +0.554 (0.0312 ✓) | -0.022 (1.0000) |
| B-hybrid/hybrid γ/Ω=0 | -0.066 (1.0000) | -0.643 (0.0312 ✓) |
| D/linear | -0.154 (0.8032) | -0.730 (0.0312 ✓) |
| D/mlp | -0.210 (0.3540) | -0.786 (0.0312 ✓) |
| D-hybrid/hybrid | +0.163 (0.8032) | -0.413 (0.0312 ✓) |

#### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 1.028 | 1.028 | 0.013 | 0.012 | 3.994 | 3.993 | 0.002 | 0.002 |
| 0.3 | 0 | 1.027 | 1.028 | 0.029 | 0.012 | 3.973 | 3.993 | 0.004 | 0.002 |
| 1 | 0 | 1.048 | 1.028 | 1.905 | 0.012 | 3.113 | 3.993 | 0.056 | 0.002 |
| 3 | 0 | 1.011 | 1.028 | 0.066 | 0.012 | 3.308 | 3.993 | 0.008 | 0.002 |
| 10 | 0 | 1.042 | 1.028 | 0.743 | 0.012 | 3.319 | 3.993 | 0.038 | 0.002 |
| 30 | 0 | 1.048 | 1.028 | 0.741 | 0.012 | 3.449 | 3.993 | 0.041 | 0.002 |
| 100 | 0 | 1.018 | 1.028 | 0.023 | 0.012 | 2.967 | 3.993 | 0.001 | 0.002 |
| 0.1 | 0.1 | 1.028 | 1.028 | 0.013 | 0.012 | 3.994 | 3.993 | 0.002 | 0.002 |
| 0.3 | 0.1 | 1.027 | 1.028 | 0.029 | 0.012 | 3.974 | 3.993 | 0.003 | 0.002 |
| 1 | 0.1 | 1.044 | 1.028 | 1.724 | 0.012 | 3.109 | 3.993 | 0.051 | 0.002 |
| 3 | 0.1 | 1.010 | 1.028 | 0.057 | 0.012 | 3.167 | 3.993 | 0.007 | 0.002 |
| 10 | 0.1 | 1.040 | 1.028 | 0.662 | 0.012 | 3.324 | 3.993 | 0.033 | 0.002 |
| 30 | 0.1 | 1.045 | 1.028 | 0.676 | 0.012 | 3.431 | 3.993 | 0.036 | 0.002 |
| 100 | 0.1 | 1.020 | 1.028 | 0.022 | 0.012 | 2.900 | 3.993 | 0.001 | 0.002 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.88 | 14 | 1.00e-04 |
| linear | fisher_ratio | 0.78 | 14 | 0.0012 |
| linear | effective_rank | -0.00 | 14 | 1.0000 |
| linear | kernel_alignment | 0.82 | 14 | 3.00e-04 |
| mlp | distance_ratio | 0.47 | 14 | 0.1006 |
| mlp | fisher_ratio | -0.20 | 14 | 0.4922 |
| mlp | effective_rank | 0.84 | 14 | 5.00e-04 |
| mlp | kernel_alignment | -0.02 | 14 | 0.9541 |

#### MCC per 1,000 parameters

| arm | head | V/Ω | γ/Ω | n | params | MCC mean | MCC per 1,000 parameters |
|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 5 | 0.187 | 37.4 |
| A | linear | 0.3 | 0 | 13 | 5 | 0.274 | 54.8 |
| A | linear | 1 | 0 | 13 | 5 | 0.511 | 102.3 |
| A | linear | 3 | 0 | 13 | 5 | 0.112 | 22.4 |
| A | linear | 10 | 0 | 13 | 5 | 0.337 | 67.4 |
| A | linear | 30 | 0 | 13 | 5 | 0.422 | 84.5 |
| A | linear | 100 | 0 | 13 | 5 | 0.095 | 18.9 |
| A | linear | 0.1 | 0.1 | 13 | 5 | 0.108 | 21.6 |
| A | linear | 0.3 | 0.1 | 13 | 5 | 0.250 | 49.9 |
| A | linear | 1 | 0.1 | 13 | 5 | 0.488 | 97.6 |
| A | linear | 3 | 0.1 | 13 | 5 | 0.117 | 23.4 |
| A | linear | 10 | 0.1 | 13 | 5 | 0.317 | 63.4 |
| A | linear | 30 | 0.1 | 13 | 5 | 0.388 | 77.7 |
| A | linear | 100 | 0.1 | 13 | 5 | 0.152 | 30.5 |
| A | mlp | 0.1 | 0 | 13 | 49 | 0.742 | 15.2 |
| A | mlp | 0.3 | 0 | 13 | 49 | 0.715 | 14.6 |
| A | mlp | 1 | 0 | 13 | 49 | 0.597 | 12.2 |
| A | mlp | 3 | 0 | 13 | 49 | 0.485 | 9.9 |
| A | mlp | 10 | 0 | 13 | 49 | 0.653 | 13.3 |
| A | mlp | 30 | 0 | 13 | 49 | 0.691 | 14.1 |
| A | mlp | 100 | 0 | 13 | 49 | 0.528 | 10.8 |
| A | mlp | 0.1 | 0.1 | 13 | 49 | 0.751 | 15.3 |
| A | mlp | 0.3 | 0.1 | 13 | 49 | 0.675 | 13.8 |
| A | mlp | 1 | 0.1 | 13 | 49 | 0.584 | 11.9 |
| A | mlp | 3 | 0.1 | 13 | 49 | 0.480 | 9.8 |
| A | mlp | 10 | 0.1 | 13 | 49 | 0.669 | 13.6 |
| A | mlp | 30 | 0.1 | 13 | 49 | 0.698 | 14.2 |
| A | mlp | 100 | 0.1 | 13 | 49 | 0.531 | 10.8 |
| A-hybrid | hybrid | 0.1 | 0 | 13 | 11 (6 + 5) | 0.149 | 13.5 |
| A-hybrid | hybrid | 0.3 | 0 | 13 | 11 (6 + 5) | 0.190 | 17.3 |
| A-hybrid | hybrid | 1 | 0 | 13 | 11 (6 + 5) | 0.518 | 47.1 |
| A-hybrid | hybrid | 3 | 0 | 13 | 11 (6 + 5) | 0.602 | 54.7 |
| A-hybrid | hybrid | 10 | 0 | 13 | 11 (6 + 5) | 0.451 | 41.0 |
| A-hybrid | hybrid | 30 | 0 | 13 | 11 (6 + 5) | 0.422 | 38.4 |
| A-hybrid | hybrid | 100 | 0 | 13 | 11 (6 + 5) | 0.488 | 44.4 |
| B | linear | – | 0 | 13 | 5 | 0.135 | 27.1 |
| B | linear | – | 0.1 | 13 | 5 | 0.128 | 25.7 |
| B | mlp | – | 0 | 13 | 49 | 0.746 | 15.2 |
| B | mlp | – | 0.1 | 13 | 49 | 0.769 | 15.7 |
| B-hybrid | hybrid | – | 0 | 13 | 11 (6 + 5) | 0.149 | 13.5 |
| C | linear | – | – | 13 | 5 | 0.215 | 43.1 |
| C | mlp | – | – | 13 | 49 | 0.791 | 16.2 |
| D | linear | – | – | 13 | 5 | 0.061 | 12.2 |
| D | mlp | – | – | 13 | 49 | 0.006 | 0.1 |
| D-hybrid | hybrid | – | – | 13 | 29 | 0.378 | 13.0 |

#### Trained pulses against the untrained start

Refits equal to their line in `mcc`, `threshold` and `epochs`: 39 of 39; only those enter the tables.

`A-hybrid`, V/Ω = 1, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 1.254 ± 0.192 [0.962, 1.799] |
| Ω_2/Ω | 1.000 | 1.406 ± 0.231 [0.908, 1.615] |
| Δ_1/Ω | 0.000 | 0.216 ± 0.777 [-1.817, 1.358] |
| Δ_2/Ω | 0.000 | 0.213 ± 0.741 [-1.915, 1.132] |
| φ_2 − φ_1 (rad) | 0.000 | -0.446 ± 0.387 [-1.182, 0.008] |

`A-hybrid`, V/Ω = 10, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 1.049 ± 0.306 [0.591, 1.626] |
| Ω_2/Ω | 1.000 | 1.176 ± 0.436 [0.557, 1.913] |
| Δ_1/Ω | 0.000 | -0.373 ± 0.714 [-0.915, 1.014] |
| Δ_2/Ω | 0.000 | -0.149 ± 0.909 [-1.503, 1.457] |
| φ_2 − φ_1 (rad) | 0.000 | -0.823 ± 0.569 [-1.923, -0.224] |

`B-hybrid`, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 0.878 ± 0.166 [0.572, 1.143] |
| Ω_2/Ω | 1.000 | 0.878 ± 0.166 [0.572, 1.143] |
| Δ_1/Ω | 0.000 | 0.108 ± 0.789 [-1.484, 1.512] |
| Δ_2/Ω | 0.000 | 0.108 ± 0.789 [-1.484, 1.512] |
| φ_2 − φ_1 (rad) | 0.000 | 0.015 ± 0.516 [-0.984, 0.936] |

### Iranian Churn

Folds per row: [13].  Holm family: 128 comparisons at α = 0.05, first threshold α/m = 3.91e-04.

#### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 0.563 ± 0.064 | [0.525, 0.602] | 0.561 ± 0.065 | [0.521, 0.600] | 4 | 5 | 0.14 | 0.49 | 0.32 |
| A | linear | 0.3 | 0 | 13 | 0.552 ± 0.070 | [0.509, 0.594] | 0.554 ± 0.061 | [0.518, 0.591] | 4 | 5 | 0.14 | 0.51 | 0.30 |
| A | linear | 1 | 0 | 13 | 0.377 ± 0.056 | [0.344, 0.411] | 0.472 ± 0.090 | [0.418, 0.526] | 4 | 5 | 0.14 | 0.51 | 0.24 |
| A | linear | 3 | 0 | 13 | 0.495 ± 0.039 | [0.471, 0.518] | 0.554 ± 0.075 | [0.509, 0.599] | 4 | 5 | 0.14 | 0.52 | 0.31 |
| A | linear | 10 | 0 | 13 | 0.508 ± 0.058 | [0.473, 0.542] | 0.581 ± 0.061 | [0.544, 0.618] | 4 | 5 | 0.13 | 0.49 | 0.31 |
| A | linear | 30 | 0 | 13 | 0.535 ± 0.066 | [0.495, 0.575] | 0.580 ± 0.059 | [0.544, 0.616] | 4 | 5 | 0.13 | 0.49 | 0.34 |
| A | linear | 100 | 0 | 13 | 0.473 ± 0.071 | [0.430, 0.515] | 0.452 ± 0.060 | [0.415, 0.488] | 4 | 5 | 0.13 | 0.48 | 0.38 |
| A | linear | 0.1 | 0.1 | 13 | 0.561 ± 0.061 | [0.524, 0.598] | 0.563 ± 0.063 | [0.525, 0.602] | 4 | 5 | 1.80 | 7.07 | 0.29 |
| A | linear | 0.3 | 0.1 | 13 | 0.546 ± 0.070 | [0.504, 0.589] | 0.557 ± 0.060 | [0.521, 0.593] | 4 | 5 | 1.80 | 7.10 | 0.38 |
| A | linear | 1 | 0.1 | 13 | 0.380 ± 0.062 | [0.343, 0.418] | 0.509 ± 0.043 | [0.483, 0.535] | 4 | 5 | 1.81 | 7.07 | 0.28 |
| A | linear | 3 | 0.1 | 13 | 0.502 ± 0.041 | [0.477, 0.527] | 0.555 ± 0.071 | [0.512, 0.597] | 4 | 5 | 1.81 | 7.08 | 0.28 |
| A | linear | 10 | 0.1 | 13 | 0.516 ± 0.060 | [0.480, 0.552] | 0.582 ± 0.063 | [0.544, 0.620] | 4 | 5 | 1.80 | 7.05 | 0.27 |
| A | linear | 30 | 0.1 | 13 | 0.544 ± 0.065 | [0.505, 0.583] | 0.581 ± 0.060 | [0.544, 0.617] | 4 | 5 | 1.80 | 7.05 | 0.29 |
| A | linear | 100 | 0.1 | 13 | 0.469 ± 0.061 | [0.433, 0.506] | 0.461 ± 0.062 | [0.423, 0.498] | 4 | 5 | 1.80 | 7.05 | 0.50 |
| A | mlp | 0.1 | 0 | 13 | 0.543 ± 0.058 | [0.508, 0.578] | 0.637 ± 0.060 | [0.601, 0.673] | 4 | 49 | 0.14 | 0.49 | 0.67 |
| A | mlp | 0.3 | 0 | 13 | 0.532 ± 0.056 | [0.498, 0.566] | 0.618 ± 0.071 | [0.575, 0.660] | 4 | 49 | 0.14 | 0.51 | 0.58 |
| A | mlp | 1 | 0 | 13 | 0.515 ± 0.035 | [0.494, 0.537] | 0.619 ± 0.061 | [0.582, 0.656] | 4 | 49 | 0.14 | 0.51 | 0.99 |
| A | mlp | 3 | 0 | 13 | 0.571 ± 0.050 | [0.541, 0.601] | 0.653 ± 0.063 | [0.615, 0.690] | 4 | 49 | 0.14 | 0.52 | 0.70 |
| A | mlp | 10 | 0 | 13 | 0.568 ± 0.048 | [0.539, 0.597] | 0.665 ± 0.063 | [0.627, 0.703] | 4 | 49 | 0.13 | 0.49 | 0.66 |
| A | mlp | 30 | 0 | 13 | 0.598 ± 0.080 | [0.549, 0.646] | 0.684 ± 0.083 | [0.634, 0.734] | 4 | 49 | 0.13 | 0.49 | 0.91 |
| A | mlp | 100 | 0 | 13 | 0.536 ± 0.060 | [0.500, 0.573] | 0.608 ± 0.059 | [0.572, 0.644] | 4 | 49 | 0.13 | 0.48 | 0.62 |
| A | mlp | 0.1 | 0.1 | 13 | 0.543 ± 0.053 | [0.511, 0.574] | 0.610 ± 0.067 | [0.570, 0.650] | 4 | 49 | 1.80 | 7.07 | 0.57 |
| A | mlp | 0.3 | 0.1 | 13 | 0.536 ± 0.055 | [0.502, 0.569] | 0.620 ± 0.074 | [0.575, 0.665] | 4 | 49 | 1.80 | 7.10 | 0.72 |
| A | mlp | 1 | 0.1 | 13 | 0.502 ± 0.053 | [0.470, 0.534] | 0.616 ± 0.063 | [0.577, 0.654] | 4 | 49 | 1.81 | 7.07 | 0.90 |
| A | mlp | 3 | 0.1 | 13 | 0.579 ± 0.058 | [0.544, 0.613] | 0.671 ± 0.065 | [0.631, 0.710] | 4 | 49 | 1.81 | 7.08 | 0.59 |
| A | mlp | 10 | 0.1 | 13 | 0.550 ± 0.051 | [0.519, 0.581] | 0.647 ± 0.057 | [0.613, 0.682] | 4 | 49 | 1.80 | 7.05 | 0.48 |
| A | mlp | 30 | 0.1 | 13 | 0.577 ± 0.064 | [0.539, 0.616] | 0.690 ± 0.066 | [0.650, 0.730] | 4 | 49 | 1.80 | 7.05 | 0.72 |
| A | mlp | 100 | 0.1 | 13 | 0.527 ± 0.065 | [0.487, 0.566] | 0.597 ± 0.076 | [0.551, 0.643] | 4 | 49 | 1.80 | 7.05 | 0.62 |
| A-hybrid | hybrid | 0.1 | 0 | 13 | 0.556 ± 0.065 | [0.517, 0.595] | 0.567 ± 0.060 | [0.531, 0.603] | 4 | 11 | 0.00 | 0.00 | 10.20 |
| A-hybrid | hybrid | 0.3 | 0 | 13 | 0.559 ± 0.068 | [0.518, 0.601] | 0.571 ± 0.061 | [0.534, 0.608] | 4 | 11 | 0.00 | 0.00 | 14.25 |
| A-hybrid | hybrid | 1 | 0 | 13 | 0.564 ± 0.062 | [0.527, 0.602] | 0.570 ± 0.055 | [0.536, 0.603] | 4 | 11 | 0.00 | 0.00 | 14.46 |
| A-hybrid | hybrid | 3 | 0 | 13 | 0.542 ± 0.077 | [0.495, 0.588] | 0.579 ± 0.064 | [0.540, 0.618] | 4 | 11 | 0.00 | 0.00 | 11.73 |
| A-hybrid | hybrid | 10 | 0 | 13 | 0.558 ± 0.049 | [0.529, 0.588] | 0.590 ± 0.068 | [0.549, 0.631] | 4 | 11 | 0.00 | 0.00 | 16.59 |
| A-hybrid | hybrid | 30 | 0 | 13 | 0.550 ± 0.047 | [0.522, 0.578] | 0.589 ± 0.067 | [0.549, 0.629] | 4 | 11 | 0.00 | 0.00 | 14.10 |
| A-hybrid | hybrid | 100 | 0 | 13 | 0.555 ± 0.050 | [0.525, 0.585] | 0.581 ± 0.058 | [0.545, 0.616] | 4 | 11 | 0.00 | 0.00 | 10.64 |
| B | linear | – | 0 | 13 | 0.558 ± 0.061 | [0.521, 0.595] | 0.566 ± 0.067 | [0.526, 0.606] | 4 | 5 | 0.13 | 0.50 | 0.37 |
| B | linear | – | 0.1 | 13 | 0.559 ± 0.064 | [0.520, 0.597] | 0.565 ± 0.062 | [0.528, 0.603] | 4 | 5 | 1.80 | 7.06 | 0.36 |
| B | mlp | – | 0 | 13 | 0.568 ± 0.051 | [0.538, 0.599] | 0.657 ± 0.092 | [0.601, 0.713] | 4 | 49 | 0.13 | 0.50 | 0.74 |
| B | mlp | – | 0.1 | 13 | 0.531 ± 0.037 | [0.509, 0.553] | 0.639 ± 0.074 | [0.594, 0.684] | 4 | 49 | 1.80 | 7.06 | 0.66 |
| B-hybrid | hybrid | – | 0 | 13 | 0.555 ± 0.066 | [0.515, 0.595] | 0.562 ± 0.061 | [0.525, 0.599] | 4 | 11 | 0.00 | 0.00 | 12.06 |
| C | linear | – | – | 13 | 0.574 ± 0.058 | [0.538, 0.609] | 0.631 ± 0.060 | [0.595, 0.667] | 4 | 5 | 0.00 | 0.00 | 0.32 |
| C | mlp | – | – | 13 | 0.632 ± 0.049 | [0.602, 0.661] | 0.762 ± 0.069 | [0.720, 0.803] | 4 | 49 | 0.00 | 0.00 | 0.80 |
| D | linear | – | – | 13 | 0.250 ± 0.105 | [0.186, 0.313] | 0.361 ± 0.057 | [0.326, 0.395] | 4 | 5 | 0.02 | 0.10 | 0.34 |
| D | mlp | – | – | 13 | 0.336 ± 0.078 | [0.289, 0.384] | 0.438 ± 0.070 | [0.396, 0.481] | 4 | 49 | 0.02 | 0.10 | 0.73 |
| D-hybrid | hybrid | – | – | 13 | 0.493 ± 0.065 | [0.454, 0.532] | 0.571 ± 0.052 | [0.540, 0.603] | 4 | 29 | 0.00 | 0.00 | 15.74 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

#### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | +0.006 (1.0000) | +0.002 (1.0000) |
| 0.3 | -0.006 (1.0000) | -0.012 (1.0000) |
| 1 | -0.181 (0.0312 ✓) | -0.178 (0.0518) |
| 3 | -0.063 (0.4150) | -0.057 (0.9741) |
| 10 | -0.050 (0.5317) | -0.042 (0.6614) |
| 30 | -0.023 (1.0000) | -0.015 (1.0000) |
| 100 | -0.085 (0.0608) | -0.089 (0.0518) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.025 (1.0000) | +0.012 (1.0000) |
| 0.3 | -0.037 (1.0000) | +0.005 (1.0000) |
| 1 | -0.053 (0.1807) | -0.029 (0.9741) |
| 3 | +0.003 (1.0000) | +0.048 (0.5317) |
| 10 | -0.000 (1.0000) | +0.019 (1.0000) |
| 30 | +0.029 (1.0000) | +0.046 (1.0000) |
| 100 | -0.032 (1.0000) | -0.004 (1.0000) |

#### Trained pulses (MCC, paired by fold)

Mean ΔMCC = A-hybrid − A/linear (what training the pulse adds) and A-hybrid − B-hybrid (what the interactions add to a trained pulse) (Holm-adjusted p; ✓: at most α).

A-hybrid/hybrid against A/linear:

| V/Ω | γ/Ω = 0 |
|---|---|
| 0.1 | -0.008 (1.0000) |
| 0.3 | +0.008 (1.0000) |
| 1 | +0.187 (0.0312 ✓) |
| 3 | +0.047 (1.0000) |
| 10 | +0.051 (0.1282) |
| 30 | +0.015 (1.0000) |
| 100 | +0.082 (0.0312 ✓) |

A-hybrid/hybrid against B-hybrid/hybrid:

| V/Ω | γ/Ω = 0 |
|---|---|
| 0.1 | +0.001 (1.0000) |
| 0.3 | +0.004 (1.0000) |
| 1 | +0.009 (1.0000) |
| 3 | -0.013 (1.0000) |
| 10 | +0.003 (1.0000) |
| 30 | -0.005 (1.0000) |
| 100 | -0.000 (1.0000) |

#### Every arm against the classical baselines (MCC, paired by fold)

Mean ΔMCC = arm − baseline (Holm-adjusted p; ✓: at most α).

Arm A, head `linear`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.010 (1.0000) | -0.013 (1.0000) |
| 0.3 | -0.022 (0.7922) | -0.027 (0.5317) |
| 1 | -0.196 (0.0312 ✓) | -0.194 (0.0312 ✓) |
| 3 | -0.079 (0.0518) | -0.072 (0.0952) |
| 10 | -0.066 (0.0952) | -0.057 (0.0312 ✓) |
| 30 | -0.039 (0.2393) | -0.030 (1.0000) |
| 100 | -0.101 (0.0312 ✓) | -0.105 (0.0312 ✓) |

Arm A, head `linear`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.068 (0.0608) | -0.071 (0.0608) |
| 0.3 | -0.080 (0.0518) | -0.085 (0.0518) |
| 1 | -0.254 (0.0312 ✓) | -0.251 (0.0312 ✓) |
| 3 | -0.137 (0.0312 ✓) | -0.130 (0.0312 ✓) |
| 10 | -0.124 (0.0518) | -0.115 (0.0518) |
| 30 | -0.097 (0.0518) | -0.087 (0.0518) |
| 100 | -0.159 (0.0312 ✓) | -0.162 (0.0312 ✓) |

Arm A, head `mlp`, against C/linear:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.031 (1.0000) | -0.031 (1.0000) |
| 0.3 | -0.042 (0.6614) | -0.038 (0.7922) |
| 1 | -0.058 (0.6614) | -0.072 (0.6614) |
| 3 | -0.003 (1.0000) | +0.005 (1.0000) |
| 10 | -0.006 (1.0000) | -0.024 (1.0000) |
| 30 | +0.024 (1.0000) | +0.004 (1.0000) |
| 100 | -0.037 (1.0000) | -0.047 (1.0000) |

Arm A, head `mlp`, against C/mlp:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 0.1 | -0.089 (0.0518) | -0.089 (0.0518) |
| 0.3 | -0.100 (0.0312 ✓) | -0.096 (0.0518) |
| 1 | -0.116 (0.0312 ✓) | -0.130 (0.0518) |
| 3 | -0.061 (0.1807) | -0.053 (0.1807) |
| 10 | -0.064 (0.4150) | -0.082 (0.1807) |
| 30 | -0.034 (1.0000) | -0.054 (0.9741) |
| 100 | -0.095 (0.0518) | -0.105 (0.0312 ✓) |

The other arms:

| arm | against C/linear | against C/mlp |
|---|---|---|
| A-hybrid/hybrid V/Ω=0.1 γ/Ω=0 | -0.018 (1.0000) | -0.076 (0.0518) |
| A-hybrid/hybrid V/Ω=0.3 γ/Ω=0 | -0.015 (1.0000) | -0.072 (0.0518) |
| A-hybrid/hybrid V/Ω=1 γ/Ω=0 | -0.009 (1.0000) | -0.067 (0.0608) |
| A-hybrid/hybrid V/Ω=3 γ/Ω=0 | -0.032 (1.0000) | -0.090 (0.0518) |
| A-hybrid/hybrid V/Ω=10 γ/Ω=0 | -0.015 (1.0000) | -0.073 (0.0518) |
| A-hybrid/hybrid V/Ω=30 γ/Ω=0 | -0.024 (1.0000) | -0.082 (0.0608) |
| A-hybrid/hybrid V/Ω=100 γ/Ω=0 | -0.019 (1.0000) | -0.077 (0.0952) |
| B/linear γ/Ω=0 | -0.016 (1.0000) | -0.074 (0.0518) |
| B/linear γ/Ω=0.1 | -0.015 (1.0000) | -0.073 (0.0518) |
| B/mlp γ/Ω=0 | -0.005 (1.0000) | -0.063 (0.3201) |
| B/mlp γ/Ω=0.1 | -0.043 (1.0000) | -0.101 (0.0518) |
| B-hybrid/hybrid γ/Ω=0 | -0.019 (1.0000) | -0.076 (0.0518) |
| D/linear | -0.324 (0.0312 ✓) | -0.382 (0.0312 ✓) |
| D/mlp | -0.237 (0.0312 ✓) | -0.295 (0.0312 ✓) |
| D-hybrid/hybrid | -0.081 (0.0518) | -0.138 (0.0312 ✓) |

#### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 1.028 | 1.034 | 2.163 | 2.190 | 3.912 | 3.903 | 0.125 | 0.130 |
| 0.3 | 0 | 1.013 | 1.034 | 2.100 | 2.190 | 3.902 | 3.903 | 0.118 | 0.130 |
| 1 | 0 | 0.954 | 1.034 | 1.387 | 2.190 | 3.140 | 3.903 | 0.091 | 0.130 |
| 3 | 0 | 1.091 | 1.034 | 2.143 | 2.190 | 3.150 | 3.903 | 0.151 | 0.130 |
| 10 | 0 | 1.096 | 1.034 | 2.795 | 2.190 | 3.308 | 3.903 | 0.172 | 0.130 |
| 30 | 0 | 1.082 | 1.034 | 2.617 | 2.190 | 3.418 | 3.903 | 0.175 | 0.130 |
| 100 | 0 | 1.057 | 1.034 | 1.484 | 2.190 | 3.153 | 3.903 | 0.106 | 0.130 |
| 0.1 | 0.1 | 1.027 | 1.033 | 2.166 | 2.191 | 3.913 | 3.905 | 0.125 | 0.129 |
| 0.3 | 0.1 | 1.013 | 1.033 | 2.104 | 2.191 | 3.903 | 3.905 | 0.118 | 0.129 |
| 1 | 0.1 | 0.956 | 1.033 | 1.449 | 2.191 | 3.138 | 3.905 | 0.093 | 0.129 |
| 3 | 0.1 | 1.100 | 1.033 | 2.175 | 2.191 | 3.025 | 3.905 | 0.154 | 0.129 |
| 10 | 0.1 | 1.093 | 1.033 | 2.764 | 2.191 | 3.294 | 3.905 | 0.171 | 0.129 |
| 30 | 0.1 | 1.079 | 1.033 | 2.587 | 2.191 | 3.389 | 3.905 | 0.174 | 0.129 |
| 100 | 0.1 | 1.053 | 1.033 | 1.427 | 2.191 | 3.060 | 3.905 | 0.110 | 0.129 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.02 | 14 | 0.9500 |
| linear | fisher_ratio | 0.49 | 14 | 0.0792 |
| linear | effective_rank | 0.90 | 14 | 1.00e-04 |
| linear | kernel_alignment | 0.45 | 14 | 0.1116 |
| mlp | distance_ratio | 0.70 | 14 | 0.0046 |
| mlp | fisher_ratio | 0.74 | 14 | 0.0034 |
| mlp | effective_rank | 0.02 | 14 | 0.9399 |
| mlp | kernel_alignment | 0.82 | 14 | 6.00e-04 |

#### MCC per 1,000 parameters

| arm | head | V/Ω | γ/Ω | n | params | MCC mean | MCC per 1,000 parameters |
|---|---|---|---|---|---|---|---|
| A | linear | 0.1 | 0 | 13 | 5 | 0.563 | 112.7 |
| A | linear | 0.3 | 0 | 13 | 5 | 0.552 | 110.3 |
| A | linear | 1 | 0 | 13 | 5 | 0.377 | 75.5 |
| A | linear | 3 | 0 | 13 | 5 | 0.495 | 98.9 |
| A | linear | 10 | 0 | 13 | 5 | 0.508 | 101.5 |
| A | linear | 30 | 0 | 13 | 5 | 0.535 | 106.9 |
| A | linear | 100 | 0 | 13 | 5 | 0.473 | 94.5 |
| A | linear | 0.1 | 0.1 | 13 | 5 | 0.561 | 112.2 |
| A | linear | 0.3 | 0.1 | 13 | 5 | 0.546 | 109.3 |
| A | linear | 1 | 0.1 | 13 | 5 | 0.380 | 76.0 |
| A | linear | 3 | 0.1 | 13 | 5 | 0.502 | 100.4 |
| A | linear | 10 | 0.1 | 13 | 5 | 0.516 | 103.3 |
| A | linear | 30 | 0.1 | 13 | 5 | 0.544 | 108.8 |
| A | linear | 100 | 0.1 | 13 | 5 | 0.469 | 93.8 |
| A | mlp | 0.1 | 0 | 13 | 49 | 0.543 | 11.1 |
| A | mlp | 0.3 | 0 | 13 | 49 | 0.532 | 10.9 |
| A | mlp | 1 | 0 | 13 | 49 | 0.515 | 10.5 |
| A | mlp | 3 | 0 | 13 | 49 | 0.571 | 11.7 |
| A | mlp | 10 | 0 | 13 | 49 | 0.568 | 11.6 |
| A | mlp | 30 | 0 | 13 | 49 | 0.598 | 12.2 |
| A | mlp | 100 | 0 | 13 | 49 | 0.536 | 10.9 |
| A | mlp | 0.1 | 0.1 | 13 | 49 | 0.543 | 11.1 |
| A | mlp | 0.3 | 0.1 | 13 | 49 | 0.536 | 10.9 |
| A | mlp | 1 | 0.1 | 13 | 49 | 0.502 | 10.2 |
| A | mlp | 3 | 0.1 | 13 | 49 | 0.579 | 11.8 |
| A | mlp | 10 | 0.1 | 13 | 49 | 0.550 | 11.2 |
| A | mlp | 30 | 0.1 | 13 | 49 | 0.577 | 11.8 |
| A | mlp | 100 | 0.1 | 13 | 49 | 0.527 | 10.7 |
| A-hybrid | hybrid | 0.1 | 0 | 13 | 11 (6 + 5) | 0.556 | 50.5 |
| A-hybrid | hybrid | 0.3 | 0 | 13 | 11 (6 + 5) | 0.559 | 50.8 |
| A-hybrid | hybrid | 1 | 0 | 13 | 11 (6 + 5) | 0.564 | 51.3 |
| A-hybrid | hybrid | 3 | 0 | 13 | 11 (6 + 5) | 0.542 | 49.2 |
| A-hybrid | hybrid | 10 | 0 | 13 | 11 (6 + 5) | 0.558 | 50.8 |
| A-hybrid | hybrid | 30 | 0 | 13 | 11 (6 + 5) | 0.550 | 50.0 |
| A-hybrid | hybrid | 100 | 0 | 13 | 11 (6 + 5) | 0.555 | 50.4 |
| B | linear | – | 0 | 13 | 5 | 0.558 | 111.6 |
| B | linear | – | 0.1 | 13 | 5 | 0.559 | 111.7 |
| B | mlp | – | 0 | 13 | 49 | 0.568 | 11.6 |
| B | mlp | – | 0.1 | 13 | 49 | 0.531 | 10.8 |
| B-hybrid | hybrid | – | 0 | 13 | 11 (6 + 5) | 0.555 | 50.5 |
| C | linear | – | – | 13 | 5 | 0.574 | 114.7 |
| C | mlp | – | – | 13 | 49 | 0.632 | 12.9 |
| D | linear | – | – | 13 | 5 | 0.250 | 49.9 |
| D | mlp | – | – | 13 | 49 | 0.336 | 6.9 |
| D-hybrid | hybrid | – | – | 13 | 29 | 0.493 | 17.0 |

#### Trained pulses against the untrained start

Refits equal to their line in `mcc`, `threshold` and `epochs`: 39 of 39; only those enter the tables.

`A-hybrid`, V/Ω = 1, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 1.109 ± 0.462 [0.101, 1.733] |
| Ω_2/Ω | 1.000 | 0.680 ± 0.336 [0.238, 1.333] |
| Δ_1/Ω | 0.000 | -0.574 ± 1.526 [-2.287, 1.423] |
| Δ_2/Ω | 0.000 | -0.191 ± 1.220 [-2.650, 1.842] |
| φ_2 − φ_1 (rad) | 0.000 | 0.019 ± 0.279 [-0.444, 0.586] |

`A-hybrid`, V/Ω = 10, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 1.305 ± 0.258 [1.036, 1.984] |
| Ω_2/Ω | 1.000 | 1.011 ± 0.503 [0.428, 1.925] |
| Δ_1/Ω | 0.000 | -0.669 ± 1.289 [-2.967, 0.876] |
| Δ_2/Ω | 0.000 | -0.076 ± 0.686 [-0.977, 1.321] |
| φ_2 − φ_1 (rad) | 0.000 | -0.112 ± 1.482 [-2.033, 3.983] |

`B-hybrid`, γ/Ω = 0, 13 folds:

| quantity | untrained start | trained: mean ± sd [min, max] over the folds |
|---|---|---|
| Ω_1/Ω | 1.000 | 1.016 ± 0.380 [0.760, 1.994] |
| Ω_2/Ω | 1.000 | 1.016 ± 0.380 [0.760, 1.994] |
| Δ_1/Ω | 0.000 | -0.341 ± 0.894 [-2.140, 0.391] |
| Δ_2/Ω | 0.000 | -0.341 ± 0.894 [-2.140, 0.391] |
| φ_2 − φ_1 (rad) | 0.000 | 0.111 ± 0.892 [-0.689, 2.384] |

### What the results show

Everything below holds for four atoms on a chain, the ideal model, exact features, no
dephasing in the trained arms, `K = 2` segments, the stated tuning budget and these two
datasets only. Each Holm p is of its dataset's family of 128.

1. **Training the pulse changes no cell significantly on the positive control, and gains in
   two cells on Iranian Churn, where the fixed pulse's linear head scores lowest**
   (`A-hybrid − A/linear`).
   On the control the means lie between −0.084 and +0.490, none significant (Holm p ≥
   0.0557). The two largest, +0.490 at `V/Ω = 3` and +0.394 at `V/Ω = 100`, are won in 12 of
   13 folds, at the two `V/Ω` where A/linear scores lowest (0.112 and 0.095). At `V/Ω = 1`,
   A/linear's best cell (0.511), the difference is +0.007 (7 of 13 folds won). On Iranian
   Churn the gains at `V/Ω = 1` (+0.187) and `V/Ω = 100` (+0.082) are won in all 13 folds
   (Holm p 0.0312 each); elsewhere the means lie between −0.008 and +0.051 (Holm p ≥
   0.1282). Those two `V/Ω` hold A/linear's two lowest means (0.377 and 0.473) and #502's
   two most negative linear A − B cells at `γ = 0` (−0.181, significant, and −0.085). With
   the trained pulse `A-hybrid` scores 0.564 and 0.555 there, beside B/linear's 0.558 and
   `B-hybrid`'s 0.555 (records, not a test).
2. **Once the pulse is trained, the interactions add nothing significant on either dataset**
   (`A-hybrid − B-hybrid`). On the control the differences are +0.273 to +0.453 at every
   `V/Ω ≥ 1`, won in 10 to 12 of 13 folds, with Holm p ≥ 0.0557, and −0.000 and +0.041 at
   `V/Ω` 0.1 and 0.3. The fixed pulse's linear A − B at `γ = 0` is significant at `V/Ω = 1`
   only (+0.376, Holm 0.0312), and the trained difference is larger than it at 3 of the 7
   `V/Ω` (3, 10 and 100) and smaller at the other 4. No test compares the two differences.
   On Iranian Churn `A-hybrid − B-hybrid` lies between −0.013 and +0.009 (Holm 1.0000 at
   every `V/Ω`). The result of #502 for Iranian Churn, no gain a head could use from the
   interactions, holds for the trained pulse too, as a record (item 3).
3. **For the trained arms the positive control's effect shows in the means, not at the
   design's significance level.** Without interactions every `⟨Z_i⟩` of `B-hybrid` is a
   function of its own atom's input, whatever the pulse, so its linear head cannot follow
   the label's bond products. `B-hybrid` stays near the floor (MCC 0.149, B/linear 0.135),
   while `A-hybrid` reaches 0.422 to 0.602 at `V/Ω ≥ 1`. But no `A-hybrid − B-hybrid` cell
   is Holm-significant (item 2), while the fixed arms' linear A − B detects it at
   `V/Ω = 1`, `γ = 0` in this run (Holm 0.0312) as in #502. So the Iranian Churn null of
   item 2 is a record about that dataset, without the significant positive control that
   backs the fixed arms' null there.
4. **No trained row is significantly above a classical baseline.** On the control `A-hybrid`
   is significantly below C/mlp (0.791) at 4 of the 7 `V/Ω` (0.1, 0.3, 1 and 100) and is
   not significantly different from C/linear (0.215) at any. Its best mean, 0.602 at
   `V/Ω = 3`, is above C/linear by +0.386 (Holm 0.0867). On Iranian Churn `A-hybrid`
   (0.542 to 0.564) and `B-hybrid` (0.555) are not significantly different from C/linear
   (0.574) or C/mlp (0.632) at any `V/Ω` (Holm p ≥ 0.0518). As in #502, C/mlp is the best
   row on both datasets.
5. **Per 1,000 parameters the trained arm scores below arm A's linear head at 12 of the 14
   grid points.** With
   11 parameters against 5, `A-hybrid` needs 2.2 times arm A's linear MCC to match its MCC
   per 1,000 parameters. On the control it reaches 13.5 to 54.7. That is above A/linear at
   `γ = 0` at `V/Ω` 3 and 100 only (54.7 against 22.4, 44.4 against 18.9) and above A/mlp at
   6 of the 7 `V/Ω`. On Iranian Churn it reaches 49.2 to 51.3, below A/linear's 75.5 to
   112.7 at every `V/Ω`, its two significant gains included (51.3 against 75.5 at `V/Ω = 1`,
   50.4 against 94.5 at `V/Ω = 100`), and above A/mlp's 10.5 to 12.2. C/linear has 43.1 on
   the control and 114.7 on Iranian Churn.
6. **Training moves the pulse, not only the head, and in no one direction.** All 78 refits
   reproduced their line's `mcc`, `threshold` and `epochs`. In each of the 52 refitted
   `A-hybrid` models (13 folds, `V/Ω` 1 and 10, two datasets), at least one segment's
   amplitude or detuning ended at least 0.339 Ω from the start (`Ω_max/2 = Ω`, `Δ = 0`),
   with a median per table of 0.533 to 1.845 Ω. In every table each trained detuning takes
   both signs over the folds, with a standard deviation of 0.69 to 1.53 Ω, so the folds do
   not agree on one trained pulse per grid point. In all 26 refitted `B-hybrid` models the
   two segments ended with the same amplitude and the same detuning, at least 0.063 Ω from
   the start.
7. **The trained arms vary more over the folds than the fixed ones.** On the control the
   fold standard deviation of `A-hybrid`'s MCC is 0.176 to 0.290 at every `V/Ω`, against
   0.098 to 0.165 for A/linear at `γ = 0`. 11 of its 91 lines there (5 of 91 on Iranian
   Churn), and 5 of 13 `B-hybrid` lines (1 of 13), stopped after 11 epochs: their best
   validation MCC was that of the first epoch. A/linear did so on 14 of 182 lines (8 of
   182).
8. **Arms A to D give #502's grids.** On the control every A − B mean equals #502's to the
   printed digit. On Iranian Churn the linear head's are equal, and the MLP head's differ by
   at most 0.003, from the 11 lines of *Setup*. The Holm p-values differ because the
   family does (128 here, 190 in #502). Among the A − B cells one is significant here and
   not there: the control's linear A − B at `V/Ω = 1`, `γ/Ω = 0.1` (+0.360, Holm 0.0386
   here, 0.0542 in #502). By the reading rules, a ✓ of one family is not set against one of
   the other.

## Limits

Any result of this run carries #502's *Limits* (four atoms, one chain, the two-level
approximation, the dephasing model, exact readout, the datasets, the fold intervals), and in
addition:

- **No dephasing for the trained arms.** `A-hybrid` and `B-hybrid` ran at `γ/Ω = 0` only
  (*Scope*), so nothing here says what training adds under dephasing; arms A to D ran at
  both rates, so their `γ/Ω = 0.1` rows are context, not a comparison with a trained arm.
  #926 runs that part.
- **`A-hybrid − A/linear` is not like for like** (*Setup*): 6 more parameters, another readout
  scaling and joint training. MCC per 1,000 parameters sets the score beside the count; it
  is not a test.
- **The ideal model, past the device.** The trained arms are the exact model at the nominal
  register, with `Ω_max = 2Ω = 25.1` rad/µs, above Aquila's 15.8 rad/µs, and are not checked
  against a device (runner docstring, *Trained pulses*).
- **One pulse shape and one tuning budget.** `K = 2` segments only, and the tuning budget of
  the other arms (4 trials over `lr` ∈ {0.003, 0.01, 0.03} and batch sizes 32 and 128). The
  largest learning rate of that space, 0.03, was chosen on 77 of the 91 `A-hybrid` lines on
  the control and 63 of 91 on Iranian Churn, so a wider search space could change the
  trained rows; it was not tried.
- **The trained pulses are refits of the final fit,** at `V/Ω` 1 and 10 and of `B-hybrid`
  only; the models of the tuning folds are not recovered. A refit that does not reproduce its
  line's `mcc`, `threshold` and `epochs` is left out of the tables; none was, 78 of 78
  matched.
- **Arms A to D reproduce #502's lines on the positive control, and on Iranian Churn all but
  11 MLP lines** (*Setup*): there an MLP row's fold MCC differs from #502's by at most 0.036,
  and its mean by at most 0.003.
- **Not tried:** the trained arms under dephasing (#926), another number of segments or
  bounds, a larger tuning budget, an MLP head on the trained readout, another geometry, more
  than four atoms, shots or device settings (under `--device aquila` the trained arms belong
  to #776, if wanted there).
