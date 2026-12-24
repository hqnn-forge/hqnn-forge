# Does training the pulse add anything a head can use?

The run of [the Rydberg features benchmark](rydberg-features-benchmark.md) (#502) repeated with
the trained analog arms `A-hybrid` and `B-hybrid` of #891 (#900, built on
`HybridBinaryClassifier` since #902/#908), behind #918. The published notes measure what a
*fixed* pulse's interaction-induced mixing adds (A − B). This note asks two more questions:
does training the pulse change a fixed map's score (`A-hybrid − A`), and does training change
what the interactions add (`A-hybrid − B-hybrid` beside A − B)? It reports records, intervals
and Holm-corrected paired tests, as #502's note does, and the reader is assumed to know that
note. It makes no claim of advantage.

**Status: timing only, the run is not started.** #918 asks for the timing first, recorded here
before choosing what to run. Measured on this machine, the run #918 specifies would take about
530 to 880 hours (22 to 37 days), more than 98 % of it the two trained arms at `γ/Ω = 0.1`,
which train through the Lindblad solver one sample at a time (*Cost*). What to run is left to a
decision on #918; no result is reported yet.

## Setup of the run as specified

Everything not listed here is as in #502's *Setup*: model and units, encoding, readout, noise
model, heads, tuning budget, data, splits and seeds.

- **Script:** `examples/benchmark_rydberg_features.py` as of commit `1829b35`, which has the
  trained arms (#900) built on `HybridBinaryClassifier` (#908). Their settings (`K = 2`
  segments, `Ω_max = 2Ω`, `Δ_max = 2√3 Ω`, `δ_max = √3 Ω`, `τ = T/K`, `ceil(n_steps/K)` steps
  per segment with `γ > 0`, inputs not standardised) are derived in the runner's docstring,
  *Trained pulses*. Untrained, the layer is arm A's map (arm B's for `B-hybrid`).
- **Arms:** all six, `--arms A B C D A-hybrid B-hybrid` (arm D also runs `D-hybrid`), on the
  chain of four atoms (`--geometry chain`, the default).
- **Grid:** #502's `V/Ω` list (0.1, 0.3, 1, 3, 10, 30, 100) and `γ/Ω` 0 and 0.1, 14 grid points.
  `B-hybrid`, like arm B, is trained once per `γ/Ω` and fold and reused at every other `V/Ω`.
- **Data and folds:** the positive control and Iranian Churn with #502's data and split seed
  (`--seed 0`, the default) and 13 stratified outer folds on both (why 13: *Statistics*), so
  that fold `k` holds the same rows as fold `k` of the published lines.
- **Parameters.** `A-hybrid` and `B-hybrid` have `3K + N + 1 = 11` trainable parameters, the
  `3K = 6` of their pulse and the `N + 1 = 5` of their linear head (`n_parameters_split`),
  against 5 for the linear head of A, B, C and D, 49 for the MLP head and 29 for `D-hybrid`.
  The note will report MCC per 1,000 parameters beside MCC (`parameter_efficiency` of
  `hqnn_forge.evaluation`, over `n_parameters`).
- **Trained pulses.** The lines record the model's class and config, not its trained weights.
  The trained segment amplitudes and detunings will be obtained outside the library by refitting
  a line's final model from its recorded rows, seeds and `hyperparameters` (`build_model` and
  `fit_and_score` of the runner) and reading `quantum_layer.pulse()`; the refit is accepted only
  if its `mcc`, `threshold` and `epochs` equal the line's. On fold 0 of R2 (*Cost*) the refit of
  `A-hybrid` at `V/Ω` 1 and 10 and of `B-hybrid` gave all three equal.
- **Environment:** Python 3.14.7, hqnn-forge 0.1.0, PennyLane 0.45.1, pennylane-lightning
  0.45.0, torch 2.16.0, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, Linux 7.3.8 (glibc 2.44)
  on the laptop of #502 (one AMD Ryzen 7 250 CPU, 16 threads). #502 ran on Python 3.13.15 and
  torch 2.14.1.
- **This environment reproduces the published lines on fold 0.** The one-fold runs of *Cost*
  with `--arms A B C D --gamma-over-omega 0 0.1` wrote 61 lines per dataset. Compared with the
  line of the same arm, head, grid point and fold (the positive control with #737's chain
  control, `rydberg_features_geometries_control_chain.jsonl.xz`, which equals #502's control
  line for line in `mcc`, `pr_auc` and `data_sha256`; Iranian Churn with #502's
  `rydberg_features_benchmark.jsonl.xz`), all 122 lines are equal in `mcc`, `epochs`,
  `data_sha256`, `train_idx`, `val_idx`, `test_idx`, `seeds`, `hyperparameters`,
  `n_parameters` and `feature_dim`. `pr_auc` is equal on 121 and differs in the 16th
  significant digit on one (Iranian Churn, A/mlp, `V/Ω = 30`, `γ/Ω = 0`). `threshold` is equal
  on 67 and differs on 55, by at most `1.19e-7`, one float32 rounding step; `mcc` is the same
  on all 122.

### Statistics

As in #502: the exact two-sided Wilcoxon signed-rank test on test MCC over the outer folds,
Holm's correction at α = 0.05 with all comparisons of one dataset in one family, and 95 %
t-intervals over the folds.

- **The family of the run as specified,** per dataset, as `examples/summarise_rydberg_benchmark.py`
  counts it (checked on a two-fold run over the whole grid, whose summary prints `Holm family:
  158 comparisons`):
    - A against B per head and grid point: 2 × 14 = 28;
    - every arm row against each of the two classical baselines: A 2 × 14 = 28, B 2 × 2 = 4,
      D 2, `D-hybrid` 1, `A-hybrid` 14, `B-hybrid` 2 (keyed by `γ/Ω` alone, as B), so 51 × 2
      = 102;
    - the two trained comparisons of *Trained pulses*, `A-hybrid − A/linear` and
      `A-hybrid − B-hybrid`, 14 each: 28;
    - m = 28 + 102 + 28 = **158**.
- **Why 13 folds suffice, on Iranian Churn too.** Holm's first threshold is
  `α/m = 0.05/158 = 3.16e-4`. The smallest exact two-sided p-value over `n` untied folds is
  `2/2^n`: `2/4096 = 4.88e-4` at 12 folds, above it, and `2/8192 = 2.44e-4` at 13, below it.
  So with 13 folds a comparison won or lost in all of them has Holm-adjusted p at most
  `158 · 2.44e-4 = 0.0386` and can be significant; the next possible p, `4/8192 = 4.88e-4`
  (12 of 13 folds, the other one the smallest difference), adjusts to at most
  `158 · 4.88e-4 = 0.0771` and cannot. The 15 folds of #746 are not needed: they were for a
  family of 526, whose `α/m = 9.51e-5` lies below the 13-fold floor. With 13 folds on Iranian
  Churn its lines also stay on #502's folds, and A, B, C and D can reproduce #502's lines.

### Reproduce (the run as specified)

```bash
run="uv run --frozen --all-extras python examples/benchmark_rydberg_features.py"
common="--folds 13 --gamma-over-omega 0 0.1 --arms A B C D A-hybrid B-hybrid"
$run --dataset positive-control $common --out control.jsonl
$run --dataset iranian-churn --data-path data/raw --download $common --out churn.jsonl
```

## Cost

Measured on the laptop of *Setup*, one run at a time, at commit `1829b35`, wall time by
`/usr/bin/time`, every run with `--no-cache`.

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
  #900 measured; without, 0.08 s and 0.33 s. At this size `--quick` says little about a full
  fold, so the full settings were timed too.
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

## Limits

Any result of this run will carry #502's *Limits* (four atoms, one chain, the two-level
approximation, the dephasing model, exact readout, the datasets, the fold intervals). The
trained arms' own (the idealised exact model at the nominal register, `Ω_max = 2Ω` above
Aquila's 15.8 rad/µs, `A-hybrid − A/linear` not like for like) are in the runner's
docstring, *Trained pulses*.
