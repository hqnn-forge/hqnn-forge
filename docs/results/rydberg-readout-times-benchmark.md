# Do readouts at several times add anything a head can use?

The run of [the Rydberg features benchmark](rydberg-features-benchmark.md) (#502) repeated with
the reservoir readout, behind #821. #804, #805 and #810 let the runner read arms A and B at
several times along a longer pulse, the readout of quantum reservoir learning
(`docs/rydberg-model.md`, *Quantum reservoir learning*, #806), and #820 adds the pair
correlations of the same embedding. This note asks whether reading the reservoir at five times
gives a head anything that one readout at the end of a pulse does not. It reports records,
intervals and Holm-corrected paired tests, as #502's note does, and the reader is assumed to
know that note. It makes no claim of advantage.

**Status: pre-registered, not yet run.** The section *Pre-registration* below, with the
commands, the comparisons and their Holm families, was committed before any full run and is
not changed after it. The timing under *Cost* puts the whole run at about 6 hours of this
machine, inside the budget of about 10 hours that #821 sets.

## Pre-registration

### Setup

Everything not listed here is as in #502's *Setup*: model and units, geometry, encoding,
noise model, heads, tuning budget, data, splits and seeds. Every option of the runner is at
its default except those in *Reproduce*.

- **Script:** `examples/benchmark_rydberg_features.py` as of commit `2f49289` (#827, the
  head of #820's pull request), which has `--readout-times` (#805), `--omega-t` (#810) and
  `--correlations` (#820).
- **The ideal model:** no `--device`, so a square pulse, a free detuning per atom, fixed
  positions and exact expectation values without detection error, as in #502.
- **The chain** of four atoms (`--geometry chain`, the default).
- **Data and folds:** the positive control and Iranian Churn, 13 stratified outer folds, with
  #502's data and split seed (`--seed 0`, the default), so that fold `k` holds the same rows
  as fold `k` of the published lines. Checked in this environment on fold 0 of both datasets
  (the one-fold runs of *Cost*): every line's `train_idx`, `val_idx`, `test_idx`,
  `data_sha256` and `seeds` equal those of the line of the same arm, head and grid point in
  `rydberg_features_benchmark.jsonl.xz`, 32 of 32 on the control and 37 of 37 on Iranian
  Churn.
- **Arms A and B only** (`--arms A B`). Arms C, D and `D-hybrid` read no Rydberg map, so none
  of the options this note varies changes them (*Arms C and D* under "Readout times" in the
  runner's docstring), and their lines on these folds are in #502's file. This environment
  reproduces them: on fold 0 of Iranian Churn all five C, D and `D-hybrid` lines equal #502's
  in `mcc` and `pr_auc`. Leaving them out keeps every Holm family to the A and B comparisons
  the question needs (*Comparisons and their Holm families*), and saves about 340 s per
  Iranian Churn fold, most of it `D-hybrid`'s training.
- **Environment:** Python 3.14.7, hqnn-forge 0.1.0, PennyLane 0.45.1, pennylane-lightning
  0.45.0, torch 2.15.0, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, Linux 7.3.4 (glibc
  2.44) on the laptop of #502 (one AMD Ryzen 7 250 CPU, 16 threads). #502 ran on Python
  3.13.15 and torch 2.14.1. **This environment reproduces the published lines:** the runner
  at its default pulse (`ΩT = π`, one readout), `--arms A B` and this note's grid, on fold 0,
  gives `mcc` and `pr_auc` equal to the published lines on all 32 lines of each dataset
  (Iranian Churn against #502's file, the control against #502's and #737's chain control),
  so a difference against the published lines below is not one of the environment.

### The readout

- **Five π pulses at the reference Ω:** `--omega-t 15.707963267948966 --readout-times 0.25
  0.5 0.75 1 1.25`, the grid #806 relates to the paper's MNIST steps. The pulse area is `5π`
  exactly as a double (`15.707963267948966 == 5 * math.pi`), so `T = 1.25` µs at `Ω = 4π`
  rad/µs, and the times are `kπ/Ω` for `k = 1, …, 5`. Each time is a program of its own; under
  the square pulse its final state is the state of the long pulse at that time, so one
  evolution read at five times gives the features (runner docstring, "Readout times").
- **Solver steps: `--n-steps 1000`,** the count that keeps the step of a π pulse, `200 · ΩT/π`
  rounded up (`Settings.n_steps`, *Steps of a longer pulse* in the runner's docstring, #817):
  `200 · 5 = 1000`, and `T/n_steps = 1.25 µs/1000 = 1.25` ns, the step of the published runs
  (`0.25 µs/200`). With the readout times the map cuts the pulse into five pieces of 0.25 µs,
  each with `ceil(1000/2^p)` steps for the largest `p` with `2^p · 0.25 <= 1.25`, so `p = 2`
  and 250 steps of 1.0 ns each (computed with the map's `_segment_steps`). Read once, the
  same pulse is one segment of 1000 steps of 1.25 ns. With `γ = 0` the count is not used.
- **Width.** With `K = 5` readouts arms A and B have `5 · 4 = 20` features, and their heads
  21 (linear) and 177 (MLP, `8 · (20 + 2) + 1`) parameters, against 5 and 49 with one
  readout. With `--correlations` a readout is `4 + 6 = 10` features, so 50 in all, and the
  heads have 51 and 417. No count is matched (decided on #809); each line records its
  `feature_dim` and `n_parameters`.
- **The pair correlations: run, with and without.** #821 leaves the choice to their cost. The
  evolution is the same with and without them, and the one-fold timing under *Cost* gives
  the correlations run about 2.1 hours of the total of about 5.9, inside the budget. So the
  five-time readout is run both without (`K5`) and with (`K5+pairs`) `--correlations`. On
  the positive control the pairs remove the control's check for the linear head as well: arm
  B's pair columns are products of two atoms' features and follow the label's bond
  products (*Pair correlations* in the runner's docstring). Without them, every column of
  `K5`'s arm B is still a function of its own atom's input, and the linear head's A − B stays
  a check of the pipeline there.

### The one-readout reference: both

Both references of #821 are run or used:

- **`π`, the published lines:** `ΩT = π`, read once at 0.25 µs, 200 steps. For Iranian Churn
  `rydberg_features_benchmark.jsonl.xz` (#502). For the positive control
  `rydberg_features_geometries_control_chain.jsonl.xz` (#737), which equals #502's control
  line for line in `mcc`, `pr_auc` and `data_sha256` (1,521 of 1,521,
  [rydberg-geometries-benchmark.md](rydberg-geometries-benchmark.md)): #502's control lines
  record no `label_bonds`, and the summariser refuses to pair them with a control run of
  today, which records the chain's (#796).
- **`5π, K = 1`:** the 5π pulse read once at its end, a new run with the same options as
  `K5` but `--readout-times`.

Why both. With the square pulse the five blocks of `K5` are the features of the pulses of
`π, 2π, …, 5π` read at their ends, so **both references are nested in `K5`**: block 1 holds
the features of the published map (exactly at `γ = 0`; at `γ > 0` up to the solver step,
1.0 ns against 1.25 ns) and block 5 those of `5π, K = 1` (exactly at `γ = 0`; 1.0 ns
against 1.25 ns otherwise). So:

- **`K5 − (5π, K = 1)`** keeps the pulse and adds four earlier readouts: it separates "more
  readouts" from "a longer pulse";
- **`K5 − π`** adds four later readouts to the published map's own: it asks whether the
  reservoir readout beats the published map, mixing the two.

The second costs nothing, the first one more run of arms A and B (*Cost*).

### The grid

`V/Ω` = 1, 3, 10, 100 and `γ/Ω` = 0, 0.1, eight grid points.

- The four `V/Ω` are every `V/Ω` at which #502 has a Holm-significant A − B cell on either
  dataset (the same subset as the ablation planned on #786).
- `γ/Ω = 0` is the noiseless map, and 0.1 the smallest published rate with dephasing, the
  nearest of them to the device's indicative 0.014 to 0.042 (`docs/rydberg-model.md`,
  *Hardware realism*); 1 and 10 are stress tests and are left out. At 5π the dephasing acts five times as long as at π: `γT = 0.1 · 5π
  = 1.57` against 0.31.
- The steps are those of a π pulse (*The readout*).

### Comparisons and their Holm families

Per dataset, five files: `K5`, `5π, K = 1` and `K5+pairs` from this run, and the published
file. The comparisons are the ones `examples/summarise_rydberg_benchmark.py` prints, with its
families: **all comparisons of one summary form one Holm family, and so do all comparisons of
one `--against` pairing** (#796), never pooled with another. "Row" below is one arm, head and
grid point; `X − Y` paired by fold is `X --against Y` (the summariser's headings call `X` the
"device" and `Y` the "ideal" run; here both are ideal runs).

| family | command | comparisons | m | α/m |
|---|---|---|---|---|
| F1 | `K5` on its own | A − B per head and grid point, 2 × 8 | 16 | 3.13e-3 |
| F2 | `5π, K = 1` on its own | A − B, 2 × 8 | 16 | 3.13e-3 |
| F3 | `K5 --against (5π, K = 1)` | rows A 16, B 2 × 2 = 4; A − B differences 16 | 36 | 1.39e-3 |
| F4 | `K5 --against π` | rows A 16, B 4; A − B differences 16 (the published rows at other grid points, and C and D, are listed as rows of one file only) | 36 | 1.39e-3 |
| F5 | `K5+pairs` on its own | A − B, 2 × 8 | 16 | 3.13e-3 |
| F6 | `K5+pairs --against K5` | rows A 16, B 4; A − B differences 16 | 36 | 1.39e-3 |
| | total per dataset | | 156 | |

Without arm C in a file its own summary has no comparison with a baseline, so F1, F2 and F5
are A − B only.

**The questions, and the comparisons that answer them:**

1. *Do more readouts of the same pulse help?* Arm A's rows of F3, `A(K5) − A(5π, K = 1)`, per
   head and grid point.
2. *Does the reservoir readout beat the published map?* Arm A's rows of F4, `A(K5) − A(π)`.
3. *What do the interactions add under the reservoir readout?* F1, `A(K5) − B(K5)`.
4. *What do the pair correlations add to it?* Arm A's rows of F6.

The other comparisons of each family (B's rows, the differences of A − B differences, F2 and
F5) are printed and reported, in the same families, as context.

**Why 13 folds suffice.** With `n` untied pairs the smallest exact two-sided p is `2/2^n`,
`2/8192 = 2.44e-4` for 13. Holm can declare a comparison significant only if
`α/m >= 2.44e-4`, so `m <= 204`. Each family above has at most 36 (a comparison won in all 13
folds then has Holm p at most `36 · 2.44e-4 = 0.0088`, one won in 12 of 13, `p = 4.88e-4` at
best, at most 0.0176), and **all 156 of one dataset stay below 204**: pooled into one family
per dataset, a comparison won in all 13 folds could still reach α (Holm p at most 0.0381),
one won in 12 of 13 no longer (0.0762).

**Reading rules,** fixed now:

- A cell is called significant only at Holm p ≤ 0.05 in its own family, as printed. The family
  error rate is controlled per family, not per dataset. A ✓ of one family is not compared with
  one of another: a smaller family alone can make a cell significant (#786).
- The 95 % t-intervals over the folds are a guide to the fold spread, not a test (#502's
  *Statistics*). The separation measures and their rank correlations across the eight grid
  points are printed by each file's summary and are not corrected for multiplicity.
- No option is changed and no run is repeated after the results are seen. A deviation from
  this plan is stated in the results under *Deviations*.
- No statement about computational or quantum advantage; a result where the readouts add
  nothing is reported as it is.

### Reproduce

```bash
common="--folds 13 --arms A B --v-over-omega 1 3 10 100 --gamma-over-omega 0 0.1 \
    --omega-t 15.707963267948966 --n-steps 1000"
times="--readout-times 0.25 0.5 0.75 1 1.25"
churn="--dataset iranian-churn --data-path data/raw --download"
run="uv run --frozen --all-extras python examples/benchmark_rydberg_features.py"
$run --dataset positive-control $common $times --out control-k5.jsonl
$run --dataset positive-control $common --out control-k1.jsonl
$run --dataset positive-control $common $times --correlations --out control-k5-pairs.jsonl
$run $churn $common $times --out churn-k5.jsonl
$run $churn $common --out churn-k1.jsonl
$run $churn $common $times --correlations --out churn-k5-pairs.jsonl
for f in control-k5 control-k1 control-k5-pairs churn-k5 churn-k1 churn-k5-pairs; do
    xz -9e -k -c $f.jsonl > docs/results/rydberg_readout_times_${f//-/_}.jsonl.xz
done
s="uv run --frozen --all-extras python examples/summarise_rydberg_benchmark.py"
d=docs/results/rydberg_readout_times
for ds in control churn; do
    $s ${d}_${ds}_k5.jsonl.xz                                       # F1
    $s ${d}_${ds}_k1.jsonl.xz                                       # F2
    $s ${d}_${ds}_k5.jsonl.xz --against ${d}_${ds}_k1.jsonl.xz      # F3
    $s ${d}_${ds}_k5_pairs.jsonl.xz                                 # F5
    $s ${d}_${ds}_k5_pairs.jsonl.xz --against ${d}_${ds}_k5.jsonl.xz  # F6
done
$s ${d}_control_k5.jsonl.xz \
    --against docs/results/rydberg_features_geometries_control_chain.jsonl.xz   # F4
$s ${d}_churn_k5.jsonl.xz --against docs/results/rydberg_features_benchmark.jsonl.xz  # F4
```

The six runs are run one at a time, each with a cache directory of its own that starts empty.

### Cost

Measured on the laptop of *Setup*, one run at a time, at commit `2f49289`.

- **`--quick` on this setup,** `--quick --no-cache --omega-t 15.707963267948966` with the
  options below (`--quick` keeps its own grid point `V/Ω = 1`, `γ/Ω = 0.1`, 40 steps, 160
  samples, one fold of 4, every arm):

    | options | wall time |
    |---|---|
    | none (`ΩT = π`, without `--omega-t`) | 5.7 s |
    | `5π`, one readout | 6.3 s |
    | `5π`, `--readout-times 0.25 0.5 0.75 1 1.25` | 6.8 to 7.3 s (18.8 s on the first, cold start) |
    | `5π`, one readout, `--correlations` | 6.7 s |
    | `5π`, five readouts, `--correlations` | 6.3 s |

  At that size the start-up dominates, so `--quick` says nothing about the full run: its
  features take 0.03 to 0.2 s per matrix.
- **One fold at full settings**, `--folds 13 --max-folds 1` with the options of *Reproduce*,
  to replace an extrapolation by a measurement:

    | run | positive control | Iranian Churn |
    |---|---|---|
    | `K5` | 64.3 s | about 506 s |
    | `5π, K = 1` | 48.6 s | 411.9 s |
    | `K5+pairs` | 67.0 s | 523.3 s |

  Iranian Churn's `K5` fold was run with every arm: 843.0 s, of which its C, D and `D-hybrid`
  lines record 337.2 s of tuning and training, so arms A and B took about 506 s. Its largest
  part is arm A's features at `γ/Ω = 0.1`: the matrices of the fold and of its three tuning
  folds took 213 s at the four `V/Ω` together, against 13 s at `γ = 0`.
- **Estimate of the full run,** 13 folds each:

    | run | positive control | Iranian Churn |
    |---|---|---|
    | `K5` | 0.23 h | 1.83 h |
    | `5π, K = 1` | 0.18 h | 1.49 h |
    | `K5+pairs` | 0.24 h | 1.89 h |
    | total | 0.65 h | 5.21 h |

  **About 5.9 hours of this machine,** 3.7 without the pair correlations, against a budget of
  about 10. The published lines cost nothing.

## Results

None yet: the run starts after this section is committed.

## Limits

Any result of this run carries #502's *Limits* (four atoms, one chain, the two-level
approximation, the dephasing model, exact readout, the datasets, the fold intervals), and in
addition:

- **The heads differ in width.** `K5`'s heads have 21 and 177 parameters, the references' 5
  and 49 (*The readout*), so a difference against a reference is that of the features and of
  the head together, under the same tuning budget in trials.
- **At 5π arm B's one-readout features lose injectivity.** Without interactions and at
  `γ = 0` a single readout at the end of a pulse of area `ΩT` is `sin²(ΩT s/2)/s²` per atom,
  which at `5π`
  vanishes at `s = 1.2` and `1.6` inside `(1, 2)`: two inputs give one feature (runner
  docstring, *What stops holding at `ΩT ≠ π`*). `K5` keeps block 1, the injective π readout.
  So B's row in F3 and every A − B cell of F2 and F3 partly measure that loss, not only what
  the readouts add.
- **The statements of `docs/rydberg-model.md` made for `ΩT = π`** (the injectivity of `f`, the
  π pulse's decay formula) do not hold at `5π`; the neglect of decay still does, since
  `T = 1.25 µs <= τ_r/100 = 1.5 µs` up to `ΩT = 6π` at the reference Ω (runner docstring).
- **The ideal model only.** This is not a device run: exact expectation values, no detection
  error, fixed positions, a square pulse. #776 (PR #786) asks what survives on device
  settings, and a device version of this study is a later issue.
