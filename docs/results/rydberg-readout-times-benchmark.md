# Do readouts at several times add anything a head can use?

The run of [the Rydberg features benchmark](rydberg-features-benchmark.md) (#502) repeated with
the reservoir readout, behind #821. #804, #805 and #810 let the runner read arms A and B at
several times along a longer pulse, the readout of quantum reservoir learning
(`docs/rydberg-model.md`, *Quantum reservoir learning*, #806), and #820 adds the pair
correlations of the same embedding. This note asks whether reading the reservoir at five times
gives a head anything that one readout at the end of a pulse does not. It reports records,
intervals and Holm-corrected paired tests, as #502's note does, and the reader is assumed to
know that note. It makes no claim of advantage.

**Pre-registered, then run.** The section *Pre-registration* below, with the commands, the
comparisons and their Holm families, was committed (`f46c4f0`) before any full run and is
unchanged since. The run took 5.3 hours of this machine (*Results*). In short, within the
limits stated below: five readouts of a 5π pulse beat one readout at its end in 30 of 32 rows
of arm A, but that one readout itself scores below the published single readout at `π` in 30
of the 32 rows (records of two files, not a test); against the published readout the five
readouts gain in 8 of 16 rows of arm A on the positive control and in 4 of 16 on Iranian
Churn, all four at `V/Ω = 1`, and lose in none; and on Iranian Churn the interactions still
add nothing a head could use (*What the results show*).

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

- **Raw results:** six files in `docs/results/`, the runner's exact JSONL, xz-compressed, 416
  lines each (13 folds × 32 lines of arms A and B), written by the commands of *Reproduce* at
  commit `f46c4f0` (the code of `2f49289`; that commit added this page only):
  `rydberg_readout_times_{control,churn}_{k5,k1,k5_pairs}.jsonl.xz`. The published files are
  unchanged.
- **Deviations from the pre-registration:** none in the design. Every run used the options
  of *Reproduce*, each with an empty cache directory of its own, one at a time, and none was
  repeated. Iranian Churn was read from an existing local copy of `Customer Churn.csv`, so
  without `--download`; its lines record the `data_sha256` of #502's lines. The commands of
  *Reproduce* name no cache directory, so as written the six runs share the default
  `rydberg_features_cache`; to start each from an empty cache, add `--cache-dir` with a new
  directory per run, or `--no-cache`. No line of the six files records a cache hit, in its
  fold or in any tuning fold.
- **Run time,** wall time measured by `/usr/bin/time` per run: positive control 691.7 s
  (`K5`), 519.6 s (`5π, K = 1`) and 717.1 s (`K5+pairs`); Iranian Churn 6,670.6 s, 4,481.2 s
  and 5,937.2 s. In all 19,017 s, **5.3 hours**, against the estimate of 5.9. The last run
  (`K5+pairs` on Iranian Churn) started at 00:39 and ended at 18:45 local time: the machine
  was most likely suspended in between, and that span is clock time, not compute time.
- **The tables** are the output of `examples/summarise_rydberg_benchmark.py` for the six
  families of *Comparisons and their Holm families*, unchanged except that each heading is
  moved down two levels and one part is left out. Without arm C in a file, the section *Every
  arm against the classical baselines* of its own summary is one line that says so (#830). The
  part left out is the section of `K5 --against π` on
  Iranian Churn that says #502's file also holds a positive control, "not compared". In the
  `--against` tables the headings name the two files, and every difference is the first file
  named minus the second (#829; the "device" and "ideal" of *Pre-registration* are the
  summariser's headings before it). Columns and marks are those of #502's note: `n` folds,
  the 95 % t-interval, `dim` and `params`, the seconds of feature simulation, and per
  comparison the mean MCC difference with its Holm-adjusted p-value (✓: at most α = 0.05 in
  its own family).

### Positive control

#### F1: `K5` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.573 ± 0.095 | [0.516, 0.631] | 0.871 ± 0.040 | [0.847, 0.895] | 20 | 21 | 0.11 | 0.42 | 0.12 |
| A | linear | 3 | 0 | 13 | 0.447 ± 0.089 | [0.393, 0.501] | 0.759 ± 0.064 | [0.721, 0.797] | 20 | 21 | 0.11 | 0.43 | 0.10 |
| A | linear | 10 | 0 | 13 | 0.613 ± 0.117 | [0.542, 0.684] | 0.861 ± 0.060 | [0.825, 0.897] | 20 | 21 | 0.10 | 0.39 | 0.08 |
| A | linear | 100 | 0 | 13 | 0.219 ± 0.142 | [0.133, 0.305] | 0.658 ± 0.078 | [0.611, 0.704] | 20 | 21 | 0.11 | 0.40 | 0.09 |
| A | linear | 1 | 0.1 | 13 | 0.477 ± 0.112 | [0.409, 0.545] | 0.855 ± 0.051 | [0.824, 0.886] | 20 | 21 | 0.97 | 3.63 | 0.11 |
| A | linear | 3 | 0.1 | 13 | 0.485 ± 0.078 | [0.438, 0.533] | 0.798 ± 0.062 | [0.761, 0.836] | 20 | 21 | 0.95 | 3.70 | 0.09 |
| A | linear | 10 | 0.1 | 13 | 0.625 ± 0.105 | [0.561, 0.688] | 0.866 ± 0.057 | [0.831, 0.900] | 20 | 21 | 0.95 | 3.63 | 0.12 |
| A | linear | 100 | 0.1 | 13 | 0.265 ± 0.174 | [0.160, 0.370] | 0.674 ± 0.102 | [0.612, 0.736] | 20 | 21 | 0.96 | 3.61 | 0.09 |
| A | mlp | 1 | 0 | 13 | 0.740 ± 0.093 | [0.684, 0.797] | 0.913 ± 0.044 | [0.886, 0.939] | 20 | 177 | 0.11 | 0.42 | 0.17 |
| A | mlp | 3 | 0 | 13 | 0.569 ± 0.088 | [0.516, 0.623] | 0.838 ± 0.065 | [0.799, 0.877] | 20 | 177 | 0.11 | 0.43 | 0.13 |
| A | mlp | 10 | 0 | 13 | 0.622 ± 0.073 | [0.577, 0.666] | 0.880 ± 0.057 | [0.846, 0.915] | 20 | 177 | 0.10 | 0.39 | 0.12 |
| A | mlp | 100 | 0 | 13 | 0.656 ± 0.096 | [0.598, 0.713] | 0.898 ± 0.065 | [0.858, 0.937] | 20 | 177 | 0.11 | 0.40 | 0.18 |
| A | mlp | 1 | 0.1 | 13 | 0.755 ± 0.090 | [0.700, 0.809] | 0.936 ± 0.042 | [0.910, 0.961] | 20 | 177 | 0.97 | 3.63 | 0.20 |
| A | mlp | 3 | 0.1 | 13 | 0.632 ± 0.130 | [0.553, 0.711] | 0.895 ± 0.064 | [0.856, 0.933] | 20 | 177 | 0.95 | 3.70 | 0.12 |
| A | mlp | 10 | 0.1 | 13 | 0.675 ± 0.055 | [0.642, 0.709] | 0.913 ± 0.045 | [0.886, 0.940] | 20 | 177 | 0.95 | 3.63 | 0.17 |
| A | mlp | 100 | 0.1 | 13 | 0.709 ± 0.087 | [0.656, 0.761] | 0.927 ± 0.043 | [0.901, 0.953] | 20 | 177 | 0.96 | 3.61 | 0.16 |
| B | linear | – | 0 | 13 | 0.064 ± 0.159 | [-0.032, 0.160] | 0.516 ± 0.071 | [0.473, 0.560] | 20 | 21 | 0.11 | 0.41 | 0.08 |
| B | linear | – | 0.1 | 13 | 0.115 ± 0.129 | [0.037, 0.193] | 0.498 ± 0.076 | [0.452, 0.544] | 20 | 21 | 0.96 | 3.64 | 0.07 |
| B | mlp | – | 0 | 13 | 0.690 ± 0.100 | [0.630, 0.750] | 0.931 ± 0.027 | [0.915, 0.948] | 20 | 177 | 0.11 | 0.41 | 0.16 |
| B | mlp | – | 0.1 | 13 | 0.748 ± 0.109 | [0.682, 0.814] | 0.937 ± 0.033 | [0.918, 0.957] | 20 | 177 | 0.96 | 3.64 | 0.14 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.509 (0.0039 ✓) | +0.362 (0.0039 ✓) |
| 3 | +0.383 (0.0039 ✓) | +0.371 (0.0054 ✓) |
| 10 | +0.549 (0.0039 ✓) | +0.510 (0.0039 ✓) |
| 100 | +0.155 (0.1963) | +0.150 (0.1196) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.050 (0.4712) | +0.007 (1.0000) |
| 3 | -0.121 (0.0725) | -0.116 (0.0977) |
| 10 | -0.069 (0.4712) | -0.072 (0.0464 ✓) |
| 100 | -0.035 (0.5947) | -0.039 (0.4712) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1.037 | 1.015 | 3.127 | 0.209 | 9.677 | 7.428 | 0.065 | 0.003 |
| 3 | 0 | 1.020 | 1.015 | 1.610 | 0.209 | 13.585 | 7.428 | 0.048 | 0.003 |
| 10 | 0 | 1.038 | 1.015 | 3.658 | 0.209 | 9.006 | 7.428 | 0.069 | 0.003 |
| 100 | 0 | 1.013 | 1.015 | 0.711 | 0.209 | 11.412 | 7.428 | 0.026 | 0.003 |
| 1 | 0.1 | 1.042 | 1.017 | 2.630 | 0.207 | 7.604 | 6.745 | 0.066 | 0.003 |
| 3 | 0.1 | 1.029 | 1.017 | 2.058 | 0.207 | 9.788 | 6.745 | 0.050 | 0.003 |
| 10 | 0.1 | 1.042 | 1.017 | 3.697 | 0.207 | 6.771 | 6.745 | 0.055 | 0.003 |
| 100 | 0.1 | 1.018 | 1.017 | 0.875 | 0.207 | 8.163 | 6.745 | 0.020 | 0.003 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.57 | 8 | 0.1485 |
| linear | fisher_ratio | 0.86 | 8 | 0.0105 |
| linear | effective_rank | -0.14 | 8 | 0.7582 |
| linear | kernel_alignment | 0.71 | 8 | 0.0606 |
| mlp | distance_ratio | 0.14 | 8 | 0.7479 |
| mlp | fisher_ratio | 0.00 | 8 | 1.0000 |
| mlp | effective_rank | -0.29 | 8 | 0.5029 |
| mlp | kernel_alignment | 0.24 | 8 | 0.5724 |

#### F2: `5π, K = 1` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.122 ± 0.158 | [0.026, 0.217] | 0.623 ± 0.080 | [0.575, 0.671] | 4 | 5 | 0.02 | 0.08 | 0.09 |
| A | linear | 3 | 0 | 13 | 0.107 ± 0.098 | [0.048, 0.167] | 0.582 ± 0.086 | [0.530, 0.634] | 4 | 5 | 0.02 | 0.08 | 0.07 |
| A | linear | 10 | 0 | 13 | 0.125 ± 0.184 | [0.014, 0.237] | 0.546 ± 0.080 | [0.498, 0.594] | 4 | 5 | 0.02 | 0.08 | 0.07 |
| A | linear | 100 | 0 | 13 | 0.073 ± 0.134 | [-0.008, 0.154] | 0.531 ± 0.068 | [0.490, 0.573] | 4 | 5 | 0.02 | 0.08 | 0.08 |
| A | linear | 1 | 0.1 | 13 | 0.272 ± 0.136 | [0.190, 0.354] | 0.704 ± 0.078 | [0.657, 0.752] | 4 | 5 | 0.71 | 2.80 | 0.08 |
| A | linear | 3 | 0.1 | 13 | 0.155 ± 0.131 | [0.076, 0.234] | 0.628 ± 0.100 | [0.568, 0.688] | 4 | 5 | 0.72 | 2.75 | 0.08 |
| A | linear | 10 | 0.1 | 13 | 0.109 ± 0.181 | [-0.000, 0.219] | 0.573 ± 0.110 | [0.507, 0.640] | 4 | 5 | 0.72 | 2.74 | 0.06 |
| A | linear | 100 | 0.1 | 13 | 0.057 ± 0.123 | [-0.017, 0.131] | 0.522 ± 0.061 | [0.485, 0.559] | 4 | 5 | 0.71 | 2.77 | 0.09 |
| A | mlp | 1 | 0 | 13 | 0.272 ± 0.110 | [0.206, 0.339] | 0.708 ± 0.059 | [0.673, 0.744] | 4 | 49 | 0.02 | 0.08 | 0.17 |
| A | mlp | 3 | 0 | 13 | 0.048 ± 0.149 | [-0.041, 0.138] | 0.599 ± 0.112 | [0.531, 0.666] | 4 | 49 | 0.02 | 0.08 | 0.09 |
| A | mlp | 10 | 0 | 13 | 0.392 ± 0.180 | [0.283, 0.500] | 0.707 ± 0.080 | [0.659, 0.755] | 4 | 49 | 0.02 | 0.08 | 0.13 |
| A | mlp | 100 | 0 | 13 | 0.106 ± 0.148 | [0.016, 0.195] | 0.598 ± 0.069 | [0.556, 0.640] | 4 | 49 | 0.02 | 0.08 | 0.12 |
| A | mlp | 1 | 0.1 | 13 | 0.433 ± 0.099 | [0.373, 0.492] | 0.799 ± 0.053 | [0.767, 0.831] | 4 | 49 | 0.71 | 2.80 | 0.16 |
| A | mlp | 3 | 0.1 | 13 | 0.187 ± 0.210 | [0.060, 0.314] | 0.692 ± 0.101 | [0.631, 0.754] | 4 | 49 | 0.72 | 2.75 | 0.15 |
| A | mlp | 10 | 0.1 | 13 | 0.571 ± 0.102 | [0.509, 0.632] | 0.798 ± 0.082 | [0.749, 0.848] | 4 | 49 | 0.72 | 2.74 | 0.16 |
| A | mlp | 100 | 0.1 | 13 | 0.278 ± 0.163 | [0.179, 0.376] | 0.692 ± 0.106 | [0.628, 0.755] | 4 | 49 | 0.71 | 2.77 | 0.18 |
| B | linear | – | 0 | 13 | 0.098 ± 0.108 | [0.033, 0.163] | 0.523 ± 0.068 | [0.482, 0.564] | 4 | 5 | 0.02 | 0.08 | 0.09 |
| B | linear | – | 0.1 | 13 | 0.138 ± 0.152 | [0.046, 0.230] | 0.520 ± 0.076 | [0.474, 0.566] | 4 | 5 | 0.71 | 2.76 | 0.08 |
| B | mlp | – | 0 | 13 | 0.462 ± 0.127 | [0.385, 0.539] | 0.780 ± 0.118 | [0.708, 0.851] | 4 | 49 | 0.02 | 0.08 | 0.11 |
| B | mlp | – | 0.1 | 13 | 0.527 ± 0.109 | [0.461, 0.593] | 0.825 ± 0.064 | [0.786, 0.864] | 4 | 49 | 0.71 | 2.76 | 0.15 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.023 (1.0000) | +0.134 (0.2927) |
| 3 | +0.009 (1.0000) | +0.017 (1.0000) |
| 10 | +0.027 (1.0000) | -0.029 (1.0000) |
| 100 | -0.025 (1.0000) | -0.081 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.189 (0.0146 ✓) | -0.094 (0.6812) |
| 3 | -0.413 (0.0095 ✓) | -0.339 (0.0039 ✓) |
| 10 | -0.070 (1.0000) | +0.044 (1.0000) |
| 100 | -0.356 (0.0073 ✓) | -0.249 (0.0073 ✓) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1.039 | 1.013 | 0.244 | 0.021 | 2.685 | 3.998 | 0.050 | 0.003 |
| 3 | 0 | 1.005 | 1.013 | 0.112 | 0.021 | 3.564 | 3.998 | 0.011 | 0.003 |
| 10 | 0 | 1.015 | 1.013 | 0.110 | 0.021 | 3.627 | 3.998 | 0.016 | 0.003 |
| 100 | 0 | 1.002 | 1.013 | 0.040 | 0.021 | 3.116 | 3.998 | 0.003 | 0.003 |
| 1 | 0.1 | 1.045 | 1.016 | 0.344 | 0.018 | 3.149 | 3.998 | 0.061 | 0.002 |
| 3 | 0.1 | 1.011 | 1.016 | 0.082 | 0.018 | 3.773 | 3.998 | 0.011 | 0.002 |
| 10 | 0.1 | 1.027 | 1.016 | 0.149 | 0.018 | 3.511 | 3.998 | 0.016 | 0.002 |
| 100 | 0.1 | 1.007 | 1.016 | 0.057 | 0.018 | 2.927 | 3.998 | 0.003 | 0.002 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.67 | 8 | 0.0832 |
| linear | fisher_ratio | 0.57 | 8 | 0.1525 |
| linear | effective_rank | 0.24 | 8 | 0.5801 |
| linear | kernel_alignment | 0.67 | 8 | 0.0832 |
| mlp | distance_ratio | 0.69 | 8 | 0.0710 |
| mlp | fisher_ratio | 0.50 | 8 | 0.2171 |
| mlp | effective_rank | 0.00 | 8 | 1.0000 |
| mlp | kernel_alignment | 0.69 | 8 | 0.0710 |

#### F3: `K5` against `5π, K = 1`

Paired by fold: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_readout_times_control_k1.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: none.

##### Every row: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_readout_times_control_k1.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_readout_times_control_k1.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.452 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.339 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.488 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | +0.146 | 13 | 0.0327 | 2.44e-04 | 0.1963 | +0.67 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.205 | 13 | 4.88e-04 | 2.44e-04 | 0.0088 **✓** | +0.98 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.330 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.516 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.208 | 13 | 7.32e-04 | 2.44e-04 | 0.0110 **✓** | +0.96 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | +0.468 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.521 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.230 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.550 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.322 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.445 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.105 | 13 | 0.0081 | 2.44e-04 | 0.0725 | +0.80 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.431 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/linear γ/Ω=0 | 13 | -0.034 | 13 | 0.6848 | 2.44e-04 | 1.0000 | -0.14 |
| B/linear γ/Ω=0.1 | 13 | -0.023 | 13 | 0.4143 | 2.44e-04 | 1.0000 | -0.27 |
| B/mlp γ/Ω=0 | 13 | +0.228 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/mlp γ/Ω=0.1 | 13 | +0.221 | 13 | 4.88e-04 | 2.44e-04 | 0.0088 **✓** | +0.98 |

##### A − B: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_readout_times_control_k1.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_control_k5.jsonl.xz`) − (A − B in `docs/results/rydberg_readout_times_control_k1.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.486 (0.0088 ✓) | +0.228 (0.0376 ✓) |
| 3 | +0.373 (0.0088 ✓) | +0.354 (0.0088 ✓) |
| 10 | +0.522 (0.0110 ✓) | +0.539 (0.0088 ✓) |
| 100 | +0.180 (0.3770) | +0.231 (0.0464 ✓) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.240 (0.0088 ✓) | +0.101 (0.1990) |
| 3 | +0.293 (0.0110 ✓) | +0.223 (0.1074) |
| 10 | +0.001 (1.0000) | -0.116 (0.1196) |
| 100 | +0.322 (0.0088 ✓) | +0.210 (0.0205 ✓) |

#### F4: `K5` against the published lines (`π`)

Paired by fold: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_features_geometries_control_chain.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: in `docs/results/rydberg_readout_times_control_k5.jsonl.xz` none, in `docs/results/rydberg_features_geometries_control_chain.jsonl.xz` 49 (A/linear chain V/Ω=0.1 γ/Ω=0, A/linear chain V/Ω=0.3 γ/Ω=0, A/linear chain V/Ω=30 γ/Ω=0, A/linear chain V/Ω=0.1 γ/Ω=0.1, A/linear chain V/Ω=0.3 γ/Ω=0.1, A/linear chain V/Ω=30 γ/Ω=0.1, A/linear chain V/Ω=0.1 γ/Ω=1, A/linear chain V/Ω=0.3 γ/Ω=1, A/linear chain V/Ω=1 γ/Ω=1, A/linear chain V/Ω=3 γ/Ω=1, A/linear chain V/Ω=10 γ/Ω=1, A/linear chain V/Ω=30 γ/Ω=1, A/linear chain V/Ω=100 γ/Ω=1, A/linear chain V/Ω=0.1 γ/Ω=10, A/linear chain V/Ω=0.3 γ/Ω=10, A/linear chain V/Ω=1 γ/Ω=10, A/linear chain V/Ω=3 γ/Ω=10, A/linear chain V/Ω=10 γ/Ω=10, A/linear chain V/Ω=30 γ/Ω=10, A/linear chain V/Ω=100 γ/Ω=10, A/mlp chain V/Ω=0.1 γ/Ω=0, A/mlp chain V/Ω=0.3 γ/Ω=0, A/mlp chain V/Ω=30 γ/Ω=0, A/mlp chain V/Ω=0.1 γ/Ω=0.1, A/mlp chain V/Ω=0.3 γ/Ω=0.1, A/mlp chain V/Ω=30 γ/Ω=0.1, A/mlp chain V/Ω=0.1 γ/Ω=1, A/mlp chain V/Ω=0.3 γ/Ω=1, A/mlp chain V/Ω=1 γ/Ω=1, A/mlp chain V/Ω=3 γ/Ω=1, A/mlp chain V/Ω=10 γ/Ω=1, A/mlp chain V/Ω=30 γ/Ω=1, A/mlp chain V/Ω=100 γ/Ω=1, A/mlp chain V/Ω=0.1 γ/Ω=10, A/mlp chain V/Ω=0.3 γ/Ω=10, A/mlp chain V/Ω=1 γ/Ω=10, A/mlp chain V/Ω=3 γ/Ω=10, A/mlp chain V/Ω=10 γ/Ω=10, A/mlp chain V/Ω=30 γ/Ω=10, A/mlp chain V/Ω=100 γ/Ω=10, B/linear γ/Ω=1, B/linear γ/Ω=10, B/mlp γ/Ω=1, B/mlp γ/Ω=10, C/linear, C/mlp, D/linear, D/mlp, D-hybrid/hybrid).

##### Every row: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_features_geometries_control_chain.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_features_geometries_control_chain.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.062 | 13 | 0.1465 | 2.44e-04 | 1.0000 | +0.47 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.335 | 13 | 4.88e-04 | 2.44e-04 | 0.0156 **✓** | +0.98 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.276 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | +0.125 | 13 | 0.0134 | 2.44e-04 | 0.2148 | +0.76 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | -0.011 | 13 | 0.7354 | 2.44e-04 | 1.0000 | -0.12 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.368 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.308 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.113 | 13 | 0.0327 | 2.44e-04 | 0.4580 | +0.67 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | +0.143 | 13 | 0.0081 | 2.44e-04 | 0.1450 | +0.80 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.085 | 13 | 0.0046 | 2.44e-04 | 0.0881 | +0.85 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | -0.031 | 13 | 0.1909 | 2.44e-04 | 1.0000 | -0.43 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.127 | 13 | 0.0012 | 2.44e-04 | 0.0354 **✓** | +0.93 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.171 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.152 | 13 | 0.0012 | 2.44e-04 | 0.0354 **✓** | +0.93 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.007 | 13 | 0.8394 | 2.44e-04 | 1.0000 | +0.08 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.178 | 13 | 4.88e-04 | 2.44e-04 | 0.0156 **✓** | +0.98 |
| B/linear γ/Ω=0 | 13 | -0.071 | 13 | 0.2734 | 2.44e-04 | 1.0000 | -0.36 |
| B/linear γ/Ω=0.1 | 13 | -0.014 | 13 | 0.7354 | 2.44e-04 | 1.0000 | -0.12 |
| B/mlp γ/Ω=0 | 13 | -0.056 | 13 | 0.1465 | 2.44e-04 | 1.0000 | -0.47 |
| B/mlp γ/Ω=0.1 | 13 | -0.021 | 12 | 0.7910 | 4.88e-04 | 1.0000 | -0.10 |

##### A − B: `docs/results/rydberg_readout_times_control_k5.jsonl.xz` − `docs/results/rydberg_features_geometries_control_chain.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_control_k5.jsonl.xz`) − (A − B in `docs/results/rydberg_features_geometries_control_chain.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.133 (0.8855) | +0.002 (1.0000) |
| 3 | +0.406 (0.0610) | +0.382 (0.0354 ✓) |
| 10 | +0.347 (0.0752) | +0.321 (0.1450) |
| 100 | +0.196 (0.3992) | +0.126 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.199 (0.0610) | +0.192 (0.0752) |
| 3 | +0.140 (0.0610) | +0.174 (0.0752) |
| 10 | +0.024 (1.0000) | +0.028 (1.0000) |
| 100 | +0.183 (0.0156 ✓) | +0.200 (0.0444 ✓) |

#### F5: `K5+pairs` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.631 ± 0.108 | [0.566, 0.696] | 0.897 ± 0.040 | [0.873, 0.921] | 50 | 51 | 0.11 | 0.42 | 0.13 |
| A | linear | 3 | 0 | 13 | 0.548 ± 0.092 | [0.493, 0.604] | 0.802 ± 0.071 | [0.759, 0.844] | 50 | 51 | 0.11 | 0.42 | 0.10 |
| A | linear | 10 | 0 | 13 | 0.659 ± 0.105 | [0.595, 0.722] | 0.888 ± 0.055 | [0.855, 0.921] | 50 | 51 | 0.10 | 0.39 | 0.09 |
| A | linear | 100 | 0 | 13 | 0.475 ± 0.146 | [0.387, 0.563] | 0.819 ± 0.057 | [0.785, 0.854] | 50 | 51 | 0.10 | 0.38 | 0.10 |
| A | linear | 1 | 0.1 | 13 | 0.610 ± 0.110 | [0.544, 0.677] | 0.901 ± 0.043 | [0.874, 0.927] | 50 | 51 | 0.96 | 3.71 | 0.13 |
| A | linear | 3 | 0.1 | 13 | 0.578 ± 0.114 | [0.509, 0.646] | 0.826 ± 0.063 | [0.788, 0.865] | 50 | 51 | 0.97 | 3.69 | 0.12 |
| A | linear | 10 | 0.1 | 13 | 0.647 ± 0.091 | [0.592, 0.701] | 0.899 ± 0.048 | [0.870, 0.928] | 50 | 51 | 0.95 | 3.67 | 0.09 |
| A | linear | 100 | 0.1 | 13 | 0.462 ± 0.177 | [0.355, 0.569] | 0.837 ± 0.061 | [0.800, 0.873] | 50 | 51 | 0.95 | 3.70 | 0.13 |
| A | mlp | 1 | 0 | 13 | 0.677 ± 0.088 | [0.624, 0.730] | 0.923 ± 0.035 | [0.902, 0.944] | 50 | 417 | 0.11 | 0.42 | 0.14 |
| A | mlp | 3 | 0 | 13 | 0.679 ± 0.070 | [0.637, 0.722] | 0.877 ± 0.064 | [0.838, 0.916] | 50 | 417 | 0.11 | 0.42 | 0.15 |
| A | mlp | 10 | 0 | 13 | 0.654 ± 0.112 | [0.586, 0.721] | 0.910 ± 0.048 | [0.881, 0.940] | 50 | 417 | 0.10 | 0.39 | 0.11 |
| A | mlp | 100 | 0 | 13 | 0.663 ± 0.101 | [0.602, 0.724] | 0.912 ± 0.044 | [0.885, 0.938] | 50 | 417 | 0.10 | 0.38 | 0.12 |
| A | mlp | 1 | 0.1 | 13 | 0.714 ± 0.121 | [0.640, 0.787] | 0.927 ± 0.041 | [0.902, 0.952] | 50 | 417 | 0.96 | 3.71 | 0.13 |
| A | mlp | 3 | 0.1 | 13 | 0.683 ± 0.077 | [0.637, 0.730] | 0.905 ± 0.061 | [0.869, 0.942] | 50 | 417 | 0.97 | 3.69 | 0.16 |
| A | mlp | 10 | 0.1 | 13 | 0.707 ± 0.129 | [0.629, 0.785] | 0.926 ± 0.038 | [0.904, 0.949] | 50 | 417 | 0.95 | 3.67 | 0.12 |
| A | mlp | 100 | 0.1 | 13 | 0.768 ± 0.081 | [0.719, 0.817] | 0.932 ± 0.052 | [0.901, 0.964] | 50 | 417 | 0.95 | 3.70 | 0.13 |
| B | linear | – | 0 | 13 | 0.686 ± 0.092 | [0.631, 0.742] | 0.903 ± 0.059 | [0.868, 0.939] | 50 | 51 | 0.11 | 0.41 | 0.14 |
| B | linear | – | 0.1 | 13 | 0.683 ± 0.101 | [0.622, 0.744] | 0.904 ± 0.056 | [0.870, 0.938] | 50 | 51 | 0.96 | 3.69 | 0.12 |
| B | mlp | – | 0 | 13 | 0.709 ± 0.108 | [0.643, 0.774] | 0.919 ± 0.048 | [0.890, 0.948] | 50 | 417 | 0.11 | 0.41 | 0.13 |
| B | mlp | – | 0.1 | 13 | 0.695 ± 0.111 | [0.628, 0.762] | 0.921 ± 0.052 | [0.890, 0.952] | 50 | 417 | 0.96 | 3.69 | 0.12 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.055 (1.0000) | -0.073 (0.7493) |
| 3 | -0.138 (0.0256 ✓) | -0.105 (0.0793) |
| 10 | -0.028 (1.0000) | -0.036 (1.0000) |
| 100 | -0.212 (0.0479 ✓) | -0.221 (0.0117 ✓) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.031 (1.0000) | +0.019 (1.0000) |
| 3 | -0.029 (1.0000) | -0.012 (1.0000) |
| 10 | -0.055 (1.0000) | +0.012 (1.0000) |
| 100 | -0.045 (1.0000) | +0.073 (0.4775) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1.044 | 1.022 | 5.208 | 7.238 | 11.209 | 9.497 | 0.090 | 0.023 |
| 3 | 0 | 1.020 | 1.022 | 3.877 | 7.238 | 17.469 | 9.497 | 0.047 | 0.023 |
| 10 | 0 | 1.038 | 1.022 | 5.373 | 7.238 | 10.733 | 9.497 | 0.074 | 0.023 |
| 100 | 0 | 1.013 | 1.022 | 3.586 | 7.238 | 13.316 | 9.497 | 0.027 | 0.023 |
| 1 | 0.1 | 1.052 | 1.025 | 5.433 | 7.200 | 8.314 | 8.095 | 0.092 | 0.019 |
| 3 | 0.1 | 1.031 | 1.025 | 3.892 | 7.200 | 10.850 | 8.095 | 0.045 | 0.019 |
| 10 | 0.1 | 1.042 | 1.025 | 5.705 | 7.200 | 7.720 | 8.095 | 0.060 | 0.019 |
| 100 | 0.1 | 1.019 | 1.025 | 4.369 | 7.200 | 9.464 | 8.095 | 0.022 | 0.019 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.74 | 8 | 0.0442 |
| linear | fisher_ratio | 0.74 | 8 | 0.0414 |
| linear | effective_rank | -0.60 | 8 | 0.1295 |
| linear | kernel_alignment | 0.79 | 8 | 0.0270 |
| mlp | distance_ratio | 0.14 | 8 | 0.7547 |
| mlp | fisher_ratio | 0.31 | 8 | 0.4601 |
| mlp | effective_rank | -0.38 | 8 | 0.3599 |
| mlp | kernel_alignment | -0.12 | 8 | 0.7893 |

#### F6: `K5+pairs` against `K5`

Paired by fold: `docs/results/rydberg_readout_times_control_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_control_k5.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: none.

##### Every row: `docs/results/rydberg_readout_times_control_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_control_k5.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_control_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_control_k5.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.058 | 11 | 0.0703 | 9.77e-04 | 0.9844 | +0.62 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.102 | 13 | 0.0012 | 2.44e-04 | 0.0293 **✓** | +0.93 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.045 | 13 | 0.0574 | 2.44e-04 | 0.8606 | +0.60 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | +0.256 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.133 | 13 | 0.0081 | 2.44e-04 | 0.1772 | +0.80 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.092 | 13 | 0.0266 | 2.44e-04 | 0.5056 | +0.69 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.022 | 12 | 0.3394 | 4.88e-04 | 1.0000 | +0.33 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.197 | 13 | 7.32e-04 | 2.44e-04 | 0.0190 **✓** | +0.96 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | -0.063 | 13 | 0.0171 | 2.44e-04 | 0.3589 | -0.74 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.110 | 13 | 0.0024 | 2.44e-04 | 0.0562 | +0.89 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.032 | 13 | 0.0942 | 2.44e-04 | 1.0000 | +0.54 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.008 | 13 | 0.9460 | 2.44e-04 | 1.0000 | +0.03 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | -0.041 | 13 | 0.2734 | 2.44e-04 | 1.0000 | -0.36 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.051 | 13 | 0.1272 | 2.44e-04 | 1.0000 | +0.49 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.031 | 11 | 0.5771 | 9.77e-04 | 1.0000 | +0.21 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.059 | 12 | 0.0771 | 4.88e-04 | 1.0000 | +0.59 |
| B/linear γ/Ω=0 | 13 | +0.622 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/linear γ/Ω=0.1 | 13 | +0.568 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/mlp γ/Ω=0 | 13 | +0.019 | 13 | 0.7354 | 2.44e-04 | 1.0000 | +0.12 |
| B/mlp γ/Ω=0.1 | 13 | -0.053 | 12 | 0.0771 | 4.88e-04 | 1.0000 | -0.59 |

##### A − B: `docs/results/rydberg_readout_times_control_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_control_k5.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_control_k5_pairs.jsonl.xz`) − (A − B in `docs/results/rydberg_readout_times_control_k5.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.564 (0.0088 ✓) | -0.435 (0.0088 ✓) |
| 3 | -0.521 (0.0088 ✓) | -0.476 (0.0088 ✓) |
| 10 | -0.577 (0.0088 ✓) | -0.546 (0.0088 ✓) |
| 100 | -0.367 (0.0190 ✓) | -0.371 (0.0088 ✓) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.082 (1.0000) | +0.012 (1.0000) |
| 3 | +0.091 (0.7163) | +0.104 (0.7163) |
| 10 | +0.014 (1.0000) | +0.084 (0.7656) |
| 100 | -0.011 (1.0000) | +0.112 (0.4297) |

### Iranian Churn

#### F1: `K5` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.533 ± 0.046 | [0.505, 0.561] | 0.665 ± 0.039 | [0.642, 0.689] | 20 | 21 | 0.95 | 3.55 | 0.55 |
| A | linear | 3 | 0 | 13 | 0.552 ± 0.055 | [0.519, 0.586] | 0.601 ± 0.062 | [0.563, 0.638] | 20 | 21 | 0.96 | 3.60 | 0.64 |
| A | linear | 10 | 0 | 13 | 0.538 ± 0.043 | [0.511, 0.564] | 0.609 ± 0.053 | [0.577, 0.641] | 20 | 21 | 0.90 | 3.37 | 0.49 |
| A | linear | 100 | 0 | 13 | 0.454 ± 0.052 | [0.422, 0.485] | 0.530 ± 0.071 | [0.487, 0.573] | 20 | 21 | 0.88 | 3.30 | 0.48 |
| A | linear | 1 | 0.1 | 13 | 0.559 ± 0.051 | [0.528, 0.590] | 0.664 ± 0.045 | [0.636, 0.691] | 20 | 21 | 16.09 | 62.17 | 0.49 |
| A | linear | 3 | 0.1 | 13 | 0.535 ± 0.059 | [0.499, 0.571] | 0.631 ± 0.055 | [0.598, 0.664] | 20 | 21 | 16.44 | 63.42 | 0.58 |
| A | linear | 10 | 0.1 | 13 | 0.541 ± 0.049 | [0.511, 0.571] | 0.607 ± 0.053 | [0.575, 0.639] | 20 | 21 | 16.37 | 63.12 | 0.45 |
| A | linear | 100 | 0.1 | 13 | 0.474 ± 0.036 | [0.452, 0.495] | 0.554 ± 0.047 | [0.526, 0.583] | 20 | 21 | 16.59 | 63.36 | 0.60 |
| A | mlp | 1 | 0 | 13 | 0.622 ± 0.075 | [0.577, 0.668] | 0.768 ± 0.060 | [0.732, 0.804] | 20 | 177 | 0.95 | 3.55 | 1.08 |
| A | mlp | 3 | 0 | 13 | 0.602 ± 0.060 | [0.566, 0.639] | 0.765 ± 0.052 | [0.733, 0.796] | 20 | 177 | 0.96 | 3.60 | 0.93 |
| A | mlp | 10 | 0 | 13 | 0.604 ± 0.077 | [0.558, 0.651] | 0.758 ± 0.057 | [0.723, 0.792] | 20 | 177 | 0.90 | 3.37 | 0.74 |
| A | mlp | 100 | 0 | 13 | 0.593 ± 0.068 | [0.552, 0.634] | 0.727 ± 0.054 | [0.695, 0.760] | 20 | 177 | 0.88 | 3.30 | 0.66 |
| A | mlp | 1 | 0.1 | 13 | 0.623 ± 0.042 | [0.597, 0.648] | 0.774 ± 0.039 | [0.751, 0.798] | 20 | 177 | 16.09 | 62.17 | 0.98 |
| A | mlp | 3 | 0.1 | 13 | 0.592 ± 0.053 | [0.560, 0.624] | 0.729 ± 0.057 | [0.694, 0.763] | 20 | 177 | 16.44 | 63.42 | 0.98 |
| A | mlp | 10 | 0.1 | 13 | 0.586 ± 0.042 | [0.561, 0.612] | 0.716 ± 0.066 | [0.677, 0.756] | 20 | 177 | 16.37 | 63.12 | 0.69 |
| A | mlp | 100 | 0.1 | 13 | 0.604 ± 0.060 | [0.567, 0.640] | 0.734 ± 0.043 | [0.708, 0.760] | 20 | 177 | 16.59 | 63.36 | 1.10 |
| B | linear | – | 0 | 13 | 0.573 ± 0.049 | [0.543, 0.602] | 0.666 ± 0.057 | [0.631, 0.701] | 20 | 21 | 0.92 | 3.46 | 0.58 |
| B | linear | – | 0.1 | 13 | 0.535 ± 0.061 | [0.498, 0.572] | 0.662 ± 0.048 | [0.633, 0.690] | 20 | 21 | 16.30 | 62.59 | 0.48 |
| B | mlp | – | 0 | 13 | 0.611 ± 0.038 | [0.588, 0.634] | 0.749 ± 0.049 | [0.719, 0.779] | 20 | 177 | 0.92 | 3.46 | 0.69 |
| B | mlp | – | 0.1 | 13 | 0.603 ± 0.046 | [0.575, 0.631] | 0.752 ± 0.058 | [0.717, 0.787] | 20 | 177 | 16.30 | 62.59 | 1.10 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.040 (0.4253) | +0.023 (1.0000) |
| 3 | -0.020 (1.0000) | -0.000 (1.0000) |
| 10 | -0.035 (0.1470) | +0.006 (1.0000) |
| 100 | -0.119 (0.0039 ✓) | -0.062 (0.1208) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.012 (1.0000) | +0.020 (1.0000) |
| 3 | -0.008 (1.0000) | -0.011 (1.0000) |
| 10 | -0.006 (1.0000) | -0.016 (1.0000) |
| 100 | -0.018 (1.0000) | +0.001 (1.0000) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.953 | 1.045 | 3.380 | 3.222 | 9.098 | 7.149 | 0.070 | 0.145 |
| 3 | 0 | 1.023 | 1.045 | 3.048 | 3.222 | 12.847 | 7.149 | 0.113 | 0.145 |
| 10 | 0 | 1.058 | 1.045 | 3.467 | 3.222 | 8.141 | 7.149 | 0.145 | 0.145 |
| 100 | 0 | 1.013 | 1.045 | 2.257 | 3.222 | 11.176 | 7.149 | 0.048 | 0.145 |
| 1 | 0.1 | 0.954 | 1.041 | 3.519 | 3.232 | 7.445 | 6.525 | 0.088 | 0.142 |
| 3 | 0.1 | 1.046 | 1.041 | 3.208 | 3.232 | 9.249 | 6.525 | 0.146 | 0.142 |
| 10 | 0.1 | 1.070 | 1.041 | 3.481 | 3.232 | 6.165 | 6.525 | 0.161 | 0.142 |
| 100 | 0.1 | 1.014 | 1.041 | 2.369 | 3.232 | 8.046 | 6.525 | 0.078 | 0.142 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.31 | 8 | 0.4642 |
| linear | fisher_ratio | 0.81 | 8 | 0.0236 |
| linear | effective_rank | -0.50 | 8 | 0.2188 |
| linear | kernel_alignment | 0.71 | 8 | 0.0596 |
| mlp | distance_ratio | -0.55 | 8 | 0.1777 |
| mlp | fisher_ratio | 0.43 | 8 | 0.2965 |
| mlp | effective_rank | -0.31 | 8 | 0.4559 |
| mlp | kernel_alignment | -0.24 | 8 | 0.5813 |

#### F2: `5π, K = 1` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.305 ± 0.066 | [0.266, 0.345] | 0.308 ± 0.044 | [0.281, 0.335] | 4 | 5 | 0.18 | 0.66 | 0.45 |
| A | linear | 3 | 0 | 13 | 0.271 ± 0.077 | [0.224, 0.318] | 0.325 ± 0.064 | [0.287, 0.363] | 4 | 5 | 0.18 | 0.66 | 0.46 |
| A | linear | 10 | 0 | 13 | 0.274 ± 0.067 | [0.233, 0.314] | 0.375 ± 0.040 | [0.351, 0.399] | 4 | 5 | 0.17 | 0.62 | 0.44 |
| A | linear | 100 | 0 | 13 | 0.126 ± 0.074 | [0.081, 0.171] | 0.209 ± 0.035 | [0.187, 0.230] | 4 | 5 | 0.16 | 0.60 | 0.46 |
| A | linear | 1 | 0.1 | 13 | 0.388 ± 0.062 | [0.351, 0.425] | 0.519 ± 0.057 | [0.485, 0.553] | 4 | 5 | 9.91 | 38.30 | 0.47 |
| A | linear | 3 | 0.1 | 13 | 0.454 ± 0.049 | [0.424, 0.483] | 0.447 ± 0.068 | [0.406, 0.488] | 4 | 5 | 9.99 | 38.66 | 0.51 |
| A | linear | 10 | 0.1 | 13 | 0.383 ± 0.077 | [0.337, 0.430] | 0.488 ± 0.038 | [0.465, 0.511] | 4 | 5 | 9.93 | 38.30 | 0.39 |
| A | linear | 100 | 0.1 | 13 | 0.289 ± 0.081 | [0.240, 0.338] | 0.312 ± 0.041 | [0.288, 0.337] | 4 | 5 | 9.98 | 38.60 | 0.51 |
| A | mlp | 1 | 0 | 13 | 0.455 ± 0.047 | [0.427, 0.483] | 0.556 ± 0.044 | [0.529, 0.583] | 4 | 49 | 0.18 | 0.66 | 0.73 |
| A | mlp | 3 | 0 | 13 | 0.335 ± 0.055 | [0.302, 0.368] | 0.401 ± 0.042 | [0.376, 0.426] | 4 | 49 | 0.18 | 0.66 | 0.68 |
| A | mlp | 10 | 0 | 13 | 0.379 ± 0.057 | [0.345, 0.414] | 0.449 ± 0.059 | [0.414, 0.484] | 4 | 49 | 0.17 | 0.62 | 0.94 |
| A | mlp | 100 | 0 | 13 | 0.204 ± 0.059 | [0.168, 0.240] | 0.335 ± 0.068 | [0.294, 0.377] | 4 | 49 | 0.16 | 0.60 | 0.66 |
| A | mlp | 1 | 0.1 | 13 | 0.500 ± 0.050 | [0.470, 0.530] | 0.617 ± 0.050 | [0.587, 0.647] | 4 | 49 | 9.91 | 38.30 | 1.10 |
| A | mlp | 3 | 0.1 | 13 | 0.472 ± 0.046 | [0.444, 0.500] | 0.519 ± 0.090 | [0.464, 0.574] | 4 | 49 | 9.99 | 38.66 | 0.73 |
| A | mlp | 10 | 0.1 | 13 | 0.471 ± 0.066 | [0.432, 0.511] | 0.587 ± 0.055 | [0.554, 0.620] | 4 | 49 | 9.93 | 38.30 | 0.95 |
| A | mlp | 100 | 0.1 | 13 | 0.448 ± 0.035 | [0.426, 0.469] | 0.556 ± 0.063 | [0.517, 0.594] | 4 | 49 | 9.98 | 38.60 | 0.80 |
| B | linear | – | 0 | 13 | 0.494 ± 0.059 | [0.459, 0.530] | 0.577 ± 0.059 | [0.541, 0.612] | 4 | 5 | 0.17 | 0.64 | 0.38 |
| B | linear | – | 0.1 | 13 | 0.510 ± 0.058 | [0.475, 0.545] | 0.589 ± 0.063 | [0.551, 0.627] | 4 | 5 | 9.87 | 38.15 | 0.42 |
| B | mlp | – | 0 | 13 | 0.518 ± 0.045 | [0.491, 0.545] | 0.610 ± 0.067 | [0.570, 0.651] | 4 | 49 | 0.17 | 0.64 | 0.72 |
| B | mlp | – | 0.1 | 13 | 0.520 ± 0.055 | [0.486, 0.553] | 0.618 ± 0.054 | [0.586, 0.651] | 4 | 49 | 9.87 | 38.15 | 0.77 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.189 (0.0044 ✓) | -0.122 (0.0085 ✓) |
| 3 | -0.224 (0.0039 ✓) | -0.056 (0.0420 ✓) |
| 10 | -0.221 (0.0039 ✓) | -0.126 (0.0039 ✓) |
| 100 | -0.368 (0.0039 ✓) | -0.221 (0.0039 ✓) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.064 (0.0085 ✓) | -0.020 (0.4143) |
| 3 | -0.183 (0.0039 ✓) | -0.048 (0.0420 ✓) |
| 10 | -0.139 (0.0044 ✓) | -0.049 (0.0957) |
| 100 | -0.314 (0.0039 ✓) | -0.072 (0.0085 ✓) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.930 | 1.077 | 0.756 | 2.320 | 2.520 | 3.936 | 0.027 | 0.145 |
| 3 | 0 | 0.981 | 1.077 | 0.565 | 2.320 | 3.898 | 3.936 | 0.039 | 0.145 |
| 10 | 0 | 0.990 | 1.077 | 0.935 | 2.320 | 3.707 | 3.936 | 0.067 | 0.145 |
| 100 | 0 | 1.005 | 1.077 | 0.060 | 2.320 | 3.061 | 3.936 | 0.005 | 0.145 |
| 1 | 0.1 | 0.930 | 1.076 | 1.302 | 2.412 | 3.145 | 3.934 | 0.045 | 0.150 |
| 3 | 0.1 | 1.017 | 1.076 | 1.361 | 2.412 | 3.735 | 3.934 | 0.099 | 0.150 |
| 10 | 0.1 | 1.021 | 1.076 | 1.627 | 2.412 | 3.504 | 3.934 | 0.112 | 0.150 |
| 100 | 0.1 | 0.996 | 1.076 | 0.519 | 2.412 | 3.039 | 3.934 | 0.042 | 0.150 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | 0.12 | 8 | 0.7932 |
| linear | fisher_ratio | 0.81 | 8 | 0.0233 |
| linear | effective_rank | 0.05 | 8 | 0.9353 |
| linear | kernel_alignment | 0.62 | 8 | 0.1159 |
| mlp | distance_ratio | 0.00 | 8 | 1.0000 |
| mlp | fisher_ratio | 0.79 | 8 | 0.0299 |
| mlp | effective_rank | -0.02 | 8 | 0.9764 |
| mlp | kernel_alignment | 0.57 | 8 | 0.1536 |

#### F3: `K5` against `5π, K = 1`

Paired by fold: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k1.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: none.

##### Every row: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k1.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k1.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.227 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.281 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.264 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | +0.327 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.171 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.081 | 13 | 0.0012 | 2.44e-04 | 0.0134 **✓** | +0.93 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.157 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.184 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | +0.168 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.268 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.225 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.388 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.122 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.120 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.115 | 13 | 4.88e-04 | 2.44e-04 | 0.0088 **✓** | +0.98 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.156 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/linear γ/Ω=0 | 13 | +0.078 | 13 | 7.32e-04 | 2.44e-04 | 0.0095 **✓** | +0.96 |
| B/linear γ/Ω=0.1 | 13 | +0.025 | 13 | 0.1909 | 2.44e-04 | 0.5859 | +0.43 |
| B/mlp γ/Ω=0 | 13 | +0.093 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| B/mlp γ/Ω=0.1 | 13 | +0.083 | 13 | 0.0012 | 2.44e-04 | 0.0134 **✓** | +0.93 |

##### A − B: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k1.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_churn_k5.jsonl.xz`) − (A − B in `docs/results/rydberg_readout_times_churn_k1.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.149 (0.0088 ✓) | +0.145 (0.0088 ✓) |
| 3 | +0.203 (0.0088 ✓) | +0.056 (0.2393) |
| 10 | +0.186 (0.0088 ✓) | +0.132 (0.0095 ✓) |
| 100 | +0.249 (0.0088 ✓) | +0.159 (0.0273 ✓) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.075 (0.1289) | +0.040 (0.5859) |
| 3 | +0.175 (0.0088 ✓) | +0.037 (0.5859) |
| 10 | +0.133 (0.0154 ✓) | +0.032 (0.5859) |
| 100 | +0.296 (0.0088 ✓) | +0.073 (0.0325 ✓) |

#### F4: `K5` against the published lines (`π`)

Paired by fold: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: in `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` none, in `docs/results/rydberg_features_benchmark.jsonl.xz` 49 (A/linear chain V/Ω=0.1 γ/Ω=0, A/linear chain V/Ω=0.3 γ/Ω=0, A/linear chain V/Ω=30 γ/Ω=0, A/linear chain V/Ω=0.1 γ/Ω=0.1, A/linear chain V/Ω=0.3 γ/Ω=0.1, A/linear chain V/Ω=30 γ/Ω=0.1, A/linear chain V/Ω=0.1 γ/Ω=1, A/linear chain V/Ω=0.3 γ/Ω=1, A/linear chain V/Ω=1 γ/Ω=1, A/linear chain V/Ω=3 γ/Ω=1, A/linear chain V/Ω=10 γ/Ω=1, A/linear chain V/Ω=30 γ/Ω=1, A/linear chain V/Ω=100 γ/Ω=1, A/linear chain V/Ω=0.1 γ/Ω=10, A/linear chain V/Ω=0.3 γ/Ω=10, A/linear chain V/Ω=1 γ/Ω=10, A/linear chain V/Ω=3 γ/Ω=10, A/linear chain V/Ω=10 γ/Ω=10, A/linear chain V/Ω=30 γ/Ω=10, A/linear chain V/Ω=100 γ/Ω=10, A/mlp chain V/Ω=0.1 γ/Ω=0, A/mlp chain V/Ω=0.3 γ/Ω=0, A/mlp chain V/Ω=30 γ/Ω=0, A/mlp chain V/Ω=0.1 γ/Ω=0.1, A/mlp chain V/Ω=0.3 γ/Ω=0.1, A/mlp chain V/Ω=30 γ/Ω=0.1, A/mlp chain V/Ω=0.1 γ/Ω=1, A/mlp chain V/Ω=0.3 γ/Ω=1, A/mlp chain V/Ω=1 γ/Ω=1, A/mlp chain V/Ω=3 γ/Ω=1, A/mlp chain V/Ω=10 γ/Ω=1, A/mlp chain V/Ω=30 γ/Ω=1, A/mlp chain V/Ω=100 γ/Ω=1, A/mlp chain V/Ω=0.1 γ/Ω=10, A/mlp chain V/Ω=0.3 γ/Ω=10, A/mlp chain V/Ω=1 γ/Ω=10, A/mlp chain V/Ω=3 γ/Ω=10, A/mlp chain V/Ω=10 γ/Ω=10, A/mlp chain V/Ω=30 γ/Ω=10, A/mlp chain V/Ω=100 γ/Ω=10, B/linear γ/Ω=1, B/linear γ/Ω=10, B/mlp γ/Ω=1, B/mlp γ/Ω=10, C/linear, C/mlp, D/linear, D/mlp, D-hybrid/hybrid).

##### Every row: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.155 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.058 | 13 | 0.0046 | 2.44e-04 | 0.1299 | +0.85 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.030 | 13 | 0.1272 | 2.44e-04 | 1.0000 | +0.49 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | -0.019 | 13 | 0.1909 | 2.44e-04 | 1.0000 | -0.43 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.178 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.033 | 13 | 0.0574 | 2.44e-04 | 1.0000 | +0.60 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.024 | 13 | 0.1465 | 2.44e-04 | 1.0000 | +0.47 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.004 | 13 | 0.5879 | 2.44e-04 | 1.0000 | +0.19 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | +0.107 | 13 | 2.44e-04 | 2.44e-04 | 0.0088 **✓** | +1.00 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | +0.029 | 13 | 0.2163 | 2.44e-04 | 1.0000 | +0.41 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.038 | 13 | 0.0803 | 2.44e-04 | 1.0000 | +0.56 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.056 | 13 | 0.0398 | 2.44e-04 | 0.9153 | +0.65 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.121 | 13 | 7.32e-04 | 2.44e-04 | 0.0227 **✓** | +0.96 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.013 | 12 | 0.5186 | 4.88e-04 | 1.0000 | +0.23 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.036 | 13 | 0.0681 | 2.44e-04 | 1.0000 | +0.58 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.077 | 13 | 0.0034 | 2.44e-04 | 0.0991 | +0.87 |
| B/linear γ/Ω=0 | 13 | +0.015 | 13 | 0.4548 | 2.44e-04 | 1.0000 | +0.25 |
| B/linear γ/Ω=0.1 | 13 | -0.024 | 13 | 0.2439 | 2.44e-04 | 1.0000 | -0.38 |
| B/mlp γ/Ω=0 | 13 | +0.042 | 13 | 0.0171 | 2.44e-04 | 0.4102 | +0.74 |
| B/mlp γ/Ω=0.1 | 13 | +0.073 | 13 | 0.0012 | 2.44e-04 | 0.0366 **✓** | +0.93 |

##### A − B: `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` − `docs/results/rydberg_features_benchmark.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_churn_k5.jsonl.xz`) − (A − B in `docs/results/rydberg_features_benchmark.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.141 (0.0156 ✓) | +0.202 (0.0088 ✓) |
| 3 | +0.043 (1.0000) | +0.057 (0.3357) |
| 10 | +0.015 (1.0000) | +0.048 (0.2175) |
| 100 | -0.034 (1.0000) | +0.028 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.064 (0.2729) | +0.048 (1.0000) |
| 3 | -0.014 (1.0000) | -0.060 (1.0000) |
| 10 | -0.004 (1.0000) | -0.036 (1.0000) |
| 100 | +0.014 (1.0000) | +0.004 (1.0000) |

#### F5: `K5+pairs` on its own

Folds per row: [13].  Holm family: 16 comparisons at α = 0.05, first threshold α/m = 0.0031.

##### Scores

| arm | head | V/Ω | γ/Ω | n | MCC mean ± sd | MCC 95 % CI | PR-AUC mean ± sd | PR-AUC 95 % CI | dim | params | feature s | total feature s | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | linear | 1 | 0 | 13 | 0.605 ± 0.049 | [0.576, 0.635] | 0.715 ± 0.059 | [0.680, 0.751] | 50 | 51 | 0.90 | 3.33 | 0.63 |
| A | linear | 3 | 0 | 13 | 0.581 ± 0.068 | [0.540, 0.622] | 0.700 ± 0.060 | [0.663, 0.736] | 50 | 51 | 0.90 | 3.37 | 0.62 |
| A | linear | 10 | 0 | 13 | 0.540 ± 0.038 | [0.516, 0.563] | 0.668 ± 0.045 | [0.641, 0.696] | 50 | 51 | 0.84 | 3.17 | 0.54 |
| A | linear | 100 | 0 | 13 | 0.549 ± 0.053 | [0.517, 0.582] | 0.692 ± 0.042 | [0.667, 0.718] | 50 | 51 | 0.82 | 3.09 | 0.57 |
| A | linear | 1 | 0.1 | 13 | 0.598 ± 0.059 | [0.562, 0.634] | 0.691 ± 0.073 | [0.647, 0.735] | 50 | 51 | 13.19 | 50.91 | 0.50 |
| A | linear | 3 | 0.1 | 13 | 0.572 ± 0.045 | [0.544, 0.599] | 0.689 ± 0.048 | [0.660, 0.718] | 50 | 51 | 13.41 | 52.11 | 0.54 |
| A | linear | 10 | 0.1 | 13 | 0.544 ± 0.055 | [0.510, 0.577] | 0.674 ± 0.070 | [0.631, 0.716] | 50 | 51 | 13.22 | 51.14 | 0.58 |
| A | linear | 100 | 0.1 | 13 | 0.550 ± 0.075 | [0.505, 0.595] | 0.665 ± 0.068 | [0.624, 0.706] | 50 | 51 | 13.23 | 50.80 | 0.59 |
| A | mlp | 1 | 0 | 13 | 0.620 ± 0.047 | [0.592, 0.649] | 0.762 ± 0.048 | [0.733, 0.791] | 50 | 417 | 0.90 | 3.33 | 0.64 |
| A | mlp | 3 | 0 | 13 | 0.602 ± 0.056 | [0.568, 0.636] | 0.756 ± 0.035 | [0.735, 0.777] | 50 | 417 | 0.90 | 3.37 | 0.74 |
| A | mlp | 10 | 0 | 13 | 0.624 ± 0.058 | [0.589, 0.659] | 0.759 ± 0.036 | [0.737, 0.780] | 50 | 417 | 0.84 | 3.17 | 0.85 |
| A | mlp | 100 | 0 | 13 | 0.602 ± 0.048 | [0.573, 0.631] | 0.772 ± 0.031 | [0.753, 0.790] | 50 | 417 | 0.82 | 3.09 | 0.79 |
| A | mlp | 1 | 0.1 | 13 | 0.629 ± 0.056 | [0.596, 0.663] | 0.776 ± 0.054 | [0.744, 0.808] | 50 | 417 | 13.19 | 50.91 | 0.82 |
| A | mlp | 3 | 0.1 | 13 | 0.631 ± 0.058 | [0.596, 0.667] | 0.772 ± 0.039 | [0.749, 0.796] | 50 | 417 | 13.41 | 52.11 | 0.83 |
| A | mlp | 10 | 0.1 | 13 | 0.621 ± 0.081 | [0.572, 0.670] | 0.757 ± 0.045 | [0.730, 0.784] | 50 | 417 | 13.22 | 51.14 | 0.86 |
| A | mlp | 100 | 0.1 | 13 | 0.617 ± 0.051 | [0.586, 0.648] | 0.757 ± 0.039 | [0.733, 0.780] | 50 | 417 | 13.23 | 50.80 | 0.68 |
| B | linear | – | 0 | 13 | 0.582 ± 0.065 | [0.543, 0.621] | 0.689 ± 0.048 | [0.660, 0.718] | 50 | 51 | 0.87 | 3.26 | 0.68 |
| B | linear | – | 0.1 | 13 | 0.571 ± 0.053 | [0.539, 0.603] | 0.690 ± 0.050 | [0.660, 0.720] | 50 | 51 | 13.16 | 51.08 | 0.63 |
| B | mlp | – | 0 | 13 | 0.632 ± 0.050 | [0.602, 0.662] | 0.782 ± 0.051 | [0.752, 0.813] | 50 | 417 | 0.87 | 3.26 | 0.94 |
| B | mlp | – | 0.1 | 13 | 0.635 ± 0.055 | [0.602, 0.669] | 0.769 ± 0.053 | [0.737, 0.801] | 50 | 417 | 13.16 | 51.08 | 0.77 |

Degenerate PCA fits (#525): fold fit in 0 of 13 folds, a tuning fit in 0 of 13 folds.

##### A against B (MCC, paired by fold)

Mean ΔMCC = A − B over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.024 (0.8855) | +0.027 (0.6699) |
| 3 | -0.001 (1.0000) | +0.000 (1.0000) |
| 10 | -0.042 (0.8855) | -0.028 (0.4258) |
| 100 | -0.033 (1.0000) | -0.021 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.012 (1.0000) | -0.006 (1.0000) |
| 3 | -0.030 (0.5969) | -0.004 (1.0000) |
| 10 | -0.008 (1.0000) | -0.015 (1.0000) |
| 100 | -0.030 (1.0000) | -0.019 (1.0000) |

##### Every arm against the classical baselines (MCC, paired by fold)

(no arm C lines, so no arm is compared with a classical baseline)

##### Separation measures (real rows of the training part, mean over folds)

| V/Ω | γ/Ω | distance_ratio A | distance_ratio B | fisher_ratio A | fisher_ratio B | effective_rank A | effective_rank B | kernel_alignment A | kernel_alignment B |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.959 | 1.070 | 4.866 | 4.823 | 9.987 | 8.747 | 0.063 | 0.132 |
| 3 | 0 | 1.012 | 1.070 | 4.798 | 4.823 | 16.027 | 8.747 | 0.108 | 0.132 |
| 10 | 0 | 1.076 | 1.070 | 4.753 | 4.823 | 9.726 | 8.747 | 0.155 | 0.132 |
| 100 | 0 | 1.018 | 1.070 | 4.790 | 4.823 | 12.936 | 8.747 | 0.050 | 0.132 |
| 1 | 0.1 | 0.957 | 1.062 | 4.887 | 4.799 | 7.810 | 7.486 | 0.077 | 0.128 |
| 3 | 0.1 | 1.028 | 1.062 | 4.899 | 4.799 | 10.257 | 7.486 | 0.132 | 0.128 |
| 10 | 0.1 | 1.089 | 1.062 | 5.001 | 4.799 | 7.068 | 7.486 | 0.170 | 0.128 |
| 100 | 0.1 | 1.017 | 1.062 | 4.762 | 4.799 | 9.311 | 7.486 | 0.078 | 0.128 |

| head | measure | Spearman ρ (Δmeasure, ΔMCC) | n grid points | permutation p |
|---|---|---|---|---|
| linear | distance_ratio | -0.69 | 8 | 0.0678 |
| linear | fisher_ratio | 0.52 | 8 | 0.1982 |
| linear | effective_rank | -0.05 | 8 | 0.9338 |
| linear | kernel_alignment | -0.33 | 8 | 0.4234 |
| mlp | distance_ratio | 0.10 | 8 | 0.8381 |
| mlp | fisher_ratio | 0.38 | 8 | 0.3563 |
| mlp | effective_rank | -0.48 | 8 | 0.2451 |
| mlp | kernel_alignment | 0.33 | 8 | 0.4257 |

#### F6: `K5+pairs` against `K5`

Paired by fold: `docs/results/rydberg_readout_times_churn_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` (`--against`).  Folds per comparison: [13].  Holm family: 36 comparisons at α = 0.05, first threshold α/m = 0.0014; its own, apart from the family of each file's summary.

Rows of one file only, not compared: none.

##### Every row: `docs/results/rydberg_readout_times_churn_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` (MCC, paired by fold)

Mean ΔMCC = `docs/results/rydberg_readout_times_churn_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` over the folds (exact two-sided Wilcoxon p and Holm-adjusted p; ✓: at most α).

| row | n | mean ΔMCC | W pairs | p (exact) | p floor | p Holm | r_rb |
|---|---|---|---|---|---|---|---|
| A/linear chain V/Ω=1 γ/Ω=0 | 13 | +0.073 | 13 | 0.0105 | 2.44e-04 | 0.3674 | +0.78 |
| A/linear chain V/Ω=3 γ/Ω=0 | 13 | +0.029 | 13 | 0.0803 | 2.44e-04 | 1.0000 | +0.56 |
| A/linear chain V/Ω=10 γ/Ω=0 | 13 | +0.002 | 13 | 0.7354 | 2.44e-04 | 1.0000 | +0.12 |
| A/linear chain V/Ω=100 γ/Ω=0 | 13 | +0.096 | 13 | 0.0012 | 2.44e-04 | 0.0439 **✓** | +0.93 |
| A/linear chain V/Ω=1 γ/Ω=0.1 | 13 | +0.040 | 13 | 0.0327 | 2.44e-04 | 0.9814 | +0.67 |
| A/linear chain V/Ω=3 γ/Ω=0.1 | 13 | +0.037 | 13 | 0.1099 | 2.44e-04 | 1.0000 | +0.52 |
| A/linear chain V/Ω=10 γ/Ω=0.1 | 13 | +0.003 | 13 | 0.4548 | 2.44e-04 | 1.0000 | +0.25 |
| A/linear chain V/Ω=100 γ/Ω=0.1 | 13 | +0.077 | 13 | 0.0134 | 2.44e-04 | 0.4431 | +0.76 |
| A/mlp chain V/Ω=1 γ/Ω=0 | 13 | -0.002 | 13 | 0.8926 | 2.44e-04 | 1.0000 | +0.05 |
| A/mlp chain V/Ω=3 γ/Ω=0 | 13 | -0.000 | 13 | 0.7354 | 2.44e-04 | 1.0000 | +0.12 |
| A/mlp chain V/Ω=10 γ/Ω=0 | 13 | +0.019 | 13 | 0.2163 | 2.44e-04 | 1.0000 | +0.41 |
| A/mlp chain V/Ω=100 γ/Ω=0 | 13 | +0.010 | 13 | 0.7869 | 2.44e-04 | 1.0000 | -0.10 |
| A/mlp chain V/Ω=1 γ/Ω=0.1 | 13 | +0.007 | 13 | 0.7869 | 2.44e-04 | 1.0000 | +0.10 |
| A/mlp chain V/Ω=3 γ/Ω=0.1 | 13 | +0.040 | 13 | 0.0574 | 2.44e-04 | 1.0000 | +0.60 |
| A/mlp chain V/Ω=10 γ/Ω=0.1 | 13 | +0.035 | 13 | 0.1465 | 2.44e-04 | 1.0000 | +0.47 |
| A/mlp chain V/Ω=100 γ/Ω=0.1 | 13 | +0.013 | 13 | 0.6355 | 2.44e-04 | 1.0000 | +0.16 |
| B/linear γ/Ω=0 | 13 | +0.009 | 13 | 0.4973 | 2.44e-04 | 1.0000 | +0.23 |
| B/linear γ/Ω=0.1 | 13 | +0.036 | 13 | 0.0266 | 2.44e-04 | 0.8250 | +0.69 |
| B/mlp γ/Ω=0 | 13 | +0.021 | 13 | 0.2163 | 2.44e-04 | 1.0000 | +0.41 |
| B/mlp γ/Ω=0.1 | 13 | +0.033 | 13 | 0.0942 | 2.44e-04 | 1.0000 | +0.54 |

##### A − B: `docs/results/rydberg_readout_times_churn_k5_pairs.jsonl.xz` − `docs/results/rydberg_readout_times_churn_k5.jsonl.xz` (MCC, paired by fold)

Mean Δ(A − B) = (A − B in `docs/results/rydberg_readout_times_churn_k5_pairs.jsonl.xz`) − (A − B in `docs/results/rydberg_readout_times_churn_k5.jsonl.xz`) over the folds (Holm-adjusted p; ✓: at most α).

Head `linear`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | +0.064 (0.5469) | +0.003 (1.0000) |
| 3 | +0.020 (1.0000) | +0.000 (1.0000) |
| 10 | -0.007 (1.0000) | -0.033 (1.0000) |
| 100 | +0.087 (0.3674) | +0.041 (1.0000) |

Head `mlp`:

| V/Ω | γ/Ω = 0 | γ/Ω = 0.1 |
|---|---|---|
| 1 | -0.023 (1.0000) | -0.026 (1.0000) |
| 3 | -0.021 (1.0000) | +0.007 (1.0000) |
| 10 | -0.002 (1.0000) | +0.002 (1.0000) |
| 100 | -0.012 (1.0000) | -0.020 (1.0000) |

### What the results show

Everything below holds for four atoms on a chain, the ideal model, exact features, the
stated tuning budget, these eight grid points and these two datasets only. Each Holm p is of
its own family (F1 to F6), and a ✓ of one family is not set against one of another.

1. **More readouts of the same 5π pulse beat one readout at its end** (question 1, F3). Arm
   A's five-time readout scores above the 5π pulse read once in 14 of 16 rows on the
   positive control (+0.205 to +0.550, Holm p 0.0088 to 0.0110; not significant: the linear
   head at `V/Ω = 100`, `γ = 0`, +0.146, Holm 0.1963, and the MLP at `V/Ω = 10`, `γ/Ω =
   0.1`, +0.105, Holm 0.0725) and in 16 of 16 on Iranian Churn (+0.081 to +0.388, Holm p
   0.0088 to 0.0134). How much of this is the reference's own loss depends on the row. All
   three runs are paired on the same folds, so the mean of `K5 − (5π, K = 1)` is that of
   `K5 − π` (F4) plus that of `π − (5π, K = 1)`, and a row's `π − (5π, K = 1)` is its F3
   mean minus its F4 mean. That second part is more than half of the F3 mean in 21 of the 32
   rows (9 of 16 on the control, 12 of 16 on Iranian Churn) and at most half in the other 11.
   Those 11 hold 9 of the 12 rows where the five-time readout also gains significantly over
   `π` (point 2); the other three, the control's MLP at `V/Ω = 100` and at `V/Ω = 3`,
   `γ/Ω = 0.1`, are among the 21. On the control the linear head at `V/Ω = 3` gains +0.339
   and +0.330 over `5π, K = 1` and +0.335 and +0.368 over `π`, and on Iranian Churn at
   `V/Ω = 1` the means of `π − (5π, K = 1)` lie between −0.008 and +0.072. Arm A's mean MCC
   at one 5π readout is below that at `π` in 30 of the 32 rows; the two exceptions are the
   linear head at `V/Ω = 3`, `γ/Ω = 0.1` on the control (0.155 against 0.117) and at
   `V/Ω = 1`, `γ/Ω = 0.1` on Iranian Churn (0.388 against 0.380). On Iranian Churn it is
   0.126 to 0.454 with the linear head and 0.204 to 0.500 with the MLP, against 0.377 to 0.516
   and 0.502 to 0.579 at `π` (#502's lines at the same grid points). Arm B's single-atom
   feature is not injective at 5π (*Limits*), and its one 5π readout scores below `π` in 7 of
   its 8 rows (not the control's linear head at `γ/Ω = 0.1`, 0.138 against 0.128).
   `π − (5π, K = 1)` was not pre-registered, so all of these are records of two files, not
   tests (*Limits*). The 5π single readout's own A − B is significantly negative in all 8
   linear cells on Iranian Churn (−0.056 to −0.368, F2).
2. **Against the published map, the five-time readout gains at some grid points and loses at
   none** (question 2, F4). On the positive control arm A gains in 8 of 16 rows: the linear
   head at `V/Ω = 3` (+0.335 and +0.368, Holm p 0.0156 and 0.0088) and 10 (+0.276 and +0.308,
   0.0088 each), and the MLP at `V/Ω = 100` (+0.127, 0.0354; +0.178, 0.0156) and at
   `V/Ω` = 1 and 3 with `γ/Ω = 0.1` (+0.171, 0.0088; +0.152, 0.0354). At `V/Ω = 1`, the
   published map's best cell, the linear head gains nothing significant (+0.062 and −0.011,
   Holm 1.0000). On Iranian Churn arm A gains in 4 of 16 rows, all at `V/Ω = 1`, where #502
   found the interactions' one significant loss on this dataset (linear head, `γ = 0`): the
   linear head +0.155 and +0.178, the MLP +0.107 and +0.121 (Holm p 0.0088, 0.0088, 0.0088,
   0.0227). Elsewhere the differences lie between −0.019 and +0.077 (Holm p ≥ 0.0991). Arm B
   changes in one row of the 8, B/mlp at `γ/Ω = 0.1` on Iranian Churn (+0.073, Holm 0.0366).
   These differences mix more readouts, a longer pulse and wider heads (21 and 177
   parameters against 5 and 49; *Limits*).
3. **Under the five-time readout the interactions help the linear head on the positive
   control at three of four `V/Ω`, and add nothing on Iranian Churn** (question 3, F1). On
   the control, A − B with the linear head is +0.362 to +0.549 at `V/Ω` = 1, 3 and 10 at
   both rates (Holm p 0.0039 to 0.0054), where #502's single readout had one significant
   cell (`V/Ω = 1`, `γ = 0`); at `V/Ω = 100` it is +0.155 and +0.150 (Holm 0.1963 and
   0.1196). The MLP head's A − B lies between −0.121 and +0.050 with one significant loss
   (`V/Ω = 10`, `γ/Ω = 0.1`, −0.072, Holm 0.0464). On Iranian Churn the linear head's A − B
   lies between −0.119 and +0.023 with one significant cell, a loss (`V/Ω = 100`, `γ = 0`,
   −0.119, Holm 0.0039), and the MLP's between −0.018 and +0.020, none significant. The
   result of #502 for Iranian Churn, no gain a head could use from the interactions, holds
   for this readout too.
4. **The pair correlations change arm A in 4 of 32 rows, all gains, and on the control they
   give arm B's linear head the label's bond products** (question 4, F6). Arm A gains with
   the pairs in 3 of 16 rows on the control (the linear head at `V/Ω = 3`, `γ = 0`, +0.102,
   Holm 0.0293, and at `V/Ω = 100`, +0.256 and +0.197, Holm 0.0088 and 0.0190) and in 1 of
   16 on Iranian Churn (linear, `V/Ω = 100`, `γ = 0`, +0.096, Holm 0.0439), and loses in
   none. On the control arm B's linear head jumps by +0.622 and
   +0.568 (Holm 0.0088), as the pre-registration expected: its pair columns are products of
   two atoms' features and follow the label's bond products. So every linear A − B cell of
   the control falls (−0.367 to −0.577, Holm p ≤ 0.0190) and, with the pairs, the control's
   A − B is no check of the pipeline for either head. On Iranian Churn no B row and no
   A − B difference changes significantly.
5. **The positive control still detects the effect it is built for** without the pairs: the
   linear head's A − B of F1 (point 3) is that check, and every column of `K5`'s arm B is a
   function of its own atom's input, so its linear head stays near its floor (MCC 0.064 and
   0.115).
6. **No row here is compared with a classical baseline.** Arm C was not run (*Setup*). As
   records only: the best `K5` row on Iranian Churn, A/mlp at `V/Ω = 1`, `γ/Ω = 0.1`, has
   mean MCC 0.623, and #502's C/mlp on the same folds 0.632.
7. **Mechanism.** The separation measures of each file's own summary move with the A − B
   differences in places (for `K5` on the control, the linear head's ΔMCC and the Fisher
   ratio's Δ have ρ = 0.86, permutation p 0.0105), but over eight dependent grid points and
   without correction, so they rank the measures and test nothing.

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
  settings, and a device version of this study is a later issue. On a device each of the five
  times is a program of its own with shots of its own (`docs/rydberg-model.md`, *Readout*),
  so the readout costs five times the shots of one; exact features hide that cost.
- **Six families, not one per dataset.** The Holm correction controls the error within each
  family as printed, not across the six families of a dataset; read with all 156 of a
  dataset in one family, only comparisons with one sign in all 13 folds (exact p `2.44e-4`)
  could stay significant (*Why 13 folds suffice* counts them as won; a loss in all 13 folds
  has the same p). Such comparisons are 38 of the 66 significant cells on the control and 34
  of the 53 on Iranian Churn (in F3, 18 of 27 and 22 of 30), and 16 of these 72 are losses
  (for example F1's one significant cell on Iranian Churn). The other 47 would not stay
  significant (for example F4's A/mlp at `V/Ω = 100`, `γ = 0` on the control, exact p
  0.0012).
- **One reference is not tested against the other.** `5π, K = 1` against the published `π`
  readout, "a longer pulse" alone, was not pre-registered; the scores of the two, and the
  difference of their means, are set side by side in *What the results show* as records only.
- **Eight grid points.** The `V/Ω` were chosen where #502 had significant A − B cells, and
  `γ/Ω` 1 and 10 were not run, so the grid is not a sample of the published one and the
  counts of significant cells do not carry over to it.
- **Not tried:** another set of readout times or pulse areas, the pair correlations at one
  readout, arms C and D on this readout's folds (unchanged by construction), shots, more
  than four atoms, another geometry.
