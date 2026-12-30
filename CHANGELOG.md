# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Packaging (`pyproject.toml`, `uv_build`), a PEP 561 `py.typed` marker and the Apache-2.0
  `LICENSE` file (#2, #86, #87)
- `PCANormalizer`: pure-NumPy PCA plus standardisation, with optional scaling of the
  components to (−π, π) for angle encoding (#4). It warns when degenerate eigenvalues make
  `components_` non-reproducible (#107)
- `restricted_normal_init_` and `block_local_init_`: small-angle initialisation of the circuit
  weights (the σ formulas are this library's own heuristics, not a published prescription)
  (#6, #109)
- `QuantumEncodingLayer`: angle embedding followed by an entangling variational ansatz, as an
  `nn.Module` around a PennyLane `TorchLayer`, differentiated with adjoint on
  `lightning.qubit` by default (#8)
- `hqnn_forge.circuits`: strongly-entangling and hardware-efficient ansatz primitives (#10)
- `FocalLoss` and `weighted_bce_loss` with `compute_class_weights` for imbalanced
  classification (#12)
- `HybridBinaryClassifier`: classical encoder → quantum layer → linear head (#14), and a
  quick-start example (#18)
- `IQPEncodingLayer`: IQP embedding (Hadamards, `RZ(x_i)` and pairwise `x_i x_j` phases,
  Havlíček et al. 2019) ahead of the same ansatz (#24)
- `ParallelHybridClassifier`: a classical MLP branch beside the quantum branch, concatenated
  into one linear head (#56)
- `hqnn_forge.diagnostics.circuit_summary` and `draw_circuit`: depth, gate and trainable
  parameter counts of a layer or classifier, and a text drawing of its circuit (#116)
- `hqnn_forge.evaluation`: `find_optimal_threshold` (MCC-optimal decision threshold),
  `matthews_corrcoef`, `f1_score`, `balanced_accuracy` and `parameter_efficiency` (#117);
  `wilcoxon_signed_rank` and `rank_biserial_correlation` for paired model comparisons (#119);
  `plot_confusion_matrix`, `plot_fold_metric_boxplot` and `plot_efficiency_frontier` (#125)
- `hqnn_forge.training.train_model`: a training loop with validation monitoring, early
  stopping and threshold selection, returning a `TrainingHistory` (#118)
- `hqnn_forge.sklearn.HybridClassifierEstimator`: a scikit-learn classifier around the binary
  models, for `cross_val_score`, `GridSearchCV` and `Pipeline` (#130)
- `save_checkpoint` / `load_checkpoint`: class, constructor arguments and weights in one file
  (#120)
- `disable_quantum_layer`: a context manager that replaces the quantum layer's output with a
  constant, for ablation studies (#121)
- `hqnn_forge.diagnostics.gradient_variance` and `gradient_variance_sweep`: variance of the
  cost gradient over random weight draws, for barren-plateau checks (#123)
- `hqnn_forge.preprocessing`: `stratified_kfold` / `iter_folds` and fold-safe `smote` /
  `oversample_fold`, which oversample the training fold only (#124)
- `hqnn_forge.data.load_credit_card_fraud`: loader for the Kaggle Credit Card Fraud dataset
  with an opt-in download and schema checks (#126)
- `hqnn_forge.noise.apply_depolarizing_noise` and `noise_sweep`: post-hoc depolarizing noise
  on a trained model's circuit, for NISQ robustness testing (#127)
- `entangler` (`"ring"` / `"strongly_entangling"`) and `readout` (`"all"` / `"first"`) on the
  encoding layers; `embedding_rotation`, `entangler`, `readout`, `encoder_activation` and
  `init_strategy="normal"` with `init_std` on the classifiers, and `published_shnn()` on both
  `HybridBinaryClassifier` (the thesis's 122-parameter SHNN configuration) and
  `ParallelHybridClassifier` (that quantum branch beside the classical MLP branch) (#159)
- `AmplitudeEncodingLayer`: amplitude embedding of up to `2**n_qubits` features per sample,
  with zero-padding and L2 normalisation in `forward`, ahead of the same entangling ansatz;
  gradients with respect to the inputs are only supported under `backprop` (#148)
- `DataReuploadingLayer`: angle embedding repeated before every variational layer
  (Pérez-Salinas et al. 2020), with the same `entangler` and `readout` options and optional
  trainable per-upload input scaling; `rotation="Z"` requires `n_layers >= 2` and leaves its
  first upload, a phase on `|0⟩`, unscaled (#149)
- `apply_variational_layers` takes a `layer_offset`, so a circuit applying the blocks one at
  a time keeps the `"strongly_entangling"` ranges of the whole ansatz (#149)
- `hqnn_forge.kernels.quantum_kernel_matrix`: pairwise state-fidelity kernel
  `|⟨Φ(x_i)|Φ(x_j)⟩|²` from any encoding layer, for `SVC(kernel="precomputed")` (#151)
- `hqnn_forge.diagnostics.fisher_information_matrix` and `effective_dimension`: Fisher
  information spectrum of the quantum weights and the effective dimension of Abbas et al. (2021);
  the effective dimension requires `κ = γn / (2π log n) ≥ e` (`n_data ≥ 74` at `γ = 1`), below
  which the formula changes sign or explodes (#153)
- `lightning.gpu` and `lightning.kokkos` accepted as `device_name`, with a fallback chain
  through `lightning.qubit` to `default.qubit` and a `RuntimeWarning` per step (#155)
- `MulticlassHybridClassifier`: shared quantum layer with `n_classes` linear heads, softmax or
  one-vs-rest probabilities, argmax `predict`; supported by `save_checkpoint` /
  `load_checkpoint` (#156)
- `noise_level` / `noise_position` on `QuantumEncodingLayer`, `IQPEncodingLayer`,
  `HybridBinaryClassifier` and `ParallelHybridClassifier`: depolarizing noise applied in train
  mode so gradients flow through the noisy circuit, practical up to about 6 qubits;
  `examples/noise_aware_training.py` compares noiseless and noise-aware training under the
  post-hoc noise sweep. Both are weight-safe `load_checkpoint` overrides, and a checkpoint
  from before them loads as noiseless. `apply_depolarizing_noise` at `p = 0` suppresses the
  training channel, and `gradient_variance` measures the layer in eval mode, so neither sees
  the train-mode noise (#157)
- `CircuitSummary.n_inert_params` / `count_inert_parameters`: trainable gate parameters that
  can never reach a measurement, found structurally and counted as a lower bound; with
  `readout="all"` they are the `n_qubits` last-layer `Rot` ω angles, with `readout="first"`
  many more (12 of 24 for the ring ansatz at 4 qubits and 2 layers).  `n_effective_params`
  appears in `to_dict()` and the printed summary; templates are decomposed before counting
  and broadcast tapes are rejected (#165)
- `entangler="brickwork"`: nearest-neighbour CNOT pairs without wrap-around, so each ⟨Z_i⟩
  readout keeps a local light cone at shallow depth; at 2 layers its total gradient variance
  stays flat from 4 to 8 qubits where the ring's falls 4.6x (#237)
- `hqnn_forge.encoding` exports every encoder and its circuit helpers: `IQPEncodingLayer`,
  `build_iqp_qnode`, `apply_variational_layers`, `readout_wires`, `measure_z`,
  `input_scaling_shape` and the option literals (#242)
- `hqnn_forge.evaluation.pr_auc`: average precision (PR-AUC) in pure torch, with the step
  interpolation of scikit-learn's `average_precision_score` and tied probabilities as one
  operating point; threshold-free, so it stays out of `METRICS` and `find_optimal_threshold`
  refuses it (#244)
- `init_seed` on `HybridBinaryClassifier`, `ParallelHybridClassifier` and
  `MulticlassHybridClassifier`: seeds weight initialisation from a private RNG, so the same
  seed gives the same weights and the global torch RNG is left exactly as it was, also when
  the constructor raises. It is recorded in `get_config()`, so rebuilding from a seeded
  model's config repeats its initial weights (#248)
- `hqnn_forge.utils.train_mode`: the train-mode counterpart of `eval_mode`, which keeps a
  submodule the caller froze in eval mode and restores every submodule's mode on exit (#249)
- `ClassicalBaseline` (a plain MLP with the classifiers' interface) and
  `hqnn_forge.utils.classical_baseline(model)`, which builds the untrained classical control
  of a hybrid model with its trainable parameter count matched to the hybrid's, every rotation
  angle counted as one parameter. `ClassicalBaseline` takes `init_seed` like the other
  classifiers, and the builder carries the hybrid's `init_seed` over, so a seeded hybrid gets
  a seeded control (#250)
- `hqnn_forge.utils.permute_quantum_layer`: the permutation null for quantum ablation, which
  runs the circuit and shuffles its readouts across the batch with a seedable generator, so
  they keep their distribution and lose only their link to the input (#251)
- `load_credit_card_fraud(download=True)` passes the Kaggle CLI's progress through as it runs,
  stops a download that prints nothing for 120 s or runs past 3600 s with a
  `DatasetDownloadError` saying which (and repeating the command to run by hand), and removes
  the partial files a failed or interrupted download created. Both bounds are fixed; the
  loader's signature is unchanged (#254)
- `hqnn_forge.data.uci`: `load_taiwanese_bankruptcy`, `load_iranian_churn` and
  `load_cervical_cancer_risk`, further imbalanced binary tabular benchmarks (CC BY 4.0), with
  an opt-in download checked against the published SHA-256 and validated headers, values and
  labels; `strict=True` also checks the documented counts (#266)
- `classical_encoder` on `HybridBinaryClassifier` and `ParallelHybridClassifier`: a
  user-supplied `nn.Module` in place of the built-in `Linear`, followed by the same activation
  and π scaling; its output width is checked at construction, and `save_checkpoint` refuses a
  model that has one (#267)
- `hqnn_forge.benchmark.run_benchmark`: a hybrid model against its matched classical control
  on identical folds of several datasets, one row per dataset and model (MCC, parameters,
  MCC per 1,000 parameters, training time, paired Wilcoxon test), with `write_csv` and
  `examples/benchmark.py` (#269)
- `hqnn_forge.experiment`: an experiment record (JSON) of a benchmark run with its config,
  seeds, fold indices, dependency versions, devices used, dataset fingerprints and metrics,
  written by `run_benchmark(record_path=...)`; `load_record` reports version differences from
  the current environment and `rerun_benchmark` repeats the run (#270)
- `examples/does_the_quantum_layer_help.py`: a step-by-step hybrid-versus-control comparison on
  one's own data, with a plain-words verdict from the paired Wilcoxon test (#271)
- `CITATION.cff`, so GitHub offers "Cite this repository" with BibTeX and APA output; its
  `version` and `license` are kept equal to `pyproject.toml` by a test (#272)
- Comparing several models over several datasets (Demšar 2006) in `hqnn_forge.evaluation`:
  `friedman_test` with the Iman–Davenport F, `nemenyi_critical_difference`,
  `compare_to_control` and `holm_correction`, NumPy-only (#273)
- `bootstrap_ci` and `paired_bootstrap_ci` in `hqnn_forge.evaluation`: class-stratified
  bootstrap intervals (BCa or percentile) for MCC, F1, balanced accuracy or any callable
  metric, and for the difference between two models on the same samples; NumPy-only (#274)
- `hqnn_forge.kernels.overlap_kernel_matrix`: the kernel estimated entry by entry from the
  compute-uncompute circuit with optional shots and any device, and `nearest_psd` to
  project an estimate onto the positive semi-definite cone (#277)
- Trainable quantum kernels: `differentiable=True` on `encoded_states` and
  `quantum_kernel_matrix`, `kernel_target_alignment` (centred) and `train_kernel_alignment`
  to fit a `DataReuploadingLayer`'s weights to a task before the SVM (#278)
- `batch_size` on `encoded_states` and `quantum_kernel_matrix`: the kernel states are simulated
  that many rows at a time, bounding the simulator's working memory; results are unchanged (#282)
- Quantum kernels under depolarising noise: `noise_level`/`noise_position` on
  `quantum_kernel_matrix` give the Hilbert–Schmidt kernel `Tr[ρ(x)ρ(y)]` with the same channel
  insertion as `hqnn_forge.noise`; `encoded_density_matrices` and `kernel_from_density_matrices` (#283)
- The published SHNN's live parameter count: 102 of its 122 trainable parameters can move
  the output (autograd, pinned by a test); the 20 dead circuit weights are kept so published
  checkpoints load unchanged, and both counts are documented (#293)
- `run_benchmark(n_seeds=...)`: each fold trained with several recorded initialisation seeds,
  fold scores averaged over them for the paired test, and the across-seed spread reported as
  `mcc_seed_std` (#294)
- `run_benchmark(tuning=Tuning(...))`: random search over training settings with the same
  trial budget and inner folds for the hybrid model and its control, inside each outer training
  split; the chosen settings are recorded (#295)
- `run_benchmark(noise_levels=...)`: each trained hybrid model also scored under
  inference-time depolarising noise, compared per level with the noise-free control, with the
  noise level at which it stops being significantly better (#296)
- `hqnn_forge.sklearn.QuantumKernelClassifier`: an `SVC(kernel="precomputed")` on the fidelity
  kernel of any encoding, with optional kernel-target alignment, depolarising noise and Platt
  probabilities, for `cross_val_score`, `GridSearchCV` and `Pipeline`; not yet usable in
  `run_benchmark` (see #409) (#339)
- The encoding layer contract, exported from `hqnn_forge.encoding`: the `EncodingLayer`
  protocol (`qlayer`, `n_qubits`, `n_features`, `prepare_inputs`, with `forward(x)` equal to
  `qlayer(prepare_inputs(x))` outside training noise), the weaker `CircuitLayer` (`qlayer`,
  `n_qubits`) the diagnostics accept, and the `is_encoding_layer` / `is_circuit_layer` runtime
  checks. `QuantumEncodingLayer`, `IQPEncodingLayer` and `DataReuploadingLayer` gain an
  `n_features` attribute, their input width, equal to `n_qubits` (#298)
- `noise_method="trajectories"` (with `noise_trajectories`) on the encoding layers and
  classifiers: training noise by Pauli-trajectory sampling, whose average output and gradient
  equal the depolarising channel's, on the layer's own device and `diff_method` in O(2^n)
  memory instead of the density path's O(4^n). `"density"` stays the default, and both are
  recorded in checkpoints (#300)
- `AmplitudeEncodingLayer` and `DataReuploadingLayer` accept the training-noise options
  (`noise_level`, `noise_position`, `noise_method`, `noise_trajectories`), so every encoding
  layer and classifier now does, with the same meaning (#302)
- `noise_level`, `noise_position`, `noise_method` and `noise_trajectories` on
  `HybridClassifierEstimator`, tunable through `GridSearchCV`; `fit` trains through the noisy
  circuit and `predict` / `predict_proba` stay noiseless (#303)
- `hqnn_forge.diagnostics.expressibility` (Sim et al. 2019, the KL divergence of the circuit's
  fidelity histogram from Haar, with exact Haar bin probabilities) and `entangling_capability`
  (mean Meyer–Wallach Q with its standard error and the Haar reference), with the building
  block `meyer_wallach`; `expressibility_from_fidelities` and `haar_fidelity_bin_probabilities`
  are in the `hqnn_forge.diagnostics.expressibility` module (#325)
- `entangler="hardware_efficient"`: a nearest-neighbour `CZ` ladder then `RY` on every qubit
  (Kandala et al. 2017), backed by `hqnn_forge.circuits.hardware_efficient_layer`, in the
  angle, IQP and re-uploading encoders and in the classifiers (and, since #333, the amplitude
  encoder). Its weights have shape `(n_layers, n_qubits)`, not `(n_layers, n_qubits, 3)`: code
  that assumes a trailing Euler-angle axis should read the shape from
  `hqnn_forge.encoding.angle_embedding.variational_weight_shape`. The default `"ring"` block now runs through
  `hqnn_forge.circuits.strongly_entangling_layer`, gate for gate as before (#331)
- `encoding_type="reuploading"` and `encoding_type="amplitude"` in `HybridBinaryClassifier`,
  `ParallelHybridClassifier`, `MulticlassHybridClassifier` and the scikit-learn estimator, with
  `trainable_input_scaling` for re-uploading. Amplitude with a classical encoder requires
  `diff_method="backprop"` and is refused at construction otherwise; `AmplitudeEncodingLayer`
  gains `entangler` and `readout`. Options an encoding cannot use raise at construction (#333)
- Multiclass in `HybridClassifierEstimator`: three or more classes train
  `MulticlassHybridClassifier` with a new `strategy` (`"softmax"` with cross-entropy or the
  new `hqnn_forge.utils.SoftmaxFocalLoss`, `"one_vs_rest"` with BCE or focal loss on one-hot targets);
  `predict_proba` is `(n, n_classes)` in `classes_` order and `threshold_` is `None`.
  `train_model` accepts `(batch, n_classes)` logits and monitors them with the new
  `MULTICLASS_METRICS` (`multiclass_matthews_corrcoef`, `macro_f1_score`,
  `multiclass_balanced_accuracy`); their labels must be class indices in `[0, n_classes)`
  in both splits, checked once before the first optimiser step (#338)
- Any PennyLane device name as `device_name`: the four simulators keep their fallback chain;
  any other name (a plugin or hardware) is constructed as given, and PennyLane's own error
  surfaces if it cannot be, so a typo still raises instead of falling back (#334)
- `shots: int | None = None` on the four encoding layers, the three classifiers and
  checkpoints (weight-safe, `None` for older files): a finite count samples every readout,
  needs `diff_method="parameter-shift"` (adjoint, backprop and finite-diff are refused at construction)
  and trains with noise only under `noise_method="trajectories"`. `hqnn_forge.noise.apply_shots` evaluates a
  model at a shot count inside a block and `shot_sweep` repeats `predict_proba` across shot
  counts. `shots=None` is bit-identical to before. The scikit-learn estimator does not take
  `shots` yet (#411) (#334)
- `hqnn_forge.training.SPSA`: simultaneous perturbation stochastic approximation (Spall 1992)
  as a `torch.optim.Optimizer`, two loss evaluations per step whatever the parameter count,
  with Spall's gain schedules and common random numbers for the torch CPU and CUDA RNGs. Its
  default direction generator is seeded from `torch.initial_seed()`, so runs under different
  `torch.manual_seed` seeds draw different directions. `train_model` calls
  a gradient-free optimiser's `step(closure)` without a backward pass. `gradient_optimizer=`
  trains the parameters after the circuit (the classical head) with a gradient optimiser such
  as Adam from the same two evaluations, at no extra circuit executions (#335)
- Noise channels beside depolarizing: `channel=` on `apply_depolarizing_noise` and
  `noise_sweep`, and `noise_channel` on the four encoding layers, the three classifiers and
  checkpoints (weight-safe, `"depolarizing"` for older files), selecting
  `"amplitude_damping"` (T1), `"phase_damping"` (T2 dephasing), `"bit_flip"` or
  `"phase_flip"`, each with its own `p` range (`[0, 1]`; depolarizing stays `[0, 0.75]`). A
  symmetric readout error is `"bit_flip"` at `position="end"`; an asymmetric one
  (`p01 ≠ p10`) is the separate `readout_error` below (#358). `noise_method="trajectories"`
  samples the Pauli channels (depolarizing, bit flip, phase flip), including inside
  `apply_shots`; the damping channels need `"density"` (#336)
- Calibration of binary probabilities in `hqnn_forge.evaluation`: `brier_score`,
  `expected_calibration_error` and `reliability_curve` (uniform or equal-count bins), the
  post-hoc `TemperatureScaler` and `PlattScaler` fitted on a validation split (raising when
  the NLL has no finite optimum, e.g. on separated classes), `plots.plot_reliability_diagram`,
  `TrainingHistory.temperature` for the returned weights, and per-fold `brier`/`ece` with
  `brier_mean`/`ece_mean` in `run_benchmark` (NaN for a fold whose probabilities are not
  finite) (#340)
- `calibration="temperature"` or `"platt"` on `HybridClassifierEstimator` (two classes): fitted
  on the validation split and applied in `predict_proba`, stored as `calibrator_`. With
  `threshold="optimal"`, `predict` is unchanged and `threshold_` is mapped through the
  calibrator. A split with no finite fit warns and stays uncalibrated (#359)
- Multiclass calibration: `multiclass_brier_score`, `top_label_ece`, `classwise_ece` and
  `MulticlassTemperatureScaler` (one temperature shared by the K logits, raising when the
  cross-entropy has no finite optimum) (#360)
- `examples/benchmark_batching.py`: inference and training-step time of the per-sample split,
  native broadcasting, `batch_obs` and `default.qubit`/backprop for every encoder, with a
  correctness check, plus a crossover by qubit count with peak memory; the README now says
  when to train with backprop instead of `lightning.qubit` (#341)
- A rendered API reference (mkdocs-material + mkdocstrings, one page per public module), built
  with `mkdocs build --strict` on every PR so a broken cross-reference, or a name in a documented
  module's `__all__` with no entry, fails CI, and deployed to GitHub Pages from `main` once
  Pages is enabled; a `docs` dependency group installs the tools (#342)
- `seed` on the encoding layers and classifiers seeds the device's shot sampling, which
  `torch.manual_seed` does not reach, so seeded shot-based runs repeat exactly; `seed` is a
  weight-safe checkpoint argument. `SPSA(..., model=model)` starts both evaluations of a step
  from the same device generator state, which cut the shot-noise variance of its gradient
  estimate about fourfold; `train_model` passes the model it trains when `model=` is not
  given (#354, #369)
- `examples/hardware_workflow.py` and a README section: shots, parameter-shift checked against
  backprop, SPSA, per-step circuit counts with `qml.Tracker`, and shot and noise sweeps, with
  how to point it at a real device (#356)
- A results page, `docs/results/trajectory-noise-study.md`, with its script
  `examples/study_trajectory_noise.py` and raw data: trajectory against density noise training
  on a breast-cancer proxy at 4 and 6 qubits. The `noise_method` documentation carries its
  recommendation: `"density"` where it fits, otherwise `"trajectories"` with
  `noise_trajectories ≥ 4` and a longer training budget (#311, #343)
- A results page, `docs/results/trajectory-collapse-study.md`, with its script
  `examples/study_trajectory_collapse.py` and raw data: lower learning rates, gradient clipping,
  a noise warm-up and more draws against trajectory runs that had not trained within 30 epochs,
  on the same proxy over 10 seeds. Only `noise_trajectories = 8` trained in every run, so the
  `noise_method` and `noise_trajectories` documentation now recommends 8 or more, or a longer
  training budget with fewer draws (#347, #367)
- `noise_method="trajectories"` for amplitude and phase damping: phase damping is sampled as the
  phase flip it equals, amplitude damping by weighted Kraus branches whose mean is the density
  channel exactly; the latter needs backprop, parameter-shift or finite-diff, `default.qubit` or
  `lightning.qubit`, and exact expectation values (#357)
- An asymmetric readout error `(p01, p10)`, applied exactly to each ⟨Z⟩ as
  `(1 − p01 − p10)⟨Z⟩ + (p10 − p01)`: `apply_readout_error` post hoc,
  `noise_sweep(..., channel="readout")`, and `readout_error=` on the layers and classifiers for
  training (weight-safe in checkpoints). The map acts on the layer's output: a layer's own
  `readout_error` is suppressed inside `apply_depolarizing_noise` like its other training
  noise, and `apply_readout_error` refuses a layer without `TrainingNoiseMixin`. A model
  trained with `readout_error` learns its offset, and
  `predict_proba` runs without it unless called inside `apply_readout_error` (#488) (#358)
- A model specification page, `docs/rydberg-model.md`, for a simulated Rydberg-atom feature
  map: units, Hamiltonian and its sign and ordering conventions, chain geometry, the detuning
  encoding, readout, Markovian dephasing, the closed-form limits each convention is checked
  against, and which assumptions a current device supports (#495, #503)
- `hqnn_forge.rydberg`: `AtomRegister` (atom positions in µm, `chain` and `ring` constructors,
  the couplings `interaction_matrix(c6)` = `C6/r⁶` and `blockade_radius(c6, omega)`; positions
  that require grad are refused) and
  `rydberg_hamiltonian(register, omega, delta, *, c6, interactions=True)`, the dense
  `2^n × 2^n` Hamiltonian of `docs/rydberg-model.md` as a `complex128` torch tensor, for one
  pulse or a batch, with atom `i` on tensor factor and PennyLane wire `i`. `DEFAULT_C6` is the
  ⁸⁷Rb `70S` value; `rydberg_hamiltonian` refuses registers above `MAX_ATOMS` = 10 atoms, the
  register itself has no limit (#496, #504)
- `hqnn_forge.rydberg.evolve(hamiltonian, t, *, gamma=0.0, n_steps=None)`: the density matrix
  `ρ(t)` of a batch of time-independent Hamiltonians, starting with every atom in `|g⟩`, under
  Markovian dephasing with the local collapse operators `√γ n_i` (a single-atom coherence
  decays at `γ/2`). `gamma=0` needs no time stepping; `gamma>0` uses a
  symmetric (Strang) splitting with the exact elementwise dissipator, second order in the step,
  and requires `n_steps`. `readout(rho, *, pairs=False)` returns `⟨n_i⟩` for every atom and
  optionally `⟨n_i n_j⟩` for every pair, from the diagonal of ρ (#497, #506)
- `hqnn_forge.rydberg.RydbergFeatureMap(register, encoding, *, c6, gamma, n_steps=None,
  interactions=True, correlations=False)`: a fixed map from a batch of inputs to the excitation
  probabilities `⟨n_i⟩` of a Rydberg array (optionally followed by the pair correlations
  `⟨n_i n_j⟩`), a preprocessing step like `PCANormalizer` and not an encoding layer.
  `transform(X)` evolves the samples in chunks and returns exact expectation values, or with
  `shots=S` and a `torch.Generator` estimates from `S` sampled bitstrings; `states(X)` returns
  the density matrices; `get_config()` records positions, `C6`, Ω, `T`, γ, the detuning bound
  and the solver steps as JSON-serialisable data that rebuilds the map. `n_steps` is required
  when `gamma > 0`. `PulseEncoding(n_features, *, omega, t=None, delta_max=None)` is the
  encoding of `docs/rydberg-model.md`, `Δ_i = Δ_max · σ(x_i)` with one input per atom, and
  defaults to `ΩT = π` and `Δ_max = √3 Ω` (#499, #508)
- `hqnn_forge.diagnostics.separation_measures(F, y)`: measures of how a fixed feature matrix
  separates inputs and two classes, without a trained head: the mean pairwise Euclidean
  distance within and between classes and their ratio (`pairwise_distances` returns the two
  sets of distances), `fisher_discriminant_ratio` along the best linear direction (the squared
  Mahalanobis distance between the class means, with the pooled within-class covariance),
  `effective_rank` of the feature covariance (exponential of the entropy of its normalised
  eigenvalues), and the alignment of `linear_feature_kernel(F)` = `F Fᵀ` with the labels
  through `kernel_target_alignment`. An undefined ratio is NaN and perfect separation `inf`.
  `docs/rydberg-model.md` states which statement each supports for the Rydberg feature map
  next to its state kernel, and that none predicts the score of a head (#500, #516)
- `hqnn_forge.models.LinearClassifier(n_input_features, *, init_seed=None)`: one affine map to a
  logit with the classifiers' interface (`predict_proba`, `get_config`, checkpoints), `n + 1`
  parameters; trained with `BCEWithLogitsLoss` it is a logistic regression. It is the linear
  head `ClassicalBaseline`, which needs a hidden layer, cannot be (#501, #517)
- `examples/benchmark_rydberg_features.py`: a benchmark runner for the Rydberg feature map. On
  identical folds, validation splits and seeds it trains a linear and a small MLP head on the
  interacting features (arm A), on the same map with `interactions=False` (B), on the
  PCA-reduced inputs themselves (C) and on the `⟨Z_i⟩` of a frozen random angle-embedding
  circuit (D), plus a trained `HybridBinaryClassifier` as a marked, less comparable row, over a
  grid of `V/Ω` (through the spacing) and `γ/Ω` at fixed `ΩT`, with the same random-search
  budget for every arm, a feature cache on disk keyed by the data fingerprint and the map's
  `get_config()`, a UCI loader or a synthetic positive control whose label depends on products
  of inputs on neighbouring atoms, and one strict-JSON line per arm, head, grid point and fold
  (scores, feature dimension, parameters, simulation and training seconds, separation
  measures, seeds, fold indices, environment). Arm B is a classical model, so `A − B` measures
  what interaction-induced mixing of inputs adds, not "quantum" against "classical";
  `--quick` is a smoke test (#501, #517)
- `separation_measures` gains `max_rows` and `seed` keywords to bound memory via deterministic
  stratified subsampling, exported as `stratified_subsample_indices` from
  `hqnn_forge.diagnostics`; `examples/benchmark_rydberg_features.py` exposes them through
  `--max-separation-rows` and `--separation-seed`, and computes non-interacting arm B once per
  dephasing rate and fold. The limit is on by default at 2000 rows: a training or test part
  above 2000 rows records its `separation` from a subsample, a smaller part is measured in
  full (#519, #520)
- `examples/benchmark_rydberg_features.py` standardises each head's features per fold, with the
  mean and standard deviation of the fold's real training rows (never synthetic, validation or
  test rows), for arms A, B, C and D alike (not `D-hybrid`), so that a score under strong
  dephasing no longer falls because the features shrink towards ½ while the optimiser keeps its
  step size; with exact features the collapse then shows through `--shots` and in the
  `separation` distances, which stay on the features as the map returns them. On by default,
  recorded as `standardise` in `settings`; `--no-standardise` restores the features as returned
  and reads the same cache entries (#518, #545)
- Full-data published SHNN baseline: MCC 0.5422 ± 0.0319 (sample standard deviation) and
  MCC/kParam 4.444, inside both unchanged published bands, though every fold peaked at epoch 1
  or 2. Recorded with all five folds and its provenance on a results page in the docs
  (#184, #583)
- `run_benchmark` reports a cross-dataset Wilcoxon comparison of mean MCCs, its
  rank-biserial effect and attainable p-value floor, and Holm-adjusted per-dataset
  p-values in the records and CSV; experiment records retain the comparison (#597)
- `--prune-cache` on `examples/benchmark_rydberg_features.py` and `FeatureCache.prune`:
  removes cache entries computed under another code digest or key environment and
  reports the removed files and bytes, leaving unreadable, legacy and partial files
  untouched (#575, #618)
- `--drop-duplicates` on `examples/benchmark_rydberg_features.py` (`Settings.drop_duplicates`):
  loads Iranian Churn without the 300 rows that repeat an earlier one, so no record sits in
  both the training and the test rows of a fold; recorded in `settings` and reflected in each
  line's `data_sha256` and `n_samples`. The default keeps the file as published, so earlier
  records stay comparable (#704, #723)
- `AtomRegister.interaction_graph` and `blockade_triangles` (pairs and triples strictly within the
  blockade radius), `hqnn_forge.circuits.blockade_schedule` (blockade CZ/CCZ gates in parallel
  layers, refusing a disconnected register) and `neutral_atom_layer` (those gates, then `Rot` on
  every atom) (#418, #643)
- `entangler="rydberg"` on every encoder and classifier: `neutral_atom_layer` on the fixed
  register `hqnn_forge.circuits.rydberg_chain(n_qubits)` (atoms 6 µm apart,
  `RYDBERG_BLOCKADE_RADIUS` = 8.69 µm, so CZ on neighbours only, in `min(3, n_qubits − 1)`
  parallel layers per block), and `CircuitSummary.n_blockade_layers`, which counts those layers
  (`None` for the other entanglers) (#418, #643)
- A results page, `docs/results/rydberg-features-benchmark.md`, with the summary script
  `examples/summarise_rydberg_benchmark.py`: one run of `examples/benchmark_rydberg_features.py`
  over the `V/Ω` and `γ/Ω` grid on the positive control and Iranian Churn, 13 folds so that the
  Holm-corrected exact Wilcoxon test can reach α = 0.05, with its raw output xz-compressed as
  `docs/results/rydberg_features_benchmark.jsonl.xz`. The interactions helped a linear head on
  the positive control and added nothing usable on Iranian Churn. The runner's `read_records`
  now also reads a `.xz` file (#502, #703)
- `atom_register`, `blockade_radius` and `ccz` on every encoder, its QNode builder, and the
  three hybrid classifiers: `entangler="rydberg"` on any connected `AtomRegister` with
  `n_qubits` atoms, at any blockade radius, optionally with CCZ on its blockade triangles.
  `None` keeps the default chain. `get_config` and checkpoints store the positions as a list of
  `[x, y]` lists, older `"rydberg"` checkpoints load as the chain, the options are refused with
  any other entangler, and `CircuitSummary.n_blockade_layers` counts the layer's own register
  (#644, #696)
- `channel="atom_loss"` (`noise_channel=` on the layers and classifiers): neutral-atom atom
  loss read out as `|1⟩`, exactly `qml.ResetError(p0=0, p1=p)`, so ⟨Z⟩ → (1 − p)⟨Z⟩ − p at
  `position="end"`; post hoc through `apply_depolarizing_noise` and `noise_sweep`, for training
  with `noise_method="density"` or as weighted Kraus trajectories with the amplitude-damping
  restrictions; loss that imaging detects (an erasure) is derived in the docstring, not a
  channel (#702) (#419, #701)
- `AnalogRydbergLayer` and `encoding_type="analog"` in every classifier: a register evolving
  under a piecewise-constant global pulse with trainable Rabi frequency, detuning and phase per
  segment (bounded by reparameterisation), each input in one atom's local detuning, simulated
  and differentiated in torch; `rydberg_hamiltonian` takes a drive `phase` (default 0)
  (#420, #698)
- `position="cz"` (`noise_position="cz"` on the layers, classifiers and estimator): the channel
  after every CZ and CCZ only, on each wire the gate acts on, for every channel and both
  `noise_method`s, e.g. atom loss at the blockade gates of `entangler="rydberg"`; a circuit
  without CZ or CCZ raises (#700, #709)
- `gamma=` and `n_steps=` on `AnalogRydbergLayer` and with `encoding_type="analog"`:
  Markovian dephasing `L_i = √γ n_i` during the pulse, the density matrix evolved segment by
  segment with `evolve`'s splitting (`n_steps` per segment, required with `gamma > 0`) and read
  out on `default.mixed`; `evolve` takes an initial state `rho0`, and
  `AnalogRydbergLayer.density_matrices` returns the final state (#699, #710)
- `quantum_kernel_matrix`, `encoded_density_matrices` and `circuit_summary` on
  `AnalogRydbergLayer` with `gamma > 0`: the kernel is the Hilbert–Schmidt kernel
  `Tr[ρ(x) ρ(y)]` of the dephased states at every `noise_level` (purities on the diagonal),
  and the summary counts the one
  `QubitDensityMatrix` and the `3K` pulse values; `encoded_states` and
  `overlap_kernel_matrix`, which need a pure state, refuse the layer with a message naming the
  reason (#711, #722)
- Noise at position `"all"` on `AnalogRydbergLayer` with `gamma > 0`: the channel acts on every
  atom after every pulse segment, `K` times per atom as with `gamma = 0`, applied to ρ in torch
  between the segments' `evolve` calls, for every channel, in training noise,
  `apply_depolarizing_noise`, `noise_sweep` and the kernels. The refusal of `"all"` with
  `gamma > 0` from #710 is lifted, except for `noise_method="trajectories"`, which stays
  refused there: the layer holds ρ anyway, so trajectories would save no memory over the exact
  channel. Every channel of `CHANNELS` carries its Kraus operators (`operators`) (#717, #743)
- `readout_error=(p01, p10)` on `RydbergFeatureMap`: a detection error that reads each atom
  through the confusion matrix `[[1 − p01, p01], [p10, 1 − p10]]`, named, ordered and
  validated as on the encoding layers and recorded by `get_config()`. The exact features
  become `p01 + c ⟨n_i⟩` and `p01² + p01 c (⟨n_i⟩ + ⟨n_j⟩) + c² ⟨n_i n_j⟩` with
  `c = 1 − p01 − p10`; with `shots` each bit of each shot is flipped, from the same generator
  after all of the call's bitstrings, which therefore stay those drawn without the error.
  `None` and `(0, 0)` give the previous features bit for bit (#730, #734)
- `position_jitter=σ`, `jitter_samples=K` and `jitter_seed` on `RydbergFeatureMap`: shot-to-shot
  position noise, each coordinate of each atom displaced by an independent `N(0, σ²)` µm in
  `K` realisations drawn once, at construction, from the seed (required with `σ > 0`, like `K`)
  and shared by every sample. The features are read from the mixture of the `K` evolved
  states, i.e. the mean of the per-realisation features, and shots are drawn from its diagonal;
  a `readout_error` acts after the mixture. Without interactions the features are those
  without jitter, bit for bit. All three are recorded by `get_config()` (#731, #735)
- `GlobalDrivePulseEncoding`, a device-compatible encoding `RydbergFeatureMap` takes in place
  of `PulseEncoding`: a local detuning pattern `Δ_i = Δ_local · h_i` quantised to `levels`
  values, `h_i = round(σ(x_i)(L − 1))/(L − 1)`, under a trapezoidal global `Ω(t)` with linear
  edges of `t_ramp` each, the pulse area `ΩT` kept over `T + t_ramp`, and each edge evolved as
  `n_ramp_segments` midpoint segments (error of second order). `levels=None, t_ramp=0` gives
  the features of `PulseEncoding` bit for bit. `device_violations()` checks Ω, `|Δ_i|`, the
  duration and the slew `Ω/t_ramp` against `DeviceLimits`, by default `AQUILA_LIMITS`, on
  request only (#732, #736)
- `AtomRegister.grid(rows, cols, spacing)`, atom `k = r · cols + c` at `(c · a, r · a)`, and
  `--geometry chain ring grid` (with `--grid-cols`) on `examples/benchmark_rydberg_features.py`:
  `V/Ω` stays the nearest-neighbour interaction in every geometry, arm B is computed once for
  all of them, every line records `geometry` and `grid_shape`, a ring or a grid gets cache
  entries of its own while the default chain keeps its keys, and both summaries group by
  geometry (#733, #739)
- The positive control of `examples/benchmark_rydberg_features.py` is labelled over the
  nearest-neighbour bonds of the run's geometry (`nearest_neighbour_bonds`, `control_bonds`,
  `bonds=` on `product_labels` and `positive_control`), so on a ring and a grid it asks for
  the products that geometry's interactions form; the chain's labels, inputs and data
  fingerprints are those from before. Every line records `label_bonds` (`null` for a UCI
  dataset). A run with `positive-control`, `--quick` included, takes one geometry and refuses
  several before any dataset is loaded (#738, #740)
- A run of `examples/benchmark_rydberg_features.py` with `positive-control` and several
  geometries runs the control once per geometry (`labels_of`, `geometry_settings`): the same
  `data_seed` and inputs, each label over its geometry's bonds, with its own folds and its own
  arms B, C and D, and the lines of a run of that geometry alone apart from `settings`, which
  is the run's. The refusal of #738 is lifted, a single-geometry run writes the same lines as
  before, a UCI dataset still computes arm B once, and the printed summary keeps one row per
  label (#741, #750)
- A results page, `docs/results/rydberg-geometries-benchmark.md`: the run of #502 repeated on
  the chain, the ring and the `2 × 2` grid, same folds and seeds, raw output xz-compressed as
  `docs/results/rydberg_features_geometries_*.jsonl.xz` (Iranian Churn in one run, the positive
  control once per geometry). On Iranian Churn the ring and the grid gave no gain either and
  lost more than the chain, descriptively: in one Holm family of 526 per dataset, 13 folds
  cannot reach α (#746). The chain lines reproduce #502's (#737, #745)
- `PCANormalizer.eigenvalue_gaps_`: the gaps `(λ_i − λ_{i+1}) / λ_0` among the retained
  eigenvalues and at the cutoff that `fit` checks for degeneracy, exactly those below
  `EIGENVALUE_GAP_WARN` raising its warning. Every line of `examples/benchmark_rydberg_features.py`
  records them as `pca` (`relative_gaps`, `min_relative_gap`, `gap_threshold`, `degenerate`),
  for the fold's fit and, under `tuning`, for each tuning fold's, and its summary counts per row
  the folds with a degenerate fit (`deg`) and with a degenerate tuning fit (`t-deg`) (#525, #748)
- `hqnn_forge.noise.erasure_kept_fraction(model, X, p, *, position="all")`: atom loss that
  imaging detects (an erasure), measured post hoc. Post-selecting on no loss leaves the clean
  state, so the kept samples' predictions are the clean model's, and the function returns the
  fraction kept, `(1 − p)^k` per row of `X`, with `k` the number of sites `qml.noise.insert`
  places on the row's circuit (`n_qubits` at `"end"`, the sum of the gate widths at `"all"`,
  `2·#CZ + 3·#CCZ` at `"cz"`). With `N` shots per row that is `N (1 − p)^k` effective shots on
  average (#702, #751)
- `examples/summarise_rydberg_benchmark.py` prints, under each dataset's scores table, in how
  many folds the PCA fit and in how many a tuning fold's fit was degenerate (the runner's `pca`
  and `tuning["pca"]` of #525, counted per fold, not per line), and `not recorded` for lines
  written before #525, as in every committed results file, whose tables are otherwise unchanged
  (#747, #752)
- `hqnn_forge.rydberg.step_count(hamiltonian, t, *, gamma, tol)`: one step count for `evolve`
  for a whole batch, the first of `2n₀, 4n₀, …` at which a third of the difference of two runs
  (the error of the finer one, by the second order of the splitting) is at most `tol` in every
  feature `⟨n_i⟩`, `⟨n_i n_j⟩` of every sample. It starts at the resolution condition
  `n₀ = ceil(2t (W + Nγ/2))` of `evolve`, not at 1, where two runs can agree while both are
  wrong. `tol` has no default and must be at least `1e-9`; called once on all inputs, the
  result is passed to `RydbergFeatureMap(n_steps=...)`. Over #598's 216 cases every count met
  `tol = 1e-6` against the exponential of the Liouvillian (#598, #761)
- `RydbergFeatureMap.step_count(X, *, tol, chunk_size=None)`: the same count for the solver runs
  of the map itself, so that a `GlobalDrivePulseEncoding` (ramp segments of their own Ω and
  duration, chained) and position jitter (displaced registers, mixed) get a count that meets
  `tol` too. It starts at the largest resolution count over every segment, register and sample
  and doubles all segments together; the docstring derives why a third of the difference of two
  runs stays the error of the chain and of the mixture. Without ramp and jitter it is
  `step_count` of the map's Hamiltonians. Over 446 cases, 342 ramped and 163 jittered, every
  count met `tol = 1e-6` against the chained exponential of the Liouvillian (#760, #768)
- `AnalogRydbergLayer.step_count(x, *, tol)`: the same count for the layer's chain of pulse
  segments under dephasing (and so for `encoding_type="analog"`, through
  `model.quantum_layer`), at the weights the layer holds when it is called. It starts at the
  largest resolution count over the segments and samples and doubles all segments together;
  `tol` bounds `⟨n_i⟩`, `⟨n_i n_j⟩` of `density_matrices`, so the outputs `⟨Z_i⟩ = 1 − 2⟨n_i⟩`
  are within about `2 · tol`. The weights are trainable and the count changes with them (1696
  at the constructor's pulse, 446 to 3792 at random weights, for 3 atoms at `γ = 10 Ω_max`), so
  it is taken once to build the layer with and checked again on the trained layer, never
  recomputed during training. At 40 random weights every count met `tol = 1e-6` against the
  chained exponential of the Liouvillian, where the largest `step_count` of the segments taken
  alone missed it by up to 1.45 times (#769, #771)
- `step_count(..., target="state")`: a step count whose estimated error of the state ρ, in the
  trace distance `½ ‖ρ_2n − ρ‖₁`, is at most `tol` for every sample, for
  `RydbergFeatureMap.states` and other uses of ρ itself. That distance bounds every feature,
  every entry of ρ and the state kernel `Tr[ρ ρ′]` (to `D + D′`), so the count is never below
  the features'. The default, `target="features"`, returns today's counts. Over #598's 216 cases
  every count met `tol = 1e-6` against the exponential of the Liouvillian (#759, #773)
- `RydbergFeatureMap.step_count(..., target="state")` and
  `AnalogRydbergLayer.step_count(..., target="state")`: the same state target for the chained
  counts, the trace distance of what `states` (with position jitter, the mixture `ρ̄` of the
  registers) and `density_matrices` return; the default `"features"` keeps today's counts. The
  map compares the two runs one chunk at a time, so `chunk_size` still bounds the memory, and
  recomputes the coarser run only when `X` spans more than one chunk (#774, #777)
- `hqnn_forge.benchmark.sample_configs` (the configurations `Tuning` draws),
  `fit_and_predict` with its `FitPrediction` (the training, validation threshold and test MCC
  of every model `run_benchmark` trains) and `hqnn_forge.experiment.plain_data` (the mapping
  of a record to strict-JSON data) are public. `examples/benchmark_rydberg_features.py` uses
  them in place of its own copies and of the private `_plain`; no number of `run_benchmark` or
  of the script changes, pinned on a seeded run of each (#524, #779)
- `DeviceLimits.min_spacing` and `DeviceLimits.region` (`(width, height)` in µm, the largest
  difference of the `x` and of the `y` coordinates of two atoms; both unbounded by default),
  `AQUILA_LIMITS` with Aquila's 4 µm and 75 × 76 µm, and `AtomRegister.device_violations`,
  which checks a register's nominal positions against them. The Aquila preset of
  `examples/benchmark_rydberg_features.py` refuses a run with a grid point whose register
  breaks a bound, naming it, and every global-drive line records `register_violations` next
  to `device_violations` (#783, #793)
- `DeviceLimits.min_row_spacing` and `DeviceLimits.position_resolution` (in µm; both 0, no
  bound, by default), `AQUILA_LIMITS` with Aquila's 4 µm between rows and 0.01 µm resolution,
  and the row check in `AtomRegister.device_violations`: a row is the atoms whose `y` round to
  one multiple of the resolution, and two rows closer than the bound in nominal `y` are
  flagged. The Aquila preset of `examples/benchmark_rydberg_features.py` now refuses the ring
  of 4 at `V/Ω = 30` and 100, whose rows are `a/√2` apart, rather than turning it onto rows.
  Without the preset, a global-drive line whose register has two rows under 4 µm apart records
  the row message in `register_violations`, which is part of its config, so its shot stream
  under `--shots` differs from before: the ring of `N = 3` to 10 above `V/Ω = 1.65`, 13.16,
  0.092, 44.4, 0.013, 0.33, 0.0029 and 4.34, and the grid above 105.3 (#794, #797)
- Device options on `examples/benchmark_rydberg_features.py`: `--readout-error P01 P10` (arms
  A, B and D read through one detection model), `--position-jitter` with `--jitter-samples`
  (displacements from a fourth seed of the run, shared by A and B), `--encoding global-drive`
  with `--levels` (no default), `--t-ramp` and `--n-ramp-segments`, and `--device aquila`,
  which sets the model page's values (`(0.01, 0.08)`, 0.2 µm, `t_ramp` at the slew bound
  rounded up, 32 segments per edge, `--shots 100`) and refuses a pulse outside the device's
  limits. Every global-drive line records its `device_violations` (a square pulse none: it
  always breaks the slew bound, and its config stays that of before), arm B keeps its reuse
  across `V/Ω` and geometries, and both summarisers refuse a row that mixes device models.
  Without the options a run writes the lines, features and cache keys of before, pinned on
  values recorded there (#775, #781)
- `RydbergFeatureMap.segment_steps`: the solver steps of each segment of the drive, in time
  order, a function of `n_steps` and the encoding and so of `get_config()` (#782, #788)
- `examples/benchmark_rydberg_features.py` records `tuning["feature_seconds"]`, the simulation
  seconds of each tuning fold's feature matrix as its cache entry stores them (a reused arm B
  line carries its source's). With the default 3 inner folds those matrices hold about three
  times the rows of the fold's own, and `feature_seconds` timed only the latter. Once a line
  records the field, the runner's `summarise` prints a `tot feat s` column and
  `examples/summarise_rydberg_benchmark.py` a `total feature s` column: fold and tuning folds
  together. Files written before print as they did (#785, #792)
- `examples/summarise_rydberg_benchmark.py DEVICE --against IDEAL` compares two runs of the
  same data, seeds and folds, e.g. one under `--device aquila` and the ideal one: per group,
  `DEVICE − IDEAL` of every row's MCC and of every A − B difference, paired by fold, with exact
  Wilcoxon and Holm-adjusted p-values in one Holm family of its own. The runs are first checked
  to have a `label_bonds` in common per dataset and, per group, the same `data_sha256`,
  `n_splits` and per-fold `test_idx` (a `ValueError` naming the group and the first differing
  fold otherwise), and rows or groups of one file only are listed, not compared. Without the
  option the output is unchanged (#784, #796)
- `hqnn_forge.preprocessing.EIGENVALUE_GAP_WARN` (`1e-12`), the relative eigenvalue gap below
  which `PCANormalizer.fit` warns, is public and in the API reference, with its value, what it
  bounds and how it was chosen. `examples/benchmark_rydberg_features.py` imports it from there
  instead of from `hqnn_forge.preprocessing.pca_normalizer`; no value or number changes
  (#780, #801)
- `readout_times` on `RydbergFeatureMap`: strictly increasing times in µs, up to the
  `evolution_time` (a later time is read by lengthening the pulse to it), at which the
  features are read, time-major, `n_t` times as many. Each time
  is one program of its own, as a device measures destructively: the square pulse of that
  length, whose state is the long pulse's at that time, or the ramped drive with both edges
  kept and the plateau shortened (`t_k >= 2 t_ramp`), listed by `RydbergFeatureMap.programs()`
  for their `device_violations`. Shots are `S` per sample and time, independent between the
  times; `states()` gains a time axis, `(n_samples, n_t, 2^N, 2^N)`, and `readout` accepts any
  leading batch axes. `step_count` bounds every time's features (or states), and
  `get_config()` records the times only when given. `None` and `(evolution_time,)` give the
  features, shots and step counts of before bit for bit (#804, #807)
- `--readout-times` on `examples/benchmark_rydberg_features.py`: arms A and B read their maps
  at each of the given times in µs (the form and bounds of `RydbergFeatureMap.readout_times`,
  refused before any data is loaded otherwise), so their features are one block of `N` per
  time. The times are recorded in `settings` and in each A and B line's `feature_map`, so in
  its cache key and shot stream; under `--device aquila` the program of every time is checked
  against the device's limits. Both summarisers refuse a row that mixes readout times. The
  times never change the pulse: a later time needs a larger `Settings.omega_t`, `--omega-t`
  below (#810). Arms C and D keep their features and parameter counts. Without
  the option a run writes the lines, features and cache keys of before, bit for bit (#805, #809)
- `--omega-t` on `examples/benchmark_rydberg_features.py`: the pulse area `ΩT` of arms A and
  B (`Settings.omega_t`, now refused unless finite and > 0), so a run can read past `π/Ω`,
  e.g. `--omega-t 15.707963267948966 --readout-times 0.25 0.5 0.75 1 1.25` for five π pulses
  (`5π`). Its default is π, so without it a run writes the lines, features and cache keys of
  before, bit for bit. A late readout time is refused naming `--omega-t` and the smallest
  value that reads it, and under `--device aquila` also saying when that value's pulse
  breaks the 4 µs bound, so that no `--omega-t` reads the time on the device. Both
  summarisers refuse a row whose lines differ in the pulse (`omega_t` or the encoding's `t`).
  `--n-steps` stays the count over the whole pulse; the docstring gives the error at `2π`
  and `5π`, the count that keeps the step of `π`, and which statements of
  `docs/rydberg-model.md` hold for `ΩT = π` only (#810, #817, #826)
- `docs/rydberg-model.md` relates the feature map to quantum reservoir learning on neutral
  atoms (Kornjača, Hu et al. 2024, arXiv:2407.02553v1) in a new *Quantum reservoir learning*
  section: a table mapping each step of the paper's pipeline onto hqnn-forge's (`PCANormalizer`,
  the two encodings, `evolve`, `readout` with `readout_times`, `shots`, the benchmark's linear
  head), the differences (position and global-pulse encodings, 108 atoms on hardware against
  `MAX_ATOMS` = 10, the paper's parameter regime, its SVM readout, time series), and the
  paper's claims reported as its own (#806, #811)
- `--correlations` on `examples/benchmark_rydberg_features.py`: arms A and B also read the pair
  correlations `⟨n_i n_j⟩`, `i < j` (`RydbergFeatureMap(correlations=True)`), from the same
  bitstrings, so their features are `K · (N + N(N−1)/2)` wide with `K` readout times, the
  readout of Kornjača, Hu et al. up to an affine map. The option is recorded in `settings`
  and in each A and B line's `feature_map`, so in its cache key and shot stream, and both
  summarisers refuse a row that mixes lines with and without it. Arms C and D keep their
  features and parameter counts, and under `--device aquila` nothing new is checked. Without
  the option a run writes the lines, features and cache keys of before, bit for bit (#820, #827)
- A results page, `docs/results/rydberg-readout-times-benchmark.md`: arms A and B read at five
  times along a 5π pulse (#804's grid), with and without the pair correlations, on the chain,
  the positive control and Iranian Churn, 13 folds of #502, its comparisons and Holm families
  pre-registered before the run; raw output as `docs/results/rydberg_readout_times_*.jsonl.xz`.
  Against the published single readout arm A gained at some grid points and lost at none (on
  Iranian Churn only at `V/Ω = 1`), and on Iranian Churn the interactions still added nothing
  a head could use (#821, #828)
- `to_braket_ahs` and `features_from_braket_ahs` in `hqnn_forge.rydberg`, with a new `braket`
  extra (`amazon-braket-sdk>=1.82.0`): the feature map's programs, one per sample and readout
  time, as Braket SDK `AnalogHamiltonianSimulation` objects in SI units (positions rounded to
  0.01 µm, the trapezoidal drive, the local detuning with the sample's pattern), and the
  features read back from their shots (`post_sequence` 0 is `|r⟩`, shots with an empty site
  dropped as erasures). Only a `GlobalDrivePulseEncoding` with `t_ramp > 0` is exported; the
  map's noise, jitter, detection error and `C6` do not enter a program. The local detuning is
  written as Aquila accepts it, and the export warns about each of its rules a program still
  breaks (see *Changed*, #823). The features agree with the SDK's local simulator `braket_ahs`
  within five standard errors for 1 to 4 atoms (#822, #825)
- `hqnn_forge.rydberg.shortest_drive_step(program)`: the shortest step between two points
  of a program's Ω, in µs, once the SDK's `discretize` has rounded the times `to_braket_ahs`
  writes to Aquila's 1 ns `timeResolution`, the step a device runs. It is the `float` nearest
  a multiple of 0.001 µs, so `step < AQUILA_LIMITS.min_time_step` compares exactly. It needs
  no Braket SDK (#853, #858)
- `hqnn_forge.preprocessing.standardise_features(features, fit_rows)`: every column centred
  and scaled by its mean and population standard deviation on the fitting rows, a column
  constant there up to rounding only centred. The rule, and its bound with the derivation in
  the docstring, are those of `examples/benchmark_rydberg_features.py` (#580, #682); see
  *Fixed* for `run_benchmark`. `standardise_with_centred_columns(features, fit_rows)` returns
  the same matrix and the columns that rule only centred although their variance is not 0,
  read off the mask that divided the features, as `StandardisedFeatures(features,
  centred_columns)` (#524, #615, #877)
- `detuning_jitter=σ_Δ` and `rabi_spread=s` on `RydbergFeatureMap`: a detuning offset
  `σ_Δ w_ki` (rad/µs) of each atom in each realisation, random from shot to shot (Doppler
  shifts) and averaged over the same `K` realisations as `position_jitter`, and one static
  pattern `Ω (1 + s u_i)` of the atoms' Rabi frequencies, the spread over the array that
  Aquila's datasheet gives as 0.02 RMS, not averaged. Both are drawn from `jitter_seed`
  (required with either; `jitter_samples` only with `detuning_jitter` or `position_jitter`),
  the pattern first, so a config without them draws the displacements it drew before.
  `get_config()` records them only when above 0, `step_count` takes its count from every
  realisation, and with both at 0 the map is the one without them, bit for bit. The
  benchmark runner gains `--detuning-jitter` and `--rabi-spread`, records both in every
  line's settings and in the summaries' device model, and the Aquila preset sets them to
  0.18 rad/µs and 0.02. With `position_jitter` the displacements are drawn without
  interactions too, so that the offsets stay the same, and `jitter_samples` keeps their bound
  `(2^63 - 1) // (16 N)` there as well; with `detuning_jitter` alone it is at most
  `(2^63 - 1) // (8 N)`, for the `(K, N)` `float64` offsets (#884, #889, #898)
- Trained analog arms in `examples/benchmark_rydberg_features.py`: `--arms … A-hybrid
  B-hybrid` trains the pulse of an `AnalogRydbergLayer` with a linear head at every grid point
  of arm A, with arm A's register, Ω, `C6` and dephasing rate and with and without
  interactions, starting from arm A's (or B's) π pulse, on the folds, seeds and tuning budget
  of `D-hybrid`. Their lines record the layer's settings and `n_parameters_split` (pulse `3K`,
  head `N + 1`); `B-hybrid` is reused across `V/Ω` and the geometries as arm B is, and
  neither uses the feature cache. They run only when named, so the default arms and every
  line of a run without them are unchanged. `examples/summarise_rydberg_benchmark.py` pairs
  `A-hybrid` with arm A's linear head and with `B-hybrid` by fold in the same Holm family
  (#891, #900)
- `encoding_type="analog"` takes the register, `C6`, interactions and pulse bounds of its
  `AnalogRydbergLayer` in every classifier: `atom_register` (the layer's `register`), `c6`,
  `interactions`, `omega_max`, `detuning_max`, `local_detuning_max` and `segment_duration`,
  at the layer's defaults unless given and refused with the other encodings. `get_config` and
  checkpoints store them as primitives, and a checkpoint written before them loads as the
  model it held, at the layer's defaults (#899, #903)
- `global_rabi_jitter=s_g` and `global_detuning_jitter=σ_c` on `RydbergFeatureMap`:
  shot-to-shot fluctuations common to the whole array, a factor `1 + s_g g_k` of every atom's
  Rabi frequency and an offset `σ_c c_k` (rad/µs) of every atom's detuning in realisation `k`,
  averaged over the same `K` realisations as `position_jitter` and `detuning_jitter`. Their
  draws, `K` values each, come after those of #889 from `jitter_seed`, so a config without
  them draws what it drew before; `get_config()` records them only when above 0, and with
  both at 0 the map is the one without them, bit for bit. With either alone `jitter_samples`
  is at most `(2^63 - 1) // 8`. The messages refusing `jitter_samples` or `jitter_seed`
  without an option now name the new options too. The benchmark runner gains
  `--global-rabi-jitter`, records it in every line's settings and in the summaries' device
  model, and the Aquila preset sets it to the datasheet's 0.008, so a `--device aquila` run
  gets other features, configs and cache keys than before (its pattern, displacements and
  offsets are those of before); no preset sets
  `global_detuning_jitter`, since no source splits the 0.18 rad/µs between the laser and the
  atoms (#896, #904)
- `detuning_spread=σ_s` on `RydbergFeatureMap`: a static pattern of detuning offsets over the
  array, `Δ_i + σ_s v_i` (rad/µs) with one standard normal `v_i` per atom drawn once from
  `jitter_seed`, the same in every shot and realisation and not averaged, as `rabi_spread` is
  for Ω. It is drawn right after the Rabi-frequency pattern, so like that pattern it depends
  on the seed and the number of atoms alone, not on `jitter_samples` or the other options, and
  a config without it draws what it drew before; turning it on moves the later draws to other
  normals of the seed. It takes a seed and no `jitter_samples`,
  `get_config()` records it only when above 0, and at 0 the map is the one without it, bit
  for bit. The messages refusing `jitter_seed` without an option, or `jitter_samples` with
  only a static pattern, now name it. The benchmark runner gains `--detuning-spread`, records
  it in every line's settings and in the summaries' device model, and the Aquila preset sets
  it to the datasheet's RMS detuning inhomogeneity, 0.37 rad/µs, so a `--device aquila` run
  gets other features, configs and cache keys than before (its Rabi-frequency pattern is that
  of before, its displacements, offsets and global factors are others); the datasheet's
  0.63 rad/µs systematic error of the global detuning is not modelled (#897, #907)
- `--global-detuning-jitter σ_c` and `Settings.global_detuning_jitter` in the Rydberg benchmark
  runner: the library's offset `σ_c c_k` (rad/µs) common to every atom of realisation `k`,
  passed to the maps of arms A and B with the run's `jitter_seed` and `jitter_samples`, so a
  run can bracket how its A − B results depend on the split of the shot-to-shot detuning
  between the laser and each atom. It is recorded in every line's `settings` (`0.0` without
  it), in `seeds["jitter_seed"]` and as the ninth entry of the summaries' device model, so
  lines with and without it, or with another split, are not pooled. The Aquila preset sets it
  to `0.0` and refuses the option beside `--device`, so a `--device aquila` run keeps its
  configs, cache keys and lines (`settings` gains the field at `0.0`); the runner's docstring
  gives the three commands that bracket the split, `σ_c` = 0, 0.18/√2 and 0.18 rad/µs with
  `σ_Δ² + σ_c² = 0.18²` (#905, #909)
- `RydbergFeatureMap(global_detuning_offset=δ)`: one fixed offset `δ` (rad/µs, either sign) of
  every atom's detuning, `Δ_i + δ`, in every shot, realisation, segment and readout time, the
  datasheet's systematic error of the global detuning (0.63 rad/µs, sign not given). It draws
  nothing and takes neither `jitter_seed` nor `jitter_samples`, `get_config()` records it only
  when it is not 0, and at 0 the map is the one without it, bit for bit. The benchmark runner
  gains `--global-detuning-offset δ` and `Settings.global_detuning_offset`, passed to the maps
  of arms A and B and recorded in every line's `settings` (`0.0` without it) and as the tenth
  entry of the summaries' device model, so lines with and without it, or with the other sign,
  are not pooled. No preset sets it: the Aquila preset sets it to `0.0` and refuses the option
  beside `--device`, so a `--device aquila` run keeps its configs, cache keys and lines
  (`settings` gains the field at `0.0`); the runner's docstring gives the two commands that
  bracket the error, `δ = +0.63` and `−0.63` rad/µs (#906, #910)
- `FullyQuantumClassifier`: a binary classifier that is the circuit alone, with no classical
  encoder and no head. The inputs reach the quantum layer unscaled and the logit is the fixed
  map `−2 atanh((1 − 2ε) ⟨Z_0⟩)`, `ε = 1e-6`, so `predict_proba` is `ε + (1 − 2ε)` times the
  probability that qubit 0 reads 1 and the only parameters are the circuit's weights (and
  `input_scaling` under re-uploading). `ε` bounds the logit at ±13.8 and a sample's BCE at 13.8
  where ⟨Z_0⟩ is ±1, as with `shots` when every shot agrees. It takes the serial model's
  circuit, noise, shot and register options, and its checkpoints round-trip (#917, #923)
- A results page, `docs/results/rydberg-trained-pulses-benchmark.md`: the Rydberg benchmark
  with the trained analog arms `A-hybrid` and `B-hybrid`, on the chain, the positive control
  and Iranian Churn, 13 folds of #502. Arms A to D ran at `γ/Ω` 0 and 0.1 and the trained arms
  at `γ/Ω = 0` only: the dephased part was timed at about 520 to 870 h and is deferred to
  #926. Raw output is in `docs/results/rydberg_trained_pulses_*.jsonl.xz`, and the trained
  pulses are refitted by the new `examples/refit_trained_pulses.py`. Training the pulse gained
  significantly only on Iranian Churn, at the two `V/Ω` where the fixed pulse lost most. Once
  the pulse was trained, the interactions added nothing significant on either dataset. Per
  1,000 parameters, the trained arms score below arm A's linear head at 12 of 14 grid points
  (#918, #924)
- A results page, `docs/results/rydberg-array-size-benchmark.md`: the Rydberg benchmark on a
  chain of six atoms, the positive control and Iranian Churn, 13 folds of #502, `γ/Ω` 0 and
  0.1, paired by fold with #502's four-atom lines on Iranian Churn. Eight atoms were timed
  (about 160 h, 8.5 h at `γ = 0` alone) and not run. Raw output is in
  `docs/results/rydberg_array_size_*_n6.jsonl.xz`. From four atoms to six no A − B difference
  on Iranian Churn changed significantly, the interactions still added nothing a head could
  use there, and the positive control still detected its effect with the linear head (#890,
  #927)
- `classical_baseline(model)` accepts a `FullyQuantumClassifier`: its control is the serial
  one, `Linear(n_in → h) → tanh → Linear(h → 1)` on the model's inputs, without dropout,
  matched to its live parameter count. A live count below the smallest control's (`n_in + 3`)
  gets width 1, larger than the model, as it already did for any model; the docs now say so
  and give the half-step bound only above `(n_in + 4)/2` (#922, #931)
- `classical_baseline(model)` warns (`RuntimeWarning`) when its control is more than half a
  width step larger than the model's live count, which happens exactly below a live count of
  `(n_input_features + 4)/2`, and names both counts and the smallest control's. Models there got
  that control silently before, such as the fully quantum model on one `hardware_efficient`
  layer, or a serial hybrid without encoder on one such layer from 3 qubits. The records and CSV
  of `run_benchmark` gain an `n_live_parameters` column after `n_parameters`, the count the
  control was matched to, so the two rows of a dataset show the gap (#930, #939)

### Changed
- **`n_layers=0` is no longer accepted** by `QuantumEncodingLayer`, `IQPEncodingLayer`,
  `AmplitudeEncodingLayer` and their `build_*_qnode` functions, and so neither by
  `QuantumKernelClassifier` nor by the classifiers and estimators that pass `n_layers`
  through (with `init_strategy="normal"` or `"block_local"`; the default `"restricted"` already
  refused it). Before, 0 built a layer with no variational block: the default
  `IQPEncodingLayer` then measured 0 for every input, and `circuit_summary` and
  `gradient_variance` failed without naming `n_layers`. Each now raises
  `ValueError: n_layers must be a positive int; got 0.`, the message `DataReuploadingLayer`
  now gives too (it said `n_layers must be ≥ 1 (one upload per layer); got 0.`). Use
  `n_layers=1`: the noiseless fidelity kernel is the same as at 0, since the ansatz cancels
  in it. Under `noise_level > 0` it is not, and the noisy kernel of the embedding alone has no
  replacement yet (#936) (#920, #932)
- `BinaryClassifierBase` no longer declares `head: nn.Linear`, since `FullyQuantumClassifier`
  has none; code typed against the base that reads `head` needs the concrete class. Every
  other binary classifier still has `head`, typed `nn.Linear` and now documented on each
  class (`ClassicalBaseline` gains an *Attributes* section), and nothing changes at runtime:
  state-dict keys are the same and earlier checkpoints load bit-identically (#917, #923)
- `to_braket_ahs` writes a local detuning that Aquila accepts, with the same features: a global
  detuning `Δ_local`, a local one of `−Δ_local` on the pattern `1 − h_k` (with `levels`, level
  `m` exported as level `L − 1 − m`), ramped from and to 0 on 0.051 µs edges before and after
  the drive, where Ω is 0 and every population stays as it is. Each edge is Aquila's 0.05 µs
  `timeDeltaMin` and one 1 ns `timeResolution`, so it keeps that bound and the slew bound after
  the SDK's `discretize` rounds every time to 1 ns. Each program is 0.102 µs longer.
  It warns only about a rule a program still breaks (`Δ_local > 125` rad/µs, a readout time
  under 0.05 µs, more than 4 µs with the edges), and the map's reference programs break none
  (#823, #841)
- `RydbergFeatureMap` with dephasing scales the solver steps of each segment of a
  `GlobalDrivePulseEncoding` drive with its duration: `n_steps` is the count of the square
  pulse, `dt = T/n_steps`, and a segment of `τ` µs takes `ceil(n_steps / 2^p)` steps, `2^p`
  the largest power of two with `2^p τ <= T`. No step is longer than `T/n_steps`, and where
  `2^P` divides `n_steps` doubling it doubles every segment's count, so `step_count`, which
  now starts at a multiple of `2^P`, keeps its two-run estimate. The benchmark's Aquila drive
  takes 328 steps per register and sample at `n_steps = 200` instead of 13 000 (25 s to 1.7 s
  for 600 samples of 4 atoms), with its features within the preset's tolerance. The square
  pulse, `t_ramp = 0` and every segment longer than `T/2` keep `n_steps`, bit for bit;
  `RydbergFeatureMap.segment_steps` returns the counts (#782, #788)
- `evolve` takes `t` and `gamma` as numbers only (a Python or NumPy scalar), as documented
  now. A tensor or array is refused with a message that says so and names `.item()` for one
  element whose value would be accepted, or the shape for more, instead of calling a valid
  value "not a finite number". The
  same holds for the arguments validated alike: `t` and `gamma` of `step_count`, `t` of
  `PulseEncoding` and `GlobalDrivePulseEncoding` (and its `t_ramp`), `gamma` and
  `position_jitter` of `RydbergFeatureMap`, and `gamma` of `AnalogRydbergLayer` (#530, #770)
- `examples/benchmark_rydberg_features.py --shots` draws every feature matrix from a shot stream
  of its own: its generator (arm D: its device) is seeded with the first four bytes of the
  SHA-256 of the matrix's config, which holds `shot_seed`, and of its inputs
  (`shot_stream_seed`). Folds, tuning folds, grid points and arms A, B and D no longer share
  their draws, which made the fold spread and the paired tests over folds understate the shot
  noise; the same matrix is still drawn alike in a repeated or resumed run. Lines record the
  seeds as `shot_stream_seed` and `tuning["shot_stream_seeds"]`, and the config gains
  `"shot_stream": "per-matrix"`; lines without them were drawn as before and are still read.
  Exact features are unchanged, and their lines record `null` for the seeds (#523, #762)
- `count_inert_weights` raises `ValueError` for a tape whose gate parameters include no tensor
  that requires grad while some of the weights do, where it used to count every weight entry as
  inert. From the tape alone this cannot be told apart from a tape built under
  `torch.no_grad()` or `torch.inference_mode()`, for which that count was silently wrong (6 of 6
  for the analog layer, 24 of 24 for strongly-entangling re-uploading, against 0 and 3). A
  weight the tape does not use is inert entry for entry, so count it directly (#721, #725)
- Devices whose registered constructor does not explicitly declare `seed` do not receive it;
  passing a non-`None` seed warns and directs users to the device's own seeding option (#659)
- `RydbergFeatureMap` estimates finite-shot features directly from integer measurement counts without
  allocating a dense diagonal state tensor; shot estimates are the correctly rounded value of
  `count / S`, guaranteeing bit-for-bit identical results across chunk sizes for the same drawn bitstrings (#617)
- `rydberg_hamiltonian` allocates the dense Hamiltonian directly as `complex128`, reducing peak
  memory usage during construction by avoiding an intermediate `float64` matrix (#591)
- `shot_sweep` evaluates and scores each exact (`shots=None`) reference once, repeating
  its probabilities and score across `n_repeats` without changing finite-shot sampling (#532)
- `numpy.random.seed` no longer makes the shot samples of an unseeded device repeat: the
  built-in simulators now draw an unseeded device's generator from OS entropy.  Pass the
  layer's or classifier's `seed` for repeatable shot-based results (#533)
- The remaining rendered API modules declare `__all__`, keeping implementation imports out
  of star imports and ensuring documentation checks cover every declared export (#550)
- The package metadata links the repository, issue tracker and changelog, and the README's
  image and file links are absolute, so both work on PyPI (#327)
- The README links the API reference site near the top and from Quick Start, Architecture and
  Methodology, and the package metadata gains a `Documentation` URL (#453)
- The quantum layers run a whole batch in one QNode call instead of looping over samples
  (#104)
- `predict_proba` and `predict` run in eval mode whatever mode the model is in, restoring every
  submodule's `training` flag afterwards, so dropout no longer makes them random (#71); they
  and `count_parameters` live once in `BinaryClassifierBase` (#113)
- `load_checkpoint` fills constructor arguments a checkpoint predates from
  `checkpoint._LEGACY_DEFAULTS` — the behaviour from before each argument existed — with a
  `RuntimeWarning` naming them, instead of refusing the file. A checkpoint written before the
  options added above still rebuilds the model it holds; a config missing anything else is
  still refused (#159)
- The restricted-variance initialiser is no longer described as barren-plateau-safe or
  -aware. Measured with `gradient_variance` (2 layers, ⟨Z_0⟩ cost), it gives no gain in initial
  gradient variance for inputs spread over (-π, π), which both classifiers feed the circuit, and
  a gain growing from 1.1x to 1.75x between 4 and 8 qubits near zero input; over (-π, π) the
  ~3x decay per two qubits is the same under either init. README and docstrings now state that
  (#162)
- Raised the `pennylane` and `pennylane-lightning` floors from `>=0.38` to `>=0.45`, the lowest
  version CI runs; 0.38 is incompatible with `autoray>=0.7`, and 0.42 was only tested on
  Python 3.10 (#80)
- Raised the `torch` floor from `>=2.2` to `>=2.3` and the `numpy` floor from `>=1.26` to
  `>=2.0`. `pennylane>=0.45` requires NumPy 2, and the torch 2.2 wheels were compiled against
  NumPy 1.x and fail to initialise NumPy 2; CI now installs every declared floor of the runtime
  dependencies and the `lightning` and `sklearn` extras (`test-lowest` job) and fails if one
  is unreachable, so a floor that stops working fails a PR instead of a user install (#143)
- `PCANormalizer`'s fitted attributes (`mean_`, `components_`, `explained_variance_`,
  `std_`) are absent before `fit`, as in scikit-learn, instead of set to `None`; reading one
  on an unfitted instance raises `AttributeError`. Check `is_fitted_` instead of comparing an
  attribute to `None` (#164)
- `block_local_init_` (and `init_strategy="block_local"`) draws layer ℓ of an L-layer circuit
  with σ_ℓ = scale / sqrt(n_qubits · (L + ℓ)) instead of scale / sqrt(n_qubits · (ℓ + 1)), so
  every σ_ℓ² is O(1/L): layer 0 gets the `restricted_normal_init_` σ and later layers taper
  by up to √2. The old first layer did not shrink with depth, sqrt(L) wider than the global
  scheme. Every `block_local` model now initialises differently, and since the whole tensor is
  now drawn in one call it advances the global RNG as `restricted` does, so seeded draws made
  after building the model (DataLoader shuffles, dropout masks) change too (#239)
- `restricted_normal_init_` and `block_local_init_` emit a `UserWarning` naming both standard
  deviations when the σ they draw is not narrower than a uniform draw over [0, 2π)
  (2π/sqrt(12) ≈ 1.81 rad), which at the default `scale = π` means `n_qubits * n_layers <= 3`;
  such a toy circuit was silently initialised wider than the regime the init exists to avoid.
  The warning is attributed to the first frame outside `hqnn_forge`, so a classifier built at
  such a size reports the user's own line. `load_checkpoint` and `gradient_variance`, whose
  draws are discarded or deliberately small, do not emit it (#240)
- `circuit_summary` decomposes a `MultiRZ` on more than two wires into one- and two-qubit
  gates before counting, so `n_two_qubit_gates` is the circuit's two-qubit cost: a k-wire
  `MultiRZ` counts as its 2(k-1) CNOTs instead of once. No circuit in the library emits such a
  gate today, so no current summary changes (#243)
- `save_checkpoint` records the constructor arguments the writing version had
  (`known_args`), and `load_checkpoint` refuses a file whose config lacks one of them instead
  of filling it from the legacy defaults; files written before `known_args` load as before
  (#247)
- `HybridClassifierEstimator.fit` no longer reseeds the global torch RNG: with `random_state`
  set, the model draws its initial weights with `init_seed=random_state`, dropout masks and
  batch order come from seeds spawned from it, and the caller's stream is restored
  afterwards. A given `random_state` therefore yields different initial weights, dropout
  masks and batch order than before (#248)
- `gradient_variance` measures layers with several trainable tensors, such as
  `DataReuploadingLayer(trainable_input_scaling=True)`, instead of refusing them:
  `total_variance` sums over the whole gradient vector, the init draws only the `weights`
  angles, and the new `GradientVarianceResult.per_tensor` maps each tensor to its variance.
  `per_parameter` keeps the weight tensor's shape for a single-tensor layer and is the flat
  concatenation otherwise (#252)
- The diagnostics resolve the encoding layer behind a model in one place, which now refuses a
  `bool` `n_qubits` (#253)
- The `torch` and `numpy` floors and the `sklearn` extra's `scikit-learn` floor carry
  per-interpreter markers, so each supported Python has floors with wheels for it: on 3.13
  `torch>=2.5` and `numpy>=2.1`, on 3.14 `torch>=2.9`, `numpy>=2.3.2` and
  `scikit-learn>=1.7.2` (#263)
- `fisher_information_matrix` and `effective_dimension` measure layers with several trainable
  tensors: the matrix spans all of them in the TorchLayer's argument order,
  `FisherSpectrum.parameter_slices` and `block(name)` locate each tensor, and `parameters=`
  measures a subset, whose matrix is the matching block. `effective_dimension` counts every
  tensor in `d` but, like `gradient_variance`, draws only the `weights` angles (#337)
- **Behaviour change:** `device_name` and `diff_method` default to `"auto"` everywhere
  (encoding layers, QNode factories, classifiers including `published_shnn()`, the
  scikit-learn estimator): `default.qubit` with backprop up to 12 qubits, `lightning.qubit`
  with adjoint above, parameter-shift with `shots`, and backprop for amplitude encoding behind
  the classical encoder. The default was `lightning.qubit` with adjoint, about 12× slower for
  batched training at the default 8 qubits (#341, #349). Outputs and gradients agree with the
  old default to float32 rounding, but Adam can take different steps on inert weights (zero
  gradient up to rounding), so training runs are not bit-identical to earlier ones; pass
  `device_name="lightning.qubit", diff_method="adjoint"` to reproduce them. Checkpoints
  written before this change record their explicit names and load unchanged; new ones record
  `"auto"`, and the encoding layers' `repr` shows the device and method actually used (#368)
- `MulticlassHybridClassifier` builds the same encoder → circuit → dropout trunk as
  `HybridBinaryClassifier`, from shared code, so it now accepts every trunk option:
  `embedding_rotation`, `entangler`, `readout` (the head reads `Linear(n_outputs, n_classes)`),
  `encoder_activation`, `noise_level` / `noise_position` / `noise_method` /
  `noise_trajectories`, and a custom `classical_encoder`. Each defaults to the behaviour the
  model had before, and a multiclass checkpoint that predates them loads as before, with the
  "predates" warning. `save_checkpoint` / `load_checkpoint` are typed against the new
  head-agnostic `ClassifierBase`. The binary models' constructors do not change (#301)
- `classical_baseline(model)` matches the control to the hybrid's live parameter count
  (`count_parameters()` minus `circuit_summary(model).n_inert_params`) rather than its total,
  so the published SHNN's control has 101 parameters, not 121, and the parallel model's 523,
  not 571. Efficiency figures (MCC/kParam) still divide by the total (#293)
- Device fallback remembers, per process, a backend that failed to initialise, so later layers
  skip it without probing it again or warning twice (`reset_device_fallback()` forgets it), and
  the fallback warning points at the caller's line rather than inside the library (#285)
- `count_inert_parameters` recognises diagonal gates and measurements structurally rather than
  by name (`Z`-only Pauli sums and products, `probs` / `sample` / `counts`, `CRZ`,
  `ControlledPhaseShift`, adjoint or controlled diagonal gates), so it can count more inert
  parameters on custom circuits; it remains a lower bound (#291)
- `CircuitSummary.n_inert_params` counts weight entries, like `n_trainable_params`, rather than
  gate-parameter slots, so `n_effective_params` can no longer go negative; the new
  `count_inert_weights` gives the per-entry count for any tape. The built-in layers report the
  same numbers as before (#292)
- Forward passes under `torch.no_grad()` skip computing unused adjoint Jacobians in
  quantum encoding layers, cutting evaluation runtime by up to 2.68× (measured on
  lightning.qubit with 8 qubits and batch size 256) (#439)
- The README shows how a benchmark runs as a Mermaid diagram (matched control, shared per-fold
  rules, the reading of the Wilcoxon result), and its architecture diagrams are Mermaid
  instead of ASCII (#451)
- Switched the package build backend from setuptools to `uv_build` and updated the
  package metadata for PEP 639-compatible license handling (#458)
- `expressibility` and `entangling_capability` run each chunk of sampled states as one
  broadcast tape instead of tape by tape, with the same draws and the same states up to
  round-off (bit-identical for every encoding layer of this package at 3 qubits, within a
  few 1e-17 for an IQP layer at 12): the default 5000 pairs of a 2-layer angle layer went
  from 35 s to 8 s at 4 qubits and from 78 s to 15 s at 8. A circuit whose operations do not
  take a batch of parameters runs tape by tape as before (#374)
- `examples/benchmark_rydberg_features.py`: every option has a help string, and `--help`
  shows its default (#526)
- `examples/benchmark_rydberg_features.py`: clarify that `--quick` runs the predefined `QUICK`
  smoke-test configuration on the positive control and ignores conflicting grid, model,
  dataset-selection, and training options (#563)
- `kernel_target_alignment` accepts array-like labels such as a NumPy array or pandas Series
  (#539)
- `HybridBinaryClassifier` and `ParallelHybridClassifier` reject `dropout_p` outside `[0, 1)`
  with the same message as `MulticlassHybridClassifier`, before any layer is built. A
  checkpoint saved with such a value no longer loads as is; `load_checkpoint` names the fix,
  `load_checkpoint(path, dropout_p=0.0)`. `ClassicalBaseline` now words its `dropout_p` error
  the same way (#651)
- `examples/summarise_rydberg_benchmark.py` groups lines by `(dataset, label_bonds)` (`groups`,
  `label_bonds`), with one section and one Holm family per group, and checks the data
  fingerprint per group. Positive-control lines of several labels read together, such as the
  chain, ring and grid control files of #737, are summarised one label after the other, each
  as on its own under a heading that adds its `label_bonds`, where they used to be refused. A
  line without `label_bonds` (a UCI dataset, or a control written before #738) is keyed `None`;
  a dataset of one group prints exactly what it printed before (#741, #750)
- `docs/results/rydberg-geometries-benchmark.md` reports Iranian Churn from a rerun with 15
  folds (`docs/results/rydberg_features_geometries_iranian_churn_15_folds.jsonl.xz`), so its
  Holm family of 526 can reach α. The ring and the grid lose to arm B significantly in 14 and 17
  cells against 3 on the chain, and no geometry has a significant gain. The 13-fold file stays
  unchanged as the record of #737's run; the 15-fold chain lines do not reproduce #502's, since
  their folds differ (#746, #755)
- `docs/results/rydberg-features-benchmark.md` says in *Limits* that its two Holm-significant
  Iranian Churn cells are not significant on the 15 folds of #746 (family of 526): the chain's
  linear loss at `V/Ω = 1`, `γ/Ω = 0` is −0.183 there (Holm p 0.0509), its MLP gain at
  `V/Ω = 10`, `γ/Ω = 1` +0.013 (Holm p 1.0000). Its own tables and its significance statements
  for its 13 folds are unchanged (#754, #757)
- `pennylane-lightning` is capped below 0.46, in the runtime dependencies (`pennylane` installs
  it anyway) and in the `lightning` extra. Its 0.46 release candidates, and its nightlies from
  0.46.0.dev51 on, require `pennylane2`, PennyLane under a new top-level module that is not on
  PyPI, and register `lightning.qubit` with it only, so the `pennylane` this library imports
  would no longer find the device and `"auto"` would fall back to `default.qubit` above 12
  qubits. Support for `pennylane2` is #839 (#835, #840)
- `AQUILA_LIMITS` and *Hardware realism* in `docs/rydberg-model.md` give both sources of
  Aquila's Rabi slew bound: the datasheet's 250 rad/µs², also the Braket device properties'
  value before April 2024, which `omega_slew_max` keeps, and the 400 rad/µs² the properties give
  since. 250 stays until `DeviceLimits` checks the 0.05 µs `timeDeltaMin` (#836, #838): within
  400 an edge at any `Ω ≤ 15.8 rad/µs` may be shorter than that (#824, #837)
- `examples/summarise_rydberg_benchmark.py results --against OTHER` heads each section and its
  two tables by the two files, `` `results` − `OTHER` ``, where it called every pairing
  "device − ideal", also for two ideal runs such as #821's; `--against` takes `OTHER`, any
  second run of the same data, seeds and folds. The guards, the pairing, the Holm family and
  every number are unchanged, and `docs/results/rydberg-readout-times-benchmark.md` shows the
  new headings (#829, #846)
- `examples/summarise_rydberg_benchmark.py results --against OTHER` ends each refusal of two
  runs on other data, folds or labels with "`--against` is paired by fold index, …", where it
  said "Device − ideal is paired by fold index, …" whatever the two files were. What each
  refusal checks and names before that is unchanged (#845, #856)
- The scalar arguments of `hqnn_forge.rydberg` validated as finite numbers take numbers only,
  as `t` and `gamma` of `evolve` do since #770: a tensor or array, also 0-d, is refused with a
  message that says so and names `.item()` for one element whose value would be accepted, or
  the shape for more, instead of calling a valid value "not a finite number". This covers
  `c6` of `rydberg_hamiltonian`, `interaction_matrix`, `blockade_radius` and
  `RydbergFeatureMap`, `omega` of `blockade_radius`, `PulseEncoding` and
  `GlobalDrivePulseEncoding`, `spacing` of `chain`, `ring` and `grid`, `blockade_radius` of the
  register's graph methods, the encoding layers and the classifier trunk, `delta_max`,
  `delta_local`, and `omega_max`, `c6`, `detuning_max`, `local_detuning_max` and
  `segment_duration` of `AnalogRydbergLayer`. A list or tuple holding a tensor that requires
  grad, or a forward-mode dual tensor, for `omega`, `delta` or `phase` of
  `rydberg_hamiltonian` raises a `TypeError` naming `torch.stack(...)`: torch raised for the
  first, and the second lost its tangent without an error (`jvp` saw a zero derivative). A
  list of constant tensors converts as before. `X` of the encodings' `detunings`, and so of
  `RydbergFeatureMap.transform`, `states`, `step_count` and `to_braket_ahs`, whose result
  carries no gradient, reads such a list as its values, as it reads one tensor: a list of
  tensors that require grad no longer raises torch's `RuntimeError`, and a list of the tensors
  of a `torch.func` transform, which NumPy cannot read, raises a `TypeError` naming
  `torch.stack(...)`. `interactions` and `correlations` of `RydbergFeatureMap` still refuse a
  NumPy bool, now naming `bool(...)` (#527, #867)
- `rydberg_hamiltonian` follows torch's device rule for `omega`, `delta` and `phase`: tensors
  on different devices raise a `ValueError` naming both, where `omega` and `phase` were moved
  to the device of `delta` without notice, and a Python or NumPy number, list, NumPy array or
  0-d CPU tensor follows the device of the other arguments. A CUDA `omega` with a list `delta`
  now gives a CUDA matrix, not a CPU one; when `delta` is a tensor the matrix stays on its
  device (#528, #869)
- The trained analog arms `A-hybrid` and `B-hybrid` of `examples/benchmark_rydberg_features.py`
  are built with `HybridBinaryClassifier(encoding_type="analog")`, given the register, `C6`,
  interactions, pulse bounds, dephasing rate and steps of their grid point, and the script's
  own `AnalogHybridClassifier` is removed. Their lines record `"class":
  "HybridBinaryClassifier"` and its config as `model`; every other field, scores included, is
  the same as before (#902, #908)
- `AnalogRydbergLayer` with `gamma > 0` reads its outputs for a whole batch from the batched
  `ρ(T)` in torch, `⟨Z_i⟩ = Tr ρ − 2⟨n_i⟩`, instead of running its `default.mixed` QNode once
  per sample, while no QNode is swapped in; training noise in train mode,
  `apply_depolarizing_noise` at `p > 0` and `apply_shots` still run the circuit per sample.
  Outputs and gradients agree with the per-sample QNode to rounding (`float32` outputs to one
  unit in the last place), so results can differ in their last digits; `gamma = 0` is
  unchanged bit for bit. One epoch of the final fit of `A-hybrid` at `V/Ω = 1`, `γ/Ω = 0.1`
  in `examples/benchmark_rydberg_features.py` takes 0.59 s instead of 6.2 s on the positive
  control and 5.1 s instead of 66 s on Iranian Churn (one 16-thread laptop) (#925, #929)
- `quantum_kernel_matrix` and `encoded_density_matrices` compute the density matrices of
  `AnalogRydbergLayer` with `gamma > 0` for the whole input (or each `batch_size` slice) in
  torch, at `noise_level = 0` and at `noise_position` `"end"` and `"all"`, instead of
  replaying its `default.mixed` circuit one row at a time; `"cz"` still raises, and a QNode
  swapped into the layer is still replayed row by row. States, kernels and their gradients
  agree with the replay to rounding (`1e-12` per entry in the tests), so kernels can differ
  in their last digits. The kernel of 562 rows on `A-hybrid`'s layer at `V/Ω = 1`,
  `γ/Ω = 0.1` takes 0.09 s instead of 1.4 s without a channel and 2.1 s with one (one
  16-thread laptop) (#928, #938)
- One rule for the integer arguments of the package: a Python or NumPy integer, not a `bool`,
  at least the argument's minimum, refused with one message, `<name> must be a positive int;
  got 0.` (`an int >= k` for another minimum, `None or …` where `None` is allowed). `shots`
  (the encoding layers, `apply_shots`, `shot_sweep`, `overlap_kernel_matrix`) and
  `noise_trajectories` now accept NumPy integers such as `np.int64(100)`, as the int they
  equal. The messages for the rydberg counts (`n_atoms`, `n_steps`, `n_features`, `levels`,
  `chunk_size`, …), `max_rows`, `batch_size`, `n_input_features` and `train_model`'s
  `max_epochs`, `batch_size` and `patience` are reworded to match (#662, #945)
- The same rule for the integer arguments that only checked a lower bound: `shot_sweep`'s
  `n_repeats`, `train_kernel_alignment`'s `steps`, `run_benchmark`'s `n_splits`,
  `validation_folds` and `n_seeds`, `Tuning`'s `n_trials` and `inner_folds`,
  `effective_dimension`'s `n_theta_samples`, the `n_samples` of `gradient_variance` and
  `entangling_capability`, and `n_qubits` of the four gate-model encoding layers and their
  builders. A `bool` (`n_repeats=True` ran once) or a float (`n_repeats=2.5` failed later with
  an error naming no argument) is refused up front, each minimum is the one it was, and the
  messages below it are reworded to match. A NumPy integer is used and recorded as the `int`
  it equals, so an `np.int32` or `np.uint8` `n_qubits`, which failed with an `OverflowError`,
  now builds the layer. The classifiers take their `n_qubits` through the same check before
  computing anything from it and record the `int` in `get_config`, so such a model is the one
  the `int` builds and its checkpoint loads: `2**np.uint8(8)` no longer wraps the amplitude
  width to 0, and `n_qubits * n_layers` no longer wraps in the restricted and block-local
  initialisers. A float or `bool` `n_qubits` gets the shared message there too, not a
  `TypeError` from `nn.Linear` or a mismatch with `n_input_features` (#693, #952, #950)
- **`classical_hidden_dim=0` is no longer accepted** by `ParallelHybridClassifier`, and so
  neither by `HybridClassifierEstimator(model="parallel")`, in `fit`, nor by `load_checkpoint`
  for a model saved with it. Before, 0 built a classical branch with no units, whose output is
  `(batch, 0)`: the model then computed exactly `HybridBinaryClassifier` with the same options
  (the same parameter count, and the same logits once the weights are copied across), and
  building it warned four times `Initializing zero-element tensors is a no-op`. It now raises
  `ValueError: classical_hidden_dim must be a positive int; got 0.` before any layer is built.
  Use `HybridBinaryClassifier` (or `model="serial"`) for the model without a classical branch;
  with `model="serial"` the argument is unused and stays unchecked (#942, #944)
- **`n_input_features=0` is no longer accepted** by `HybridBinaryClassifier`,
  `ParallelHybridClassifier`, `MulticlassHybridClassifier` and `ClassicalBaseline`, nor by
  `load_checkpoint` for a model saved with it. Before, 0 built a classical encoder (or MLP)
  from no features, with `UserWarning: Initializing zero-element tensors is a no-op`, and the
  model returned the same logits for every sample. It now raises `ValueError: n_input_features
  must be a positive int; got 0.`, `LinearClassifier`'s rule; `FullyQuantumClassifier` and
  `use_classical_encoder=False` already refused it, now with that message (#943, #960)

### Fixed
- `train_model` raises `ValueError` naming the argument and its value for a NaN, float or bool
  `max_epochs`, `batch_size` or `patience`, including whole-valued floats such as `10.0`,
  before any training, instead of failing later or, for `patience=nan`, silently disabling
  early stopping; NumPy integers are still accepted (#612, #632)
- `run_benchmark` refuses a `max_epochs`, `batch_size` or `patience` that `train_model`
  refuses, with `train_model`'s own check and `ValueError`, before any dataset is read, and
  `Tuning` refuses such a value in a search space when it is built, its message prefixed with
  the model. Before, it failed in the first fold, or, in a search space, in whichever fold
  drew it, after the folds before were computed. Both refuse an `lr` that is not a finite
  number `> 0` (NaN, `0`, `inf`, a `bool`, a tensor) the same way, where Adam refused NaN only when
  built and trained on with `0` or `inf`. NumPy numbers are accepted as before (#636, #947)
- The classifiers take a NumPy integer `n_layers` as the `int` it equals before computing
  anything from it, and keep that `int` in `n_layers` and `get_config`, as they do for
  `n_qubits` since #950. Before, `init_strategy="restricted"` computed `n_qubits * n_layers`
  in the NumPy type, where it wraps: at 2 qubits `np.uint8(129)` drew the circuit weights with
  σ = 2.22 instead of 0.196, with only a `RuntimeWarning`, and `np.int8(100)` failed with
  `expected a nonnegative input`. The checkpoint of a model built with any NumPy `n_layers`
  did not load. With `encoding_type="analog"`, an `n_layers` that is not a positive int is
  now refused as `n_layers`, not as the layer's `n_segments` (#953, #958)
- The checkpoint of a classifier built with a NumPy integer `n_input_features`, `n_classes`
  (`MulticlassHybridClassifier`) or `n_steps` (`encoding_type="analog"`) loads: the models
  take each as the `int` it equals and record that `int` in `get_config`, as they do for
  `n_qubits` and `n_layers`. Before, `save_checkpoint` wrote the NumPy scalar without error,
  and `load_checkpoint`, which reads with `weights_only=True`, failed with "could not be read
  as a torch archive". A `bool` or float `n_input_features` (`True` was taken as one feature)
  and a float `n_classes` (which failed in `nn.Linear`) are refused by name with the shared
  message, and `n_classes=1` now reads `n_classes must be an int >= 2; got 1.` (#943, #960)
- `apply_shots(model, None)` and a `shot_sweep` with `None` in `shots` raise the same
  `ValueError` as layer construction on a sampling-only device, before any QNode is swapped
  or any prediction runs, instead of PennyLane's `DeviceError` at the first forward pass (#684)
- `examples/benchmark_rydberg_features.py` uses a pairwise-summation bound for every
  standardised column in steps 2 and 4: at 150 fitting rows, a `½ + 2⁻⁵²g` column is only
  centred up to about 16 units in the last place, rather than the old bound's 150, so raw
  inputs and strong-dephasing results can differ from earlier runs; result lines also list
  columns only centred despite nonzero computed variance (#682)
- `examples/benchmark.py` refuses `--max-rows` below 2, `--folds` below 2, `--qubits` below 2,
  and `--epochs`, `--layers` or `--seeds` below 1 with a usage error before any data is loaded,
  instead of failing later with a traceback (#661, #669)
- `examples/benchmark_rydberg_features.py --prune-cache` refuses a `--cache-dir` that is not an
  existing directory instead of creating it and reporting an empty prune, says why when the
  code digest is unavailable, and ignores every other option (an invalid `--patience` no longer
  stops it). A stale entry it cannot remove is reported in the new `PruneReport.not_removed` and
  printed as such rather than listed as unreadable, one removed meanwhile by another process is
  skipped, and a corrupt compressed entry is listed as unreadable instead of stopping the
  prune (#634, #667)
- `examples/benchmark_rydberg_features.py`: `check_writable()` applies Windows' limit of 255
  UTF-16 code units per filename when `os.pathconf` is unavailable, so a long output
  filename is refused, or probed with a short prefix, instead of failing (#650, #657)
- `examples/benchmark_rydberg_features.py` treats a feature cache entry it cannot read (empty, truncated, missing a field, or removed while being read) as a miss: it warns, recomputes the features and replaces the entry, instead of stopping the run (#621, #631)
- `examples/benchmark_rydberg_features.py` also treats a feature cache entry whose compressed member does not decode (a damaged deflate, LZMA or Zstandard stream, an encrypted member or an unsupported compression method) as unreadable: it warns naming the file, recomputes the features and replaces the entry, instead of stopping the run. `--prune-cache` already listed such a file as unreadable (#800, #813)
- `examples/benchmark_rydberg_features.py` treats a feature cache entry it can read but whose features are not a finite matrix with one row per input (a row too many or too few, a 1-D array, a NaN or an infinity) as a miss: it warns naming the file, recomputes the features and replaces the entry, instead of handing the heads rows of other samples or stopping later with an `IndexError`. `--prune-cache` does not read the features: it removes such an entry only when it is stale and leaves a current one to be replaced by the next request (#640, #798)
- `examples/benchmark_rydberg_features.py` holds the features a map computes to the rule it applies to a cached entry (a finite matrix with one row per input): a map that returns a NaN, an infinity, the wrong number of rows or a 1-D array raises a `ValueError` naming its config and writes no cache entry, instead of storing features that every later request rejects and recomputes. This applies with `--no-cache` too, so the heads never receive such features (#799, #812)
- Circuit diagnostics (`circuit_summary`, `draw_circuit`, `count_inert_parameters`) no
  longer fail on PennyLane 0.46 development builds, where `qml.transforms.decompose` stopped
  accepting a tape (#623)
- `examples/does_the_quantum_layer_help.py` now reuses the rounding-aware
  feature standardisation so near-constant columns are centred rather than
  incorrectly scaled to unit variance (#604)
- `examples/benchmark_rydberg_features.py`: the summary's `feat s` and `fit s` columns average
  only the lines that were computed, so a row of reused arm B lines shows `-` instead of
  `0.00`; `--max-separation-rows` 1, 2 or a negative value ends in a command-line error
  instead of a traceback or no limit, and `0` is the one spelling of no limit; the docstring
  states that a reused line's `feature_cache_hit` is that of its source line (#541, #607)
- `separation_measures` and `stratified_subsample_indices` refuse a `max_rows` that is a
  float, a bool or a string with a `ValueError` naming it, where they failed late or took
  `True` for one row, and so does `max_separation_rows` of the Rydberg benchmark's
  `Settings`; with fewer rows than classes, ties between equally large classes go to the
  lower label on every NumPy; both docstrings state that a small class can be left with one
  row and what that does to the measures. `stratified_subset` of `examples/benchmark.py`
  uses `stratified_subsample_indices`, so it keeps exactly `--max-rows` rows and every class
  (the rows of the credit-card data at the default are unchanged) (#541, #607)
- A readout error `(p01, p10)` on a sampled layer (`shots=`, or inside `apply_shots`) flips
  each shot, drawn from the device's seeded generator, instead of rescaling the estimate: the
  output now has the shot noise `(1 − ⟨Z'⟩²)/shots` of a device with that error, where its
  spread was scaled by `|1 − p01 − p10|`, too small for every ⟨Z⟩ and zero at
  `p01 + p10 = 1`. Gradients are unchanged in expectation, but a seeded layer's sampled
  gradients take other values, as the flips now draw from the device's generator before the
  backward pass; exact layers are unaffected (#486, #546)
- Pin PyPI diagram links to their release README, replace tilde-fenced Mermaid blocks and blocks
  with whitespace before `mermaid`, and use GitHub-compatible anchors for whitespace, inline links,
  closing `#` sequences and repeated headings (#534)
- Building a classifier or encoding layer on a built-in simulator (`default.qubit` or a
  lightning device), with or without `init_seed`, no longer advances NumPy's global RNG, and
  neither do train-mode density noise, `encoded_states`, `quantum_kernel_matrix`,
  `encoded_density_matrices`, `QuantumKernelClassifier.fit` or `expressibility`: their devices
  get an explicit `seed=None` instead of PennyLane's default, which draws from `np.random` (#533)
- Replace Mermaid diagrams with links to the GitHub repository in the package description at release
  time, so PyPI does not display raw diagram source (#485)
- `validate_device_shots` also detects sampling-only devices that set no device-level shots,
  which PennyLane deprecates: it compiles a small probe tape through the device's own
  preprocessing with and without shots, and raises a construction-time `ValueError` when
  `shots=None` was requested and only the analytic compile fails (#462)
- Encoding layers raise a construction-time `ValueError` when a resolved device has finite
  shots but `shots=None` was requested, guiding users to pass explicit `shots` and
  `diff_method="parameter-shift"` (#431)
- The classifiers applied the `·π` angle scaling to input that bypasses the classical encoder,
  so `PCANormalizer(scale_to_pi=True)` output was scaled twice (#63)
- `PCANormalizer`: `transform` centred with the batch's mean instead of the training mean (#65);
  non-2-D input, too few samples, `n_components < 1` or non-integer, single-feature input and
  training data of rank below `n_components` now raise a clear `ValueError` (#67, #73, #78,
  #83, #106); eigenvector signs are canonicalised, so `components_` no longer depends on the
  LAPACK build (#81)
- The initialiser tests had too little power to reject a flat σ, and one failed at random
  (#22, #105)
- Device fallback raised `AttributeError` on PennyLane 0.45, where `qml.DeviceError` no longer
  exists; the chain now catches `pennylane.exceptions.DeviceError` and is exercised by a test
  (#155)
- `disable_quantum_layer` fills the quantum layer's readout width (`n_outputs`) rather than
  `n_qubits`, so an ablated model built with `readout="first"` matches its `Linear(1 → 1)` head
  instead of raising a shape error where the real model works (#159)
- `QuantumEncodingLayer` and `build_encoding_qnode` reject an unknown `rotation` axis at
  construction, where `entangler` and `readout` are already rejected; it used to construct
  cleanly and fail inside PennyLane on the first forward pass (#159)
- `circuit_summary` and `count_inert_parameters` raised `TypeError` with PennyLane's
  graph-based decomposition enabled (`qml.decomposition.enable_graph()`), which requires a
  `gate_set`; both now pass one. The library's own layers count the same in both modes, and
  `GlobalPhase` ops the graph emits are not counted; a gate outside `LOGICAL_GATE_SET`
  (`CRX`, `Toffoli`, ...) may be decomposed by a different rule, so its counts can differ
  (#243)
- The evaluation plots return the root `Figure` when drawing into an axes on a (nested)
  sub-figure, and raise `ValueError` for a detached axes instead of returning `None` (#246)
- `HybridClassifierEstimator.fit` raised on a NumPy integer `random_state` (as scikit-learn
  tooling passes) in `torch.Generator().manual_seed`; it is now taken as the int it is (#248)
- `train_model` no longer calls `model.train()` each epoch, which unfroze submodules the
  caller had put in eval mode (a frozen batch-norm layer's statistics kept moving); it trains
  under `train_mode` and returns the model in the modes it had on entry, so a model passed in
  eval mode now comes back in eval mode. With `batch_size > 1`, a trailing batch of one sample
  is merged into the batch before it, so a batch-norm model no longer fails when
  `n % batch_size == 1` (#249)
- `weighted_bce_loss` raises `ValueError` for a `reduction` other than `"mean"`, `"sum"` or
  `"none"`, as `FocalLoss` does, instead of silently returning the unreduced per-sample loss
  (#261)
- `circuit_summary`, `draw_circuit` and `gradient_variance` raised on an
  `AmplitudeEncodingLayer`, because they built their sample input with `n_qubits` features;
  they now use the layer's input width and `prepare_inputs`. For an amplitude layer with
  `diff_method="backprop"`, the default sample requires gradients so the summary and drawing
  describe the gradient-carrying state preparation circuit (matching an amplitude layer behind
  a classical encoder, padding included), retaining every rotation and emitting `2**n - 1` `RY`,
  `2**n - 1` `RZ`, and `2**(n + 1) - 4` `CNOT` gates on both PennyLane 0.45 and 0.46; an amplitude
  layer fed raw features without gradients can execute fewer gates, and under other differentiation
  methods (such as `adjoint` or `parameter-shift`) which reject input gradients, the sample carries
  no gradients and reflects the no-gradient circuit (#279, #705, #706)
- `circuit_summary` raised `AttributeError` on PennyLane 0.46, whose `specs` resources drop
  `num_gates`, `gate_types` and `gate_sizes`; it now counts depth and gates on the decomposed
  tape itself and gives the same summary on 0.45 and 0.46 (#364)
- `examples/benchmark_rydberg_features.py` served cached features computed by older code or
  other library versions as hits. The cache key now also holds the Python, `hqnn_forge` and
  package versions of `experiment.environment()` and a SHA-256 of the source of `hqnn_forge`
  and of the script, so a change of either computes anew (entries of an earlier cache
  directory are no longer read); each entry stores the environment it was computed in, and
  the lines record it as `feature_environment`, and their `tuning` per tuning fold as
  `feature_environments` and `feature_cache_hits` (#522, #543)
- The `evolve` docstring said that two runs with `n` and `2n` steps differ by about 3/4 of
  the coarser run's error without saying when: at coarse steps they can agree while both are
  wrong (one atom at `ΩT = 16π`, `γ = 0.1 Ω` gives `⟨n⟩ = 0` to rounding at 1, 2, 4, 8 and 16 steps,
  where the answer is 0.358).
  It now states the condition under which the estimate held, `dt · (W + Nγ/2) <= 1/2` with
  `W` the spread of the energies, how close it came in seeded sweeps (#627), the error size
  below which it fails, and that `n_steps` keeps no default or rule (#507, #599)
- `examples/benchmark_rydberg_features.py` refuses before any dataset is loaded what it used to
  fail on late or not at all: an `--out` that cannot be written (it raised only after the first
  arm was trained), `n_atoms` above 12 with arm D, whose circuits run on `default.qubit` with
  backprop (`AUTO_BACKPROP_MAX_QUBITS`), `n_atoms` above 12 on the positive control with any
  arms (`POSITIVE_CONTROL_MAX_ATOMS`: each PCA fit takes the covariance of its `2^N − 1`
  columns, 2.6 GiB at 13 atoms), an `lr` that is not finite and `> 0`, and `batch_size < 1`,
  also as values of the search space (`--lr 0` ran to completion, and `--batch-size 0` too with
  tuning on), and `max_epochs < 1` and `patience < 1` (other than `None`) as values of the
  search space too. `--patience 0` now means no early stopping, recorded as `null` (a negative
  `--patience` ends in a command-line error), and a dataset name outside `DATASETS` raises a
  `ValueError` listing the allowed names instead of `tuple.index(x): x not in tuple`
  (#540, #605, #606)
- `examples/benchmark_rydberg_features.py`: checking `--out` no longer opens FIFOs or
  devices, and valid long output filenames are accepted without making the temporary
  probe name too long (#628)
- `examples/benchmark_rydberg_features.py`: `preprocess` standardises the raw columns with
  `standardise_features`, so a column constant on the fitting rows up to rounding (σ of a few
  ulp, not exactly 0) is only centred instead of scaled to unit variance, where its rounding
  noise could take a principal component. Inputs, and so every arm's scores, change only on
  datasets with such a column. Such a column no longer adds to the centred rank either, so on
  a dataset where it was what lifted the rank to `n_atoms`, `PCANormalizer.fit` now raises
  `centred data has rank r < n_components` and the run stops, where it used to take the
  rounding noise as an input (#580, #600)
- `evolve`: gradients through it were silently wrong where the Hamiltonian has
  degenerate eigenvalues (#505, #668)
- `circuit_summary` raised `RuntimeError` under `torch.no_grad()` and
  `torch.inference_mode()`, and the default `draw_circuit` of a backprop amplitude layer
  dropped its `RZ` blocks there. Both now build the circuit with grad mode on, so the result
  no longer depends on the caller's mode (#707, #720)
- `evolve`: forward-mode derivatives (`torch.func.jacfwd`, `jvp`, `torch.autograd.forward_ad`)
  were still wrong at degenerate eigenvalues, and with gradients on, the state came from
  `torch.linalg.matrix_exp` and differed from the one without, by up to `3.6e-8` at a large
  `‖H·t‖`. The propagator now always comes from `eigh`, the same in every autograd mode, and
  is differentiated in its eigenbasis (Daleckii–Krein) in reverse and forward mode. At
  `MAX_ATOMS`, forward and backward take about twice the forward pass, where `matrix_exp`
  took over 20 times as long and 3 to 4.5 times the memory (#674, #697)
- `wilcoxon_signed_rank` and `rank_biserial_correlation` treat a paired difference of at most
  `1e-12` as zero and absolute differences within `1e-12` of each other as tied, so round-off
  no longer adds a pair or splits a tie; the new keyword `atol` sets the tolerance (#595, #681)
- `count_inert_weights` refuses a tape built under `torch.no_grad()` or
  `torch.inference_mode()` with a `ValueError` saying to build it with grad mode on. Such a
  tape used to fail inside `torch.autograd.grad` with an opaque error or, for the analog
  layer, whose `QubitUnitary` is computed from the weights, and for the variational blocks of
  `DataReuploadingLayer(entangler="strongly_entangling")`, to count every weight as inert. A
  tape built correctly is now counted the same when the call itself is made under either mode,
  where the analog layer's matrix parameters used to fail (#721, #725)
- `AtomRegister` refuses positions with a forward-mode tangent (`torch.func.jvp`, `jacfwd`,
  `torch.autograd.forward_ad`), which it used to accept and store without their derivative, so
  `jacfwd` through a register returned zeros; a list or tuple holding a tensor that requires
  grad is refused whatever the grad mode, where `no_grad` and `inference_mode` used to let it
  through (#531, #724)
- `examples/summarise_rydberg_benchmark.py` refuses a dataset whose lines carry more than one
  `data_sha256` (a line without it counting as one more), with a `ValueError` naming the
  dataset and each fingerprint with its number of lines. Two positive-control runs of different
  geometries or seeds read together used to be merged into one section without a word, arm B,
  C and D from whichever run came last, paired by fold with arm A of the other data in one
  Holm family (#742, #744)
- `examples/summarise_rydberg_benchmark.py` refuses a group (dataset and label bonds) whose
  lines record more than one `n_splits`, or more than one `test_idx` for one fold, with a
  `ValueError` naming the dataset, its label bonds and the values found, before printing
  anything. The 13- and 15-fold Iranian Churn files read together, or two runs of a UCI dataset
  with different seeds, passed the fingerprint guard and were paired by fold index across
  different splits in one Holm family (#753, #756)
- `examples/summarise_rydberg_benchmark.py` and the `summarise` of
  `examples/benchmark_rydberg_features.py` refuse a row (arm, head, grid point) whose lines
  differ in how their features were measured, `(measurement, shots,
  feature_map["shot_stream"])`, with a `ValueError` naming the dataset, its label bonds, the row
  and each value found, before printing anything. An exact run and a shots run, or a shots run
  from before #762 (one shot stream for every fold) and one since (a stream per matrix), of the
  same data and folds read together were pooled in one row: the runner took its mean and spread
  over both kinds of line, and the summariser kept the later line of each fold (#763, #767)
- The "Choosing `n_steps`" note of `evolve` said the two-run estimate was within 10 % in 99 % of
  the cases of its seeded sweeps without saying which cases: it is 99 % of those whose error is
  above the rounding floor of about `1e-10` (1452 of 1463; over all 1500 it is 1470, 98 %), and
  the note now says so. It called the point at 0.83 "outside" the sweeps, though it lies within
  their ranges and they only did not draw it, and it now also gives the sweeps' lower extreme
  (0.91), the share and both extremes at `dt · (W + Nγ/2) <= 1` (90 %, 0.71 to 3.5) and the
  spread below the floor (0.57 to 11.7 times the estimate). The sweep is now in the repository,
  an opt-in test that checks each figure (`HQNN_FORGE_REPRODUCE=1`, `TestTheSeededSweep` in
  `tests/test_rydberg_lindblad.py`), and the note names it (#627, #772)
- `step_count(..., target="state")`, `RydbergFeatureMap.step_count(..., target="state")` and
  `AnalogRydbergLayer.step_count(..., target="state")` raise a `RuntimeError` naming the count
  when a run returns a state that is not finite, instead of returning a count, doubling
  without end or failing in `eigvalsh`: the trace distance of such a state is NaN, where
  `eigvalsh` had returned finite eigenvalues for a NaN on the diagonal (0 for a 2×2 diagonal
  difference) or failed to converge, and the maximum over several chunks keeps it, where it had
  dropped it. With `target="features"` a NaN or infinite state is still refused by `readout`
  (`ValueError`), and a finite state whose features overflow now raises the same
  `RuntimeError`, where it had doubled without end. Not reachable from validated inputs
  (#787, #795)
- The *Measured* paragraph of `RydbergFeatureMap.step_count` did not say which inputs its
  feature figures hold for: they are standard normal, `torch.randn(2, N)` per case from one
  generator seeded 768, and it now says so. It also says that #768's earlier 446 cases and
  0.987 to 1.018 came from inputs that were not recorded; under the starting count before #782
  the seeded inputs gave 0.953 for a single atom. The opt-in features sweep
  (`HQNN_FORGE_REPRODUCE=1`) now checks each figure the paragraph quotes for the features to its
  last digit, where it had allowed any ratio from 0.9 to 1.1 (#778, #802)
- The opt-in state sweep behind the *Measured* paragraph of `RydbergFeatureMap.step_count`
  (`HQNN_FORGE_REPRODUCE=1`) now checks each figure the paragraph quotes for `target="state"`
  to its last digit, and the split of the state's count against the features' count (241, 176
  and 2 cases), where it had allowed any ratio from 0.9 to 1.1 and not checked the split. Its
  recorded run reproduces every figure, under the declared floors as well, and the paragraph
  now says that both opt-in tests check their figures (#803, #814)
- `RydbergFeatureMap.step_count` raises a `RuntimeError` before its first run when its shortest
  segment, of `p` halvings, forces every count it can try to at least `2^(p+1)` steps of the
  chain read last, so many that their rounding, about one machine epsilon (`2^-52`) per step, is
  above `tol`: no such count could be backed by the two-run estimate, which does not see
  rounding. The message names the segment, its `p` and the start `n₀`. Such a map had run
  `n₀ >= 2^p` steps without end and without an error: a ramp edge of `6e-17` µs (`p = 51`), or
  readout times one float apart (`p = 52`). Every other map, one without a short segment among
  them, gets the same count as before (#808, #816)
- `step_count` and `AnalogRydbergLayer.step_count` raise a `RuntimeError` before their first run
  when the smallest count they can return, `2n₀`, takes so many solver steps (`2n₀`, or `2Kn₀`
  over the layer's `K` segments) that their rounding, about one machine epsilon (`2^-52`) per
  step, is above `tol`. `RydbergFeatureMap.step_count` now applies the same rule to its own start,
  `ε S(2n₀)`, rather than only to the start its shortest segment forces. A large spread
  (atoms deep in the blockade) can set such a start without any short segment: two atoms 0.5 µm
  apart, `T = 1` µs, `Ω = γ = 4π`, `x = 0.3` give `n₀ = 693816475` and a rounding of `3.08e-7`.
  Below that `tol`, all three had run from `n₀`, and any count they returned was one the
  two-run estimate could not back. The message names `n₀` and the rounding. Where the map's
  durations alone are past the line (#808), its message keeps the advice to lengthen the
  shortest segment or raise `tol`; where only the start is, it advises raising `tol`. Without a
  ramp, jitter or readout times, the map still refuses exactly where `step_count` on its
  Hamiltonians does (#815, #831)
- `step_count`, `AnalogRydbergLayer.step_count` and `RydbergFeatureMap.step_count` stop their
  doubling at the same line: after a count `n` whose estimate is above `tol`, they raise a
  `RuntimeError` before the run at `2n` when its solver steps `S(2n)` (on the map's chain read
  last) put the rounding, `2^-52 S(2n)`, above `tol`. They no longer try such a count. A start
  below the line could double past it: with features whose error is `a/n²` (a stubbed solver,
  `a = 1.5 · 4e-9 · 2^46`), a map with a ramp edge of `0.9 T/2^20` µs at `tol = 1e-9` returned
  `2^25`, whose rounding is `7.45e-9`. The message names the last count tried, the next one,
  their solver steps, counted where the start's message counts them, and their roundings.
  Every count returned now has its rounding at most `tol` (#818, #833)
- `examples/summarise_rydberg_benchmark.py` prints, for a group without arm C (neither
  `C/linear` nor `C/mlp`, as a run of `--arms A B`), one line under *Every arm against the
  classical baselines* saying that no arm is compared with a baseline. It used to print a
  header-only grid per head and baseline and an empty table *The other arms*, which read as if
  the comparisons had been run. With one baseline only its grids and its column are printed,
  and `--long` leaves out an empty arm − baseline table. The Holm family is unchanged, and a
  group with both baselines prints what it printed before, less a grid or table that had no
  rows (#830, #844)
- `DeviceLimits.min_time_step` (in µs; 0, no bound, by default), `AQUILA_LIMITS` with the
  0.05 µs `rydbergGlobal.timeDeltaMin` of Aquila's Braket device properties, and its check in
  `GlobalDrivePulseEncoding.device_violations`, which names an edge `t_ramp`, or a plateau
  `T − t_ramp` other than 0, shorter than it, with a relative allowance of 10⁻¹² for `float64`
  rounding (a program's plateau of 0.05 µs on paper, `t_k = 0.15` µs at `t_ramp = 0.05` µs,
  is `0.04999999999999999` and passes). An edge at the slew bound, `Ω/250`, is shorter
  at every `Ω < 12.5` rad/µs, and passed. The Aquila preset of
  `examples/benchmark_rydberg_features.py` sets `t_ramp` to the longer of the two bounds:
  0.05 µs for every `Ω ≤ 12.5` rad/µs, where it was `Ω/250` rounded up (0.0032 µs at
  `Ω = π/4`), so those runs get other cache keys, and 0.0503 µs at the reference Ω as before.
  It now refuses a readout time whose program has a plateau between 0 and 0.05 µs
  (`0.1006 < t_k < 0.1506` µs at the reference Ω). Without the preset, a global-drive line
  with an edge, or a plateau other than 0, under 0.05 µs (`t_ramp = 0` among them) records
  the new message in `device_violations`, which is part of its config, so its cache key and
  shot stream under `--shots` differ from before (#836, #849)
- `AQUILA_LIMITS.omega_slew_max` is 400 rad/µs², the `rabiFrequencySlewRateMax` of Aquila's
  Braket device properties since April 2024; it kept the datasheet's 250 until
  `min_time_step` was checked (#836). Within 400 the 0.05 µs between two waveform points bind
  at every `Ω ≤ 15.8` rad/µs, so the Aquila preset of `examples/benchmark_rydberg_features.py`
  sets `t_ramp` to 0.05 µs there. Above 12.5 rad/µs it was `Ω/250` rounded up: 0.0503 µs at
  the reference Ω and 0.0632 µs at `Ω = 15.8`. The preset's pulse at those Ω changes, and
  with it its lines' cache keys and shot streams under `--shots`; at the reference Ω it lasts
  0.3 µs, and it refuses the readout times `0.1 < t_k < 0.15` µs. Without the preset, a
  global-drive line with an edge steeper than 250 rad/µs² (`t_ramp = 0` among them) records
  different `device_violations`, part of its config, so its cache key and shot stream change
  too (#838, #850)
- The *Step counts* paragraph of `examples/benchmark_rydberg_features.py` said that
  `RydbergFeatureMap.step_count(X, tol=1e-4)` returned at most 3072 under the Aquila preset
  from `V/Ω = 10` on; at `V/Ω = 100` it returns 3328 and 3584 at the default `random_state` 0. It
  now gives that seed's counts at the 0.05 µs edge, 512 to 3584, and says that from
  `V/Ω = 10` on they vary with the jitter seed, which moves the atoms and with them the
  interaction the starting count resolves: 512 to 5120 over `random_state` 0 to 9. A test
  checks the counts at `V/Ω = 100` for seeds 0, 2 and 6 against the starting count rebuilt
  from the plateau's spectrum (#851, #859)
- `to_braket_ahs` checks the drive as a device runs it: it rounds Ω's times to Aquila's 1 ns
  `timeResolution` as the SDK's `discretize` does, and warns, in a `UserWarning` of its own,
  when a step of Ω is then shorter than `AQUILA_LIMITS.min_time_step` (0.05 µs) or a slope
  steeper than `AQUILA_LIMITS.omega_slew_max` (400 rad/µs²), naming how many programs break
  each and the readout time of the first. An edge of 0.05 µs whose ends lie half way between
  two ns could become 49 ns without a warning: read at `0.15 + 0.0005 k` µs, 28 of 400
  programs, each of which passes `device_violations`. The rules are checked on the series the
  device receives, where two points that round to one ns are one, with the later value. Where
  their values differ, the ends of an edge `t_ramp` of at most 1 ns, that series is a pulse
  other than the map's, which Aquila would run where it keeps the rules: a third `UserWarning`
  names those programs. The drive's times are still written as the map has them, since points
  moved onto the grid would change the pulse it simulates; with `t_ramp` and the readout times
  in whole ns, the Aquila preset's among them, nothing changes (#842, #852)
- `examples/summarise_rydberg_benchmark.py` prints, for a group without arm B (as a run of
  `--arms A C`), one line under *A against B* saying that no A − B difference is compared, and
  `--against` one line under its A − B heading when no B row is in both runs. Both used to
  print a header-only grid per head of arm A, and with `--long` an empty A − B table, which
  read as if the comparisons had been run. No A − B grid or table without rows is printed,
  and with `--long` no *Every comparison* heading without a table. The Holm families are
  unchanged, and every committed result prints what it printed before (#843, #855)
- The Aquila preset of `examples/benchmark_rydberg_features.py` (`--device aquila`) refuses a
  readout time whose program, as `to_braket_ahs` exports it and the SDK's `discretize` rounds
  it to 1 ns, has two points of Ω less than 0.05 µs apart, naming the time and the rounded
  step. It checked the times before the rounding only, so a time whose falling edge has both
  ends half way between two ns could pass and give a program Aquila refuses: 0.1505 µs at the
  reference Ω, a 49 ns edge, among 28 of the times `0.15 + 0.0005 k` µs, `k < 400`. Readout
  times in whole ns, 0.151 µs among them, and the preset's own pulse at the reference Ω are
  not affected (#853, #858)
- `examples/summarise_rydberg_benchmark.py` prints, under *Separation measures* of a group
  without arm B (as a run of `--arms A C`), arm A's measures only and one line saying that no
  A − B difference is correlated. It used to print a column of `–` for every measure of B and
  a rank correlation over 0 grid points (`| – | 0 | – |`) per head and measure, which read as
  if the correlations had been computed. Every committed result prints what it printed before
  (#854, #860)
- The Aquila preset of `examples/benchmark_rydberg_features.py` (`--device aquila`) refuses a
  pulse that, as `to_braket_ahs` exports it and the SDK's `discretize` rounds it to 1 ns, has
  two points of Ω less than 0.05 µs apart, naming Ω and the rounded step, as it refuses such a
  readout time (#853). It checked the pulse before the rounding only, so an Ω that puts
  `T = π/Ω` half way between two ns could pass and give a pulse Aquila refuses:
  `Ω = π/0.2035` rad/µs, a 49 ns falling edge. The reference Ω (a pulse of 0.3 µs) and every
  `T` in whole ns are not affected (#857, #862)
- `examples/summarise_rydberg_benchmark.py` prints, under *Separation measures* of a group with
  arm B, one line for a head of arm A that has no B line of its own at any of its grid points,
  saying that no A − B difference is correlated, in place of its rank correlations over 0 grid
  points (`| – | 0 | – |`); a head that arm A lacks in one geometry gets neither there. B's
  measures at a grid point are read from any head of B that has it, not only from arm A's first
  head, whose lack printed `–`. Only lines put together by hand are affected (the runner writes
  B for every head and `γ/Ω` of A): every committed result prints what it printed before (#861,
  #864)
- `examples/summarise_rydberg_benchmark.py` no longer raises `KeyError` under *Separation
  measures* when arm A's first head lacks a grid point that another head of A has, e.g. a head
  in one geometry only: arm A's measures at a grid point are read from the first head, in the
  order of the heads, that has it, as B's are since #861. Only lines put together by hand are
  affected (the runner writes every head of A at every grid point): every committed result
  prints what it printed before (#863, #866)
- `hqnn_forge.rydberg` names the argument when it refuses input it cannot convert: `None`, text
  or other objects for `positions`, `omega`, `delta`, `phase` or `X` raise
  `TypeError: <name> must hold real numbers`, and a ragged list
  `ValueError: <name> must be rectangular`, where NumPy or torch raised. An `int` beyond the
  float range (`10**400`) is refused with the documented `ValueError` instead of an
  `OverflowError`, and one beyond `int64` but in range is read as its float. An `int` too long
  for Python to write out (`10**5000`, over 4300 digits) is shown by its number of digits in the
  refusal of a numeric argument, where Python's own `ValueError` named no argument. A NumPy
  array is copied, so a read-only one no longer warns. `blockade_radius` refuses a `c6/omega`
  that overflows or underflows (it returned `inf` or 0), `interaction_matrix` reports the
  distance of a pair too close for `float64` (it printed 0 µm for atoms `1e-200` µm apart), and
  `RydbergFeatureMap` names `encoding` for a wrong key of an `encoding` dict (#527, #867)
- `hqnn_forge.rydberg` refuses a tensor on MPS for `positions`, `omega`, `delta`, `phase` or `X`
  with `TypeError: <name> must be on a device with float64 …`, naming `.cpu()`, where torch's
  own `TypeError` for the conversion to `float64`, which MPS lacks, named no argument (#528, #869)
- `Settings` of `examples/benchmark_rydberg_features.py` refuses NaN, a float or a `bool` as
  `n_atoms`, `shots`, `hidden`, `circuit_layers`, `n_splits`, `validation_folds`,
  `max_folds`, `n_trials` or `inner_folds`, and NaN or `inf` in `v_over_omega` or
  `gamma_over_omega` (`--v-over-omega nan`), with a `ValueError` naming the setting and the
  value. `n_atoms=True` ran a one-atom register, a NaN grid value failed only once its grid
  point was reached, and the other counts failed late inside torch, PennyLane or
  scikit-learn. A count whose bound binds only with arm D or with tuning must be an integer
  without them too; every integer accepted before still is, NumPy integers included (#638,
  #872)
- `examples/benchmark_rydberg_features.py` served cached features as hits after an upgrade of
  a distribution that `experiment.environment()` does not record, such as autoray, through
  which PennyLane's `default.qubit` computes arm D. The cache key now also holds the name and
  version of every installed distribution, so an upgrade of any of them computes anew, one
  that computes nothing (ruff, say) included; each entry stores them and `--prune-cache`
  removes entries of other distributions and those written before. Every existing entry is a
  miss once. The experiment records are unchanged: `docs/methodology.md` ("Reproducibility")
  states that `load_record` compares the recorded versions only (#542, #873)
- `examples/benchmark_rydberg_features.py` took the code digest in its feature cache's key
  after its imports, so an edit of `hqnn_forge` or of the script saved while torch and
  PennyLane import filed the features of the code the process had loaded under the key of
  the edited files. The digest is now also taken before those imports (the package found
  with `importlib.util.find_spec`, which does not execute it); where the two differ, the
  cache refuses a directory with a message that names `--no-cache`, and `--prune-cache`
  refuses to prune. An edit of the script between Python reading it and the first digest is
  still not seen (#574, #875)
- `examples/benchmark_rydberg_features.py` read the versions and distributions in its feature
  cache's key when the cache was built, after the datasets had loaded, so an upgrade installed
  in between (a `uv sync` in another terminal while the datasets load, say) filed the features
  of the modules the process had imported under the new versions, and the next run, which
  has them, read those entries as hits. They are now read once while the script is imported,
  after its imports and beside the code digest, and the cache keys by those. An upgrade
  installed while the imports run, and one of a distribution imported only during the run
  (sympy, mpmath, triton), are still not seen; #887 tracks them (#874, #888)
- `examples/benchmark_rydberg_features.py` read the versions in its feature cache's key only
  after its imports, so an upgrade installed while torch and PennyLane imported, or one of a
  distribution the run imports only later (sympy, mpmath and triton, which the first
  optimiser of a head imports), filed features computed with either version under one
  version's name. The distributions are now also read before the imports, and the cache
  refuses a directory where the two readings differ (`--prune-cache` refuses to prune);
  before an entry is stored they are read again where a module was imported since, and a
  distribution imported only since the script's import that has changed stops the run
  without storing. Both messages name the distributions and `--no-cache` (#887, #893)
- `examples/benchmark_rydberg_features.py` counted a distribution as imported by its top-level
  modules when its feature cache checked, before storing an entry, for a distribution changed
  since the script's import. A torch upgrade installed after the import and before the first
  optimiser of a head (which imports `torch._dynamo` and 330 more modules of torch) was not
  refused, and the features computed with the new modules on top of the old torch were stored
  under the old version's name; so was a later module of sympy after the check had seen sympy.
  The check now compares modules by their full names, and stops the run without storing where
  the distribution of a module imported since its last check (the first time, since the
  script's import) has changed since the import (#892, #901)
- `run_benchmark` standardises every fold and every tuning trial with
  `hqnn_forge.preprocessing.standardise_features`, so a column constant on the fitting rows up
  to rounding (`1.5` and `1.5 ± 2⁻⁵²`, say, whose σ is at most 2⁻⁵² but not 0) is only centred.
  It used to be divided by that σ, which made its rounding noise a feature of unit variance in
  both models' training. Other columns are standardised to within rounding of before: the
  column sums are now pairwise, which makes the mean more accurate, and the float64 values
  differ by the rounding error of the old row-by-row sums, which grows with `|μ|/σ` (in random
  columns up to about 10⁻¹⁴ at `|μ|/σ` = 1 and 10⁻⁸ at 10⁶). The float32 inputs the models
  train on, and so the results, stay the same except where such a difference crosses a
  float32 rounding boundary: rare, and mostly in columns whose mean is large against their
  spread (`|μ|/σ` above about 10³). There a share of the inputs moves (on 200 to 10⁴ rows, up
  to 0.02 % at 10³ and 2 to 9 % at 10⁶), each by one float32 step, or by at most 3·10⁻⁸ if it
  is smaller than ½, and the results can change too. On the datasets checked, the
  seeded test runs included, they are unchanged.
  `examples/does_the_quantum_layer_help.py` imports the function from the library instead of
  from the Rydberg benchmark script, so it runs on its own, and the Rydberg benchmark script
  imports it and `standardise_with_centred_columns` instead of keeping its own copy of the
  rule; its `raw_constant_columns`, `feature_constant_columns` and every other number are
  unchanged (#524, #615, #877)
- `AtomRegister.chain`, `ring` and `grid` refuse an `n_atoms`, `rows` or `cols` above `2^53`,
  the largest count up to which every integer is exact in `float64`, and a grid of more than
  `2^59 - 1` atoms, the most whose positions torch holds, with the documented `ValueError`
  naming the count (`rows * cols` for the latter). `10**30` raised torch's `OverflowError` and
  `2**62` its `RuntimeError`, which named no argument; the other counts keep no upper bound
  (#868, #885)
- `Settings` of `examples/benchmark_rydberg_features.py` refuses an `omega` or `c6` that is not
  a finite number > 0 (NaN, `inf`, `True`, 0 or below), an `n_steps` or `n_samples` that is
  not an integer >= 1 (NaN, a float, `True`, 0) and a `random_state` or `separation_seed`
  that is not an integer >= 0 (`--seed -1`), with a `ValueError` naming the setting and the
  value. `omega=0` raised a `ZeroDivisionError`, a NaN or negative `omega` or `c6` failed only
  once the first grid point's register or pulse was built, `n_steps` was checked only at a
  grid point with `γ > 0`, `n_samples` only when the positive control was drawn and the seeds
  only where a generator was made from them (#871, #886)
- `evolve` refuses `hamiltonian` and `rho0` on different devices with a `ValueError` naming
  both, before any value is read, where torch's mixed-device `RuntimeError`, which names
  neither, came after the eigendecomposition; a tensor on MPS gets the `TypeError` of
  `rydberg_hamiltonian`, naming the argument and `.cpu()` (#870, #883)
- Four counts that torch or `float` cannot take are refused with a `ValueError` naming the
  count, where torch's `TypeError`, `ValueError` or `RuntimeError`, or Python's
  `OverflowError`, named no argument. Each bound comes from where the count is used:
  `AnalogRydbergLayer`'s `n_segments` at `(2^63 - 1) // 24`, the most segments whose
  `(n_segments, 3)` `float64` pulse torch holds; `RydbergFeatureMap`'s `jitter_samples`, with
  interactions, at `(2^63 - 1) // (16 N)` for the `(K, N, 2)` `float64` displacements; the
  `shots` of `RydbergFeatureMap.transform` at `2^60 - 1` for the `int64` draw, or at
  `(2^63 - 1) // (8 N)` with a readout error, for the `(S, N)` `float64` flips; and `n_steps`
  of `evolve`, `RydbergFeatureMap` and `AnalogRydbergLayer` with `gamma > 0` below
  `2^1024 - 2^970`, the counts for which the step `t / n_steps` is a `float64`. At
  `gamma = 0` `n_steps` still takes any count; for `jitter_samples` without interactions see
  `detuning_jitter` in *Added* (#884, #894)
- The gate-model encoding layers (`QuantumEncodingLayer`, `IQPEncodingLayer`,
  `DataReuploadingLayer`, `AmplitudeEncodingLayer`) refuse three counts beyond what torch or
  PennyLane's simulators hold with a `ValueError` naming the count, where torch's `TypeError`,
  `ValueError` or `RuntimeError`, NumPy's `OverflowError` or `ValueError`, or lightning's
  `ValueError` named no argument, and `lightning.qubit`, with every wire read out, crashed
  the process at shot counts from `⌈2^64 / n_qubits⌉` on whose product with `n_qubits`
  wraps around to a size it can allocate: `n_layers` above `(2^63 - 1) // (24 n_qubits)`
  (`// (8 n_qubits)` for `"hardware_efficient"`), the most layers whose `float64` weights
  torch holds; `shots` above `(2^63 - 1) // (8 n_qubits)`, the most shots whose
  `(shots, n_qubits)` 64-bit samples the simulators hold, also in the `build_*_qnode`
  functions; and, in a train-mode forward with trajectory noise, `noise_trajectories` above
  `(2^63 - 1) // b` for an input of `b` bytes, the most draws whose repeat of the input torch
  holds (also in `AnalogRydbergLayer`, and naming `n_trajectories` in
  `run_with_training_noise`) (#895, #921)
- The same layers, and their `build_*_qnode` functions, refuse an `n_layers` that is not an
  integer (`1.5`, `2.0`, `None`) or is a `bool` with a `ValueError` naming it, as `shots` and
  `noise_trajectories` are refused, where torch's `TypeError` in `TorchLayer` named no
  argument. `QuantumEncodingLayer`, `IQPEncodingLayer` and `AmplitudeEncodingLayer` refuse a
  negative `n_layers` the same way, where torch raised `RuntimeError: Trying to create tensor
  with negative dimension`. NumPy integers are still accepted (#920, #932)
- `IQPEncodingLayer` and `build_iqp_qnode` refuse an `n_repeats` that is not an integer
  (`1.5`, `None`), is a `bool` or is below 1 with `ValueError: n_repeats must be a positive
  int; got 0.`, in the form `n_layers` uses, before the circuit is built. Before, a float
  raised Python's `TypeError` from `range`, a `bool` was taken as 1 or 0, and 0 or a negative
  count built a layer that no input entered, failing at the first forward with a
  `RuntimeError` naming no argument. NumPy integers are accepted (#933, #941)
- `apply_shots` and `shot_sweep` refuse a shot count above `(2^63 - 1) // (8 n)`, `n` the
  wires of the layer's device, with the same `ValueError` naming `shots` as the layers'
  own (#895), before the layer is changed or, in `shot_sweep`, before the first evaluation,
  where NumPy's `OverflowError` named no argument and `lightning.qubit` could crash the
  process; a model without a quantum layer now gets `shot_sweep`'s `TypeError` for any
  non-empty sweep, where one of finite counts only got `apply_shots`'s (#919, #935)
- `overlap_kernel_matrix` refuses a shot count above `(2^63 - 1) // (8 n)`, `n` the layer's
  `n_qubits` on the default device or the wires of a given `device`, with the same
  `ValueError` naming `shots` as the layers' own (#895), before any circuit runs, where
  NumPy's `OverflowError` or `MemoryError` named no argument. A `bool`, a `float` or a NumPy
  integer now gets the layers' `ValueError` naming `shots` too, where PennyLane's `TypeError`
  or `ValueError` named no argument; the message for a count below 1 is now the layers' own
  (#934, #940)
- The kernels (`quantum_kernel_matrix`, `encoded_density_matrices`, `encoded_states`,
  `overlap_kernel_matrix`, `train_kernel_alignment`, the diagnostics `expressibility` and
  `entangling_capability`, and `QuantumKernelClassifier`'s `decision_function`, `predict` and
  `predict_proba` on its `layer_`) raise the same `RuntimeError` inside
  `apply_depolarizing_noise` with `p > 0` on every layer and at every position, whatever the
  channel, before any circuit runs, naming the function and pointing to `noise_level=` where
  it takes one (for the classifier's methods, to the `noise_level` and `noise_position` it was
  fitted with). `train_kernel_alignment` now names itself, not `quantum_kernel_matrix`, in its
  `TypeError` for a hybrid classifier or another module. Before, `AnalogRydbergLayer`
  with `gamma > 0` at `position="all"` was the exception: its noisy QNode carries no
  transform, so the kernels replayed it and returned the block's noisy kernel for a call
  that means the kernel without a channel, and a `noise_level` passed inside such a block
  silently replaced the block's `p`; every other cell already raised, for the transform.
  Outside the block, `noise_level=p` at the block's position gives the states of the
  block's circuit for the depolarising channel; results outside a block, at `p = 0` and
  inside `apply_shots` are unchanged (#937, #955)
- `ParallelHybridClassifier` refuses a `classical_hidden_dim` that is not an integer (`1.5`,
  `None`), is a `bool` or is negative with the same `ValueError` naming it, in the form
  `n_layers` uses, before any layer is built, where torch raised `TypeError: empty(): argument
  'size' ...` or `RuntimeError: Trying to create tensor with negative dimension`, naming no
  argument. NumPy integers are still accepted, and used and recorded in `get_config` as the
  `int` they equal (#942, #944)
- `examples/benchmark.py` refuses a `--noise` level outside `[0, 0.75]` with a usage error
  before any data is loaded, instead of failing with a traceback after the credit-card CSV
  is loaded (#676, #679)

### Removed
- `PCANormalizer`'s `copy` option, which never had an effect (#77)
- The unused `apply_restricted_init` helper (#114)
- `black` from the `dev` extra; `ruff format` is the only formatter, sharing the
  `line-length = 99` ruff already enforces, so the two tools can no longer disagree (#141)
- `requirements.txt`; `pyproject.toml` is now the only place dependencies are declared (#80)
- Python 3.10 support; `requires-python` is now `>=3.11`. 3.10 reaches end of life in
  October 2026 and current PennyLane releases no longer install on it, so CI tests 3.11
  (the floor) and 3.14 (the newest) instead (#108)
- `rotation="Z"` on `QuantumEncodingLayer` and `build_encoding_qnode`, and
  `embedding_rotation="Z"` on `HybridBinaryClassifier` and `ParallelHybridClassifier`, now
  raise `ValueError`. The single `RZ` embedding acts on `|0…0⟩`, where it is a global phase, so
  the quantum layer returned the same outputs for every input and a `"Z"` kernel was all ones.
  A checkpoint saved with `"Z"` no longer loads; its quantum layer never depended on the input,
  so retrain with `"X"` or `"Y"`. `DataReuploadingLayer(rotation="Z", n_layers >= 2)` is
  unchanged (#275)
