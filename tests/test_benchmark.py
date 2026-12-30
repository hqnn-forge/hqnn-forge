"""
tests/test_benchmark.py
=======================
hqnn_forge.benchmark.run_benchmark (#199) on small synthetic data: both
models see identical folds and training inputs, nothing from a test fold
reaches training, the reported statistics are the library's own functions of
the per-fold scores, and a run is repeatable without touching the global RNG.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from hqnn_forge import benchmark
from hqnn_forge.benchmark import COLUMNS, BenchmarkResult, run_benchmark, write_csv
from hqnn_forge.evaluation import (
    parameter_efficiency,
    rank_biserial_correlation,
    wilcoxon_signed_rank,
)
from hqnn_forge.models import HybridBinaryClassifier, LinearClassifier
from hqnn_forge.preprocessing import standardise_features
from hqnn_forge.training import train_model

N_SPLITS = 4

#: The start of ``classical_baseline``'s warning for a control more than half a
#: width step larger than the hybrid (#930).  An error in this module, so only the
#: test that asks for it (pytest.warns) may build such a control.
OVERSIZED = "classical_baseline built a control with"
pytestmark = pytest.mark.filterwarnings(f"error:{OVERSIZED}:RuntimeWarning")


def _hybrid(n_input_features: int) -> nn.Module:
    # 2 x 1 is too small for the restricted-variance init to restrict anything
    # (it warns), and the runner does not care which init the hybrid uses.
    return HybridBinaryClassifier(
        n_input_features,
        2,
        1,
        device_name="default.qubit",
        diff_method="backprop",
        init_strategy="normal",
    )


def _data(seed: int = 0, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4)) * [1.0, 5.0, 0.1, 50.0] + [0.0, 3.0, 0.0, -20.0]
    y = (X[:, 0] + rng.standard_normal(n) * 0.5 > 1.0).astype(int)
    return X, y


def _run(datasets: dict[str, tuple[np.ndarray, np.ndarray]], **kwargs: Any) -> BenchmarkResult:
    options: dict[str, Any] = dict(
        n_splits=N_SPLITS, max_epochs=2, batch_size=32, smote_kwargs={"k_neighbors": 3}
    )
    options.update(kwargs)
    return run_benchmark(datasets, _hybrid, **options)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every train_model call's inputs and returned history, in call order."""
    calls: list[dict[str, Any]] = []
    real = benchmark.train_model

    def spy(model: nn.Module, loss_fn: Any, optimizer: Any, *tensors: Any, **kw: Any) -> Any:
        state = kw["generator"].get_state().clone()
        history = real(model, loss_fn, optimizer, *tensors, **kw)
        calls.append(
            {
                "model": type(model).__name__,
                "module": model,
                "tensors": [t.clone() for t in tensors],
                "generator": state,
                "options": {k: v for k, v in kw.items() if k != "generator"},
                "history": history,
            }
        )
        return history

    monkeypatch.setattr(benchmark, "train_model", spy)
    return calls


class TestSameFoldsForBoth:
    def test_identical_indices_and_training_inputs(self, captured: list[dict[str, Any]]) -> None:
        result = _run({"a": _data()})
        assert [c["model"] for c in captured] == [
            "HybridBinaryClassifier",
            "ClassicalBaseline",
        ] * N_SPLITS
        for k in range(N_SPLITS):
            hyb, ctl = captured[2 * k], captured[2 * k + 1]
            for got, want in zip(ctl["tensors"], hyb["tensors"]):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            assert torch.equal(ctl["generator"], hyb["generator"])  # same batch order
            assert ctl["options"] == hyb["options"]
            f_h, f_c = result.folds[2 * k], result.folds[2 * k + 1]
            assert (f_h.model, f_c.model) == ("hybrid", "control") and f_h.fold == f_c.fold == k
            for attr in ("train_idx", "val_idx", "test_idx"):
                np.testing.assert_array_equal(getattr(f_h, attr), getattr(f_c, attr))
            assert (f_h.init_seed, f_h.batch_seed, f_h.n_synthetic) == (
                f_c.init_seed,
                f_c.batch_seed,
                f_c.n_synthetic,
            )

    def test_both_are_built_under_the_recorded_init_seed(self) -> None:
        seen: list[int] = []

        def build(n_input_features: int) -> nn.Module:
            seen.append(torch.initial_seed())
            return _hybrid(n_input_features)

        result = run_benchmark(
            {"a": _data()}, build, n_splits=2, max_epochs=1, smote_kwargs={"k_neighbors": 3}
        )
        # The control is classical_baseline(build(...)), so build runs for both.
        assert seen == [f.init_seed for f in result.folds]
        assert seen[0] == seen[1] and seen[2] == seen[3] and seen[0] != seen[2]

    def test_the_control_is_the_matched_baseline(self) -> None:
        records = _run({"a": _data()}).records
        hybrid, control = records
        assert (hybrid["architecture"], control["architecture"]) == (
            "HybridBinaryClassifier",
            "ClassicalBaseline",
        )
        # classical_baseline's bound: within half a width step of the hybrid.
        n_in = 4
        assert abs(hybrid["n_parameters"] - control["n_parameters"]) <= (n_in + 2) / 2

    def test_records_the_live_counts(self) -> None:
        """
        #930: ``n_live_parameters`` is the count the control was matched to.
        ``_hybrid(4)`` holds ``Linear(4 → 2)`` (10), one ring layer of ``Rot`` on 2
        qubits (6) and ``Linear(2 → 1)`` (3): 19.  Before a ⟨Z_i⟩ readout the
        CNOTs map Z strings to Z strings, so each last-layer ``ω`` (an RZ) is
        inert: 17 live.  ``(n_in + 2) h + 1 = 6h + 1`` is closest to 17 at h = 3
        (19, 2 above; h = 2 gives 13, 4 below).
        """
        hybrid, control = _run({"a": _data()}).records
        assert (hybrid["n_parameters"], hybrid["n_live_parameters"]) == (19, 17)
        assert (control["n_parameters"], control["n_live_parameters"]) == (19, 19)

    def test_a_control_beyond_half_a_step_warns_and_shows_in_the_records(
        self, tmp_path: Path
    ) -> None:
        """
        #930: one ``hardware_efficient`` layer on the 4 features, no encoder,
        ⟨Z_0⟩ = cos x_0 cos θ_0 (``tests/test_fully_quantum_classifier.py``):
        4 RY angles and the ``Linear(1 → 1)`` head make 6, of which θ_0 and the
        head's 2 are live.  3 is below (n_in + 4)/2 = 4, so the control is the
        smallest, ``n_in + 3 = 7``, 4 more than the model and beyond half a step
        (3).  The CSV carries both live counts.
        """

        def small(n_input_features: int) -> nn.Module:
            return HybridBinaryClassifier(
                n_input_features,
                n_input_features,
                1,
                entangler="hardware_efficient",
                use_classical_encoder=False,
                readout="first",
                device_name="default.qubit",
                diff_method="backprop",
                init_strategy="normal",
            )

        with pytest.warns(RuntimeWarning, match=OVERSIZED + " 7 parameters against .* 3 live"):
            result = run_benchmark(
                {"a": _data()}, small, n_splits=2, max_epochs=1, smote_kwargs={"k_neighbors": 3}
            )
        hybrid, control = result.records
        assert (hybrid["n_parameters"], hybrid["n_live_parameters"]) == (6, 3)
        assert (control["n_parameters"], control["n_live_parameters"]) == (7, 7)
        path = tmp_path / "benchmark.csv"
        write_csv(result.records, path)
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [(r["n_parameters"], r["n_live_parameters"]) for r in rows] == [
            ("6", "3"),
            ("7", "7"),
        ]

    def test_folds_partition_the_rows(self) -> None:
        X, y = _data()
        result = _run({"a": (X, y)})
        tests = [f.test_idx for f in result.folds if f.model == "hybrid"]
        np.testing.assert_array_equal(np.sort(np.concatenate(tests)), np.arange(y.size))
        for f in result.folds:
            parts = [f.train_idx, f.val_idx, f.test_idx]
            assert sum(p.size for p in parts) == y.size
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(y.size))
            # Stratified: each part keeps positives.
            assert all(y[p].sum() > 0 for p in parts)

    def test_threshold_is_the_validation_threshold(self, captured: list[dict[str, Any]]) -> None:
        result = _run({"a": _data()})
        for fold, call in zip(result.folds, captured):
            assert fold.threshold == call["history"].best_threshold
            assert fold.epochs == call["history"].n_epochs
            assert call["options"]["monitor"] == "mcc"

    def test_reported_mcc_is_the_test_rows_at_that_threshold(
        self, captured: list[dict[str, Any]]
    ) -> None:
        # Recompute each fold's score from the trained model: standardise by
        # the training part (train + validation rows), predict the test rows,
        # cut at the recorded threshold and take the MCC from the confusion
        # counts.  At 0.5 instead, at least one fold scores differently, so
        # this also pins that the tuned threshold is the one applied.
        X, y = _data()
        result = _run({"a": (X, y)})
        differs_at_half = False
        for fold, call in zip(result.folds, captured):
            train_part = np.sort(np.concatenate([fold.train_idx, fold.val_idx]))
            X_fold = standardise_features(X, train_part)
            prob = call["module"].predict_proba(
                torch.from_numpy(X_fold[fold.test_idx].astype(np.float32))
            )
            truth = y[fold.test_idx]

            def mcc(pred: np.ndarray, truth: np.ndarray = truth) -> float:
                tp = float(np.sum((pred == 1) & (truth == 1)))
                tn = float(np.sum((pred == 0) & (truth == 0)))
                fp = float(np.sum((pred == 1) & (truth == 0)))
                fn = float(np.sum((pred == 0) & (truth == 1)))
                den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                return 0.0 if den == 0 else (tp * tn - fp * fn) / den

            assert fold.mcc == pytest.approx(mcc((prob >= fold.threshold).numpy()), abs=1e-12)
            differs_at_half |= mcc((prob >= 0.5).numpy()) != pytest.approx(fold.mcc, abs=1e-12)
        assert differs_at_half


class TestNoLeakage:
    def test_test_rows_do_not_reach_training(self, captured: list[dict[str, Any]]) -> None:
        X, y = _data()
        _run({"a": (X, y)})
        first = [c["tensors"] for c in captured[:2]]
        test_rows = _run({"a": (X, y)}).folds[0].test_idx
        captured.clear()

        changed = X.copy()
        changed[test_rows] += 1e3  # would move any statistic computed over them
        _run({"a": (changed, y)})
        for before, after in zip(first, [c["tensors"] for c in captured[:2]]):
            # X_train, y_train, X_val, y_val: scaling, SMOTE and the
            # validation rows depend on the fold's training part only.
            for got, want in zip(after, before):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_scaling_uses_the_training_part_only(self) -> None:
        X = np.array([[0.0, 5.0], [2.0, 5.0], [100.0, 7.0]])
        scaled = standardise_features(X, np.array([0, 1]))
        np.testing.assert_allclose(scaled[:2, 0], [-1.0, 1.0])
        np.testing.assert_allclose(scaled[2], [99.0, 2.0])  # constant column only centred

    def test_scaling_is_standardise_features_on_the_training_part(
        self, captured: list[dict[str, Any]]
    ) -> None:
        # The library's one standardisation (#615), fitted on the training part.
        X, y = _data()
        result = _run({"a": (X, y)}, oversample=False)
        for fold, call in zip(result.folds, captured):
            train_part = np.concatenate([fold.train_idx, fold.val_idx])
            scaled = standardise_features(X, train_part).astype(np.float32)
            X_train, _, X_val, _ = call["tensors"]
            torch.testing.assert_close(X_train, torch.from_numpy(scaled[fold.train_idx]))
            torch.testing.assert_close(X_val, torch.from_numpy(scaled[fold.val_idx]))

    def test_oversampling_adds_only_training_rows(self, captured: list[dict[str, Any]]) -> None:
        result = _run({"a": _data()})
        for fold, call in zip(result.folds, captured):
            X_train, y_train = call["tensors"][:2]
            assert fold.n_synthetic > 0
            assert X_train.shape[0] == fold.train_idx.size + fold.n_synthetic
            assert int(y_train.sum()) == int((y_train == 0).sum())  # balanced by SMOTE

    def test_without_oversampling(self, captured: list[dict[str, Any]]) -> None:
        result = _run({"a": _data()}, oversample=False)
        for fold, call in zip(result.folds, captured):
            assert fold.n_synthetic == 0
            assert call["tensors"][0].shape[0] == fold.train_idx.size


#: One unit in the last place of 1.5 (and of every float64 in [1, 2)).
ULP = 2.0**-52


def _near_constant_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``_data`` with a column 0 of ``1.5`` and ``1.5 ± 2⁻⁵²`` in front (#615)."""
    X, y = _data(seed)
    steps = np.random.default_rng(615 + seed).integers(-1, 2, size=y.size)
    return np.column_stack([1.5 + steps * ULP, X]), y


class TestNearConstantColumn:
    """
    A column constant on the fitting rows up to rounding is only centred (#615).

    Column 0 is ``1.5`` and ``1.5 ± 2⁻⁵²``.  On ``n ≤ 128`` fitting rows its
    computed variance is at most ``(2⁻⁵²)²``, far below the rounding bound
    ``(2 ceil(log2 n) ε · 1.5)² ≥ (2 · 6 · 1.5)² ε²`` of
    :func:`~hqnn_forge.preprocessing.standardise_features`, so every row ``r``
    the models see becomes ``X[r, 0] − c`` for one ``c`` per standardisation.
    The trainer gets float32, which holds ``X[r, 0] − c`` (a small multiple of
    ``2⁻⁵²``) exactly, so ``X[r, 0] − z_r`` recovers ``c`` without rounding.
    By the docstring's derivation the computed mean is within
    ``δ = 25 (ε/2) · 1.5`` of the exact mean for ``n ≤ 128``.  Under the
    ``σ == 0`` rule the column is divided by its ``σ`` (a fraction of
    ``2⁻⁵²``) instead and its rounding noise becomes values of order 1, so no
    single ``c`` fits.
    """

    @staticmethod
    def _check(
        X: np.ndarray,
        fit_rows: np.ndarray,
        seen: list[tuple[np.ndarray, torch.Tensor]],
    ) -> None:
        from sklearn.preprocessing import StandardScaler

        assert 0 < X[fit_rows, 0].var() and fit_rows.size <= 128
        exact_mean = math.fsum(X[fit_rows, 0]) / fit_rows.size
        rows = np.concatenate([r for r, _ in seen])
        got = torch.cat([t for _, t in seen]).double().numpy()
        offsets = np.unique(X[rows, 0] - got[:, 0])
        assert offsets.size == 1, offsets
        assert abs(offsets[0] - exact_mean) <= 25 * (ULP / 2) * 1.5 + ULP
        np.testing.assert_array_equal(got[:, 0], X[rows, 0] - offsets[0])
        # The other columns are scaled as StandardScaler fitted on the same rows
        # scales them: equal up to one float32 rounding step (relative 2⁻²³).
        expected = StandardScaler().fit(X[fit_rows]).transform(X[rows])[:, 1:]
        np.testing.assert_allclose(got[:, 1:], expected.astype(np.float32), rtol=2.0**-23, atol=0)

    def test_every_fold_only_centres_it(self, captured: list[dict[str, Any]]) -> None:
        X, y = _near_constant_data()
        result = _run({"a": (X, y)}, oversample=False)
        assert len(captured) == len(result.folds) == 2 * N_SPLITS
        for fold, call in zip(result.folds, captured):
            train_part = np.concatenate([fold.train_idx, fold.val_idx])
            X_train, _, X_val, _ = call["tensors"]
            self._check(X, train_part, [(fold.train_idx, X_train), (fold.val_idx, X_val)])

    def test_every_tuning_trial_only_centres_it(
        self, monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]]
    ) -> None:
        trials: list[tuple[int, np.ndarray, np.ndarray]] = []
        real = benchmark._evaluate_config

        def spy(
            model_name: str, hybrid: Any, X: Any, y: Any, fit: Any, val: Any, *a: Any, **k: Any
        ) -> float:
            trials.append((len(captured), np.asarray(fit), np.asarray(val)))
            return real(model_name, hybrid, X, y, fit, val, *a, **k)

        monkeypatch.setattr(benchmark, "_evaluate_config", spy)
        X, y = _near_constant_data()
        tuning = benchmark.Tuning(n_trials=2, search_spaces=SPACES, inner_folds=2)
        _run({"a": (X, y)}, n_splits=2, max_epochs=1, tuning=tuning, oversample=False)
        assert len(trials) == 2 * (2 * 2 * 2)  # folds x models x trials x inner folds
        for index, fit, val in trials:
            X_fit, _, X_val, _ = captured[index]["tensors"]
            self._check(X, fit, [(fit, X_fit), (val, X_val)])


class TestReportedStatistics:
    def test_columns_and_values_follow_from_the_fold_scores(self) -> None:
        X, y = _data()
        result = _run({"first": (X, y), "second": _data(seed=1)})
        assert [(r["dataset"], r["model"]) for r in result.records] == [
            ("first", "hybrid"),
            ("first", "control"),
            ("second", "hybrid"),
            ("second", "control"),
        ]
        for record in result.records:
            assert tuple(record) == COLUMNS
            folds = [
                f
                for f in result.folds
                if f.dataset == record["dataset"] and f.model == record["model"]
            ]
            scores = np.array([f.mcc for f in folds])
            assert record["fold_mcc"] == tuple(scores)
            assert record["mcc_mean"] == pytest.approx(scores.mean(), abs=0)
            assert record["mcc_std"] == pytest.approx(scores.std(ddof=1), abs=0)
            assert record["mcc_per_kparam"] == parameter_efficiency(
                record["n_parameters"], record["mcc_mean"]
            )
            assert record["train_seconds"] == pytest.approx(sum(f.train_seconds for f in folds))
            assert record["n_folds"] == N_SPLITS
        first = result.records[0]
        assert (first["n_samples"], first["n_positives"]) == (y.size, int(y.sum()))

    def test_p_value_is_wilcoxon_on_the_per_fold_scores(self) -> None:
        result = _run({"a": _data()}, n_splits=6)
        hybrid, control = result.records
        test = wilcoxon_signed_rank(hybrid["fold_mcc"], control["fold_mcc"])
        for record in (hybrid, control):
            assert record["wilcoxon_p"] == test.p_value
            assert record["wilcoxon_min_p"] == test.min_p_value
            assert record["rank_biserial"] == rank_biserial_correlation(
                hybrid["fold_mcc"], control["fold_mcc"]
            )

    def test_all_folds_tied_gives_nan_not_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            benchmark,
            "_fit_and_score",
            lambda *a, **k: benchmark.FitScore(0.3, 0.5, 0.01, 1, 0.2, 0.1),
        )
        hybrid, control = _run({"a": _data()}).records
        assert math.isnan(hybrid["wilcoxon_p"]) and math.isnan(control["wilcoxon_min_p"])
        assert hybrid["rank_biserial"] == 0.0

    def test_one_diverged_fold_makes_the_calibration_mean_nan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = iter(range(1000))

        def fit(*a: object, **k: object) -> benchmark.FitScore:
            first = next(calls) == 0  # the hybrid's first fold diverged
            nan_or = lambda v: math.nan if first else v
            return benchmark.FitScore(
                0.0 if first else 0.3, 0.5, 0.01, 1, nan_or(0.2), nan_or(0.1)
            )

        monkeypatch.setattr(benchmark, "_fit_and_score", fit)
        hybrid, control = _run({"a": _data()}).records
        assert math.isnan(hybrid["brier_mean"]) and math.isnan(hybrid["ece_mean"])
        assert control["brier_mean"] == pytest.approx(0.2)
        assert control["ece_mean"] == pytest.approx(0.1)

    def test_five_folds_cannot_reach_five_percent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The limit the module docstring warns about: the hybrid wins every fold.
        scores = iter([0.9, 0.1] * 5)
        monkeypatch.setattr(
            benchmark,
            "_fit_and_score",
            lambda *a, **k: benchmark.FitScore(next(scores), 0.5, 0.01, 1, 0.2, 0.1),
        )
        hybrid, _ = _run({"a": _data()}, n_splits=5).records
        assert hybrid["wilcoxon_p"] == hybrid["wilcoxon_min_p"] == 0.0625


class TestAcrossDatasets:
    @staticmethod
    def scored(
        monkeypatch: pytest.MonkeyPatch,
        pairs: list[tuple[float, float]],
        *,
        n_seeds: int = 1,
    ) -> BenchmarkResult:
        # Six folds per dataset, every fold with these mean MCCs; .125, -.25,
        # .5 are binary-exact differences, avoiding round-off ties. With two
        # seeds the models get opposite offsets, so any single seed's
        # differences (-.0625, -.4375, .3125 or .3125, -.0625, .6875) rank
        # differently from the seed-averaged ones.
        offsets = {"hybrid": (-0.0625, 0.0625), "control": (0.125, -0.125)}
        scores = iter(
            score
            for means in pairs
            for _fold in range(6)
            for model, mean in zip(("hybrid", "control"), means, strict=True)
            for score in ([mean] if n_seeds == 1 else [mean + o for o in offsets[model]])
        )
        monkeypatch.setattr(
            benchmark,
            "_fit_and_score",
            lambda *a, **k: benchmark.FitScore(next(scores), 0.5, 0.01, 1, 0.2, 0.1),
        )
        return _run(
            {f"d{i}": _data(i, n=160 + 40 * i) for i in range(len(pairs))},
            n_splits=6,
            n_seeds=n_seeds,
            oversample=False,
        )

    def test_five_datasets_cannot_reach_five_percent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self.scored(monkeypatch, [(0.5, 0.25)] * 5)
        comparison = result.cross_dataset
        assert comparison is not None
        assert comparison["wilcoxon_p"] == comparison["wilcoxon_min_p"] == 0.0625
        assert comparison["n_pairs"] == 5
        assert comparison["rank_biserial"] == 1.0

    @pytest.mark.parametrize("n_seeds", [1, 2])
    def test_hand_worked_dataset_means_and_holm_family(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, n_seeds: int
    ) -> None:
        result = self.scored(
            monkeypatch, [(0.375, 0.25), (0.0, 0.25), (0.75, 0.25)], n_seeds=n_seeds
        )
        comparison = result.cross_dataset
        assert comparison is not None
        assert comparison["datasets"] == ("d0", "d1", "d2")
        assert comparison["models"] == ("hybrid", "control")
        assert comparison["n_datasets"] == comparison["n_pairs"] == 3
        assert [row["mcc_mean"] for row in result.records] == [0.375, 0.25, 0.0, 0.25, 0.75, 0.25]
        # Differences .125, -.25, .5 have signed ranks +1, -2, +3.
        # W+ = 4; six of the eight sign assignments are at least as extreme.
        assert comparison["wilcoxon_statistic"] == 4.0
        assert comparison["wilcoxon_p"] == 0.75
        assert comparison["wilcoxon_min_p"] == 0.25
        assert comparison["rank_biserial"] == pytest.approx((4 - 2) / 6)
        # Each separate six-fold test has p = 2/64. Holm's three-test
        # family gives max(3, 2, 1) * 2/64 = 3/32 on BOTH model rows.
        for row in result.records:
            assert row["wilcoxon_p"] == 1 / 32
            assert row["wilcoxon_p_holm"] == 3 / 32
        path = tmp_path / "metrics.csv"
        write_csv(result.records, path)
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        assert [float(row["wilcoxon_p_holm"]) for row in rows] == [3 / 32] * 6
        from hqnn_forge.experiment import load_record, save_record

        record_path = tmp_path / "run.json"
        save_record(result, record_path)
        record, _ = load_record(record_path)
        assert record["cross_dataset"]["wilcoxon_p"] == 0.75
        assert record["cross_dataset"]["rank_biserial"] == pytest.approx(1 / 3)

    def test_tied_datasets_drop_from_cross_test_but_keep_holm_family(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self.scored(monkeypatch, [(0.5, 0.25), (0.25, 0.25), (0.75, 0.25)])
        comparison = result.cross_dataset
        assert comparison is not None
        assert comparison["n_datasets"] == 3 and comparison["n_pairs"] == 2
        assert comparison["wilcoxon_p"] == comparison["wilcoxon_min_p"] == 0.5
        assert comparison["rank_biserial"] == 1.0
        for row in result.records:
            if row["dataset"] == "d1":
                assert math.isnan(row["wilcoxon_p_holm"])
            else:
                # The undefined test occupies the third (unrejectable) slot.
                assert row["wilcoxon_p_holm"] == 3 / 32

    def test_round_off_between_means_is_a_tie(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Dataset d0 has the same three fold MCCs in reverse order, so its
        # mean MCCs differ only by round-off; d1 and d2 favour the hybrid.
        folds = {"d0": [(0.1, 0.3), (0.2, 0.2), (0.3, 0.1)], "d1": [(0.5, 0.25)] * 3}
        folds["d2"] = folds["d1"]
        scores = iter(score for name in folds for fold in folds[name] for score in fold)
        monkeypatch.setattr(
            benchmark,
            "_fit_and_score",
            lambda *a, **k: benchmark.FitScore(next(scores), 0.5, 0.01, 1, 0.2, 0.1),
        )
        result = _run(
            {name: _data(i) for i, name in enumerate(folds)}, n_splits=3, oversample=False
        )
        hybrid, control = result.records[:2]
        assert hybrid["mcc_mean"] != control["mcc_mean"]  # the round-off is there
        comparison = result.cross_dataset
        assert comparison is not None
        assert comparison["n_pairs"] == 2
        assert comparison["wilcoxon_statistic"] == 3.0
        assert comparison["wilcoxon_p"] == comparison["wilcoxon_min_p"] == 0.5
        assert comparison["rank_biserial"] == 1.0

    def test_all_dataset_means_tied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = self.scored(monkeypatch, [(0.25, 0.25), (0.5, 0.5)])
        comparison = result.cross_dataset
        assert comparison is not None
        assert comparison["n_pairs"] == 0
        for key in ("wilcoxon_statistic", "wilcoxon_p", "wilcoxon_min_p"):
            assert math.isnan(comparison[key])
        assert comparison["rank_biserial"] == 0.0
        assert all(math.isnan(row["wilcoxon_p_holm"]) for row in result.records)

    def test_fold_differences_cancel_before_cross_dataset_test(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Every dataset has six non-zero fold differences but mean MCC .25
        # for BOTH models. Pooling folds would manufacture twelve pairs.
        scores = iter([0.5, 0.25, 0.0, 0.25] * 6)
        monkeypatch.setattr(
            benchmark,
            "_fit_and_score",
            lambda *a, **k: benchmark.FitScore(next(scores), 0.5, 0.01, 1, 0.2, 0.1),
        )
        result = _run({"first": _data(), "second": _data(1)}, n_splits=6, oversample=False)
        assert result.cross_dataset is not None
        assert result.cross_dataset["n_pairs"] == 0
        assert math.isnan(result.cross_dataset["wilcoxon_p"])
        assert result.cross_dataset["rank_biserial"] == 0.0
        assert all(row["wilcoxon_p_holm"] == 1.0 for row in result.records)

    def test_one_dataset_has_no_cross_dataset_test(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = self.scored(monkeypatch, [(0.5, 0.25)])
        assert result.cross_dataset is None
        for row in result.records:
            assert row["wilcoxon_p_holm"] == row["wilcoxon_p"] == 1 / 32


class TestRepeatability:
    def test_same_seed_same_result(self) -> None:
        a, b = _run({"a": _data()}), _run({"a": _data()})
        strip = lambda r: {k: v for k, v in r.items() if k != "train_seconds"}
        assert [strip(r) for r in a.records] == [strip(r) for r in b.records]
        assert [(f.threshold, f.mcc, f.init_seed) for f in a.folds] == [
            (f.threshold, f.mcc, f.init_seed) for f in b.folds
        ]

    def test_another_seed_other_folds(self) -> None:
        a, b = _run({"a": _data()}), _run({"a": _data()}, random_state=1)
        assert not np.array_equal(a.folds[0].test_idx, b.folds[0].test_idx)

    def test_global_rng_is_neither_read_nor_moved(self) -> None:
        torch.manual_seed(7)
        first = _run({"a": _data()})
        after_first = torch.rand(3)
        torch.manual_seed(99)  # a different global state must not change the run
        second = _run({"a": _data()})
        assert [f.mcc for f in first.folds] == [f.mcc for f in second.folds]
        torch.manual_seed(7)
        torch.testing.assert_close(torch.rand(3), after_first, rtol=0, atol=0)


class TestInputsAndOutput:
    @pytest.mark.parametrize(
        ("datasets", "kwargs", "match"),
        [
            ({}, {}, "datasets is empty"),
            ({"a": _data()}, {"n_splits": 1}, r"n_splits must be an int >= 2; got 1\."),
            (
                {"a": _data()},
                {"validation_folds": 1},
                r"validation_folds must be an int >= 2; got 1\.",
            ),
            ({"a": (_data()[0], _data()[1] * 2)}, {}, "y must be binary"),
            ({"a": (_data()[0][:, 0], _data()[1])}, {}, r"X must be \(n_samples, n_features\)"),
        ],
        ids=["empty", "one-split", "one-validation-fold", "labels", "shape"],
    )
    def test_rejected(self, datasets: dict, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _run(datasets, **kwargs)

    def test_nan_rejected(self) -> None:
        X, y = _data()
        X[3, 1] = np.nan
        with pytest.raises(ValueError, match="NaN or infinite"):
            _run({"a": (X, y)})

    def test_builder_must_return_a_classifier(self) -> None:
        build: Callable[[int], nn.Module] = lambda n: nn.Linear(n, 1)
        with pytest.raises(TypeError, match="hybrid must return a hybrid classifier"):
            run_benchmark({"a": _data()}, build, n_splits=2, max_epochs=1)

    def test_csv(self, tmp_path: Path) -> None:
        result = _run({"a": _data()})
        path = tmp_path / "benchmark.csv"
        write_csv(result.records, path)
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [tuple(r) for r in rows] == [COLUMNS, COLUMNS]
        for row, record in zip(rows, result.records):
            assert tuple(float(s) for s in row["fold_mcc"].split(";")) == record["fold_mcc"]
            assert float(row["mcc_mean"]) == record["mcc_mean"]
            assert row["model"] == record["model"]


# ---------------------------------------------------------------------------
# Several initialisation seeds per fold (#206)
# ---------------------------------------------------------------------------


class TestSeveralSeeds:
    def test_same_seeds_same_scores(self) -> None:
        a = _run({"a": _data()}, n_seeds=3)
        b = _run({"a": _data()}, n_seeds=3)
        assert [f.mcc for f in a.folds] == [f.mcc for f in b.folds]
        assert [f.init_seed for f in a.folds] == [f.init_seed for f in b.folds]

    def test_distinct_seeds_give_distinct_initial_weights(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[int, torch.Tensor]] = []
        controls: list[torch.Tensor] = []
        real_baseline = benchmark.classical_baseline

        def baseline(model: nn.Module) -> Any:
            control = real_baseline(model)
            controls.append(
                torch.cat([p.detach().flatten().clone() for p in control.parameters()])
            )
            return control

        monkeypatch.setattr(benchmark, "classical_baseline", baseline)

        def build(n_input_features: int) -> nn.Module:
            model = _hybrid(n_input_features)
            assert isinstance(model, HybridBinaryClassifier)
            weights = model.quantum_layer.qlayer.weights
            assert isinstance(weights, torch.Tensor)
            seen.append((torch.initial_seed(), weights.detach().clone()))
            return model

        result = run_benchmark(
            {"a": _data()},
            build,
            n_splits=2,
            max_epochs=1,
            n_seeds=3,
            smote_kwargs={"k_neighbors": 3},
        )
        # Per fold: 3 hybrid builds, then 3 for the control, the same seeds.
        assert [s for s, _ in seen] == [f.init_seed for f in result.folds]
        for fold in range(2):
            hybrid = seen[6 * fold : 6 * fold + 3]
            control = seen[6 * fold + 3 : 6 * fold + 6]
            assert len({s for s, _ in hybrid}) == 3
            assert [s for s, _ in hybrid] == [s for s, _ in control]
            for i in range(3):
                for j in range(i + 1, 3):
                    assert not torch.equal(hybrid[i][1], hybrid[j][1])
                    control_i, control_j = controls[3 * fold + i], controls[3 * fold + j]
                    assert not torch.equal(control_i, control_j)
        assert len(controls) == 6
        assert [f.seed_index for f in result.folds[:6]] == [0, 1, 2, 0, 1, 2]

    def test_a_seeded_builder_is_refused(self) -> None:
        # A model's own init_seed overrides the runner's: every repeat would
        # start from the same weights and report a spread of zero.
        def build(n_input_features: int) -> nn.Module:
            return HybridBinaryClassifier(
                n_input_features,
                2,
                1,
                device_name="default.qubit",
                init_strategy="normal",
                init_seed=7,
            )

        with pytest.raises(ValueError, match="init_seed=None"):
            run_benchmark({"a": _data()}, build, n_splits=2, max_epochs=1, n_seeds=2)
        # One seed per fold is unaffected.
        run_benchmark(
            {"a": _data()}, build, n_splits=2, max_epochs=1, smote_kwargs={"k_neighbors": 3}
        )

    def test_a_seeded_sampling_device_is_refused(self) -> None:
        # A device seed replays the same shot noise in every repeat.  The
        # check runs before training, so the slow shot-based fit never starts.
        def build(n_input_features: int) -> nn.Module:
            return HybridBinaryClassifier(
                n_input_features,
                2,
                1,
                device_name="default.qubit",
                diff_method="parameter-shift",
                shots=50,
                seed=7,
            )

        with pytest.raises(ValueError, match="seed=None; got seed=7"):
            run_benchmark({"a": _data()}, build, n_splits=2, max_epochs=1, n_seeds=2)

    def test_one_seed_is_the_default_run(self) -> None:
        default, explicit = _run({"a": _data()}), _run({"a": _data()}, n_seeds=1)
        strip = lambda r: {k: v for k, v in r.items() if k != "train_seconds"}
        assert [strip(r) for r in default.records] == [strip(r) for r in explicit.records]
        assert default.records[0]["mcc_seed_std"] is None

    def test_fold_scores_are_seed_means_and_the_test_pairs_folds(self) -> None:
        result = _run({"a": _data()}, n_seeds=3)
        assert len(result.folds) == N_SPLITS * 2 * 3
        for record in result.records:
            per_fold = [
                [f.mcc for f in result.folds if f.model == record["model"] and f.fold == k]
                for k in range(N_SPLITS)
            ]
            assert all(len(scores) == 3 for scores in per_fold)
            assert record["fold_mcc"] == pytest.approx(tuple(np.mean(s) for s in per_fold))
            assert record["mcc_seed_std"] == pytest.approx(
                float(np.mean([np.std(s, ddof=1) for s in per_fold]))
            )
            assert record["n_seeds"] == 3
        hybrid, control = result.records
        try:
            p = wilcoxon_signed_rank(hybrid["fold_mcc"], control["fold_mcc"]).p_value
        except ValueError:
            p = math.nan
        assert (math.isnan(p) and math.isnan(hybrid["wilcoxon_p"])) or hybrid["wilcoxon_p"] == p

    def test_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"n_seeds must be a positive int; got 0\."):
            _run({"a": _data()}, n_seeds=0)


# ---------------------------------------------------------------------------
# The same tuning budget for both models (#207)
# ---------------------------------------------------------------------------

SPACES: dict[str, dict[str, list[Any]]] = {
    "hybrid": {"lr": [0.01, 0.05, 0.1], "batch_size": [16, 32]},
    "control": {"lr": [0.01, 0.05, 0.1], "batch_size": [16, 32]},
}


def _tuned(**kwargs: Any) -> BenchmarkResult:
    tuning = benchmark.Tuning(n_trials=3, search_spaces=SPACES, inner_folds=2)
    return _run({"a": _data()}, n_splits=3, tuning=tuning, **kwargs)


class TestTuning:
    def test_outer_test_rows_are_never_seen_during_search(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, np.ndarray, np.ndarray]] = []
        real = benchmark._evaluate_config

        def spy(
            model_name: str, hybrid: Any, X: Any, y: Any, fit: Any, val: Any, *a: Any, **k: Any
        ) -> float:
            calls.append((model_name, np.asarray(fit), np.asarray(val)))
            return real(model_name, hybrid, X, y, fit, val, *a, **k)

        monkeypatch.setattr(benchmark, "_evaluate_config", spy)
        result = _tuned()
        per_fold = len(calls) // 3
        assert per_fold == 2 * 3 * 2  # models x trials x inner folds
        for k in range(3):
            fold = next(f for f in result.folds if f.fold == k)
            train_part = np.concatenate([fold.train_idx, fold.val_idx])
            for _, fit, val in calls[k * per_fold : (k + 1) * per_fold]:
                seen = np.concatenate([fit, val])
                assert not np.intersect1d(seen, fold.test_idx).size
                assert np.isin(seen, train_part).all()

    def test_both_models_get_the_same_budget_and_inner_folds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        real = benchmark._evaluate_config

        def spy(
            model_name: str, hybrid: Any, X: Any, y: Any, fit: Any, val: Any, *a: Any, **k: Any
        ) -> float:
            calls.append((model_name, tuple(np.sort(fit)), tuple(np.sort(val))))
            return real(model_name, hybrid, X, y, fit, val, *a, **k)

        monkeypatch.setattr(benchmark, "_evaluate_config", spy)
        _tuned()
        hybrid = [c[1:] for c in calls if c[0] == "hybrid"]
        control = [c[1:] for c in calls if c[0] == "control"]
        assert len(hybrid) == len(control) == 3 * 3 * 2  # folds x trials x inner
        assert sorted(set(hybrid)) == sorted(set(control))

    def test_the_best_configuration_is_chosen_and_used(
        self, monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]]
    ) -> None:
        # A scoring stand-in whose best configuration is known: lr 0.05, batch 16.
        def score(
            model_name: str,
            hybrid: Any,
            X: Any,
            y: Any,
            fit: Any,
            val: Any,
            settings: Any,
            **k: Any,
        ) -> float:
            return -abs(settings["lr"] - 0.05) - 0.001 * settings["batch_size"]

        monkeypatch.setattr(benchmark, "_evaluate_config", score)
        tuning = benchmark.Tuning(
            n_trials=6, search_spaces=SPACES, inner_folds=2
        )  # the whole 3 x 2 grid
        result = _run({"a": _data()}, n_splits=3, tuning=tuning)
        for fold in result.folds:
            assert fold.hyperparameters == {"batch_size": 16, "lr": 0.05}
        # The final training runs with the chosen settings.
        assert all(c["options"]["batch_size"] == 16 for c in captured)

    def test_trials_are_drawn_from_the_space(self) -> None:
        configs = benchmark.sample_configs({"lr": [1, 2, 3], "batch_size": [4, 5]}, 4, seed=0)
        assert len(configs) == 4 and len({tuple(sorted(c.items())) for c in configs}) == 4
        assert all(c["lr"] in (1, 2, 3) and c["batch_size"] in (4, 5) for c in configs)
        # A space smaller than the budget is tried in full, once each.
        assert len(benchmark.sample_configs({"lr": [1, 2]}, 5, seed=0)) == 2

    def test_every_trial_and_every_final_fit_goes_through_fit_and_predict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The one fit-and-score of ``run_benchmark``, shared with the Rydberg script (#524)."""
        calls: list[int] = []
        real = benchmark.fit_and_predict

        def spy(*args: Any, **kwargs: Any) -> benchmark.FitPrediction:
            calls.append(len(args[6]))  # the rows scored
            return real(*args, **kwargs)

        monkeypatch.setattr(benchmark, "fit_and_predict", spy)
        tuning = benchmark.Tuning(n_trials=2, search_spaces=SPACES, inner_folds=2)
        result = _run({"a": _data()}, n_splits=2, max_epochs=1, tuning=tuning)
        # Per fold: both models' 2 trials x 2 inner folds, then the two final fits on the
        # test rows, in the order of result.folds.
        assert len(calls) == 2 * (2 * 2 * 2 + 2)
        finals = [calls[10 * k + 8 + m] for k in range(2) for m in range(2)]
        assert finals == [f.test_idx.size for f in result.folds]


# ---------------------------------------------------------------------------
# The shared pieces of a run: the draw of tuning and fit-and-predict (#524)
# ---------------------------------------------------------------------------


class TestSampleConfigs:
    """Against the grid written out by hand (keys sorted, the last varying fastest)."""

    SPACE: dict[str, list[int]] = {"lr": [1, 2, 3], "batch_size": [4, 5]}
    GRID: list[dict[str, int]] = [
        {"batch_size": 4, "lr": 1},
        {"batch_size": 4, "lr": 2},
        {"batch_size": 4, "lr": 3},
        {"batch_size": 5, "lr": 1},
        {"batch_size": 5, "lr": 2},
        {"batch_size": 5, "lr": 3},
    ]

    @pytest.mark.parametrize("n_trials", [6, 7, 100])
    def test_a_budget_of_the_whole_grid_gets_it_in_grid_order(self, n_trials: int) -> None:
        assert benchmark.sample_configs(self.SPACE, n_trials, seed=5) == self.GRID

    @pytest.mark.parametrize(
        ("seed", "n_trials", "indices"), [(0, 4, [1, 2, 3, 4]), (1, 3, [1, 2, 4])]
    )
    def test_a_smaller_budget_is_a_draw_without_replacement_in_grid_order(
        self, seed: int, n_trials: int, indices: list[int]
    ) -> None:
        # The indices of the docstring's draw, recorded from it once and checked here too.
        drawn = np.random.default_rng(seed).choice(6, size=n_trials, replace=False)
        assert sorted(drawn.tolist()) == indices
        expected = [self.GRID[i] for i in indices]
        assert benchmark.sample_configs(self.SPACE, n_trials, seed) == expected
        # The order in which the space lists its keys does not enter.
        reordered = {"batch_size": [4, 5], "lr": [1, 2, 3]}
        assert benchmark.sample_configs(reordered, n_trials, seed) == expected

    @pytest.mark.parametrize(
        ("space", "n_trials", "match"),
        [
            ({"lr": [1]}, 0, r"n_trials must be a positive int; got 0\."),
            ({"lr": [1], "batch_size": []}, 2, r"no values to draw from for \['batch_size'\]\."),
        ],
    )
    def test_rejected(self, space: dict[str, list[int]], n_trials: int, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            benchmark.sample_configs(space, n_trials, seed=0)


class _History:
    """What ``fit_and_predict`` reads of a ``TrainingHistory``."""

    def __init__(self, best_threshold: float | None, n_epochs: int) -> None:
        self.best_threshold = best_threshold
        self.n_epochs = n_epochs


class TestFitAndPredict:
    """
    The threshold, the labels and the MCC against a confusion matrix counted by hand,
    with ``train_model`` replaced by a recorder and fixed test probabilities.
    """

    #: Test probabilities and labels: two rows sit exactly on the threshold 0.25.
    PROBABILITY = [0.1, 0.25, 0.3, 0.2, 0.9, 0.25]
    Y_TEST = np.array([0, 1, 1, 0, 0, 1], dtype=np.int64)

    def _fit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        best_threshold: float | None,
        probability: list[float] | None = None,
    ) -> tuple[benchmark.FitPrediction, dict[str, Any]]:
        seen: dict[str, Any] = {}

        def fake_train_model(
            model: nn.Module, loss_fn: Any, optimizer: Any, *tensors: Any, **kwargs: Any
        ) -> _History:
            seen.update(loss=loss_fn, optimizer=optimizer, tensors=tensors, kwargs=kwargs)
            return _History(best_threshold, 3)

        monkeypatch.setattr(benchmark, "train_model", fake_train_model)
        model = LinearClassifier(2)
        values = torch.tensor(self.PROBABILITY if probability is None else probability)
        monkeypatch.setattr(model, "predict_proba", lambda x: values)
        rng = np.random.default_rng(0)
        X_train, X_val, X_test = (
            rng.normal(size=(8, 2)),
            rng.normal(size=(4, 2)),
            rng.normal(size=(6, 2)),
        )
        fit = benchmark.fit_and_predict(
            model,
            nn.BCEWithLogitsLoss,
            X_train,
            np.array([0, 1] * 4, dtype=np.int64),
            X_val,
            np.array([0, 1, 0, 1], dtype=np.int64),
            X_test,
            self.Y_TEST,
            lr=0.02,
            max_epochs=9,
            batch_size=4,
            patience=2,
            batch_seed=11,
        )
        seen["inputs"] = (X_train, X_val)
        return fit, seen

    def test_a_probability_at_the_threshold_is_positive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # ŷ = p >= 0.25: [0, 1, 1, 0, 1, 1] against [0, 1, 1, 0, 0, 1] gives
        # TP = 3, FP = 1, TN = 2, FN = 0, so MCC = (3·2 − 1·0)/√(4·3·3·2) = 1/√2.
        fit, _ = self._fit(monkeypatch, 0.25)
        assert fit.threshold == 0.25
        assert fit.mcc == pytest.approx(1 / math.sqrt(2), abs=1e-15)
        assert (fit.epochs, fit.finite) == (3, True)
        torch.testing.assert_close(fit.probability, torch.tensor(self.PROBABILITY), rtol=0, atol=0)

    def test_without_a_recorded_threshold_it_is_one_half(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # ŷ = p >= 0.5: [0, 0, 0, 0, 1, 0] gives TP = 0, FP = 1, TN = 2, FN = 3,
        # so MCC = (0·2 − 1·3)/√(1·3·3·5) = −1/√5.
        fit, _ = self._fit(monkeypatch, None)
        assert fit.threshold == 0.5
        assert fit.mcc == pytest.approx(-1 / math.sqrt(5), abs=1e-15)

    def test_nan_probabilities_label_every_row_negative(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # No row is positive: TP = FP = 0, a zero factor of the denominator, MCC 0.
        fit, _ = self._fit(monkeypatch, 0.25, [math.nan] * 6)
        assert (fit.mcc, fit.finite) == (0.0, False)

    def test_the_training_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, seen = self._fit(monkeypatch, 0.25)
        assert isinstance(seen["loss"], nn.BCEWithLogitsLoss)
        assert isinstance(seen["optimizer"], torch.optim.Adam)
        assert seen["optimizer"].param_groups[0]["lr"] == 0.02
        X_train, X_val = seen["inputs"]
        x_train, y_train, x_val, y_val = seen["tensors"]
        assert all(t.dtype == torch.float32 for t in seen["tensors"])
        torch.testing.assert_close(x_train, torch.from_numpy(X_train.astype(np.float32)))
        torch.testing.assert_close(x_val, torch.from_numpy(X_val.astype(np.float32)))
        assert y_train.tolist() == [0.0, 1.0] * 4 and y_val.tolist() == [0.0, 1.0, 0.0, 1.0]
        kwargs = dict(seen["kwargs"])
        generator = kwargs.pop("generator")
        assert kwargs == {"max_epochs": 9, "batch_size": 4, "monitor": "mcc", "patience": 2}
        assert torch.equal(generator.get_state(), torch.Generator().manual_seed(11).get_state())

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (
                {"n_trials": 0, "search_spaces": SPACES},
                r"n_trials must be a positive int; got 0\.",
            ),
            (
                {"n_trials": 2, "search_spaces": SPACES, "inner_folds": 1},
                r"inner_folds must be an int >= 2; got 1\.",
            ),
            ({"n_trials": 2, "search_spaces": {"hybrid": {}}}, "exactly the keys"),
            (
                {"n_trials": 2, "search_spaces": {"hybrid": {"n_layers": [1]}, "control": {}}},
                "cannot be tuned",
            ),
            (
                {"n_trials": 2, "search_spaces": {"hybrid": {"lr": []}, "control": {}}},
                "no values to draw from",
            ),
        ],
    )
    def test_rejected(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            benchmark.Tuning(**kwargs)


# ---------------------------------------------------------------------------
# Training settings refused up front, by train_model's rule (#636)
# ---------------------------------------------------------------------------

#: The counts ``train_model`` checks (#632), and whether ``None`` is one of their values.
COUNTS: dict[str, bool] = {"max_epochs": False, "batch_size": False, "patience": True}
#: Values ``train_model`` refuses for every count: NaN, a float, a whole-valued float and a
#: bool.
BAD_COUNTS: list[Any] = [math.nan, 7.5, 10.0, True]
#: Each refused ``lr`` with its message: NaN, at most 0, an infinity (Adam takes it and
#: the weights become infinite or NaN after the first step), a bool and a tensor (Adam
#: takes one, but an experiment record cannot hold it: ``plain_data`` raises TypeError).
BAD_LRS: list[tuple[Any, str]] = [
    (math.nan, "lr must be a finite number > 0; got nan."),
    (0.0, "lr must be a finite number > 0; got 0.0."),
    (-0.01, "lr must be a finite number > 0; got -0.01."),
    (math.inf, "lr must be a finite number > 0; got inf."),
    (True, "lr must be a finite number > 0; got True."),
    (
        torch.tensor(0.01),
        (
            "lr must be a finite number > 0, not a tensor; got tensor(0.0100). Pass "
            "lr.item() to use its value: no derivative with respect to lr is taken."
        ),
    ),
]
#: A valid value of each tunable setting, drawn beside a refused one.
VALID: dict[str, Any] = {"lr": 0.01, "max_epochs": 2, "batch_size": 16, "patience": 5}

REFUSED_COUNTS = [
    pytest.param(name, value, id=f"{name}={value!r}") for name in COUNTS for value in BAD_COUNTS
] + [
    pytest.param(name, None, id=f"{name}=None") for name, none_ok in COUNTS.items() if not none_ok
]
REFUSED_LRS = [pytest.param(value, message, id=f"lr={value!r}") for value, message in BAD_LRS]


def _train_model_message(name: str, value: Any) -> str:
    """The ``ValueError`` message of ``train_model(..., name=value)``, before any training."""
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError) as caught:
        train_model(
            model,
            nn.BCEWithLogitsLoss(),
            torch.optim.Adam(model.parameters()),
            torch.zeros(2, 1),
            torch.tensor([0.0, 1.0]),
            **{name: value},
        )
    return str(caught.value)


class _UnreadDatasets(Mapping[str, tuple[np.ndarray, np.ndarray]]):
    """One dataset that fails the test when read: its size is all a check may ask."""

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("the datasets were read before the training settings were checked")

    def __getitem__(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError("the datasets were read before the training settings were checked")


def _unbuilt(n_input_features: int) -> nn.Module:
    raise AssertionError("a model was built before the training settings were checked")


class TestTrainingSettingsAreCheckedUpFront:
    """``run_benchmark`` refuses a setting ``train_model`` or Adam would, before any data."""

    def test_a_valid_call_reads_the_datasets(self) -> None:
        # The control of the tests below: without a refused setting the run goes on to
        # the datasets, so a check made there or later would not be up front.
        with pytest.raises(AssertionError, match="the datasets were read"):
            run_benchmark(_UnreadDatasets(), _unbuilt, **VALID)

    @pytest.mark.parametrize(("name", "value"), REFUSED_COUNTS)
    def test_a_count_gets_train_models_message(self, name: str, value: Any) -> None:
        message = _train_model_message(name, value)
        assert message.startswith(f"{name} must be ") and message.endswith(f"got {value!r}.")
        with pytest.raises(ValueError) as caught:
            run_benchmark(_UnreadDatasets(), _unbuilt, **{**VALID, name: value})
        assert str(caught.value) == message

    @pytest.mark.parametrize(("value", "message"), REFUSED_LRS)
    def test_lr(self, value: Any, message: str) -> None:
        with pytest.raises(ValueError) as caught:
            run_benchmark(_UnreadDatasets(), _unbuilt, **{**VALID, "lr": value})
        assert str(caught.value) == message

    def test_patience_none_and_numpy_values_are_accepted(self) -> None:
        with pytest.raises(AssertionError, match="the datasets were read"):
            run_benchmark(
                _UnreadDatasets(),
                _unbuilt,
                lr=np.float32(0.25),  # type: ignore[arg-type]
                max_epochs=np.int64(2),  # type: ignore[arg-type]
                batch_size=np.int32(16),  # type: ignore[arg-type]
                patience=None,
            )


class TestSearchSpaceValuesAreCheckedAtConstruction:
    """``Tuning`` refuses every value ``train_model`` or Adam would, prefixed by its model."""

    @staticmethod
    def _tuning(model: str, name: str, values: list[Any]) -> benchmark.Tuning:
        spaces: dict[str, dict[str, list[Any]]] = {"hybrid": {}, "control": {}}
        spaces[model][name] = values
        return benchmark.Tuning(n_trials=2, search_spaces=spaces)

    @pytest.mark.parametrize("model", ["hybrid", "control"])
    @pytest.mark.parametrize(("name", "value"), REFUSED_COUNTS)
    def test_a_count_gets_train_models_message(self, model: str, name: str, value: Any) -> None:
        # The refused value is not the first one, so every value is checked, not a sample.
        with pytest.raises(ValueError) as caught:
            self._tuning(model, name, [VALID[name], value])
        assert str(caught.value) == f"{model}: {_train_model_message(name, value)}"

    @pytest.mark.parametrize("model", ["hybrid", "control"])
    @pytest.mark.parametrize(("value", "message"), REFUSED_LRS)
    def test_lr(self, model: str, value: Any, message: str) -> None:
        with pytest.raises(ValueError) as caught:
            self._tuning(model, "lr", [VALID["lr"], value])
        assert str(caught.value) == f"{model}: {message}"

    def test_valid_spaces_are_kept_and_drawn_as_before(self) -> None:
        spaces: dict[str, dict[str, list[Any]]] = {
            "hybrid": {
                "lr": [np.float32(0.25), 1, 0.01],
                "max_epochs": [np.int64(2), 3],
                "patience": [None, np.int32(4)],
            },
            "control": {"batch_size": [16, np.int64(32)], "patience": [None]},
        }
        tuning = benchmark.Tuning(n_trials=5, search_spaces=spaces)
        assert tuning.search_spaces is spaces
        assert tuning.search_spaces == {
            "hybrid": {
                "lr": [np.float32(0.25), 1, 0.01],
                "max_epochs": [np.int64(2), 3],
                "patience": [None, np.int32(4)],
            },
            "control": {"batch_size": [16, np.int64(32)], "patience": [None]},
        }
        # The 12-entry grid, against which the draw of 5 is the one sample_configs makes.
        drawn = benchmark.sample_configs(tuning.search_spaces["hybrid"], 5, seed=3)
        grid = [
            {"lr": lr, "max_epochs": epochs, "patience": patience}
            for lr in spaces["hybrid"]["lr"]
            for epochs in spaces["hybrid"]["max_epochs"]
            for patience in spaces["hybrid"]["patience"]
        ]
        chosen = np.random.default_rng(3).choice(12, size=5, replace=False)
        assert drawn == [grid[int(i)] for i in sorted(chosen)]
        assert [type(c["max_epochs"]) for c in drawn] == [
            type(grid[int(i)]["max_epochs"]) for i in sorted(chosen)
        ]


# ---------------------------------------------------------------------------
# Hybrid against control across a noise sweep (#208)
# ---------------------------------------------------------------------------


def _hybrid_fold(k: int, mcc: float, noise_mcc: dict[float, float]) -> benchmark.FoldResult:
    """A hybrid fold result carrying only what the noise comparison reads."""
    idx = np.arange(1)
    return benchmark.FoldResult(
        dataset="d",
        model="hybrid",
        fold=k,
        train_idx=idx,
        val_idx=idx,
        test_idx=idx,
        n_synthetic=0,
        split_seed=0,
        inner_seed=0,
        smote_seed=0,
        init_seed=0,
        batch_seed=0,
        threshold=0.5,
        mcc=mcc,
        train_seconds=0.0,
        epochs=1,
        device=None,
        noise_mcc=noise_mcc,
    )


class TestNoiseSweep:
    def test_zero_noise_reproduces_and_full_noise_is_uninformative(self) -> None:
        result = _run({"a": _data()}, noise_levels=[0.0, 0.3, 0.75], noise_position="end")
        hybrid = [f for f in result.folds if f.model == "hybrid"]
        control = [f for f in result.folds if f.model == "control"]
        # p = 0 replaces nothing: the noiseless score, bit for bit.
        assert all(f.noise_mcc[0.0] == f.mcc for f in hybrid)
        # p = 3/4 at the end is fully depolarising: every <Z> is 0, the output
        # is the same for every sample, and MCC of a constant prediction is 0.
        assert all(f.noise_mcc[0.75] == 0.0 for f in hybrid)
        assert all(f.noise_mcc == {} for f in control)
        # Noise drives the score towards chance (MCC 0), which is down from a
        # good model but up from one that is worse than chance, as a briefly
        # trained one can be.
        means = [row["hybrid_mcc_mean"] for row in result.noise]
        assert abs(means[2]) <= abs(means[0])

    def test_rows_follow_from_the_fold_scores(self) -> None:
        result = _run({"a": _data()}, noise_levels=[0.2, 0.0], n_seeds=2)
        hybrid, control = result.records
        assert [row["noise_level"] for row in result.noise] == [0.0, 0.2]
        for row in result.noise:
            per_fold = tuple(
                float(
                    np.mean(
                        [
                            f.noise_mcc[row["noise_level"]]
                            for f in result.folds
                            if f.model == "hybrid" and f.fold == k
                        ]
                    )
                )
                for k in range(N_SPLITS)
            )
            assert row["hybrid_fold_mcc"] == per_fold
            assert row["hybrid_mcc_mean"] == pytest.approx(np.mean(per_fold))
            assert row["control_mcc_mean"] == pytest.approx(control["mcc_mean"])
            try:
                expected = wilcoxon_signed_rank(
                    per_fold, control["fold_mcc"], alternative="greater"
                )
                assert row["p_hybrid_better"] == expected.p_value
            except ValueError:
                assert math.isnan(row["p_hybrid_better"])
        # The zero-noise row is the noiseless comparison.
        assert result.noise[0]["hybrid_fold_mcc"] == pytest.approx(hybrid["fold_mcc"])

    @pytest.mark.parametrize(
        ("hybrid_by_level", "expected"),
        [
            # better without noise, lost at 0.2
            ({0.1: [0.9] * 6, 0.2: [0.1] * 6}, {"better_noiseless": True, "lost_at": 0.2}),
            # better at every swept level
            ({0.1: [0.9] * 6, 0.2: [0.8] * 6}, {"better_noiseless": True, "lost_at": None}),
        ],
    )
    def test_summary(self, hybrid_by_level: dict[float, list[float]], expected: dict) -> None:
        folds = [
            _hybrid_fold(k, 0.9, {p: v[k] for p, v in hybrid_by_level.items()}) for k in range(6)
        ]
        _, summary = benchmark._noise_comparison(
            "d",
            folds,
            6,
            list(hybrid_by_level),
            [0.9] * 6,
            [0.3, 0.2, 0.25, 0.35, 0.1, 0.15],
            0.05,
        )
        assert summary == expected

    def test_never_better_has_no_level(self) -> None:
        folds = [_hybrid_fold(k, 0.1, {0.1: 0.1}) for k in range(6)]
        _, summary = benchmark._noise_comparison("d", folds, 6, [0.1], [0.1] * 6, [0.5] * 6, 0.05)
        assert summary == {"better_noiseless": False, "lost_at": None}

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"noise_levels": [0.9]}, r"noise level must lie in \[0, 0.75\]"),
            ({"noise_levels": [0.1], "noise_position": "middle"}, "noise_position must be"),
        ],
    )
    def test_rejected(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _run({"a": _data()}, **kwargs)


# ---------------------------------------------------------------------------
# A seeded run, against numbers recorded before the helpers were shared (#524)
# ---------------------------------------------------------------------------

#: The tuning of the pinned run: the control's grid (6) is larger than the
#: budget (2), so its configurations are a random draw, not the whole grid.
PINNED_TUNING = benchmark.Tuning(
    n_trials=2,
    search_spaces={
        "hybrid": {"lr": [0.01, 0.03, 0.1]},
        "control": {"lr": [0.01, 0.03, 0.1], "batch_size": [16, 32]},
    },
    inner_folds=2,
)

#: ``(model, fold, seed_index, mcc, threshold, epochs, brier, ece, hyperparameters)`` of
#: every ``FoldResult`` of :func:`_pinned_run`, in order.  Recorded on c6ce325 (``main``
#: before #524, whose private ``_fit_and_score`` and ``_sample_configs`` the run went
#: through) with Python 3.13 and the locked dependencies, as the ``repr`` of each value of
#: ``result.folds``.  On the declared floors (Python 3.11, torch 2.3.0, PennyLane 0.45) the
#: same run differs only in the hybrid's thresholds, Brier scores and ECEs, by at most
#: 1.5e-7 relative (float32 rounding in its circuit); with the newest dependencies on
#: Python 3.14 it is equal.  Hence ``rel=1e-6`` for those three and equality for the rest.
PINNED_FOLDS: list[tuple[str, int, int, float, float, int, float, float, dict[str, Any]]] = [
    ("hybrid", 0, 0, -0.3085304536722668, 0.33060216903686523, 3, 0.19878986617741598, 0.28849848014552415, {"lr": 0.1}),
    ("hybrid", 0, 1, -0.11857936244317066, 0.34217381477355957, 2, 0.19914991209511404, 0.29862508541200217, {"lr": 0.1}),
    ("control", 0, 0, 0.6742083750340275, 0.44874751567840576, 3, 0.10843546668829955, 0.17749110264022178, {"batch_size": 32, "lr": 0.1}),
    ("control", 0, 1, 0.318529494648516, 0.5052579641342163, 2, 0.12754034626783278, 0.2198960395847879, {"batch_size": 32, "lr": 0.1}),
    ("hybrid", 1, 0, 0.3476767476825577, 0.4864552915096283, 4, 0.18672603273616012, 0.3403041407465935, {"lr": 0.1}),
    ("hybrid", 1, 1, 0.03863074974250641, 0.4010036587715149, 4, 0.20237398087120417, 0.2510642617940903, {"lr": 0.1}),
    ("control", 1, 0, 0.5396503655414019, 0.5002725124359131, 2, 0.12052263035634396, 0.2512470234185457, {"batch_size": 32, "lr": 0.1}),
    ("control", 1, 1, 0.4981167541368988, 0.5889585018157959, 2, 0.11831982242168466, 0.1546763960272074, {"batch_size": 32, "lr": 0.1}),
    ("hybrid", 2, 0, 0.36845506613308465, 0.5895894765853882, 2, 0.18216980798345916, 0.2622399963438511, {"lr": 0.03}),
    ("hybrid", 2, 1, -0.20001902768532515, 0.41008269786834717, 3, 0.2161856047336422, 0.26115107350051403, {"lr": 0.03}),
    ("control", 2, 0, 0.6972125160644389, 0.5285782814025879, 4, 0.1360627490425037, 0.24769549760967494, {"batch_size": 16, "lr": 0.01}),
    ("control", 2, 1, -0.15209125683114622, 0.5040912628173828, 2, 0.2952428189054187, 0.3653160039335489, {"batch_size": 16, "lr": 0.01}),
    ("hybrid", 3, 0, 0.346843987809648, 0.5772862434387207, 2, 0.2505165352896215, 0.3259222094829266, {"lr": 0.01}),
    ("hybrid", 3, 1, -0.29315098498896436, 0.5283404588699341, 3, 0.2641799290861653, 0.3680146947885171, {"lr": 0.01}),
    ("control", 3, 0, 0.7462025072446365, 0.4997085630893707, 3, 0.14300499909765288, 0.23638867300290328, {"batch_size": 32, "lr": 0.1}),
    ("control", 3, 1, 0.6953288019758299, 0.5140228271484375, 3, 0.07935083937519145, 0.1606803910854535, {"batch_size": 32, "lr": 0.1}),
]  # fmt: skip

#: ``(model, mcc_mean, mcc_std, mcc_seed_std, brier_mean, ece_mean, wilcoxon_p,
#: rank_biserial)`` of the run's records, recorded with :data:`PINNED_FOLDS`.
PINNED_RECORDS: list[tuple[str, float, float, float, float, float, float, float]] = [
    ("hybrid", 0.022665840322258726, 0.1719229648487537, 0.3018402243507316, 0.21251145862159782, 0.2994774927767524, 0.125, -1.0),
    ("control", 0.5021446947268254, 0.1833189534303184, 0.22934831139954298, 0.14105995901936597, 0.2266738909127929, 0.125, -1.0),
]  # fmt: skip


def _pinned_run() -> BenchmarkResult:
    """Tuning drawn from a grid larger than the budget, two seeds, early stopping, SMOTE."""
    return _run({"a": _data()}, max_epochs=4, patience=1, n_seeds=2, tuning=PINNED_TUNING)


class TestSeededRunIsUnchanged:
    """
    ``run_benchmark``'s numbers are those of ``main`` before its tuning draw and its
    fit-and-score were shared with ``examples/benchmark_rydberg_features.py`` (#524).

    The run goes through every part that moved: the configurations drawn for tuning, the
    training and validation threshold of each trial and of each final fit, the test MCC at
    that threshold and the calibration of the test probabilities.
    """

    def test_every_fold_and_record_is_as_recorded(self) -> None:
        result = _pinned_run()
        assert len(result.folds) == len(PINNED_FOLDS)
        for fold, pinned in zip(result.folds, PINNED_FOLDS, strict=True):
            model, k, seed_index, mcc, threshold, epochs, brier, ece, chosen = pinned
            assert (fold.model, fold.fold, fold.seed_index) == (model, k, seed_index)
            assert (fold.mcc, fold.epochs, fold.hyperparameters) == (mcc, epochs, chosen)
            assert fold.threshold == pytest.approx(threshold, rel=1e-6)
            assert fold.brier == pytest.approx(brier, rel=1e-6)
            assert fold.ece == pytest.approx(ece, rel=1e-6)
        for record, row in zip(result.records, PINNED_RECORDS, strict=True):
            name, mcc_mean, mcc_std, mcc_seed_std, brier_mean, ece_mean, p, effect = row
            assert record["model"] == name
            assert (record["mcc_mean"], record["mcc_std"], record["mcc_seed_std"]) == (
                mcc_mean,
                mcc_std,
                mcc_seed_std,
            )
            assert record["brier_mean"] == pytest.approx(brier_mean, rel=1e-6)
            assert record["ece_mean"] == pytest.approx(ece_mean, rel=1e-6)
            assert (record["wilcoxon_p"], record["rank_biserial"]) == (p, effect)
