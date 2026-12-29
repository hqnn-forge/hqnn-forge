"""
tests/test_classical_baseline.py
================================
``ClassicalBaseline`` and ``classical_baseline(model)`` (#178): the classical
control of an ablation study, matched in parameter count to the hybrid model,
and to ``FullyQuantumClassifier`` (#922), with a warning for a control more
than half a width step larger than the model (#930).
"""

from __future__ import annotations

import contextlib
import math
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from hqnn_forge.diagnostics import circuit_summary
from hqnn_forge.models import (
    ClassicalBaseline,
    FullyQuantumClassifier,
    HybridBinaryClassifier,
    MulticlassHybridClassifier,
    ParallelHybridClassifier,
)
from hqnn_forge.models.classical_baseline import mlp_parameter_count
from hqnn_forge.training import train_model
from hqnn_forge.utils import classical_baseline, load_checkpoint, save_checkpoint

CPU: dict[str, Any] = dict(device_name="default.qubit", diff_method="backprop")

#: The start of the ``RuntimeWarning`` ``classical_baseline`` gives for a control
#: more than half a width step larger than the model's live count (#930).
OVERSIZED = "classical_baseline built a control with"

# The warning is an error everywhere in this module, so a configuration that
# raises it without a test asking for it (pytest.warns) fails.
pytestmark = pytest.mark.filterwarnings(f"error:{OVERSIZED}:RuntimeWarning")


def _hybrid(cls: type, **kwargs: Any) -> Any:
    return cls(**{"n_input_features": 30, "n_qubits": 8, "n_layers": 2, **CPU, **kwargs})


def _live(hybrid: Any) -> int:
    """The count ``classical_baseline`` matches: total minus inert circuit weights."""
    return int(hybrid.count_parameters() - circuit_summary(hybrid).n_inert_params)


def _same_weights(a: nn.Module, b: nn.Module) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def _step(control: ClassicalBaseline) -> int:
    """Parameters one more unit of hidden width adds to the control."""
    dims = control.get_config()["hidden_dims"]
    n_in = control.get_config()["n_input_features"]
    wider = [d + 1 for d in dims]
    return mlp_parameter_count(n_in, wider) - mlp_parameter_count(n_in, dims)


class TestClassicalBaseline:
    def test_parameter_count_formula(self) -> None:
        model = ClassicalBaseline(7, [5, 3])
        assert (
            model.count_parameters()
            == mlp_parameter_count(7, [5, 3])
            == 7 * 5 + 5 + 5 * 3 + 3 + 3 + 1
        )

    def test_forward_is_one_logit_per_sample(self) -> None:
        assert ClassicalBaseline(4, [6]).forward(torch.randn(5, 4)).shape == (5, 1)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (dict(hidden_dims=[]), "at least one"),
            (dict(hidden_dims=[0]), "at least one"),
            (dict(hidden_dims=[3], activation="gelu"), "activation"),
            (dict(hidden_dims=[3], dropout_p=1.0), "dropout_p"),
        ],
    )
    def test_invalid_arguments(self, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            ClassicalBaseline(4, **kwargs)

    def test_init_seed(self) -> None:
        """As on the hybrid classifiers (#175): reproducible from the seed, the
        global RNG left exactly as it was, and non-integers refused."""
        torch.manual_seed(1)
        a = ClassicalBaseline(4, [6, 2], init_seed=np.int64(3))  # type: ignore[arg-type]
        torch.manual_seed(2)
        before = torch.random.get_rng_state()
        b = ClassicalBaseline(4, [6, 2], init_seed=3)
        assert torch.equal(torch.random.get_rng_state(), before)
        assert type(a.get_config()["init_seed"]) is int
        assert _same_weights(a, b)
        assert not _same_weights(a, ClassicalBaseline(4, [6, 2], init_seed=4))
        with pytest.raises(TypeError, match="init_seed"):
            ClassicalBaseline(4, [6], init_seed=1.5)  # type: ignore[arg-type]

    def test_a_failed_build_leaves_the_global_rng_alone(self) -> None:
        torch.manual_seed(123)
        before = torch.random.get_rng_state()
        with pytest.raises(ValueError, match="dropout_p"):
            ClassicalBaseline(4, [6], dropout_p=1.0, init_seed=3)
        assert torch.equal(torch.random.get_rng_state(), before)

    def test_checkpoint_round_trip(self, tmp_path: Path) -> None:
        model = ClassicalBaseline(4, [6, 2], activation="tanh", dropout_p=0.1).eval()
        save_checkpoint(model, tmp_path / "c.pt")
        loaded = load_checkpoint(tmp_path / "c.pt")
        x = torch.randn(3, 4)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    "cls", [HybridBinaryClassifier, ParallelHybridClassifier], ids=["serial", "parallel"]
)
class TestBuilder:
    def test_has_no_quantum_layer(self, cls: type) -> None:
        control = classical_baseline(_hybrid(cls))
        assert isinstance(control, ClassicalBaseline)
        assert not hasattr(control, "quantum_layer")
        assert all(
            type(m).__module__.startswith("torch.nn")
            for m in control.modules()
            if m is not control
        )

    @pytest.mark.parametrize(
        "sizes",
        [
            dict(),
            dict(n_input_features=5, n_qubits=3, n_layers=1),
            dict(n_layers=6),
            dict(readout="first"),
        ],
        ids=["default", "small", "deep", "first"],
    )
    def test_count_within_half_a_width_step(self, cls: type, sizes: dict) -> None:
        """The documented tolerance, around the live count: no integer width
        gets closer."""
        hybrid = _hybrid(cls, **sizes)
        control = classical_baseline(hybrid)
        gap = abs(control.count_parameters() - _live(hybrid))
        assert gap <= _step(control) / 2

    def test_matched_on_the_live_count_not_the_total(self, cls: type) -> None:
        """#234: the inert circuit weights are left out of the target."""
        hybrid = _hybrid(cls, readout="first")
        n_inert = circuit_summary(hybrid).n_inert_params
        assert n_inert > 0
        control = classical_baseline(hybrid)
        target = hybrid.count_parameters() - n_inert
        assert abs(control.count_parameters() - target) <= _step(control) / 2

    def test_no_neighbouring_width_is_closer(self, cls: type) -> None:
        hybrid = _hybrid(cls)
        control = classical_baseline(hybrid)
        n_in, dims = 30, control.get_config()["hidden_dims"]
        target = _live(hybrid)
        gap = abs(control.count_parameters() - target)
        for delta in (-1, 1):
            other = [d + delta for d in dims]
            assert gap <= abs(mlp_parameter_count(n_in, other) - target)

    def test_carries_input_width_and_dropout(self, cls: type) -> None:
        control = classical_baseline(_hybrid(cls, n_input_features=11, dropout_p=0.2))
        assert control.get_config()["n_input_features"] == 11
        assert control.get_config()["dropout_p"] == 0.2

    def test_a_seeded_hybrid_gets_a_seeded_control(self, cls: type) -> None:
        """The hybrid's init_seed is carried over: same weights whatever the
        global state, and the global RNG is neither reseeded nor advanced."""
        hybrid = _hybrid(cls, init_seed=7)
        torch.manual_seed(1)
        a = classical_baseline(hybrid)
        torch.manual_seed(2)
        before = torch.random.get_rng_state()
        b = classical_baseline(hybrid)
        assert torch.equal(torch.random.get_rng_state(), before)
        assert a.get_config()["init_seed"] == 7
        assert _same_weights(a, b)
        assert _same_weights(a, ClassicalBaseline(**a.get_config()))

    def test_an_unseeded_hybrid_gets_an_unseeded_control(self, cls: type) -> None:
        hybrid = _hybrid(cls)
        torch.manual_seed(5)
        a = classical_baseline(hybrid)
        torch.manual_seed(5)
        b = classical_baseline(hybrid)
        assert a.get_config()["init_seed"] is None
        assert _same_weights(a, b)
        assert not _same_weights(a, classical_baseline(hybrid))

    def test_it_trains(self, cls: type) -> None:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(200, 30, generator=g)
        y = (x[:, 0] - x[:, 1] > 0).float()
        torch.manual_seed(0)
        control = classical_baseline(_hybrid(cls))
        history = train_model(
            control,
            nn.BCEWithLogitsLoss(),
            torch.optim.Adam(control.parameters(), lr=0.01),
            x,
            y,
            max_epochs=30,
            batch_size=32,
        )
        assert history.epochs[-1].train_loss < 0.5 * history.epochs[0].train_loss
        assert (control.predict(x) == y.long()).float().mean() > 0.9


class TestShapes:
    def test_serial_is_one_tanh_hidden_layer(self) -> None:
        control = classical_baseline(_hybrid(HybridBinaryClassifier))
        assert control.get_config() == {
            "n_input_features": 30,
            "hidden_dims": [9],
            "activation": "tanh",
            "dropout_p": 0.0,
            "init_seed": None,
        }

    def test_parallel_is_the_widened_branch(self) -> None:
        control = classical_baseline(_hybrid(ParallelHybridClassifier))
        assert control.get_config()["hidden_dims"] == [20, 20]
        assert control.get_config()["activation"] == "relu"

    def test_published_shnn(self) -> None:
        """122 trainable, 102 live by autograd (test_published_shnn_parity), 106
        by the structural lower bound on the inert ones.  Both targets give the
        same width, h = 10: 101 parameters, against 121 matched on the total."""
        hybrid = HybridBinaryClassifier.published_shnn(**CPU)
        assert hybrid.count_parameters() == 122
        assert _live(hybrid) == 106
        control = classical_baseline(hybrid)
        assert control.get_config()["hidden_dims"] == [10]
        assert control.count_parameters() == 101
        n_in = control.get_config()["n_input_features"]
        exact = min(range(1, 20), key=lambda h: (abs(mlp_parameter_count(n_in, [h]) - 102), h))
        assert exact == 10

    def test_published_parallel(self) -> None:
        hybrid = ParallelHybridClassifier.published_shnn(**CPU)
        assert (hybrid.count_parameters(), _live(hybrid)) == (554, 538)
        assert classical_baseline(hybrid).count_parameters() == 523

    def test_other_models_are_refused(self) -> None:
        multiclass = MulticlassHybridClassifier(
            n_input_features=4, n_qubits=2, n_layers=1, n_classes=3, **CPU
        )
        with pytest.raises(TypeError, match="FullyQuantumClassifier"):
            classical_baseline(multiclass)


def _closed_form_width(n_in: int, target: int) -> int:
    """
    The width the matching rule picks for a one-hidden-layer control, in closed form.

    ``count(h) = (n_in + 2) h + 1`` is linear in ``h``, so the real width that
    hits ``target`` is ``u = (target − 1)/(n_in + 2)``; the nearest integer,
    halves rounded down, is ``⌈u − 1/2⌉``, and widths start at 1.  Exact
    arithmetic, so a tie is a tie.
    """
    u = Fraction(target - 1, n_in + 2)
    return max(1, math.ceil(u - Fraction(1, 2)))


@pytest.mark.parametrize("n_in", [1, 4, 8, 30])
def test_half_a_step_holds_from_n_in_plus_4_over_2_for_either_shape(n_in: int) -> None:
    """
    The documented threshold for width 1: ``count(1) − T ≤ (count(2) − count(1))/2``
    exactly when ``T ≥ (n_in + 4)/2``, for one hidden layer and the parallel shape.
    """
    for dims in ([1], [1, 1]):
        c1 = mlp_parameter_count(n_in, dims)
        c2 = mlp_parameter_count(n_in, [d + 1 for d in dims])
        assert Fraction(c1) - Fraction(c2 - c1, 2) == Fraction(n_in + 4, 2)


class TestFullyQuantum:
    """
    #922: the control of ``FullyQuantumClassifier``, the serial one-hidden-layer
    tanh MLP on the same ``n_input_features``, with
    ``(n_input_features + 2) h + 1`` parameters.
    """

    @pytest.mark.parametrize(
        ("options", "total", "live", "width", "n_control"),
        [
            # Ring, ⟨Z_0⟩: u = 11/6, h = ⌈4/3⌉ = 2, 6·2 + 1.
            (dict(n_input_features=4, n_qubits=4, n_layers=2), 24, 12, 2, 13),
            # u = 19/10, h = ⌈1.4⌉ = 2, 10·2 + 1.
            (dict(n_input_features=8, n_qubits=8, n_layers=2), 48, 20, 2, 21),
            # u = 69/10, h = ⌈6.4⌉ = 7, 10·7 + 1.
            (
                dict(n_input_features=8, n_qubits=8, n_layers=4, entangler="strongly_entangling"),
                96,
                70,
                7,
                71,
            ),
            # u = 86/10, h = ⌈8.1⌉ = 9, 10·9 + 1.  87 is 6 above h = 8 (81) and 4
            # below h = 9 (91): a count off by +1 (82, 92) would tie and pick 8,
            # the tie case below catches one off by −1.
            (
                dict(n_input_features=8, n_qubits=8, n_layers=5, entangler="strongly_entangling"),
                120,
                87,
                9,
                91,
            ),
            # Amplitude, 5 features on 3 qubits: u = 9/7, h = 1, 7·1 + 1.
            (
                dict(n_input_features=5, n_qubits=3, n_layers=2, encoding_type="amplitude"),
                18,
                10,
                1,
                8,
            ),
            # 24 weights + 8 input scales.  u = 21/6 = 3.5: h = 3 (19) and h = 4 (25)
            # are both 3 from 22, and the tie goes to the smaller model.
            (
                dict(
                    n_input_features=4,
                    n_qubits=4,
                    n_layers=2,
                    encoding_type="reuploading",
                    trainable_input_scaling=True,
                ),
                32,
                22,
                3,
                19,
            ),
        ],
        ids=[
            "ring-4",
            "ring-8",
            "strongly-entangling",
            "strongly-entangling-near-tie",
            "amplitude",
            "reuploading-tie",
        ],
    )
    def test_matched_count_against_the_closed_form(
        self, options: dict, total: int, live: int, width: int, n_control: int
    ) -> None:
        model = FullyQuantumClassifier(**options, **CPU)
        assert (model.count_parameters(), _live(model)) == (total, live)
        n_in = options["n_input_features"]
        assert _closed_form_width(n_in, live) == width
        control = classical_baseline(model)
        assert control.get_config()["hidden_dims"] == [width]
        assert control.count_parameters() == (n_in + 2) * width + 1 == n_control
        assert abs(n_control - live) <= (n_in + 2) / 2

    def test_shape_and_carried_options(self) -> None:
        """One tanh hidden layer on the model's own input width, no dropout (the
        model has none) and the model's ``init_seed``."""
        model = FullyQuantumClassifier(
            n_input_features=6,
            n_qubits=3,
            n_layers=2,
            encoding_type="amplitude",
            init_seed=7,
            **CPU,
        )
        control = classical_baseline(model)
        assert control.get_config() == {
            "n_input_features": 6,
            "hidden_dims": [_closed_form_width(6, _live(model))],
            "activation": "tanh",
            "dropout_p": 0.0,
            "init_seed": 7,
        }
        assert control.forward(torch.zeros(2, 6)).shape == (2, 1)

    @pytest.mark.parametrize(
        ("options", "live"),
        [
            # n_layers · n_qubits = 4 RY angles; ⟨Z_0⟩ = cos x_0 cos θ_0 (worked in
            # tests/test_fully_quantum_classifier.py), so 1 is live: against
            # count(1) = 7, 6 apart, beyond half a step (3).
            (dict(n_input_features=4, n_qubits=4, n_layers=1), 1),
            # 18 RY angles, 12 structurally inert: 6 live against count(1) = 9,
            # 3 apart, within half a step (4).
            (dict(n_input_features=6, n_qubits=6, n_layers=3), 6),
        ],
        ids=["gap-beyond-half-a-step", "gap-within-half-a-step"],
    )
    def test_too_small_for_any_width(self, options: dict, live: int) -> None:
        """
        Below ``count(1) = n_in + 3`` no width reaches the target: the rule's
        closest width is 1, the smallest control, larger than the model by
        ``n_in + 3 − live``.  That is within half a width step only for a live
        count of at least ``(n_in + 4)/2``, and beyond it the builder warns (#930).
        """
        model = FullyQuantumClassifier(**options, entangler="hardware_efficient", **CPU)
        assert model.count_parameters() == options["n_layers"] * options["n_qubits"]
        assert _live(model) == live
        n_in = options["n_input_features"]
        assert live < n_in + 3
        beyond = 2 * live < n_in + 4
        expect = (
            pytest.warns(RuntimeWarning, match=OVERSIZED) if beyond else contextlib.nullcontext()
        )
        with expect:
            control = classical_baseline(model)
        assert control.get_config()["hidden_dims"] == [1]
        assert control.count_parameters() == n_in + 3
        gap = control.count_parameters() - live
        assert gap == n_in + 3 - live
        assert (gap <= (n_in + 2) / 2) == (live >= (n_in + 4) / 2)


def _numel(n_in: int, hidden_dims: list[int]) -> int:
    """Parameters of a built ``ClassicalBaseline``, counted tensor by tensor."""
    return sum(p.numel() for p in ClassicalBaseline(n_in, hidden_dims).parameters())


def _oversized(model: Any) -> list[warnings.WarningMessage]:
    """The #930 warnings ``classical_baseline(model)`` gives, however filters are set."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classical_baseline(model)
    return [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and str(w.message).startswith(OVERSIZED)
    ]


def _with_live_count(model: Any, live: int, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``model`` with ``count_parameters()`` patched so its live count is ``live``."""
    total = live + circuit_summary(model).n_inert_params
    monkeypatch.setattr(model, "count_parameters", lambda trainable_only=True: total)
    assert _live(model) == live
    return model


#: Small circuits: ``init_strategy="normal"``, since the restricted-variance
#: default restricts nothing at 2 × 1 and says so.
SMALL: dict[str, Any] = {**CPU, "init_strategy": "normal"}

#: The two control shapes, by the model class that gets each, and a small model
#: of that class on ``n_in`` inputs.
SHAPES: dict[str, Any] = {
    "one-hidden-layer": lambda n_in: HybridBinaryClassifier(n_in, 2, 1, **SMALL),
    "two-hidden-layer": lambda n_in: ParallelHybridClassifier(n_in, 2, 1, **SMALL),
}


class TestOversizedControlWarning:
    """
    #930: below a live count of ``(n_in + 4)/2`` the width-1 control is more than
    half a width step larger than the model, for either shape, and
    ``classical_baseline`` says so with a ``RuntimeWarning``.
    """

    @pytest.mark.parametrize("n_in", [1, 2, 4, 7, 30])
    def test_counts_step_and_threshold_against_built_modules(self, n_in: int) -> None:
        """
        ``count(1)`` and the step to width 2, by counting a built module's
        tensors: one hidden layer ``n_in + 3`` and ``n_in + 2``, two
        ``n_in + 5`` and ``n_in + 6``.  ``count(1) − step/2 = (n_in + 4)/2`` for
        both, the live count below which width 1 is beyond half a step.
        """
        for dims, smallest, step in (([1], n_in + 3, n_in + 2), ([1, 1], n_in + 5, n_in + 6)):
            assert _numel(n_in, dims) == smallest
            assert _numel(n_in, [d + 1 for d in dims]) - _numel(n_in, dims) == step
            assert Fraction(smallest) - Fraction(step, 2) == Fraction(n_in + 4, 2)

    @pytest.mark.parametrize("shape", list(SHAPES))
    @pytest.mark.parametrize("n_in", [1, 4, 7])
    def test_fires_exactly_below_n_in_plus_4_over_2(
        self, shape: str, n_in: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Every live count from 0 to past the width-2 control: the warning fires
        exactly when ``2 T < n_in + 4``.  At an even ``n_in`` that leaves the
        integer ``T = (n_in + 4)/2`` itself silent, its gap exactly half a step.
        """
        model = SHAPES[shape](n_in)
        two = [2] if shape == "one-hidden-layer" else [2, 2]
        for live in range(_numel(n_in, two) + 2):
            fired = _oversized(_with_live_count(model, live, monkeypatch))
            assert len(fired) == (1 if 2 * live < n_in + 4 else 0), (shape, n_in, live)

    def test_names_both_counts_and_the_smallest_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Parallel shape at ``n_in = 4``, live count 3: the control has
        ``count(1) = 9``, 6 more, beyond half of the step ``n_in + 6 = 10``."""
        model = _with_live_count(SHAPES["two-hidden-layer"](4), 3, monkeypatch)
        (w,) = _oversized(model)
        message = str(w.message)
        assert message.startswith(
            "classical_baseline built a control with 9 parameters against "
            "ParallelHybridClassifier's 3 live ones, 6 more, beyond half a width step (5)."
        )
        assert "smallest two-hidden-layer control has 9 (width 1)" in message
        assert "below (n_input_features + 4)/2 = 4;" in message
        assert w.filename == __file__  # stacklevel: the caller's line

    @pytest.mark.parametrize(
        ("cls", "n_qubits", "live", "n_control"),
        [
            # n_in = 2: T = 3 is (n_in + 4)/2 itself.  count(1) = 5, 2 above, and half
            # a step is (n_in + 2)/2 = 2: on the bound, no warning.
            (HybridBinaryClassifier, 2, 3, 5),
            # n_in = 3: T = 3 is below 3.5.  count(1) = 6, 3 above, half a step 2.5.
            (HybridBinaryClassifier, 3, 3, 6),
            # The #922 case: 1 live against count(1) = 7, 6 above, half a step 3.
            (FullyQuantumClassifier, 4, 1, 7),
        ],
        ids=["serial-at-the-threshold", "serial-below-it", "fully-quantum"],
    )
    def test_models_at_and_below_the_threshold(
        self, cls: type, n_qubits: int, live: int, n_control: int
    ) -> None:
        """
        One ``hardware_efficient`` layer on ``RX(x_i)|0⟩`` with a ⟨Z_0⟩ readout:
        ``⟨Z_0⟩ = cos x_0 cos θ_0`` (``tests/test_fully_quantum_classifier.py``),
        so one angle is live whatever ``n_qubits``.  The serial hybrid without
        encoder adds its ``Linear(1 → 1)`` head: 3 live.
        """
        options: dict[str, Any] = dict(
            n_input_features=n_qubits, n_qubits=n_qubits, n_layers=1, **SMALL
        )
        options.update(entangler="hardware_efficient")
        if cls is HybridBinaryClassifier:
            options.update(use_classical_encoder=False, readout="first")
        model = cls(**options)
        assert _live(model) == live
        fired = _oversized(model)
        control = classical_baseline(model) if not fired else None
        assert len(fired) == (1 if 2 * live < n_qubits + 4 else 0)
        if control is not None:
            assert control.count_parameters() == n_control
            assert 2 * (n_control - live) == n_qubits + 2  # exactly half a step
        else:
            assert f"with {n_control} parameters against {cls.__name__}'s {live} live" in str(
                fired[0].message
            )

    @pytest.mark.parametrize("n_in", [1, 2, 8])
    def test_a_parallel_model_never_lands_there(self, n_in: int) -> None:
        """
        The parallel model's branch and head alone hold ``(n_in + 1) + 2 + 3 =
        n_in + 6`` parameters at ``classical_hidden_dim = 1`` and one readout,
        above ``count(1) = n_in + 5``: a width always reaches its live count.
        """
        model = ParallelHybridClassifier(
            n_input_features=n_in,
            n_qubits=2,
            n_layers=1,
            classical_hidden_dim=1,
            entangler="hardware_efficient",
            readout="first",
            **SMALL,
        )
        classical = sum(p.numel() for p in model.classical_branch.parameters()) + sum(
            p.numel() for p in model.head.parameters()
        )
        assert classical == n_in + 6
        assert _live(model) >= classical > n_in + 5
        assert _oversized(model) == []

    @pytest.mark.filterwarnings("ignore:Initializing zero-element tensors:UserWarning")
    @pytest.mark.parametrize(("n_qubits", "fires"), [(2, False), (3, True), (4, True)])
    def test_a_parallel_model_without_its_branch_can(self, n_qubits: int, fires: bool) -> None:
        """
        ``classical_hidden_dim=0`` is accepted and leaves no branch: without
        encoder, ``readout="first"`` and one ``hardware_efficient`` layer, the
        live angle and the ``Linear(1 → 1)`` head make 3 live, below
        ``(n_qubits + 4)/2`` from 3 qubits on, against ``count(1) = n_qubits + 5``.
        """
        model = ParallelHybridClassifier(
            n_input_features=n_qubits,
            n_qubits=n_qubits,
            n_layers=1,
            classical_hidden_dim=0,
            entangler="hardware_efficient",
            use_classical_encoder=False,
            readout="first",
            **SMALL,
        )
        assert sum(p.numel() for p in model.classical_branch.parameters()) == 0
        assert _live(model) == 3
        fired = _oversized(model)
        assert len(fired) == int(fires)
        if fires:
            assert f"with {n_qubits + 5} parameters against ParallelHybridClassifier's 3 live" in (
                str(fired[0].message)
            )
