"""
hqnn_forge.utils.ablation
=========================
Switch off a hybrid model's quantum layer to measure what it contributes.

The question "is the circuit carrying signal, or would the classical layers
around it do as well on their own?" is answered by comparing a model with its
quantum layer against the same model with that layer replaced by a constant.
:func:`disable_quantum_layer` does the replacement for the duration of a
``with`` block, without retraining and without touching the weights.

The replacement output is ``fill`` (default 0.0) for every qubit.  0 is the
midpoint of the ⟨Z⟩ range [-1, 1], i.e. the readout of a maximally
uninformative qubit, so the head sees "no quantum information" rather than an
out-of-distribution value.  The circuit is not executed at all inside the
block, so an ablated evaluation is also much faster.

:func:`permute_quantum_layer` is the other null: the circuit runs, and its
readouts are shuffled across the batch, so they keep their distribution and
lose only their correspondence to the input.  Comparing the full model against
both says whether the head needs the readout's content or only its scale.

Example
-------
::

    from hqnn_forge.evaluation import find_optimal_threshold
    from hqnn_forge.models import ParallelHybridClassifier
    from hqnn_forge.utils import disable_quantum_layer

    model = ParallelHybridClassifier(n_input_features=30, n_qubits=8, n_layers=2)
    # ... train model ...
    full = find_optimal_threshold(y_val, model.predict_proba(X_val)).score
    with disable_quantum_layer(model):
        ablated = find_optimal_threshold(y_val, model.predict_proba(X_val)).score
    print(f"MCC with circuit {full:.3f}, without {ablated:.3f}")

Which topology
--------------
Only a model with a classical path around the circuit gives a meaningful
comparison.  In :class:`~hqnn_forge.models.ParallelHybridClassifier` the
classical branch still reaches the head, so the ablated score is the score of
that branch on its own.  In :class:`~hqnn_forge.models.HybridBinaryClassifier`
the quantum layer is the only path from input to head, so ablating it leaves
``head(full((n_qubits,), fill))``: one probability for every sample, a constant
predictor scoring 0 MCC by construction.  That number restates the topology and
measures nothing.  A classical baseline for the serial model has to be a
separately trained classical model, not this context manager.

For either topology, the classical control a reviewer asks for is a model of
comparable capacity trained *from scratch*: a head trained alongside the
circuit has adapted to its outputs, so ablating after training measures
dependence, not the best achievable classical performance.  (Training a serial
model from scratch inside the block trains its head's bias and nothing else.)
:func:`classical_baseline` builds that control.

Matched capacity
----------------
:func:`classical_baseline` returns an untrained
:class:`~hqnn_forge.models.ClassicalBaseline` whose trainable parameter count
is the closest it can get to the model's **live** count:
``count_parameters()`` minus the circuit weights that can never move the
output, ``circuit_summary(model).n_inert_params`` (#234).  Every other
rotation angle counts as one parameter.  A dead weight adds no capacity, so a
control matched on the total would get a live parameter for each one the
hybrid cannot use: the published SHNN has 122 trainable parameters, 102 of
them live, and a control matched on 122 would have 121, 19% more than the
hybrid's live count.  It does not claim an angle is worth a ``Linear``
weight; it holds the count fixed so that the comparison is about what the
parameters are, not how many there are.

``n_inert_params`` is structural and a lower bound: for strongly-entangling
layers with a ⟨Z_0⟩ readout it finds 16 of the 20 dead weights.  The target is
therefore an upper bound on the live count, and the control is never smaller
than one matched to the exact live count.  For the published SHNN both
targets, 106 and 102, give the same 101-parameter control.  Efficiency figures
(MCC/kParam) still divide by the total, the published convention; only the
match uses the live count.

The architecture keeps the hybrid's classical shape and replaces the circuit's
capacity with width:

* ``HybridBinaryClassifier`` → ``Linear(n_in → h) → tanh → Linear(h → 1)``,
  the serial model with its encoder, circuit and head replaced by one hidden
  layer, ``h`` chosen to match.
* ``ParallelHybridClassifier`` → its classical branch plus a head,
  ``Linear(n_in → w) → ReLU → Linear(w → w) → ReLU → Linear(w → 1)``, the
  branch widened from ``classical_hidden_dim`` to the ``w`` that matches.
* ``FullyQuantumClassifier`` → the serial control,
  ``Linear(n_in → h) → tanh → Linear(h → 1)`` on the model's own
  ``n_input_features`` (``n_qubits``, or up to ``2**n_qubits`` under amplitude
  encoding).  The circuit is the whole model and, as in the serial hybrid, the
  only path from input to logit, so one hidden layer replaces it.  The model
  has no dropout, so the control has ``dropout_p=0``.

The counts, in parameters, as functions of the width (each ``Linear(a → b)``
holds ``a·b`` weights and ``b`` biases)::

    one hidden layer:  count(h) = (n_in·h + h) + (h + 1)
                                = (n_in + 2) h + 1
    parallel:          count(w) = (n_in·w + w) + (w² + w) + (w + 1)
                                = w² + (n_in + 3) w + 1

Both increase strictly with the width.  The rule picks, for the target ``T``
(the live count), the width ``h ≥ 1`` minimising ``|count(h) − T|``, the
smaller on a tie.  For one hidden layer that is
``h = max(1, ⌈u − 1/2⌉)`` with ``u = (T − 1)/(n_in + 2)``: ``u`` is the real
width whose count is exactly ``T``, ``count`` is linear in ``h``, so the
closest integer width is ``u`` rounded to the nearest integer, halves down,
which is ``⌈u − 1/2⌉``.  The code finds the same width for either shape
without the closed form: it steps up from 1 to the first width at or past
``T``, then keeps whichever of it and the one below is closer.

Widths are integers, so the match is to within half the parameters one more
unit adds: ``(n_in + 2) / 2`` for the serial control, ``(2w + n_in + 4) / 2``
for the parallel one, whenever some width reaches ``T`` (below).  At 30
features, 8 qubits and 2 layers that bound is 5.4% of the serial model's 297
live parameters (305 in total: with the all-qubit readout the 8 last-layer
``ω`` are inert; the control has 289) and 3.4% of the parallel model's 1081
(1089 in total; the control has 1061).  At its defaults (8 qubits, 2 ring
layers, ⟨Z_0⟩) the fully quantum model has 48 parameters, 20 of them live,
and gets a 21-parameter control of width 2.  ``dropout_p`` is carried over
(0 for the fully quantum model), and so is
``init_seed``: a seeded hybrid gets a control seeded with the same seed, so the
pair is reproducible without touching the global torch RNG (#175), and an
unseeded one gets a control drawn from the global RNG as before.  For another
seed, rebuild it: ``ClassicalBaseline(**{**control.get_config(), "init_seed": s})``.

**A target no width reaches.**  Widths start at 1 (``ClassicalBaseline``
refuses 0), and ``count(1)`` is ``n_in + 3`` for one hidden layer and
``n_in + 5`` for the parallel shape.  Below that the closest width is 1: the
control is the smallest of its shape, larger than the model by
``count(1) − T``.  That is within half a step, ``(count(2) − count(1))/2``,
for ``T ≥ (n_in + 4)/2`` and beyond it below, for either shape
(``n_in + 3 − (n_in + 2)/2 = n_in + 5 − (n_in + 6)/2 = (n_in + 4)/2``).  The
fully quantum model lands here often: under ``entangler="hardware_efficient"``
its whole count is ``n_layers · n_qubits``, and at 4 qubits and 1 layer one
of those 4 angles is live, against a 7-parameter control.  So does a serial
hybrid without its encoder: with ``use_classical_encoder=False``,
``readout="first"`` and one ``hardware_efficient`` layer it has 3 live
parameters (that angle and its ``Linear(1 → 1)`` head) on ``n_qubits`` inputs,
below ``(n_qubits + 4)/2`` from 3 qubits on.  A parallel model with a
classical branch never does: at ``classical_hidden_dim ≥ 1`` its branch and
head alone hold at least ``(n_in + 1) + 2 + 3 = n_in + 6`` parameters
(``classical_hidden_dim = 1``, one readout), more than
``count(1) = n_in + 5``.  ``classical_hidden_dim=0``, which the model accepts,
leaves no branch: without encoder, with ``readout="first"`` and one
``hardware_efficient`` layer it then has the serial model's 3 live parameters,
below ``(n_qubits + 4)/2`` from 3 qubits on as well.  A smaller control would
need another shape, such as :class:`~hqnn_forge.models.LinearClassifier`
(``n_in + 1`` parameters); the control keeps its shape instead, and
``control.count_parameters()`` minus the live count says how many parameters
it has beyond the model's.

:func:`classical_baseline` warns (``RuntimeWarning``) when that excess is more
than half a width step, ``2 (count(h) − T) > count(h + 1) − count(h)`` in
integers, naming both counts and ``count(1)`` (#930).  Only width 1 can meet
it.  A wider control above ``T`` was kept because ``count(h) − T < (count(h) −
count(h − 1))/2``, and the step never shrinks with the width (constant
``n_in + 2`` for one hidden layer, ``2h + n_in + 4`` for the parallel shape); a
control below ``T`` exceeds nothing.  At width 1 it holds exactly for
``T < (n_in + 4)/2``, the threshold above.  ``run_benchmark`` records both
counts per dataset (``n_live_parameters``), so its CSV shows the excess too.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    # Type-only: hqnn_forge.models imports hqnn_forge.utils.
    from hqnn_forge.models import ClassicalBaseline


def classical_baseline(model: nn.Module) -> ClassicalBaseline:
    """
    Untrained classical control for ``model``, matched in parameter count.

    See "Matched capacity" above for the architecture and the matching rule.
    Train it on the same data with the same recipe as ``model``; its score is
    the classical reference ``model``'s has to beat.

    Parameters
    ----------
    model:
        A ``HybridBinaryClassifier``, ``ParallelHybridClassifier`` or
        ``FullyQuantumClassifier``.

    Returns
    -------
    ClassicalBaseline
        With ``count_parameters()`` the closest a width can get to ``model``'s
        live count, ``model.count_parameters() -
        circuit_summary(model).n_inert_params``: within half a width step of
        it, unless the live count is below the smallest control's, where the
        control has width 1 (see "A target no width reaches" above).  It takes
        ``model``'s ``n_input_features``, ``dropout_p`` (0 for
        ``FullyQuantumClassifier``, which has no dropout) and ``init_seed``.

    Warns
    -----
    RuntimeWarning
        When the control is more than half a width step larger than the live
        count, which happens exactly for a live count below
        ``(n_input_features + 4)/2``: the comparison is then against a model
        with that many more parameters, and the warning names both counts and
        the smallest control's.

    Raises
    ------
    TypeError
        If ``model`` is none of these three binary classifiers.
    """
    # Imported here: hqnn_forge.models and hqnn_forge.diagnostics import
    # hqnn_forge.utils.
    from hqnn_forge.diagnostics import circuit_summary
    from hqnn_forge.models import (
        ClassicalBaseline,
        FullyQuantumClassifier,
        HybridBinaryClassifier,
        ParallelHybridClassifier,
    )
    from hqnn_forge.models.classical_baseline import mlp_parameter_count

    if isinstance(model, ParallelHybridClassifier):

        def shape(width: int) -> list[int]:
            return [width, width]

        activation = "relu"
    elif isinstance(model, HybridBinaryClassifier | FullyQuantumClassifier):

        def shape(width: int) -> list[int]:
            return [width]

        activation = "tanh"
    else:
        raise TypeError(
            f"classical_baseline expects a HybridBinaryClassifier, "
            f"ParallelHybridClassifier or FullyQuantumClassifier; got {type(model).__name__}."
        )

    config = model.get_config()
    n_in = config["n_input_features"]
    # FullyQuantumClassifier has no dropout, and no dropout_p in its config.
    dropout_p = 0.0 if isinstance(model, FullyQuantumClassifier) else config["dropout_p"]
    # Matched on the live count (#234): a weight that can never move the output
    # adds no capacity for the control to match.
    target = model.count_parameters() - circuit_summary(model).n_inert_params

    def count(width: int) -> int:
        return mlp_parameter_count(n_in, shape(width))

    # count is increasing in width: step up to the first width at or past the
    # target, then keep whichever of it and the one below is closer (the
    # smaller on a tie, so the control is never the larger model by choice).
    # A target below count(1) never enters the loop and keeps width 1, the
    # closest there is ("A target no width reaches" above).
    width = 1
    while count(width) < target:
        width += 1
    if width > 1 and target - count(width - 1) <= count(width) - target:
        width -= 1
    control = ClassicalBaseline(
        n_in,
        shape(width),
        activation=activation,
        dropout_p=dropout_p,
        init_seed=config["init_seed"],
    )
    # More than half a step larger, in integers (#930).  Only width 1 can be
    # ("A target no width reaches" above), and there exactly for T < (n_in + 4)/2.
    excess = control.count_parameters() - target
    step = count(width + 1) - count(width)
    if 2 * excess > step:
        name = "one-hidden-layer" if len(shape(1)) == 1 else "two-hidden-layer"
        warnings.warn(
            f"classical_baseline built a control with {control.count_parameters()} parameters "
            f"against {type(model).__name__}'s {target} live ones, {excess} more, beyond half "
            f"a width step ({step / 2:g}). The smallest {name} control has {count(1)} "
            f"(width 1), and none comes within half a step of a live count below "
            f"(n_input_features + 4)/2 = {(n_in + 4) / 2:g}; compare the two counts "
            f"when reading the comparison.",
            RuntimeWarning,
            stacklevel=2,
        )
    return control


@contextmanager
def disable_quantum_layer(model: nn.Module, fill: float = 0.0) -> Iterator[nn.Module]:
    """
    Replace ``model.quantum_layer``'s output with the constant ``fill``.

    Inside the block the layer returns a tensor of shape
    ``(*batch_dims, n_outputs)`` filled with ``fill``, in the input's dtype and
    device, without running the circuit.  ``n_outputs`` is the layer's readout
    width -- ``n_qubits`` for ``readout="all"``, 1 for ``readout="first"`` -- so
    the head downstream sees the width it was built for.  The output therefore
    carries no gradient to the quantum weights or to anything upstream of it.  The
    original ``forward`` is restored on exit, including when the block raises.

    Training inside the block is allowed and trains only the parameters that
    still influence the loss.

    Parameters
    ----------
    model:
        A hybrid classifier with a ``quantum_layer`` attribute whose layer has
        ``n_qubits``.
    fill:
        Constant output per qubit.  Must lie in [-1, 1], the range of a Pauli-Z
        expectation.  Default: 0.0.

    Yields
    ------
    nn.Module
        The disabled quantum layer.

    Raises
    ------
    TypeError
        If ``model`` has no suitable ``quantum_layer``.
    ValueError
        If ``fill`` is outside [-1, 1], or, inside the block, if the layer is
        called with an input whose last dimension is not ``n_qubits``.
    RuntimeError
        If the layer's ``forward`` is already replaced (nested use on the same
        model, including inside :func:`permute_quantum_layer`).
    """
    if not -1.0 <= fill <= 1.0:
        raise ValueError(f"fill must lie in [-1, 1], the range of <Z>; got {fill}.")

    def constant(layer: nn.Module, n_qubits: int, n_outputs: int) -> Forward:
        def constant_forward(x: torch.Tensor) -> torch.Tensor:
            # The encoding layers reject an input whose width is not n_qubits; the
            # replacement has to reject it too, or an ablated run silently returns
            # numbers for input the full model refuses.
            if x.shape[-1] != n_qubits:
                raise ValueError(
                    f"Input feature dimension {x.shape[-1]} does not match n_qubits={n_qubits}."
                )
            return torch.full((*x.shape[:-1], n_outputs), fill, dtype=x.dtype, device=x.device)

        return constant_forward

    with _replace_forward(model, "disable_quantum_layer", constant) as layer:
        yield layer


@contextmanager
def permute_quantum_layer(
    model: nn.Module, generator: torch.Generator | None = None
) -> Iterator[nn.Module]:
    """
    Shuffle ``model.quantum_layer``'s output across the batch.

    The permutation null of feature-importance work.  Inside the block the
    circuit still runs, and its ``(batch, n_outputs)`` output is returned with
    the rows permuted: every sample receives some other sample's quantum
    readout.  The readouts keep their distribution -- the same rows, the same
    spread -- and lose only their correspondence to the input, so the head
    sees in-distribution values that carry no information about *this*
    sample.  :func:`disable_quantum_layer` removes both at once: the
    correspondence and all variance.  A model that scores the same under both
    nulls depends on the readout's scale, not its content; one that recovers
    under the permutation needs something non-constant in those slots.

    Unlike the constant null, this one is meaningful for
    ``HybridBinaryClassifier``: a permuted serial model is not a constant
    predictor.  Each forward pass draws a fresh permutation of its batch, so
    score a validation set in one batch, or accept that the null is drawn per
    batch.

    The permuted output is detached: no gradient reaches the quantum weights
    or anything upstream of the layer.  The original ``forward`` is restored
    on exit, including when the block raises.

    Parameters
    ----------
    model:
        A hybrid classifier with a ``quantum_layer`` attribute whose layer has
        ``n_qubits``.
    generator:
        Source of the permutations.  Pass a seeded one: the ablated score is a
        random variable, and without a seed it cannot be reproduced.  ``None``
        draws from the global torch RNG.

    Yields
    ------
    nn.Module
        The permuted quantum layer.

    Warns
    -----
    RuntimeWarning
        When a forward pass leaves the output unchanged: a batch of one sample
        (or an unbatched input), or a draw of the identity permutation.  The
        "ablated" output is then the real one, and a score computed from it
        says nothing about the null.

    Raises
    ------
    TypeError
        If ``model`` has no suitable ``quantum_layer``.
    RuntimeError
        If the layer's ``forward`` is already replaced (nested use on the same
        model, including inside :func:`disable_quantum_layer`).
    """

    def permuted(layer: nn.Module, n_qubits: int, n_outputs: int) -> Forward:
        # Looked up on the class: the instance attribute is about to shadow it.
        real_forward = type(layer).forward.__get__(layer)

        def permuted_forward(x: torch.Tensor) -> torch.Tensor:
            out = real_forward(x).detach()
            batch = out.shape[0] if out.ndim > 1 else 1
            perm = torch.randperm(batch, generator=generator)
            if batch < 2 or torch.equal(perm, torch.arange(batch)):
                warnings.warn(
                    f"permute_quantum_layer left a batch of {batch} unchanged "
                    f"({'one sample has nothing to swap with' if batch < 2 else 'the identity permutation was drawn'}); "
                    f"the ablated output is the real one for this forward pass.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return out if out.ndim < 2 else out[perm.to(out.device)]

        return permuted_forward

    with _replace_forward(model, "permute_quantum_layer", permuted) as layer:
        yield layer


Forward = Callable[[torch.Tensor], torch.Tensor]


@contextmanager
def _replace_forward(
    model: nn.Module, caller: str, make_forward: Callable[[nn.Module, int, int], Forward]
) -> Iterator[nn.Module]:
    """
    Shadow ``model.quantum_layer.forward`` with ``make_forward(layer, n_qubits,
    n_outputs)`` for the block, and restore it on exit.

    The two ablations share this, so they check the model, refuse nesting and
    restore ``forward`` identically.
    """
    layer = getattr(model, "quantum_layer", None)
    n_qubits = getattr(layer, "n_qubits", None)
    if not isinstance(layer, nn.Module) or not isinstance(n_qubits, int):
        raise TypeError(
            f"{caller} expects a model with a quantum_layer attribute; got {type(model).__name__}."
        )
    # The readout decides how wide the layer's output is, and the head is built
    # for that width; filling n_qubits wide would break readout="first".
    n_outputs = getattr(layer, "n_outputs", None)
    if not isinstance(n_outputs, int):
        n_outputs = n_qubits
    if "forward" in vars(layer):
        raise RuntimeError(
            f"{type(layer).__name__}.forward is already overridden on this instance; "
            f"{caller} cannot be nested with itself or with the other ablation."
        )

    # nn.Module.__call__ dispatches to self.forward, so an instance attribute
    # shadows the class method for this layer only.
    layer.forward = make_forward(layer, n_qubits, n_outputs)  # type: ignore[method-assign]
    try:
        yield layer
    finally:
        del layer.forward
