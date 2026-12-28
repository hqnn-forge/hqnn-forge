"""
hqnn_forge.rydberg.register
===========================
The positions of a neutral-atom array and what follows from them alone: the
pairwise van der Waals couplings and the blockade radius.

Units are those of ``docs/rydberg-model.md``: ħ = 1, lengths in µm, angular
frequencies in rad/µs, so ``C6`` is in rad/µs · µm⁶.

One register serves both ways of using the array:

* the analog model (:func:`~hqnn_forge.rydberg.rydberg_hamiltonian`) takes the
  continuous couplings ``V_ij = C6 / |r_i − r_j|⁶`` from
  :meth:`AtomRegister.interaction_matrix`;
* a gate-based entangler connects the pairs closer than the blockade radius
  ``R_b = (C6/Ω)^(1/6)`` (:meth:`AtomRegister.blockade_radius`).  Since
  ``V_ij > Ω`` exactly when ``|r_i − r_j| < R_b``, that unit-disk graph is the
  set of pairs with ``V_ij > Ω``: the two views are the same geometry.  A
  pair at exactly ``R_b`` has ``V_ij = Ω`` and lies on the boundary of the
  graph.  The convention is strict: it is **not** an edge
  (:meth:`AtomRegister.interaction_graph`), since ``V_ij > Ω`` is what makes
  the doubly excited state blockaded.  :meth:`AtomRegister.blockade_triangles`
  lists the triples pairwise inside ``R_b``, and
  :func:`hqnn_forge.circuits.blockade_schedule` schedules gates on both.

A register holds positions and nothing else.  The atomic species (``C6``) and
the drive (Ω) are arguments of the methods that need them.

References
----------
* Saffman, Walker & Mølmer (2010) "Quantum information with Rydberg atoms",
  Reviews of Modern Physics 82, 2313.
* Bernien et al. (2017) "Probing many-body dynamics on a 51-atom quantum
  simulator", Nature 551, 579–584.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch.autograd import forward_ad

if TYPE_CHECKING:
    # Only for the annotation: feature_map imports this module.
    from hqnn_forge.rydberg.feature_map import DeviceLimits

__all__ = ["AtomRegister"]


def _shown(value: Any) -> str:
    """
    ``repr(value)`` for an error message, or the length of an ``int`` too long for it.

    Python refuses to write an ``int`` of more than
    ``sys.get_int_max_str_digits()`` digits (4300 by default) as text, with a
    ``ValueError`` of its own that names no argument; such an ``int`` is shown
    as ``an int of 5001 digits`` (``10**5000``), or ``a negative int of …``.
    The count is exact: with ``b`` the bit length of ``|n|``, the number of
    digits is ``k`` or ``k + 1`` for ``k = ⌊b log10 2⌋``, and ``k + 1``
    exactly when ``|n| >= 10^k``.
    """
    try:
        return repr(value)
    except ValueError:
        if not isinstance(value, numbers.Integral):
            return f"a {type(value).__name__} too long to write out"
        number = int(value)
        magnitude = abs(number)
        k = int(magnitude.bit_length() * math.log10(2))
        digits = k + 1 if magnitude >= 10**k else k
        return f"{'a negative' if number < 0 else 'an'} int of {digits} digits"


def _refuse_tensor_or_array(
    value: Any, name: str, requirement: str, check: Callable[[Any, str], float]
) -> None:
    """
    A ``ValueError`` naming the argument if ``value`` is a tensor or NumPy array.

    The scalar arguments of the package take numbers only (#530, #527): a
    Python or NumPy scalar, never a tensor or an array.  ``float()`` would
    read a one-element tensor and drop its graph without a word, so one is
    refused whatever its shape.  For one element the message names
    ``.item()``, but only when the value ``.item()`` returns passes ``check``,
    so that a ``tensor(nan)`` is not sent on to a second refusal; for more
    than one it names the shape.  ``requirement`` is what ``check`` asks
    for, without its article (``"finite number > 0"``).
    """
    if not isinstance(value, (torch.Tensor, np.ndarray)):
        return
    kind = "tensor" if isinstance(value, torch.Tensor) else "NumPy array"
    if math.prod(value.shape) == 1:
        message = f"{name} must be a {requirement}, not a {kind}; got {value!r}."
        try:
            check(value.item(), name)
        except (ValueError, RuntimeError):  # RuntimeError: a meta tensor has no value
            raise ValueError(message) from None
        raise ValueError(
            f"{message} Pass {name}.item() to use its value: no derivative with "
            f"respect to {name} is taken."
        )
    raise ValueError(
        f"{name} must be a single {requirement}, not a {kind} of shape {tuple(value.shape)}."
    )


def _finite_number(value: Any, name: str, *, positive: bool = False) -> float:
    """
    ``value`` as a float, or a ``ValueError`` naming the argument.

    A Python or NumPy real number (``numbers.Real``), not a ``bool``.  An
    ``int`` beyond the ``float64`` range (``|value| >= 2^1024 − 2^970``, which
    rounds to ``2^1024``, so ``float()`` raises ``OverflowError``) is not a
    finite number and is refused as an infinity is; one too long to write out
    is named by its number of digits (:func:`_shown`).  A tensor or a NumPy
    array is not a number, whatever its shape: it is refused saying so, with
    ``.item()`` named for a single acceptable element
    (:func:`_refuse_tensor_or_array`).
    """
    requirement = "finite number > 0" if positive else "finite number"
    _refuse_tensor_or_array(
        value,
        name,
        requirement,
        lambda item, label: _finite_number(item, label, positive=positive),
    )
    number = math.nan
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an int beyond the float range
            number = math.inf
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name} must be a {requirement}; got {_shown(value)}.")
    return number


def _positive_integer(value: Any, name: str, *, or_none: bool = False) -> int:
    """
    ``value`` as an ``int >= 1``, or a ``ValueError`` naming the argument.

    A Python or NumPy integer (``numbers.Integral``), not a ``bool``.  The one
    rule for every count of the package (atoms, rows, solver steps, features,
    shots, chunk sizes); ``or_none`` only adds "or None" to the message, for a
    count whose caller takes ``None`` before calling this.  It has no upper
    bound: a count is bounded where it is used, if at all (#868, #884), by
    :func:`_index_count`, :func:`_held_count` or
    ``hqnn_forge.rydberg.lindblad._solver_steps``.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        suffix = " or None" if or_none else ""
        raise ValueError(f"{name} must be an integer >= 1{suffix}; got {_shown(value)}.")
    return int(value)


#: The largest count up to which every integer is exact in ``float64`` (#868):
#: the count itself and its indices ``0, …, count − 1``.  Every integer up to
#: ``2^53`` is a ``float64`` and ``2^53 + 1`` is not: it rounds to ``2^53``.
#: :meth:`AtomRegister.chain` and :meth:`~AtomRegister.ring` number the atoms
#: with ``torch.arange(n, dtype=torch.float64)``, which computes its length
#: from ``n`` and its values in ``float64``.  ``n = 2^53 + 1`` gives one atom
#: too few: ``torch.arange(2**53 - 2, 2**53 + 1, dtype=torch.float64)`` has 2
#: elements, not 3.  From ``n = 2^53 + 2`` two atoms share an index:
#: ``torch.arange(2**53 - 1, 2**53 + 2, dtype=torch.float64)`` is
#: ``[2^53 − 1, 2^53, 2^53]``.  :meth:`~AtomRegister.grid` numbers its columns
#: and its rows the same way, ``torch.arange(cols, dtype=torch.float64)`` and
#: ``torch.arange(rows, dtype=torch.float64)``, so the bound holds for ``rows``
#: and ``cols`` each, and ``grid(1, n, a)`` stays ``chain(n, a)``.
_MOST_INDICES = 2**53

#: The largest byte count of a tensor torch holds (#868, #884).  Torch counts a
#: tensor's bytes, its elements times the bytes of each, in ``int64`` and
#: refuses a size whose count overflows (``RuntimeError: Storage size
#: calculation overflowed``), on CPU and on the meta device alike, so a tensor
#: whose first dimension is a count ``n`` and whose other dimensions hold ``b``
#: bytes holds at most ``n = (2^63 − 1) // b``.  Measured on torch 2.15.0 and
#: on 2.3.0, the lowest floor.  A size torch holds can still be too large to
#: allocate, which torch refuses stating the bytes.
_MOST_BYTES = 2**63 - 1

#: The most atoms whose positions torch holds: an ``(n, 2)`` ``float64`` tensor
#: has ``16 n`` bytes, and torch refuses a size whose byte count overflows
#: ``int64`` (:data:`_MOST_BYTES`), so
#: ``n <= (2^63 − 1) // 16 = 2^59 − 1``.  Only ``grid`` reaches it, with
#: ``rows · cols`` atoms; ``chain`` and ``ring`` stop at :data:`_MOST_INDICES`.
#: ``grid`` never passes ``rows · cols`` to ``torch.arange``, whose length is
#: computed in ``float64`` for ``int64`` too: ``torch.arange(2**59 - 1)`` has
#: ``2^59`` elements, ``torch.arange(2**53 + 1)`` has ``2^53``.
_MOST_POSITIONS = _MOST_BYTES // 16


def _held_count(
    count: int, value: Any, name: str, row_bytes: int, rows: str, *, holder: str = "torch holds"
) -> int:
    """
    ``count``, or a ``ValueError`` naming it if torch cannot hold that many rows.

    ``count`` is ``value`` as :func:`_positive_integer` returned it, the first
    dimension of a tensor whose other dimensions hold ``row_bytes`` bytes:
    torch holds at most ``(2^63 − 1) // row_bytes`` such rows
    (:data:`_MOST_BYTES`).  Above it torch fails with an error that names no
    argument: a ``RuntimeError`` where its size calculation overflows
    ``int64``, a ``TypeError`` or ``ValueError`` where the count does not
    convert to one (``2^64``, ``10^30``).  ``rows`` says what a row is and
    which tensor they make, for the message: ``"segments whose (n_segments,
    3) float64 pulse"``.  Each caller sets the bound where its count becomes
    that tensor (#884), as #868 set the atom counts' where they become
    positions: a count that becomes no tensor keeps no upper bound.
    ``holder`` ends the message, naming what holds the rows, for an array
    that is not a torch tensor: NumPy and ``std::vector`` refuse more than
    ``2^63 − 1`` bytes as well, and PennyLane's simulators keep their samples
    in one or the other (``"PennyLane's simulators hold"``, #895).
    """
    most = _MOST_BYTES // row_bytes
    if count > most:
        raise ValueError(
            f"{name} must be at most (2^63 - 1) // {row_bytes} = {most}, the most {rows} "
            f"{holder}; got {_shown(value)}."
        )
    return count


def _index_count(value: Any, name: str) -> int:
    """
    ``value`` as a count of ``chain``, ``ring`` or ``grid``, or a ``ValueError``.

    :func:`_positive_integer`, and at most :data:`_MOST_INDICES` (``2^53``),
    so that the count and every index below it are exact in ``float64``.
    Above it ``chain`` and ``ring`` would build one atom too few
    (``2^53 + 1``) or two atoms with one index, and so one position (from
    ``2^53 + 2``), or torch fails with an error that names no argument: a
    ``RuntimeError`` where its size
    calculation overflows ``int64`` (``2^62``, ``2^63 − 1``), an
    ``OverflowError`` where the count does not convert to one (``2^64``).
    The bound is the constructors' own, set where the count becomes an
    index: the other counts are bounded where they are used, if at all
    (``n_steps`` at ``gamma = 0`` and ``chunk_size`` take any, #884).
    """
    count = _positive_integer(value, name)
    if count > _MOST_INDICES:
        raise ValueError(
            f"{name} must be at most 2^53 = {_MOST_INDICES}, the largest count up to "
            f"which every integer is exact in float64; got {_shown(value)}."
        )
    return count


def _real_tensor(value: Any, name: str, *, detached: bool = False) -> torch.Tensor:
    """
    ``value`` as a ``float64`` tensor, or an error naming the argument.

    A tensor keeps its device and its graph.  Anything else goes through NumPy
    first: ``torch.as_tensor`` reads Python floats as ``float32``, which would
    round a position or a detuning to 7 digits before the conversion to
    ``float64``; NumPy reads them as ``float64``.  The result is a fresh
    ``float64`` copy that shares no memory with the argument, so a read-only
    array (from ``np.broadcast_to``, for example) is converted without torch's
    warning about non-writable arrays, and is never written through.

    NumPy holds an ``int`` beyond ``int64`` and ``uint64`` as a Python object.
    An ``object`` array is converted element by element when every element is
    a real number (``numbers.Real``, not a ``bool``), an ``int`` beyond the
    ``float64`` range to an infinity of its sign, which the caller's
    finiteness check then refuses.

    Raises ``TypeError`` for complex, boolean or other data that is not real
    numbers (``None``, text, other objects), and ``ValueError`` for a ragged
    nesting of sequences, of which NumPy builds no array.

    A tensor on MPS raises ``TypeError`` naming the argument and ``.cpu()``
    (#528): MPS has no ``float64``, and torch's own error for the conversion
    does not say which argument it was.

    A list or tuple holding a tensor that would take a derivative along (one
    that requires grad while grad mode is on, or a dual tensor of forward
    mode) raises ``TypeError`` naming ``torch.stack(...)`` (#527): NumPy
    cannot convert the first and drops the tangent of the second without a
    word.  A list of constant tensors converts as any list does; under
    ``torch.no_grad()`` a tensor that requires grad is a constant.

    ``detached=True`` is for a caller that detaches the result, so that no
    derivative reaches the argument whatever its form (``X`` of the
    encodings' ``detunings``).  There such a list or tuple is read as its
    values, as a tensor is: the refusal above would name a ``torch.stack``
    whose derivative the caller drops too.  Only the tensors of a
    ``torch.func`` transform (``grad``, ``jvp``, ``jacrev``, ``jacfwd``),
    which NumPy cannot read, still raise ``TypeError`` naming
    ``torch.stack(...)``, which the transform can.
    """
    if not isinstance(value, torch.Tensor):
        derivative = isinstance(value, (list, tuple)) and _carries_derivative(
            value, grad_mode=True
        )
        if derivative and not detached:
            raise TypeError(
                f"{name} must be one tensor to keep a derivative, such as torch.stack(...) "
                f"of its elements; got a {type(value).__name__} holding a tensor that "
                f"requires grad or has a forward-mode tangent, which NumPy would convert "
                f"without its derivative."
            )
        try:
            # No graph is recorded either way: a list that carries a derivative
            # reaches this point only with detached=True, and NumPy reads a tensor
            # that requires grad only under no_grad.
            with torch.no_grad():
                array = np.asarray(value)
        except RuntimeError as error:
            if not derivative:
                raise
            raise TypeError(
                f"{name} must be one tensor, such as torch.stack(...) of its elements, "
                f"inside a torch.func transform; got a {type(value).__name__} of the "
                f"transform's tensors, which NumPy cannot read. The result carries no "
                f"derivative with respect to {name} either way."
            ) from error
        except ValueError as error:
            raise ValueError(
                f"{name} must be rectangular, with the same length along each axis; NumPy "
                f"builds no array from it: {error}"
            ) from error
        kind = array.dtype.kind
        if kind in "US":
            raise TypeError(f"{name} must hold real numbers; got text.")
        if kind not in "iufO":  # b(ool), c(omplex), datetimes, structured
            raise TypeError(f"{name} must hold real numbers; got dtype {array.dtype}.")
        floats = (
            _real_elements(array, name)
            if kind == "O"
            else np.array(array, dtype=np.float64, order="C")  # a copy
        )
        return torch.from_numpy(floats)
    if value.is_complex() or value.dtype == torch.bool:
        raise TypeError(f"{name} must hold real numbers; got dtype {value.dtype}.")
    _refuse_mps(value, name)
    return value.to(torch.float64)


def _refuse_mps(value: torch.Tensor, name: str) -> None:
    """
    A ``TypeError`` naming ``name``, ``float64`` and ``.cpu()`` for a tensor on MPS (#528).

    torch's own ``TypeError`` for the conversion to ``float64``, which MPS
    lacks, names no argument.
    """
    if value.device.type == "mps":
        raise TypeError(
            f"{name} must be on a device with float64, in which the Rydberg model is "
            f"computed; got a tensor on {value.device}, and MPS has no float64. Pass "
            f"{name}.cpu() to compute on the CPU."
        )


def _real_elements(array: np.ndarray, name: str) -> np.ndarray:
    """
    The ``float64`` values of an ``object`` array of real numbers, or a ``TypeError``.

    ``float()`` of each element; an ``int`` (or another real) too large for
    ``float64`` becomes ``±inf`` by its sign, so that it is refused as not
    finite rather than as not a number.
    """
    values = []
    for item in array.flat:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            what = (
                type(item).__name__
                if array.ndim == 0
                else f"an element of type {type(item).__name__}"
            )
            raise TypeError(f"{name} must hold real numbers; got {what}.")
        try:
            values.append(float(item))
        except OverflowError:  # an int beyond the float range
            # numbers.Real declares no comparison with int to mypy; an int or a
            # Fraction has one.
            values.append(math.inf if cast(Any, item) > 0 else -math.inf)
    return np.array(values, dtype=np.float64).reshape(array.shape)  # C order, as .flat


def _carries_derivative(value: Any, *, grad_mode: bool = False) -> bool:
    """
    Whether ``value``, or a tensor in a list or tuple of it, would take a derivative along.

    A tensor that requires grad does for reverse mode (``backward``,
    ``torch.func.grad``, ``jacrev``), whatever the grad mode the register is
    built under; with ``grad_mode=True`` only while grad mode is on, where an
    operation on it would record a graph (for a value used at once, not
    stored, like ``omega`` and ``delta``).  A dual tensor of forward mode does
    not require grad, and ``.detach()`` strips its tangent, so it is
    recognised by its tangent:
    ``unpack_dual`` returns one for a ``torch.autograd.forward_ad.make_dual``
    tensor and for the inputs of ``torch.func.jvp`` and ``jacfwd``, and ``None``
    for any other tensor, also outside a dual level.  Lists and tuples are
    walked, since a container of tensors that require grad is converted
    without a graph under ``torch.no_grad()`` or ``torch.inference_mode()``.
    """
    if isinstance(value, torch.Tensor):
        reverse = value.requires_grad and (torch.is_grad_enabled() or not grad_mode)
        return reverse or forward_ad.unpack_dual(value).tangent is not None
    if isinstance(value, (list, tuple)):
        return any(_carries_derivative(item, grad_mode=grad_mode) for item in value)
    return False


class AtomRegister:
    """
    The positions of the atoms of an array, in µm, in a plane.

    Atoms are counted from 0 in the order of the rows of ``positions``.  That
    order is the order of everything derived from the register: row and column
    ``i`` of :meth:`interaction_matrix`, and tensor factor (PennyLane wire)
    ``i`` of :func:`~hqnn_forge.rydberg.rydberg_hamiltonian`.

    Parameters
    ----------
    positions:
        Shape ``(n_atoms, 2)``, one ``(x, y)`` row per atom, in µm.  Any
        real-valued array-like; it is copied and stored as ``float64``.  The
        positions are constants: the copy carries no graph, so a tensor that
        requires grad, a dual tensor of forward mode (``torch.func.jvp``,
        ``jacfwd``, ``torch.autograd.forward_ad``), or a list or tuple
        holding either, is refused instead of losing its derivative
        unnoticed, whatever the grad mode.

    Raises
    ------
    TypeError
        If ``positions`` is complex or boolean, holds something other than
        real numbers (``None``, text, other objects), or is a tensor on MPS,
        which has no ``float64``: pass ``positions.cpu()``.
    ValueError
        If ``positions`` is ragged (rows of different lengths), does not have
        shape ``(n_atoms, 2)`` with at least one atom, carries a derivative
        (a tensor, or a list or tuple of tensors, that requires grad or has a
        forward-mode tangent), holds a NaN or an infinity (an ``int`` beyond
        the ``float64`` range counts as one), or places two atoms at the same
        point (their coupling ``C6 / 0`` would be infinite).

    Notes
    -----
    Only exact duplicates are refused.  How close two atoms may sensibly be is
    a statement about the atom, not the geometry: the ``C6 / r⁶`` form is a
    long-distance one, and ``docs/rydberg-model.md`` does not use it below
    4 µm.  The register has no upper limit on the number of atoms; the dense
    Hamiltonian has (:data:`~hqnn_forge.rydberg.MAX_ATOMS`).  :meth:`chain`
    and :meth:`ring` build at most ``2^53`` atoms, and :meth:`grid` at most
    ``2^53`` rows and columns: the largest count up to which every integer
    is exact in ``float64``.  :meth:`grid` builds at most ``2^59 − 1`` atoms in all, the
    most whose ``float64`` positions torch holds.  What a device
    allows, a smallest spacing and a region, is reported on request by
    :meth:`device_violations` and never refused here.

    Examples
    --------
    >>> register = AtomRegister.chain(3, spacing=5.0)
    >>> register.positions.tolist()
    [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]
    >>> v = register.interaction_matrix(c6=15625.0)  # V = C6 / 5^6 = 1
    >>> v[0, 1].item(), v[0, 2].item()
    (1.0, 0.015625)
    """

    def __init__(self, positions: Any) -> None:
        # Asked of the argument, before any conversion: under torch.no_grad() the
        # conversion of another dtype, or of a list of tensors, returns a tensor that no
        # longer requires grad, and .detach() strips a forward-mode tangent (#531).
        if _carries_derivative(positions):
            raise ValueError(
                "positions must not require grad or carry a forward-mode tangent "
                "(torch.func.jvp, jacfwd, forward_ad): the register stores them as constants, "
                "so no derivative would reach them. Pass detached values, such as "
                "positions.detach(), to use them."
            )
        tensor = _real_tensor(positions, "positions")
        if tensor.ndim != 2 or tensor.shape[1] != 2:
            raise ValueError(
                f"positions must have shape (n_atoms, 2), one (x, y) row per atom in µm; "
                f"got shape {tuple(tensor.shape)}."
            )
        if tensor.shape[0] < 1:
            raise ValueError("positions must hold at least one atom; got shape (0, 2).")
        tensor = tensor.detach().to(device="cpu", dtype=torch.float64, copy=True)
        finite = torch.isfinite(tensor).all(dim=1)
        if not bool(finite.all()):
            atom = int((~finite).nonzero()[0, 0])
            raise ValueError(
                f"positions must be finite; atom {atom} is at {tuple(tensor[atom].tolist())}."
            )
        same = (tensor[:, None, :] == tensor[None, :, :]).all(dim=-1)
        duplicates = torch.triu(same, diagonal=1).nonzero()
        if len(duplicates):
            i, j = (int(k) for k in duplicates[0])
            raise ValueError(
                f"positions must not repeat: atoms {i} and {j} are both at "
                f"{tuple(tensor[i].tolist())}."
            )
        self._positions = tensor

    @classmethod
    def chain(cls, n_atoms: int, spacing: float) -> AtomRegister:
        """
        An open chain: atom ``i`` at ``r_i = (i · spacing, 0)``.

        This is the geometry of ``docs/rydberg-model.md``.  Atoms ``i`` and
        ``j`` are ``|i − j| · spacing`` apart, so with ``V = C6 / spacing⁶``
        the nearest-neighbour coupling, ``V_ij = V / |i − j|⁶``.

        Parameters
        ----------
        n_atoms:
            Number of atoms, at least 1 and at most ``2^53`` (class Notes).
        spacing:
            Distance between neighbouring atoms in µm, finite and positive.

        Raises
        ------
        ValueError
            If ``n_atoms`` is not an integer ``>= 1``, is above ``2^53``, or
            ``spacing`` is not a finite number ``> 0`` (a tensor or NumPy array
            is not a number).
        """
        n = _index_count(n_atoms, "n_atoms")
        a = _finite_number(spacing, "spacing", positive=True)
        x = torch.arange(n, dtype=torch.float64) * a
        return cls(torch.stack([x, torch.zeros_like(x)], dim=1))

    @classmethod
    def ring(cls, n_atoms: int, spacing: float) -> AtomRegister:
        """
        A closed ring: the corners of a regular polygon of side ``spacing``.

        Atom ``i`` sits at ``R · (cos θ_i, sin θ_i)`` with ``θ_i = 2π i / n``,
        counterclockwise from the positive x axis around the origin.  Two
        atoms ``k`` steps apart around the ring subtend the angle ``2π k / n``
        and are the chord ``2 R sin(π k / n)`` apart.  Setting the ``k = 1``
        chord to ``spacing`` fixes the radius::

            R = spacing / (2 sin(π / n))

        so every atom has both ring neighbours at ``spacing``, including atoms
        ``n − 1`` and ``0``.  For ``n = 2`` this is two atoms ``spacing``
        apart (``R = spacing / 2``).  For ``n = 1`` there is no chord and the
        formula has no finite value; the single atom is placed at the origin.

        Parameters
        ----------
        n_atoms:
            Number of atoms, at least 1 and at most ``2^53`` (class Notes).
        spacing:
            Distance between neighbouring atoms in µm (the chord, not the
            arc), finite and positive.

        Raises
        ------
        ValueError
            If ``n_atoms`` is not an integer ``>= 1``, is above ``2^53``, or
            ``spacing`` is not a finite number ``> 0`` (a tensor or NumPy array
            is not a number).
        """
        n = _index_count(n_atoms, "n_atoms")
        a = _finite_number(spacing, "spacing", positive=True)
        if n == 1:
            return cls(torch.zeros(1, 2, dtype=torch.float64))
        radius = a / (2 * math.sin(math.pi / n))
        theta = 2 * math.pi * torch.arange(n, dtype=torch.float64) / n
        return cls(radius * torch.stack([torch.cos(theta), torch.sin(theta)], dim=1))

    @classmethod
    def grid(cls, rows: int, cols: int, spacing: float) -> AtomRegister:
        """
        A rectangular grid of ``rows × cols`` atoms on a square lattice of side ``spacing``.

        Atoms are counted row-major: atom ``k = r · cols + c``, for row
        ``0 <= r < rows`` and column ``0 <= c < cols``, sits at::

            r_k = (c · spacing, r · spacing)

        so row 0 runs along the positive x axis from the origin, atoms
        ``0, …, cols − 1``, and each further row lies one ``spacing`` higher
        in y.  Atoms ``k`` and ``l`` with ``(r, c) = divmod(k, cols)`` are
        ``spacing · √(Δr² + Δc²)`` apart, so with ``V = C6 / spacing⁶`` the
        nearest-neighbour coupling,

        ::

            V_kl = V / (Δr² + Δc²)³

        Each atom has its nearest neighbours (``V``) left, right, above and
        below: ``k ± 1`` in the same row and ``k ± cols``; two at a corner,
        three on an edge, four inside.  The next-nearest are the diagonals at
        ``√2 · spacing``, with ``V / 8``.  ``grid(1, n, a)`` is
        :meth:`chain` ``(n, a)``.

        Parameters
        ----------
        rows, cols:
            Number of rows and of columns, each at least 1 and at most
            ``2^53``, with at most ``2^59 − 1`` atoms ``rows · cols`` (class
            Notes).
        spacing:
            Distance between neighbouring atoms of a row or of a column in
            µm, finite and positive.

        Raises
        ------
        ValueError
            If ``rows`` or ``cols`` is not an integer ``>= 1`` or is above
            ``2^53``, ``rows · cols`` is above ``2^59 − 1``, or ``spacing`` is
            not a finite number ``> 0`` (a tensor or NumPy array is not a
            number).

        Examples
        --------
        >>> AtomRegister.grid(2, 2, spacing=5.0).positions.tolist()
        [[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]]
        """
        n_rows = _index_count(rows, "rows")
        n_cols = _index_count(cols, "cols")
        if n_rows * n_cols > _MOST_POSITIONS:
            raise ValueError(
                f"rows * cols must be at most 2^59 - 1 = {_MOST_POSITIONS}, the most atoms "
                f"whose float64 positions torch holds; got rows={_shown(rows)}, "
                f"cols={_shown(cols)} ({n_rows * n_cols} atoms)."
            )
        a = _finite_number(spacing, "spacing", positive=True)
        # Each axis numbered on its own, never the atoms: torch.arange computes its
        # length in float64 for int64 too, so torch.arange(rows * cols) has 2^59
        # elements at rows * cols = 2^59 - 1 and 2^53 at 2^53 + 1 (#868).
        c = torch.arange(n_cols, dtype=torch.float64) * a
        r = torch.arange(n_rows, dtype=torch.float64) * a
        y, x = torch.meshgrid(r, c, indexing="ij")
        return cls(torch.stack([x.reshape(-1), y.reshape(-1)], dim=1))

    @property
    def positions(self) -> torch.Tensor:
        """A copy of the positions: ``float64``, shape ``(n_atoms, 2)``, in µm."""
        return self._positions.clone()

    @property
    def n_atoms(self) -> int:
        """Number of atoms."""
        return self._positions.shape[0]

    def interaction_matrix(self, c6: float) -> torch.Tensor:
        """
        The van der Waals couplings ``V_ij = C6 / |r_i − r_j|⁶`` of every pair.

        With ``d_ij = r_i − r_j`` the squared distance is
        ``|d_ij|² = d_ij,x² + d_ij,y²``, and ``|d_ij|⁶ = (|d_ij|²)³``, which is
        how it is computed (no square root).  ``d_ij = −d_ji`` enters only
        squared, so the matrix is symmetric exactly, not just to rounding.  The
        diagonal is set to 0: an atom does not interact with itself, and the
        Hamiltonian sums over pairs ``i < j`` only.

        Parameters
        ----------
        c6:
            The ``C6`` coefficient in rad/µs · µm⁶.  Positive is repulsive
            (it raises the energy of a doubly excited pair), as for
            :data:`~hqnn_forge.rydberg.DEFAULT_C6`; the sign is kept.

        Returns
        -------
        torch.Tensor
            Shape ``(n_atoms, n_atoms)``, ``float64``, in rad/µs: entry
            ``[i, j]`` couples atoms ``i`` and ``j``.

        Raises
        ------
        ValueError
            If ``c6`` is not a finite number (a tensor or NumPy array is not
            one: a number is expected, ``c6.item()`` for one element), or a
            coupling is not finite because two atoms are too close for
            ``float64``.
        """
        c6 = _finite_number(c6, "c6")
        difference = self._positions[:, None, :] - self._positions[None, :, :]
        squared = (difference**2).sum(dim=-1)
        diagonal = torch.eye(self.n_atoms, dtype=torch.bool)
        # 1 on the diagonal in place of 0, so that no 0/0 is formed there.
        v = (c6 / squared.masked_fill(diagonal, 1.0) ** 3).masked_fill(diagonal, 0.0)
        if not bool(torch.isfinite(v).all()):
            i, j = (int(k) for k in (~torch.isfinite(v)).nonzero()[0])
            # The distance of the rows themselves: the squared distance can have
            # underflowed to 0 (1e-200 µm apart), and math.dist scales instead.
            distance = math.dist(self._positions[i].tolist(), self._positions[j].tolist())
            raise ValueError(
                f"the interaction c6 / r^6 is not finite for atoms {i} and {j}, "
                f"{distance:.3g} µm apart (c6={c6!r})."
            )
        return v

    @staticmethod
    def blockade_radius(c6: float, omega: float) -> float:
        """
        The blockade radius ``R_b = (C6/Ω)^(1/6)``, in µm.

        It is the distance at which the coupling equals the Rabi frequency:
        ``C6 / R_b⁶ = Ω``.  Closer pairs have ``V_ij > Ω`` and cannot both be
        excited by a resonant drive; so ``V/Ω = (R_b/a)⁶`` for a pair at
        distance ``a``.  The radius depends on the atom and the drive, not on
        the positions, so it can be called on the class as well as on a
        register.  For :data:`~hqnn_forge.rydberg.DEFAULT_C6` and
        ``Ω = 4π rad/µs`` it is 8.69 µm.

        Parameters
        ----------
        c6:
            The ``C6`` coefficient in rad/µs · µm⁶, positive.
        omega:
            The Rabi frequency Ω in rad/µs, positive (the coefficient of
            ``X`` in the Hamiltonian is ``Ω/2``).  Both are Python or NumPy
            numbers.  A tensor or a NumPy array, also a 0-d one, is refused,
            naming ``.item()`` for one element: the radius is a ``float``, so
            no derivative would reach it (#527).

        Returns
        -------
        float
            ``R_b`` in µm.

        Raises
        ------
        ValueError
            If ``c6`` or ``omega`` is not a finite number ``> 0`` (a tensor
            or NumPy array is not a number), or the
            quotient ``c6/omega`` is not one in ``float64``: it overflows to
            ``inf`` (``1e308 / 1e-308``) or underflows to 0 (``1e-308 /
            1e308``), where ``R_b`` would be infinite or 0.
        """
        c6 = _finite_number(c6, "c6", positive=True)
        omega = _finite_number(omega, "omega", positive=True)
        quotient = c6 / omega
        # (c6/omega)^(1/6) is finite and > 0 exactly when the quotient is.
        if not (math.isfinite(quotient) and quotient > 0):
            raise ValueError(
                f"the blockade radius (c6/omega)^(1/6) is not a finite number > 0 for "
                f"c6={c6!r} and omega={omega!r}: c6/omega rounds to {quotient!r} in float64."
            )
        return quotient ** (1 / 6)

    def _blockaded(self, blockade_radius: float) -> torch.Tensor:
        """
        Boolean ``(n_atoms, n_atoms)`` matrix of ``|r_i − r_j| < R_b`` for ``i ≠ j``.

        Compared as ``|r_i − r_j|² < R_b²``, without a square root, so a
        distance that is exactly ``R_b`` (``5 µm`` against ``R_b = 5``, whose
        squares are exact in ``float64``) falls outside, as the strict
        convention says.
        """
        radius = _finite_number(blockade_radius, "blockade_radius", positive=True)
        difference = self._positions[:, None, :] - self._positions[None, :, :]
        squared = (difference**2).sum(dim=-1)
        inside = squared < radius**2
        inside.fill_diagonal_(False)
        return inside

    def interaction_graph(self, blockade_radius: float) -> list[tuple[int, int]]:
        """
        The edges of the unit-disk graph at radius ``R_b``: every pair with ``|r_i − r_j| < R_b``.

        These are the pairs a blockade CZ can couple.  The comparison is
        **strict**: a pair exactly ``R_b`` apart has ``V_ij = C6 / R_b⁶ = Ω``
        (:meth:`blockade_radius`), the edge of the blockade, not inside it, so
        it is not an edge.  Equivalently, the edges are the pairs with
        ``V_ij > Ω`` for ``R_b = (C6/Ω)^(1/6)``.

        Parameters
        ----------
        blockade_radius:
            ``R_b`` in µm, a finite number ``> 0``; for instance
            ``AtomRegister.blockade_radius(c6, omega)``.

        Returns
        -------
        list of tuple of int
            The edges ``(i, j)`` with ``i < j``, sorted lexicographically.
            Atom indices are the rows of :attr:`positions` and the PennyLane
            wires of the gate-based circuits.

        Raises
        ------
        ValueError
            If ``blockade_radius`` is not a finite number ``> 0``.

        Examples
        --------
        >>> AtomRegister.chain(3, spacing=5.0).interaction_graph(6.0)
        [(0, 1), (1, 2)]
        """
        inside = torch.triu(self._blockaded(blockade_radius), diagonal=1)
        return [(int(i), int(j)) for i, j in inside.nonzero().tolist()]

    def blockade_triangles(self, blockade_radius: float) -> list[tuple[int, int, int]]:
        """
        The triangles of :meth:`interaction_graph`: triples of atoms pairwise closer than ``R_b``.

        Three atoms that blockade each other pairwise support a native CCZ
        (Levine et al. 2019, PRL 123, 170503).  The same strict ``< R_b``
        convention applies to each of the three pairs.

        Returns
        -------
        list of tuple of int
            The triples ``(i, j, k)`` with ``i < j < k``, sorted
            lexicographically.

        Raises
        ------
        ValueError
            If ``blockade_radius`` is not a finite number ``> 0``.
        """
        inside = self._blockaded(blockade_radius).tolist()
        n = self.n_atoms
        return [
            (i, j, k)
            for i in range(n)
            for j in range(i + 1, n)
            if inside[i][j]
            for k in range(j + 1, n)
            if inside[i][k] and inside[j][k]
        ]

    def device_violations(self, limits: DeviceLimits) -> list[str]:
        """
        The register bounds of a device these positions break, as messages naming each; empty if none.

        Checked, in the field order of
        :class:`~hqnn_forge.rydberg.DeviceLimits`, its register fields
        (the pulse fields are the encoding's,
        :meth:`~hqnn_forge.rydberg.GlobalDrivePulseEncoding.device_violations`),
        in µm, the unit of :attr:`positions` and of the limits:

        * ``min_spacing``: the distance of the closest pair::

              d_min = min_{i<j} |r_i − r_j|,   |r_i − r_j|² = (x_i − x_j)² + (y_i − y_j)²

          broken when ``d_min < min_spacing``.  The squared distances are
          computed as in :meth:`interaction_matrix` and compared before the
          one square root, which is increasing, so the pair with the
          smallest square is the closest.  The message names it as atoms
          ``i`` and ``j``, ``i < j``, rows of :attr:`positions`; of pairs
          whose squared distances are equal in ``float64`` the first in
          lexicographic order (the bonds of :meth:`chain`, ``i · a`` apart
          in ``x``, can differ by rounding and are then not equal).  One
          atom has no pair and never breaks it.
        * ``region = (W, H)``: the extent along each axis::

              w = max_i x_i − min_i x_i,        h = max_i y_i − min_i y_i

          which is the largest difference between the ``x`` coordinates of
          two atoms (``max_ij (x_i − x_j)``), and in ``y``, the definition
          of the Braket device schema.  Broken when ``w > W`` (the width,
          along ``x``) or ``h > H`` (the height, along ``y``), one message
          for each.  Both are differences, so a shift of the register
          changes nothing; a rotation does, and the register is checked as
          given, in its own axes.
        * ``min_row_spacing``, with ``position_resolution = δ``: the gap
          between rows.  A row is the atoms whose ``y`` the device takes as
          one value: with ``δ > 0`` atom ``i`` is in row::

              k_i = round(y_i / δ)        (nearest integer, ties to even)

          the multiple of ``δ`` the Braket SDK's
          ``AtomArrangement.discretize`` rounds ``y_i`` to (``round`` of a
          ``Decimal``, also ties to even; here of ``y_i / δ`` in
          ``float64``, which can differ from it only where ``y_i / δ`` is
          within rounding of a half-integer),
          and with ``δ = 0`` ``k_i = y_i`` exactly.  Rounding is
          non-decreasing, so sorting the distinct keys
          ``k_(1) < … < k_(m)`` sorts the rows by ``y``: every ``y`` of row
          ``r + 1`` is at least every ``y`` of row ``r``.  The gap between
          rows ``r`` and ``s > r`` is the smallest ``|y_i − y_j|`` of an atom
          of each, ``min_(row s) y − max_(row r) y``, and is smallest for
          ``s = r + 1``, so::

              g = min_r ( min_{k_j = k_(r+1)} y_j − max_{k_i = k_(r)} y_i )

          broken when ``g < min_row_spacing``.  The gap is of the nominal
          ``y``, as the other bounds are of the nominal positions; ``δ`` only
          says which atoms share a row.  So ``y`` within float rounding of
          each other, such as ``0`` and ``R sin π ≈ 1e-16 R`` in
          :meth:`ring`, are one row on a device with ``δ = 0.01`` µm, while
          ``δ = 0`` takes them as two rows ``1e-16 R`` apart.  The message
          names the pair that makes ``g``, as atoms ``i < j``: the atom of
          largest ``y`` in the lower row and of smallest ``y`` in the upper
          (the lowest index among equal ``y``), in the lowest pair of rows
          among equal gaps.  One row has no gap and never breaks it.  Unlike
          the region, a shift can change the rows, by a ``y`` crossing a
          half-multiple of ``δ``.

        A value equal to its limit passes, as in the encoding's check.  Each
        message starts with the field name and a colon.

        **These are the nominal positions.**  A device's register bounds are
        on the sites a program asks for; the shot-to-shot spread about them
        (``position_jitter`` of
        :class:`~hqnn_forge.rydberg.RydbergFeatureMap`) is the device's own
        and not a setting, so a map with jitter is checked through its
        :attr:`~hqnn_forge.rydberg.RydbergFeatureMap.register`, never its
        displaced realisations.  The check is never run by a map itself.

        Parameters
        ----------
        limits:
            The bounds to check against, such as
            :data:`~hqnn_forge.rydberg.AQUILA_LIMITS`.  Required, as ``c6``
            is for :meth:`interaction_matrix`: the register holds positions
            and nothing else.

        Examples
        --------
        >>> from hqnn_forge.rydberg import AQUILA_LIMITS
        >>> AtomRegister.chain(6, spacing=4.03).device_violations(AQUILA_LIMITS)
        []
        >>> AtomRegister.chain(6, spacing=16.0).device_violations(AQUILA_LIMITS)
        ['region: max x − min x = 80 µm exceeds the width 75 µm']
        >>> AtomRegister([[0.0, 0.0], [5.0, 3.5]]).device_violations(AQUILA_LIMITS)
        ['min_row_spacing: min |y_i − y_j| of two rows = 3.5 µm (atoms 0 and 1) is below 4 µm']
        """
        positions = self._positions
        violations = []
        n = self.n_atoms
        if n > 1:
            difference = positions[:, None, :] - positions[None, :, :]
            squared = (difference**2).sum(dim=-1)
            # Only the pairs i < j; argmin of the row-major flattening returns the first.
            pairs = torch.ones(n, n, dtype=torch.bool).triu(diagonal=1)
            closest = int(torch.argmin(squared.masked_fill(~pairs, math.inf)))
            i, j = divmod(closest, n)
            distance = math.sqrt(float(squared[i, j]))
            if distance < limits.min_spacing:
                violations.append(
                    f"min_spacing: min |r_i − r_j| = {distance:.6g} µm (atoms {i} and {j}) "
                    f"is below {limits.min_spacing:.6g} µm"
                )
        width, height = limits.region
        extent = positions.max(dim=0).values - positions.min(dim=0).values
        for axis, value, limit, side in (
            ("x", extent[0], width, "width"),
            ("y", extent[1], height, "height"),
        ):
            if float(value) > limit:
                violations.append(
                    f"region: max {axis} − min {axis} = {float(value):.6g} µm exceeds the "
                    f"{side} {limit:.6g} µm"
                )
        row_gap = self._row_gap(limits.position_resolution)
        if row_gap is not None and row_gap[0] < limits.min_row_spacing:
            gap, i, j = row_gap
            violations.append(
                f"min_row_spacing: min |y_i − y_j| of two rows = {gap:.6g} µm "
                f"(atoms {i} and {j}) is below {limits.min_row_spacing:.6g} µm"
            )
        return violations

    def _row_gap(self, resolution: float) -> tuple[float, int, int] | None:
        """
        ``(g, i, j)``, the gap between rows and its pair ``i < j``, of :meth:`device_violations`.

        ``None`` for a single row.  Rows are the keys ``round(y / δ)``
        (Python's ``round``, ties to even, to an ``int``) for ``δ > 0``, and
        ``y`` itself for ``δ = 0``.
        """
        ys = self._positions[:, 1].tolist()
        keys: list[float] = [round(y / resolution) for y in ys] if resolution > 0 else ys
        rows: dict[float, list[int]] = {}
        for atom, key in enumerate(keys):
            rows.setdefault(key, []).append(atom)
        ordered = [rows[key] for key in sorted(rows)]
        best: tuple[float, int, int] | None = None
        for lower, upper in itertools.pairwise(ordered):
            # min() returns the first of equal values, and the atoms of a row are in order.
            top = min(lower, key=lambda atom: -ys[atom])
            bottom = min(upper, key=lambda atom: ys[atom])
            gap = ys[bottom] - ys[top]
            if best is None or gap < best[0]:
                best = (gap, min(top, bottom), max(top, bottom))
        return best

    def __repr__(self) -> str:
        return f"AtomRegister(positions={self._positions.tolist()})"
