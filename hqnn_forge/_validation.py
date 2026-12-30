"""
hqnn_forge._validation
======================
Argument checks shared across the library.

:func:`check_int` is the one rule for an integer argument (#662): a count of
atoms, layers, shots, steps, rows or epochs.  Each site used to carry its own
copy, and the copies drifted: ``shots`` and ``noise_trajectories`` refused a
NumPy integer that every other count took, and the messages came in four
wordings.  A site keeps only its own name, minimum and whether ``None`` is
allowed; an upper bound, where a count has one, is checked where the count
is used (``_held_count`` and ``_index_count`` in
:mod:`hqnn_forge.rydberg.register`).
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Literal, overload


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


@overload
def check_int(
    value: object, name: str, *, minimum: int, allow_none: Literal[False] = False
) -> int: ...


@overload
def check_int(value: object, name: str, *, minimum: int, allow_none: bool) -> int | None: ...


def check_int(value: object, name: str, *, minimum: int, allow_none: bool = False) -> int | None:
    """
    ``value`` as a plain ``int >= minimum``, or a ``ValueError`` naming ``name``.

    A Python or NumPy integer (``numbers.Integral``, which NumPy's integer
    types are registered as) is accepted and returned as ``int(value)``.  A
    ``bool`` is a flag, not a count, and is refused although it is an
    ``int``; so are a ``np.bool_``, a float (a whole one such as ``3.0``
    too), a ``Fraction``, a ``Decimal``, a string, a tensor and anything
    else that is not a ``numbers.Integral``.  ``None`` is returned as
    ``None`` if ``allow_none``, and refused otherwise.

    The message is the one the gate-model counts used before (#920, #933):
    ``n_layers must be a positive int; got 0.`` for a ``minimum`` of 1,
    ``max_rows must be an int >= 3; got 2.`` for any other, each with
    ``None or`` before the count when ``allow_none`` (``shots must be None
    or a positive int; got 0.``).  The value is shown by its ``repr``, or by
    its number of digits where it is too long to write out (:func:`_shown`).

    Raises
    ------
    ValueError
        If ``value`` is not such an integer.
    """
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        count = "a positive int" if minimum == 1 else f"an int >= {minimum}"
        requirement = f"None or {count}" if allow_none else count
        raise ValueError(f"{name} must be {requirement}; got {_shown(value)}.")
    return int(value)
