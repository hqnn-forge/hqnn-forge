"""
tests/test_validation.py
========================
#662: ``check_int`` in ``hqnn_forge._validation`` is the one rule for an
integer argument of the library: a Python or NumPy integer
(``numbers.Integral``), not a ``bool``, at least ``minimum``, and ``None``
only where allowed.  It returns a plain ``int`` and refuses everything else
with one message, ``<name> must be a positive int; got <value>.`` for a
minimum of 1 and ``<name> must be an int >= <minimum>; got <value>.``
otherwise, both with ``None or`` before the count when ``None`` is allowed.

Each expected value and message below is written out by hand, not built
from the helper's own wording.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import torch

from hqnn_forge._validation import check_int

#: ``(value, minimum, allow_none)`` and the plain int it is returned as.
ACCEPTED: list[tuple[Any, int, bool, int | None]] = [
    (1, 1, False, 1),
    (7, 1, False, 7),
    (10**30, 1, False, 10**30),  # no upper bound
    (np.int64(100), 1, False, 100),
    (np.int32(3), 1, False, 3),
    (np.uint8(2), 1, False, 2),
    (3, 3, False, 3),  # at the minimum
    (np.int64(3), 3, True, 3),
    (0, 0, False, 0),
    (-2, -5, False, -2),
    (5, 1, True, 5),
    (None, 1, True, None),
    (None, 3, True, None),
]

#: ``(value, minimum, allow_none)`` and the exact message, naming ``n``.
REFUSED: list[Any] = [
    (0, 1, False, "n must be a positive int; got 0."),
    (-1, 1, False, "n must be a positive int; got -1."),
    (np.int64(0), 1, False, "n must be a positive int; got np.int64(0)."),
    (np.int32(0), 1, False, "n must be a positive int; got np.int32(0)."),
    (True, 1, False, "n must be a positive int; got True."),
    (False, 1, False, "n must be a positive int; got False."),
    (np.True_, 1, False, "n must be a positive int; got np.True_."),
    (1.5, 1, False, "n must be a positive int; got 1.5."),
    (3.0, 1, False, "n must be a positive int; got 3.0."),
    (np.float64(3.0), 1, False, "n must be a positive int; got np.float64(3.0)."),
    ("3", 1, False, "n must be a positive int; got '3'."),
    ([3], 1, False, "n must be a positive int; got [3]."),
    (Fraction(3), 1, False, "n must be a positive int; got Fraction(3, 1)."),
    (Decimal(3), 1, False, "n must be a positive int; got Decimal('3')."),
    (torch.tensor(3), 1, False, "n must be a positive int; got tensor(3)."),
    (None, 1, False, "n must be a positive int; got None."),
    (0, 1, True, "n must be None or a positive int; got 0."),
    (True, 1, True, "n must be None or a positive int; got True."),
    (2.0, 1, True, "n must be None or a positive int; got 2.0."),
    (2, 3, False, "n must be an int >= 3; got 2."),
    (np.int64(2), 3, False, "n must be an int >= 3; got np.int64(2)."),
    (None, 3, False, "n must be an int >= 3; got None."),
    (2, 3, True, "n must be None or an int >= 3; got 2."),
    (3.0, 3, True, "n must be None or an int >= 3; got 3.0."),
    (-1, 0, False, "n must be an int >= 0; got -1."),
    (True, 0, False, "n must be an int >= 0; got True."),
    pytest.param(
        -(10**5000),
        1,
        False,
        "n must be a positive int; got a negative int of 5001 digits.",
        id="-10**5000",  # too long for an automatic id
    ),
]


class TestCheckInt:
    @pytest.mark.parametrize(("value", "minimum", "allow_none", "expected"), ACCEPTED)
    def test_an_integer_is_returned_as_a_plain_int(
        self, value: Any, minimum: int, allow_none: bool, expected: int | None
    ) -> None:
        result = check_int(value, "n", minimum=minimum, allow_none=allow_none)
        assert result == expected
        assert type(result) is type(expected)

    @pytest.mark.parametrize(("value", "minimum", "allow_none", "message"), REFUSED)
    def test_anything_else_is_refused_with_the_shared_message(
        self, value: Any, minimum: int, allow_none: bool, message: str
    ) -> None:
        with pytest.raises(ValueError) as excinfo:
            check_int(value, "n", minimum=minimum, allow_none=allow_none)
        assert str(excinfo.value) == message

    def test_the_message_names_the_argument(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            check_int(0, "noise_trajectories", minimum=1)
        assert str(excinfo.value) == "noise_trajectories must be a positive int; got 0."

    def test_allow_none_defaults_to_false(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            check_int(None, "shots", minimum=1)
        assert str(excinfo.value) == "shots must be a positive int; got None."
