"""
tests/test_rydberg_register.py
==============================
``AtomRegister`` (#496): positions, the chain and ring constructors, the
interaction matrix ``C6 / r^6`` and the blockade radius.

Every expected number is obtained another way than the code computes it: a
distance worked out by hand, a ratio fixed by the geometry, or a figure
quoted in ``docs/rydberg-model.md``.
"""

from __future__ import annotations

import dataclasses
import decimal
import inspect
import itertools
import math
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import scipy.spatial
import torch

import hqnn_forge.encoding.analog_rydberg as analog_rydberg
import hqnn_forge.rydberg.feature_map as feature_map
import hqnn_forge.rydberg.lindblad as lindblad
import hqnn_forge.rydberg.register as register_module
from hqnn_forge.encoding import AnalogRydbergLayer
from hqnn_forge.rydberg import (
    AQUILA_LIMITS,
    DEFAULT_C6,
    AtomRegister,
    DeviceLimits,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
)
from hqnn_forge.rydberg.register import _real_tensor

#: The reference Rabi frequency of ``docs/rydberg-model.md``, in rad/µs.
OMEGA_REF = 4 * math.pi


class TestPositions:
    def test_positions_are_stored_as_float64_rows(self) -> None:
        register = AtomRegister([[0, 0], [3, 4]])
        assert register.n_atoms == 2
        assert register.positions.dtype == torch.float64
        assert register.positions.tolist() == [[0.0, 0.0], [3.0, 4.0]]

    def test_python_floats_keep_double_precision(self) -> None:
        """``torch.as_tensor`` alone would read them as float32: 0.1 → 0.10000000149."""
        assert AtomRegister([[0.1, 0.2], [5.74, 0.3]]).positions.tolist() == [
            [0.1, 0.2],
            [5.74, 0.3],
        ]

    def test_accepts_numpy_and_tensors(self) -> None:
        rows = [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]
        from_numpy = AtomRegister(np.array(rows, dtype=np.float32))
        from_tensor = AtomRegister(torch.tensor(rows))
        assert from_numpy.positions.tolist() == rows
        assert from_tensor.positions.tolist() == rows

    def test_the_register_does_not_alias_its_input(self) -> None:
        source = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=torch.float64)
        register = AtomRegister(source)
        source[1, 0] = 9.0
        register.positions[1, 0] = 7.0
        assert register.positions.tolist() == [[0.0, 0.0], [5.0, 0.0]]

    def test_one_atom_is_a_register(self) -> None:
        register = AtomRegister([[1.5, -2.0]])
        assert register.n_atoms == 1
        assert register.interaction_matrix(DEFAULT_C6).tolist() == [[0.0]]

    @pytest.mark.parametrize(
        "positions",
        [
            [0.0, 1.0],  # one row given flat
            [[0.0, 1.0, 2.0]],  # three coordinates
            [[[0.0, 1.0]]],  # an extra axis
            [[0.0], [1.0]],  # one coordinate
        ],
    )
    def test_rejects_other_shapes(self, positions: list) -> None:
        with pytest.raises(ValueError, match=r"shape \(n_atoms, 2\)"):
            AtomRegister(positions)

    def test_rejects_an_empty_register(self) -> None:
        with pytest.raises(ValueError, match="at least one atom"):
            AtomRegister(torch.empty(0, 2))

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_positions_and_names_the_atom(self, bad: float) -> None:
        with pytest.raises(ValueError, match=r"finite.*atom 1"):
            AtomRegister([[0.0, 0.0], [bad, 1.0], [2.0, 0.0]])

    def test_rejects_duplicates_and_names_the_pair(self) -> None:
        with pytest.raises(ValueError, match=r"atoms 0 and 2 are both at \(1\.0, 2\.0\)"):
            AtomRegister([[1.0, 2.0], [0.0, 0.0], [1.0, 2.0]])

    def test_rejects_complex_and_boolean_positions(self) -> None:
        with pytest.raises(TypeError, match="real numbers"):
            AtomRegister(torch.zeros(2, 2, dtype=torch.complex128))
        with pytest.raises(TypeError, match="real numbers"):
            AtomRegister(torch.zeros(2, 2, dtype=torch.bool))

    @pytest.mark.parametrize(
        ("positions", "what"),
        [
            (None, "NoneType"),
            ("ab", "text"),
            ([["a", "b"], ["c", "d"]], "text"),
            ([[0.0, 0.0], [None, 1.0]], "an element of type NoneType"),
            ([[0.0, 0.0], [1j, 1.0]], "dtype complex128"),
            ([[0, 0], [True, 10**400]], "an element of type bool"),  # an object array
            ({"x": 1.0}, "dict"),
            (np.zeros((2, 2), dtype="datetime64[s]"), "dtype datetime64[s]"),
        ],
    )
    def test_rejects_positions_that_are_not_numbers_naming_the_argument(
        self, positions: object, what: str
    ) -> None:
        """#527: these failed inside NumPy or torch, with a message that did not name them."""
        with pytest.raises(
            TypeError, match=re.escape(f"positions must hold real numbers; got {what}.")
        ):
            AtomRegister(positions)

    @pytest.mark.parametrize("positions", [[[0, 0], [1]], [[0.0, 0.0], 1.0], [[0.0, [0.0]]]])
    def test_rejects_ragged_positions_naming_the_argument(self, positions: object) -> None:
        with pytest.raises(ValueError, match=r"^positions must be rectangular"):
            AtomRegister(positions)

    def test_integers_beyond_int64_are_real_numbers(self) -> None:
        """NumPy holds them as Python objects; ``2^70`` is exact in ``float64``."""
        register = AtomRegister([[0, 0], [2**70, 0]])
        assert register.positions.tolist() == [[0.0, 0.0], [2.0**70, 0.0]]

    @pytest.mark.parametrize(
        "huge", [pytest.param(10**400, id="1e400"), pytest.param(-(10**400), id="-1e400")]
    )
    def test_an_integer_beyond_the_float_range_is_not_finite(self, huge: int) -> None:
        with pytest.raises(ValueError, match=r"positions must be finite; atom 1 is at \(0\.0, "):
            AtomRegister([[0, 0], [0, huge]])

    def test_a_read_only_array_is_copied(self) -> None:
        """#527: the tensor shares no memory with the argument, which is never written through."""
        rows = np.broadcast_to(np.array([[0.0, 0.0], [5.0, 0.0]]), (2, 2))
        assert not rows.flags.writeable
        tensor = _real_tensor(rows, "positions")
        assert not np.shares_memory(tensor.numpy(), rows)
        tensor[1, 0] = 9.0
        assert rows.tolist() == [[0.0, 0.0], [5.0, 0.0]]
        assert AtomRegister(rows).positions.tolist() == [[0.0, 0.0], [5.0, 0.0]]

    def test_a_writable_float64_array_is_copied_too(self) -> None:
        source = np.array([1.0, 2.0])
        tensor = _real_tensor(source, "delta")
        source[0] = 7.0
        assert tensor.tolist() == [1.0, 2.0]

    @pytest.mark.slow  # a fresh interpreter importing torch: about 1.2 s
    def test_a_read_only_array_raises_no_warning(self) -> None:
        """
        Torch warns about a non-writable array once per process, so the check needs its own.

        Under ``-W error`` the warning would end the process with a ``UserWarning``.
        """
        script = (
            "import numpy as np\n"
            "from hqnn_forge.rydberg import AtomRegister, rydberg_hamiltonian\n"
            "d = np.array([0.5, 0.25, 1.0])\n"
            "d.setflags(write=False)\n"
            "h = rydberg_hamiltonian(AtomRegister.chain(3, 5.0), 1.0, d, c6=1e6)\n"
            "r = AtomRegister(np.broadcast_to(np.array([[0.0, 0.0], [5.0, 0.0]]), (2, 2)))\n"
            "print(h.real.diagonal()[:2].tolist(), r.positions.tolist())\n"
        )
        result = subprocess.run(
            [sys.executable, "-W", "error", "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        # Atom 2 is the last bit: |ggr⟩ is index 1, at −Δ_2.
        assert result.stdout.strip() == "[0.0, -1.0] [[0.0, 0.0], [5.0, 0.0]]"

    def test_rejects_positions_that_require_grad(self) -> None:
        """Storing a detached copy would drop the gradient without a word."""
        positions = torch.tensor([[0.0, 0.0], [5.0, 0.0]], requires_grad=True)
        with pytest.raises(ValueError, match="must not require grad"):
            AtomRegister(positions)
        with pytest.raises(ValueError, match="must not require grad"):
            AtomRegister(positions * 2.0)  # a non-leaf of the graph as well
        with pytest.raises(ValueError, match="must not require grad"):
            AtomRegister(positions.detach().double().requires_grad_())  # no conversion
        with pytest.raises(ValueError, match="must not require grad"):
            AtomRegister(torch.nn.Parameter(positions.detach()))
        assert AtomRegister(positions.detach()).positions.tolist() == [[0.0, 0.0], [5.0, 0.0]]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_rejects_positions_that_require_grad_under_no_grad(self, dtype: torch.dtype) -> None:
        """The float64 copy of a float32 tensor made under ``no_grad`` requires none."""
        positions = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=dtype, requires_grad=True)
        with torch.no_grad(), pytest.raises(ValueError, match="must not require grad"):
            AtomRegister(positions)

    def test_rejects_positions_with_a_forward_mode_tangent(self) -> None:
        """#531: a dual tensor does not require grad, and ``.detach()`` drops its tangent."""
        positions = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=torch.float64)

        def total(pos: torch.Tensor) -> torch.Tensor:
            return AtomRegister(pos).interaction_matrix(15625.0).sum()

        with pytest.raises(ValueError, match="must not require grad or carry a forward-mode"):
            torch.func.jacfwd(total)(positions)
        with pytest.raises(ValueError, match="must not require grad or carry a forward-mode"):
            torch.func.jvp(total, (positions,), (torch.ones_like(positions),))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(positions, torch.ones_like(positions))
            with pytest.raises(ValueError, match="must not require grad or carry a forward-mode"):
                AtomRegister(dual)
            # Inside a dual level a tensor without a tangent is still a constant.
            assert AtomRegister(positions).positions.tolist() == positions.tolist()
        with pytest.raises(ValueError, match="must not require grad"):
            torch.func.jacrev(total)(positions)  # reverse mode, refused as before

    @pytest.mark.parametrize("mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
    @pytest.mark.parametrize("container", [list, tuple])
    def test_rejects_a_list_of_rows_that_require_grad(self, mode: object, container: type) -> None:
        """#531: under no_grad the rows used to be converted and their gradient dropped."""
        p = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=torch.float64, requires_grad=True)
        rows = container([p[0], p[1]])
        nested = container([[p[0, 0], 0.0], [5.0, 0.0]])  # one entry deep inside a row
        with mode():  # type: ignore[operator]
            for positions in (rows, nested):
                with pytest.raises(ValueError, match="must not require grad"):
                    AtomRegister(positions)

    def test_constant_inputs_are_accepted_as_before(self) -> None:
        expected = [[0.0, 0.0], [5.0, 0.0]]
        tensor = torch.tensor(expected, requires_grad=True)
        for positions in (
            expected,
            tuple(map(tuple, expected)),
            np.array(expected),
            tensor.detach(),
            [tensor[0].detach(), tensor[1].detach()],
        ):
            assert AtomRegister(positions).positions.tolist() == expected
        with torch.no_grad():
            assert AtomRegister([tensor[0] * 1, tensor[1] * 1]).positions.tolist() == expected
        assert AtomRegister.chain(2, 5.0).positions.tolist() == expected
        assert AtomRegister.ring(3, 5.0).n_atoms == 3

    def test_repr_shows_the_positions(self) -> None:
        assert repr(AtomRegister([[0, 0], [5.5, 0]])) == (
            "AtomRegister(positions=[[0.0, 0.0], [5.5, 0.0]])"
        )


class TestChain:
    def test_atom_i_sits_at_i_times_the_spacing_on_the_x_axis(self) -> None:
        """The geometry of docs/rydberg-model.md: ``r_i = (i · a, 0)``."""
        register = AtomRegister.chain(4, 5.5)
        assert register.positions.tolist() == [[0.0, 0.0], [5.5, 0.0], [11.0, 0.0], [16.5, 0.0]]

    def test_a_chain_of_one(self) -> None:
        assert AtomRegister.chain(1, 5.0).positions.tolist() == [[0.0, 0.0]]

    @pytest.mark.parametrize("n_atoms", [0, -1, 2.0, True, "3"])
    def test_rejects_a_bad_atom_count(self, n_atoms: object) -> None:
        with pytest.raises(ValueError, match="n_atoms must be an integer >= 1"):
            AtomRegister.chain(n_atoms, 5.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "spacing", [0.0, -5.0, math.nan, math.inf, True, "5", pytest.param(10**400, id="1e400")]
    )
    def test_rejects_a_bad_spacing(self, spacing: object) -> None:
        with pytest.raises(ValueError, match="spacing must be a finite number > 0"):
            AtomRegister.chain(3, spacing)  # type: ignore[arg-type]


class TestRing:
    @pytest.mark.parametrize("n_atoms", [2, 3, 4, 5, 6, 9])
    def test_neighbours_are_one_spacing_apart_around_the_ring(self, n_atoms: int) -> None:
        spacing = 6.0
        positions = AtomRegister.ring(n_atoms, spacing).positions.numpy()
        for i in range(n_atoms):
            j = (i + 1) % n_atoms  # includes the pair that closes the ring
            assert math.dist(positions[i], positions[j]) == pytest.approx(spacing, rel=1e-13)

    @pytest.mark.parametrize("n_atoms", [3, 4, 6])
    def test_atoms_lie_on_a_circle_around_the_origin(self, n_atoms: int) -> None:
        """Circumradius of a regular polygon of side ``a``: ``a / (2 sin(π/n))``."""
        spacing = 6.0
        radii = AtomRegister.ring(n_atoms, spacing).positions.norm(dim=1)
        expected = {3: spacing / math.sqrt(3), 4: spacing / math.sqrt(2), 6: spacing}[n_atoms]
        assert radii.tolist() == pytest.approx([expected] * n_atoms, rel=1e-13)

    def test_atom_0_is_on_the_positive_x_axis_and_the_order_is_counterclockwise(self) -> None:
        """A square of side ``a``: corners at ``(±a/√2, 0)`` and ``(0, ±a/√2)``."""
        r = 4.0 / math.sqrt(2)
        positions = AtomRegister.ring(4, 4.0).positions
        expected = torch.tensor([[r, 0.0], [0.0, r], [-r, 0.0], [0.0, -r]], dtype=torch.float64)
        assert torch.allclose(positions, expected, rtol=0, atol=1e-14)

    def test_a_ring_of_one_is_one_atom_at_the_origin(self) -> None:
        assert AtomRegister.ring(1, 5.0).positions.tolist() == [[0.0, 0.0]]

    def test_square_and_hexagon_couplings_follow_from_the_geometry(self) -> None:
        """Square diagonal ``a√2`` → ``V/8``; hexagon: ``a√3`` → ``V/27`` and ``2a`` → ``V/64``."""
        c6, spacing = 729.0, 3.0  # nearest-neighbour V = 729 / 3^6 = 1
        square = AtomRegister.ring(4, spacing).interaction_matrix(c6)
        assert square[0].tolist() == pytest.approx([0.0, 1.0, 1 / 8, 1.0], rel=1e-12)
        hexagon = AtomRegister.ring(6, spacing).interaction_matrix(c6)
        assert hexagon[0].tolist() == pytest.approx(
            [0.0, 1.0, 1 / 27, 1 / 64, 1 / 27, 1.0], rel=1e-12
        )

    def test_rejects_bad_arguments(self) -> None:
        with pytest.raises(ValueError, match="n_atoms must be an integer >= 1"):
            AtomRegister.ring(0, 5.0)
        with pytest.raises(ValueError, match="spacing must be a finite number > 0"):
            AtomRegister.ring(4, 0.0)


#: Every count of the package that goes through ``_positive_integer``, as a call
#: returning the count it was given.
COUNTS: dict[str, Callable[[Any], int | None]] = {
    "n_atoms": lambda n: AtomRegister.chain(n, 5.0).n_atoms,
    "rows": lambda n: AtomRegister.grid(n, 1, 5.0).n_atoms,
    "cols": lambda n: AtomRegister.grid(1, n, 5.0).n_atoms,
    "n_features": lambda n: PulseEncoding(n, omega=1.0).n_features,
    "n_qubits": lambda n: AnalogRydbergLayer(n, n_segments=1).n_qubits,
    "n_segments": lambda n: AnalogRydbergLayer(1, n_segments=n).n_segments,
    "n_steps": lambda n: (
        RydbergFeatureMap(
            AtomRegister.chain(1, 5.0),
            PulseEncoding(1, omega=1.0),
            c6=DEFAULT_C6,
            gamma=0.1,
            n_steps=n,
        ).n_steps
    ),
}


class TestPositiveInteger:
    """#527: one rule for the counts of the rydberg modules and the analog layer."""

    def test_the_modules_share_one_helper(self) -> None:
        for module in (lindblad, feature_map, analog_rydberg):
            assert module._positive_integer is register_module._positive_integer
        # The copies it replaces; lindblad._atom_count is another check, of a matrix's shape.
        assert not hasattr(register_module, "_atom_count")
        assert not hasattr(lindblad, "_step_count")

    @pytest.mark.parametrize("name", list(COUNTS))
    @pytest.mark.parametrize("value", [1, 3, np.int64(3), np.uint8(2)])
    def test_an_integer_is_accepted_as_an_int(self, name: str, value: Any) -> None:
        count = COUNTS[name](value)
        assert count == int(value)
        assert type(count) is int

    @pytest.mark.parametrize("name", list(COUNTS))
    @pytest.mark.parametrize(
        "value", [0, -1, np.int64(0), 2.0, np.float64(3.0), True, np.True_, "3", [3]]
    )
    def test_anything_else_is_refused_with_the_same_message(self, name: str, value: Any) -> None:
        with pytest.raises(
            ValueError, match=f"^{re.escape(f'{name} must be an integer >= 1; got {value!r}.')}$"
        ):
            COUNTS[name](value)


class TestGrid:
    def test_a_2_by_3_grid_is_row_major_by_hand(self) -> None:
        """Atom ``k = r · cols + c`` at ``(c · a, r · a)``: row 0 left to right, then row 1."""
        a = 5.5
        assert AtomRegister.grid(2, 3, a).positions.tolist() == [
            [0.0, 0.0],
            [5.5, 0.0],
            [11.0, 0.0],
            [0.0, 5.5],
            [5.5, 5.5],
            [11.0, 5.5],
        ]

    def test_a_square_has_v_on_its_edges_and_v_over_8_on_its_diagonals(self) -> None:
        """2 × 2: edges (0,1), (2,3), (0,2), (1,3) at ``a``; diagonals at ``√2 a``, ``(√2)⁶ = 8``."""
        c6, spacing = 15625.0, 5.0  # nearest-neighbour V = 15625 / 5^6 = 1
        v = AtomRegister.grid(2, 2, spacing).interaction_matrix(c6)
        expected = [
            [0.0, 1.0, 1.0, 1 / 8],
            [1.0, 0.0, 1 / 8, 1.0],
            [1.0, 1 / 8, 0.0, 1.0],
            [1 / 8, 1.0, 1.0, 0.0],
        ]
        torch.testing.assert_close(
            v, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=0
        )

    def test_couplings_of_a_3_by_4_grid_from_the_lattice_offsets(self) -> None:
        """``V_kl = V / (Δr² + Δc²)³`` with ``(r, c) = divmod(k, cols)``, summed by hand."""
        rows, cols, c6, spacing = 3, 4, 729.0, 3.0  # V = 1
        v = AtomRegister.grid(rows, cols, spacing).interaction_matrix(c6).numpy()
        for k in range(rows * cols):
            for m in range(rows * cols):
                (rk, ck), (rm, cm) = divmod(k, cols), divmod(m, cols)
                squared = (rk - rm) ** 2 + (ck - cm) ** 2
                expected = 0.0 if k == m else 1.0 / squared**3
                assert v[k, m] == pytest.approx(expected, rel=1e-12)

    def test_one_row_is_the_chain(self) -> None:
        assert AtomRegister.grid(1, 4, 6.0).positions.tolist() == (
            AtomRegister.chain(4, 6.0).positions.tolist()
        )

    @pytest.mark.parametrize("name", ["rows", "cols"])
    @pytest.mark.parametrize("count", [0, -1, 2.0, True, "3"])
    def test_rejects_a_bad_count(self, name: str, count: object) -> None:
        shape = {"rows": 2, "cols": 2, name: count}
        with pytest.raises(ValueError, match=f"{name} must be an integer >= 1"):
            AtomRegister.grid(shape["rows"], shape["cols"], 5.0)  # type: ignore[arg-type]

    def test_rejects_a_bad_spacing(self) -> None:
        with pytest.raises(ValueError, match="spacing must be a finite number > 0"):
            AtomRegister.grid(2, 2, -1.0)


#: The end of the refusal of a count above ``2^53`` (#868).
INEXACT = "the largest count up to which every integer is exact in float64"

#: Counts above ``2^53``, one per way torch failed or erred before #868:
#: ``2^53 + 1`` rounds to ``2^53``, one atom too few; ``2^62`` and ``2^63 − 1``
#: (rounded to ``2^63`` on the way) overflow its size calculation, ``2^64`` and
#: ``10^30`` its conversion to ``int64``.
BEYOND_2_53 = [
    pytest.param(2**53 + 1, id="2^53+1"),
    pytest.param(2**62, id="2^62"),
    pytest.param(2**63 - 1, id="2^63-1"),
    pytest.param(np.uint64(2**64 - 1), id="np.uint64(2^64-1)"),
    pytest.param(2**64, id="2^64"),
    pytest.param(10**30, id="10^30"),
]


class _Built(Exception):
    """Raised by :class:`_Spy` in place of a register, holding the positions' shape and device."""


class _Spy(AtomRegister):
    """An :class:`AtomRegister` whose constructor raises :class:`_Built` with what it is given."""

    def __init__(self, positions: Any) -> None:
        raise _Built(tuple(positions.shape), positions.device.type)


class TestCountsBeyondWhatTheRegisterBuilds:
    """
    #868: ``chain``, ``ring`` and ``grid`` refuse a count they cannot build, naming it.

    A count above ``2^53`` (``n_atoms``, ``rows``, ``cols``) is not exact in
    ``float64`` or has indices that are not, and ``rows · cols`` above ``2^59 − 1`` atoms
    has more positions than torch holds.  Both bounds are checked against
    torch and float64 first, then at the boundary, where the constructor
    builds the positions in full (on the meta device, so that nothing is
    allocated).
    """

    def test_float64_holds_every_integer_up_to_2_53_and_not_one_more(self) -> None:
        assert float(2**53) == 2**53
        assert float(2**53 + 1) == 2**53
        # chain's and ring's numbering, at a count of 2^53 + 1: the end rounds to
        # 2^53, so arange builds one atom too few (2 here, not 3).
        assert torch.arange(2**53 - 2, 2**53 + 1, dtype=torch.float64).numel() == 2
        assert torch.arange(2**53 - 2, 2**53, dtype=torch.float64).numel() == 2
        # At a count of 2^53 + 2: two atoms with the index 2^53.
        numbered = torch.arange(2**53 - 1, 2**53 + 2, dtype=torch.float64)
        assert numbered.tolist() == [2**53 - 1, 2**53, 2**53]
        # Its length is computed in float64 too: 2^53 + 3 rounds to 2^53 + 4.
        assert torch.arange(2**53, 2**53 + 3, dtype=torch.float64).numel() == 4
        assert register_module._MOST_INDICES == 2**53

    def test_torch_holds_2_59_minus_1_positions_and_not_one_more(self) -> None:
        """An ``(n, 2)`` ``float64`` tensor has ``16 n`` bytes, counted in ``int64``."""
        assert 16 * (2**59 - 1) <= 2**63 - 1 < 16 * 2**59
        held = torch.empty((2**59 - 1, 2), dtype=torch.float64, device="meta")
        assert held.numel() == 2**60 - 2
        with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
            torch.empty((2**59, 2), dtype=torch.float64, device="meta")
        assert register_module._MOST_POSITIONS == 2**59 - 1

    @pytest.mark.parametrize(
        ("build", "count"),
        [
            pytest.param(
                lambda: _Spy.chain(np.int64(2**53), 5.0),  # type: ignore[arg-type]
                2**53,
                id="chain",
            ),
            pytest.param(lambda: _Spy.ring(2**53, 5.0), 2**53, id="ring"),
            pytest.param(lambda: _Spy.grid(2**53, 1, 5.0), 2**53, id="grid-rows"),
            pytest.param(lambda: _Spy.grid(1, 2**53, 5.0), 2**53, id="grid-cols"),
            # 2^59 − 1 = 179951 · 3203431780337, each factor below 2^53:
            # torch.arange(2**59 - 1) would have 2^59 elements, one atom too many.
            pytest.param(lambda: _Spy.grid(179951, 3203431780337, 5.0), 2**59 - 1, id="grid-both"),
            # 2^53 + 1 = 3 · 3002399751580331: torch.arange(2**53 + 1) would have 2^53.
            pytest.param(lambda: _Spy.grid(3, 3002399751580331, 5.0), 2**53 + 1, id="grid-2^53+1"),
        ],
    )
    def test_the_bounds_themselves_are_built_in_full(
        self, build: Callable[[], AtomRegister], count: int
    ) -> None:
        """Every one of the ``count`` atoms gets its position: ``(count, 2)``, no more, no less."""
        with torch.device("meta"), pytest.raises(_Built) as built:
            build()
        assert built.value.args == ((count, 2), "meta")

    @pytest.mark.parametrize("count", BEYOND_2_53)
    def test_chain_names_n_atoms(self, count: Any) -> None:
        message = f"n_atoms must be at most 2^53 = 9007199254740992, {INEXACT}; got {count!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.chain(count, 5.0)

    @pytest.mark.parametrize("count", BEYOND_2_53)
    def test_ring_names_n_atoms(self, count: Any) -> None:
        message = f"n_atoms must be at most 2^53 = 9007199254740992, {INEXACT}; got {count!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.ring(count, 5.0)

    @pytest.mark.parametrize("name", ["rows", "cols"])
    @pytest.mark.parametrize("count", BEYOND_2_53)
    def test_grid_names_rows_or_cols(self, name: str, count: Any) -> None:
        shape = {"rows": 1, "cols": 1, name: count}
        message = f"{name} must be at most 2^53 = 9007199254740992, {INEXACT}; got {count!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.grid(shape["rows"], shape["cols"], 5.0)

    @pytest.mark.parametrize(
        ("rows", "cols"),
        [
            pytest.param(2**53, 64, id="2^59"),
            pytest.param(179951, 3203431780337 + 1, id="2^59-1+179951"),
            pytest.param(2**32, 2**32, id="2^64"),
            pytest.param(2**53, 2**53, id="2^106"),
        ],
    )
    def test_grid_names_both_when_only_their_product_is_too_many(
        self, rows: int, cols: int
    ) -> None:
        assert rows <= 2**53 and cols <= 2**53 and rows * cols > 2**59 - 1
        message = (
            "rows * cols must be at most 2^59 - 1 = 576460752303423487, the most atoms whose "
            f"float64 positions torch holds; got rows={rows}, cols={cols} ({rows * cols} atoms)."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.grid(rows, cols, 5.0)

    def test_a_count_too_long_to_write_out_is_named_by_its_digits(self) -> None:
        message = (
            f"n_atoms must be at most 2^53 = 9007199254740992, {INEXACT}; "
            "got an int of 5001 digits."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.chain(10**5000, 5.0)

    def test_the_other_counts_keep_no_upper_bound(self) -> None:
        """
        The bound is the register's, not ``_positive_integer``'s (#868).

        At ``gamma = 0`` the evolution is exact and does not use ``n_steps``,
        and a ``chunk_size`` above the batch is one chunk: both give the
        features they give without the count, bit for bit, at ``10^30``.
        """
        assert register_module._positive_integer(10**30, "n_steps") == 10**30
        omega = OMEGA_REF
        register = AtomRegister.chain(2, AtomRegister.blockade_radius(DEFAULT_C6, omega))
        X = torch.tensor([[1.0, -1.0], [0.5, 2.0]], dtype=torch.float64)

        def features(n_steps: int | None, chunk_size: int | None) -> torch.Tensor:
            feature_map = RydbergFeatureMap(
                register, PulseEncoding(2, omega=omega), c6=DEFAULT_C6, gamma=0.0, n_steps=n_steps
            )
            return feature_map.transform(X, chunk_size=chunk_size)

        exact = features(None, None)
        assert torch.equal(features(10**30, None), exact)
        assert torch.equal(features(None, 10**30), exact)


class TestInteractionMatrix:
    def test_a_3_4_5_triangle_by_hand(self) -> None:
        """Distances 3, 4 and 5 µm: ``V = C6 / 729``, ``C6 / 4096``, ``C6 / 15625``."""
        register = AtomRegister([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
        v = register.interaction_matrix(1.0e6)
        expected = [
            [0.0, 1.0e6 / 729, 1.0e6 / 4096],
            [1.0e6 / 729, 0.0, 1.0e6 / 15625],
            [1.0e6 / 4096, 1.0e6 / 15625, 0.0],
        ]
        assert v.dtype == torch.float64
        assert torch.allclose(v, torch.tensor(expected, dtype=torch.float64), rtol=1e-14, atol=0)

    def test_three_atom_chain_next_nearest_is_one_64th_of_the_nearest(self) -> None:
        """The full tail of docs/rydberg-model.md: twice the distance, ``2^6 = 64``."""
        v = AtomRegister.chain(3, 5.7).interaction_matrix(DEFAULT_C6)
        nearest = DEFAULT_C6 / 5.7**6
        assert v[0, 1].item() == pytest.approx(nearest, rel=1e-13)
        assert v[1, 2].item() == pytest.approx(nearest, rel=1e-13)
        assert (v[0, 2] / v[0, 1]).item() == pytest.approx(1 / 64, rel=1e-13)

    def test_six_atom_chain_follows_one_over_separation_to_the_sixth(self) -> None:
        """``V_ij = V / |i − j|^6``: 1, 1/64, 1/729, 1/4096, 1/15625 along the first row."""
        v = AtomRegister.chain(6, 2.0).interaction_matrix(64.0)  # V = 64 / 2^6 = 1
        assert v[0].tolist() == pytest.approx(
            [0.0, 1.0, 1 / 64, 1 / 729, 1 / 4096, 1 / 15625], rel=1e-13
        )

    def test_symmetric_with_an_exactly_zero_diagonal(self) -> None:
        generator = torch.Generator().manual_seed(0)
        register = AtomRegister(torch.rand(6, 2, generator=generator, dtype=torch.float64) * 20)
        v = register.interaction_matrix(DEFAULT_C6)
        assert torch.equal(v, v.T)
        assert torch.equal(v.diagonal(), torch.zeros(6, dtype=torch.float64))
        assert bool((v[~torch.eye(6, dtype=torch.bool)] > 0).all())

    def test_does_not_depend_on_where_the_register_sits(self) -> None:
        """Only differences of positions enter: a translation and a 90° turn change nothing."""
        rows = torch.tensor([[0.0, 0.0], [4.0, 1.0], [2.0, 7.0]], dtype=torch.float64)
        turned = torch.stack([-rows[:, 1], rows[:, 0]], dim=1) + torch.tensor([10.0, -3.0])
        v = AtomRegister(rows).interaction_matrix(DEFAULT_C6)
        assert torch.allclose(AtomRegister(turned).interaction_matrix(DEFAULT_C6), v, rtol=1e-12)

    def test_the_sign_of_c6_is_kept(self) -> None:
        v = AtomRegister.chain(2, 2.0).interaction_matrix(-64.0)
        assert v.tolist() == [[0.0, -1.0], [-1.0, 0.0]]

    def test_default_c6_matches_the_measurement_quoted_on_the_model_page(self) -> None:
        """Bernien et al. (2017): ``2π × 24.4 MHz`` near 5.7 µm; the page states 24.1 at 5.74."""
        v = AtomRegister.chain(2, 5.74).interaction_matrix(DEFAULT_C6)[0, 1].item()
        assert v / (2 * math.pi) == pytest.approx(24.1, abs=0.05)

    @pytest.mark.parametrize("c6", [math.nan, math.inf, "1e6", True, None])
    def test_rejects_a_bad_c6(self, c6: object) -> None:
        with pytest.raises(ValueError, match="c6 must be a finite number"):
            AtomRegister.chain(2, 5.0).interaction_matrix(c6)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "c6", [pytest.param(10**400, id="1e400"), pytest.param(-(10**400), id="-1e400")]
    )
    def test_an_integer_c6_beyond_the_float_range_is_not_finite(self, c6: int) -> None:
        """#527: ``float(10**400)`` raised a bare ``OverflowError``."""
        with pytest.raises(ValueError, match=re.escape(f"c6 must be a finite number; got {c6}.")):
            AtomRegister.chain(2, 5.0).interaction_matrix(c6)

    def test_an_integer_c6_inside_the_float_range_is_its_float(self) -> None:
        """``2^1000`` is exact in ``float64``: ``V = 2^1000 / 2^6`` at a spacing of 2."""
        v = AtomRegister.chain(2, 2.0).interaction_matrix(2**1000)
        assert v[0, 1].item() == 2.0**994

    def test_refuses_an_interaction_that_overflows(self) -> None:
        register = AtomRegister([[0.0, 0.0], [1e-60, 0.0]])
        with pytest.raises(ValueError, match=r"not finite.*atoms 0 and 1"):
            register.interaction_matrix(DEFAULT_C6)

    @pytest.mark.parametrize(
        ("second", "distance"),
        [
            ((1e-200, 0.0), "1e-200"),  # the squared distance 1e-400 underflows to 0
            ((3e-200, 4e-200), "5e-200"),  # a 3-4-5 triangle off the axes
            ((3e-60, 4e-60), "5e-60"),  # squared 2.5e-119, then cubed 1.6e-357: 0
        ],
    )
    def test_the_refusal_names_the_distance_of_the_pair(
        self, second: tuple[float, float], distance: str
    ) -> None:
        """#527: the message took the square root of a squared distance that had underflowed."""
        register = AtomRegister([[0.0, 0.0], [1.0, 1.0], list(second)])
        with pytest.raises(
            ValueError,
            match=re.escape(f"for atoms 0 and 2, {distance} µm apart (c6=1.0)."),
        ):
            register.interaction_matrix(1.0)


#: Longer than the 4300 digits Python writes out by default: ``10^5000`` has 5001.
TOO_LONG = 10**5000


class TestIntegersTooLongToWriteOut:
    """
    #527: an ``int`` beyond ``sys.get_int_max_str_digits()`` digits as a numeric argument.

    ``{value!r}`` in the refusal raised Python's own ``ValueError: Exceeds the
    limit (4300 digits) for integer string conversion``, which names no
    argument; the refusal now names it and the length of the ``int``.
    """

    @pytest.mark.parametrize(
        "number",
        [
            pytest.param(10**4300, id="10^4300"),  # 4301 digits, the first too long
            pytest.param(10**5000 - 1, id="10^5000-1"),  # 5000 nines
            pytest.param(TOO_LONG, id="10^5000"),
            pytest.param(-(10**4400), id="-10^4400"),
            pytest.param(2**20000, id="2^20000"),
            pytest.param(3**10000 + 7, id="3^10000+7"),  # 4772 digits
        ],
    )
    def test_the_digits_are_counted_exactly(self, number: int) -> None:
        """Counted another way: ``len(str(|n|))`` with the limit lifted for the check."""
        limit = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(0)
        try:
            digits = len(str(abs(number)))
        finally:
            sys.set_int_max_str_digits(limit)
        sign = "a negative" if number < 0 else "an"
        assert register_module._shown(number) == f"{sign} int of {digits} digits"

    def test_a_number_python_writes_out_is_its_repr(self) -> None:
        assert register_module._shown(10**4300 - 1) == repr(10**4300 - 1)  # 4300 digits
        assert register_module._shown(np.float64(0.5)) == repr(np.float64(0.5))

    @pytest.mark.parametrize(
        ("call", "message"),
        [
            pytest.param(
                lambda: AtomRegister.chain(2, 5.0).interaction_matrix(TOO_LONG),
                "c6 must be a finite number; got an int of 5001 digits.",
                id="c6 of interaction_matrix",
            ),
            pytest.param(
                lambda: AtomRegister.blockade_radius(DEFAULT_C6, TOO_LONG),
                "omega must be a finite number > 0; got an int of 5001 digits.",
                id="omega of blockade_radius",
            ),
            pytest.param(
                lambda: AtomRegister.chain(2, -TOO_LONG),
                "spacing must be a finite number > 0; got a negative int of 5001 digits.",
                id="spacing",
            ),
            pytest.param(
                lambda: AtomRegister.chain(-TOO_LONG, 5.0),
                "n_atoms must be an integer >= 1; got a negative int of 5001 digits.",
                id="n_atoms",
            ),
            pytest.param(
                lambda: PulseEncoding(1, omega=1.0, t=TOO_LONG),
                "t must be a finite number >= 0; got an int of 5001 digits.",
                id="t of PulseEncoding",
            ),
            pytest.param(
                lambda: lindblad._tolerance(TOO_LONG),
                "tol must be a finite number >= 1e-09; got an int of 5001 digits.  Below an",
                id="tol",
            ),
            pytest.param(
                lambda: RydbergFeatureMap(
                    AtomRegister.chain(2, 6.0),
                    PulseEncoding(2, omega=1.0),
                    c6=DEFAULT_C6,
                    gamma=0.0,
                    position_jitter=0.1,
                    jitter_samples=2,
                    jitter_seed=TOO_LONG,
                ),
                "jitter_seed must be an integer in [0, 2^64); got an int of 5001 digits.",
                id="jitter_seed",
            ),
            pytest.param(
                lambda: RydbergFeatureMap(
                    AtomRegister.chain(2, 6.0),
                    PulseEncoding(2, omega=1.0),
                    c6=DEFAULT_C6,
                    gamma=0.0,
                    jitter_seed=TOO_LONG,
                ),
                "jitter_seed is used only with position_jitter > 0, detuning_jitter > 0, "
                "rabi_spread > 0, global_rabi_jitter > 0, global_detuning_jitter > 0 or "
                "detuning_spread > 0; got jitter_seed=an int of 5001 digits with "
                "position_jitter=0.0, detuning_jitter=0.0, rabi_spread=0.0, "
                "global_rabi_jitter=0.0, global_detuning_jitter=0.0 and detuning_spread=0.0.",
                id="jitter_seed without jitter",
            ),
            pytest.param(
                lambda: GlobalDrivePulseEncoding(2, omega=1.0, levels=-TOO_LONG, t_ramp=0.0),
                "levels must be an integer >= 2 or None; got a negative int of 5001 digits.",
                id="levels",
            ),
            pytest.param(
                lambda: GlobalDrivePulseEncoding(
                    2, omega=1.0, levels=None, t_ramp=0.0, n_ramp_segments=TOO_LONG
                ),
                "n_ramp_segments is used only with t_ramp > 0; got n_ramp_segments=an int of "
                "5001 digits with t_ramp=0.0.",
                id="n_ramp_segments without a ramp",
            ),
        ],
    )
    def test_the_refusal_names_the_argument(self, call: Callable[[], Any], message: str) -> None:
        with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
            call()


class TestDefaultC6:
    def test_value_stated_on_the_model_page(self) -> None:
        """``2π × 862 690 MHz µm⁶ = 5 420 441 rad/µs · µm⁶``."""
        assert pytest.approx(2 * math.pi * 862690, rel=1e-15) == DEFAULT_C6
        assert round(DEFAULT_C6) == 5_420_441

    # PennyLane 0.46 removed ``qml.pulse``; the value itself stays pinned by
    # test_value_stated_on_the_model_page, so only the cross-check goes (#569).
    @pytest.mark.may_skip  # the upstream job runs the PennyLane nightly
    @pytest.mark.skipif(
        not hasattr(qml, "pulse"),
        reason="qml.pulse is gone (PennyLane 0.46); nothing to cross-check DEFAULT_C6 against",
    )
    def test_is_pennylanes_default_coefficient(self) -> None:
        """PennyLane (up to 0.45) takes it in MHz µm⁶ and multiplies by 2π itself."""
        signature = inspect.signature(qml.pulse.rydberg_interaction)
        in_mhz = signature.parameters["interaction_coeff"].default
        assert in_mhz == 862690
        assert pytest.approx(2 * math.pi * in_mhz, rel=1e-15) == DEFAULT_C6


class TestBlockadeRadius:
    def test_by_hand(self) -> None:
        """``(64 / 1)^(1/6) = 2`` and ``(729 / 1)^(1/6) = 3``."""
        assert AtomRegister.blockade_radius(64.0, 1.0) == pytest.approx(2.0, rel=1e-14)
        assert AtomRegister.blockade_radius(1458.0, 2.0) == pytest.approx(3.0, rel=1e-14)

    def test_callable_on_a_register_too(self) -> None:
        register = AtomRegister.chain(3, 5.0)
        assert register.blockade_radius(64.0, 1.0) == AtomRegister.blockade_radius(64.0, 1.0)

    def test_reference_value_of_the_model_page(self) -> None:
        """``R_b = 8.69 µm`` at ``Ω = 4π rad/µs`` with the default C6."""
        assert AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF) == pytest.approx(8.69, abs=5e-3)

    def test_two_atoms_one_blockade_radius_apart_interact_with_omega(self) -> None:
        """The definition: ``V(R_b) = Ω``, the boundary of the unit-disk graph of #418."""
        radius = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        v = AtomRegister.chain(2, radius).interaction_matrix(DEFAULT_C6)[0, 1].item()
        assert v == pytest.approx(OMEGA_REF, rel=1e-12)

    @pytest.mark.parametrize(
        ("ratio", "spacing"),
        [(0.1, 12.76), (0.3, 10.62), (1, 8.69), (3, 7.24), (10, 5.92), (30, 4.93), (100, 4.03)],
    )
    def test_spacing_table_of_the_model_page(self, ratio: float, spacing: float) -> None:
        """``a = R_b · (V/Ω)^(−1/6)``, to the two decimals the page prints."""
        radius = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        assert radius * ratio ** (-1 / 6) == pytest.approx(spacing, abs=5.1e-3)
        v = AtomRegister.chain(2, spacing).interaction_matrix(DEFAULT_C6)[0, 1].item()
        # A spacing rounded to 0.005 µm moves V by up to 6 · 0.005 / a, under 1 %.
        assert v / OMEGA_REF == pytest.approx(ratio, rel=1e-2)

    @pytest.mark.parametrize(
        ("c6", "omega", "name"),
        [
            (0.0, 1.0, "c6"),
            (-64.0, 1.0, "c6"),
            (math.nan, 1.0, "c6"),
            (64.0, 0.0, "omega"),
            (64.0, -1.0, "omega"),
            (64.0, math.inf, "omega"),
        ],
    )
    def test_rejects_non_positive_arguments(self, c6: float, omega: float, name: str) -> None:
        with pytest.raises(ValueError, match=f"{name} must be a finite number > 0"):
            AtomRegister.blockade_radius(c6, omega)

    @pytest.mark.parametrize(
        ("c6", "omega", "name"),
        [
            pytest.param(10**400, 1.0, "c6", id="c6"),
            pytest.param(64.0, 10**400, "omega", id="omega"),
        ],
    )
    def test_rejects_an_integer_beyond_the_float_range(
        self, c6: float, omega: float, name: str
    ) -> None:
        """#527: ``float(10**400)`` raised a bare ``OverflowError``."""
        with pytest.raises(ValueError, match=f"{name} must be a finite number > 0; got 1000"):
            AtomRegister.blockade_radius(c6, omega)

    @pytest.mark.parametrize(
        ("c6", "omega", "quotient"),
        [(1e308, 1e-308, "inf"), (1e-308, 1e308, "0.0"), (DEFAULT_C6, 5e-324, "inf")],
    )
    def test_rejects_a_quotient_outside_the_float_range(
        self, c6: float, omega: float, quotient: str
    ) -> None:
        """#527: ``(1e308 / 1e-308)^(1/6)`` was returned as ``inf``, and the reverse as 0."""
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"the blockade radius (c6/omega)^(1/6) is not a finite number > 0 for "
                f"c6={c6!r} and omega={omega!r}: c6/omega rounds to {quotient} in float64."
            ),
        ):
            AtomRegister.blockade_radius(c6, omega)

    def test_a_quotient_near_the_ends_of_the_float_range(self) -> None:
        """``(1e300 / 1e-6)^(1/6) = 1e51`` and ``(1e-300 / 1e6)^(1/6) = 1e-51``."""
        assert AtomRegister.blockade_radius(1e300, 1e-6) == pytest.approx(1e51, rel=1e-14)
        assert AtomRegister.blockade_radius(1e-300, 1e6) == pytest.approx(1e-51, rel=1e-14)

    @pytest.mark.parametrize("name", ["c6", "omega"])
    @pytest.mark.parametrize(
        "wrap",
        [
            pytest.param(lambda v: torch.tensor(v, dtype=torch.float64), id="tensor ()"),
            pytest.param(
                lambda v: torch.tensor(v, dtype=torch.float64, requires_grad=True),
                id="tensor () requiring grad",
            ),
            pytest.param(lambda v: torch.tensor([v], dtype=torch.float64), id="tensor (1,)"),
            pytest.param(np.array, id="ndarray ()"),
        ],
    )
    def test_a_one_element_tensor_or_array_is_refused_naming_item(
        self, name: str, wrap: Callable[[float], Any]
    ) -> None:
        """
        #527 (D2): numbers only, as #770 decided for ``t`` and ``gamma``.

        The value was reported as "not a finite number > 0".  Following the
        hint gives the radius of the page, 8.69 µm at ``Ω = 4π rad/µs``.
        """
        values: dict[str, Any] = {"c6": DEFAULT_C6, "omega": OMEGA_REF}
        value = wrap(values[name])
        kind = "tensor" if isinstance(value, torch.Tensor) else "NumPy array"
        message = (
            f"{name} must be a finite number > 0, not a {kind}; got {value!r}. Pass "
            f"{name}.item() to use its value: no derivative with respect to {name} is taken."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.blockade_radius(**{**values, name: value})
        radius = AtomRegister.blockade_radius(**{**values, name: value.item()})
        assert radius == AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        assert radius == pytest.approx(8.69, abs=5e-3)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(torch.tensor(math.nan), id="tensor nan"),
            pytest.param(torch.tensor(-1.0), id="tensor -1"),
            pytest.param(torch.tensor(0.0), id="tensor 0"),
            pytest.param(torch.tensor(1 + 1j), id="complex"),
            pytest.param(torch.tensor(True), id="bool"),
            pytest.param(torch.empty((), device="meta"), id="meta"),
            pytest.param(np.array(math.inf), id="ndarray inf"),
        ],
    )
    def test_a_one_element_tensor_of_a_bad_value_is_refused_without_item(self, value: Any) -> None:
        """Its ``.item()`` would be refused too, so the hint is left out."""
        kind = "tensor" if isinstance(value, torch.Tensor) else "NumPy array"
        message = f"omega must be a finite number > 0, not a {kind}; got {value!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.blockade_radius(DEFAULT_C6, value)

    @pytest.mark.parametrize(
        "value",
        [torch.tensor([1.0, 2.0]), torch.ones(2, 1), np.array([1.0, 2.0])],
        ids=["tensor (2,)", "tensor (2, 1)", "ndarray (2,)"],
    )
    def test_a_tensor_or_array_of_more_elements_is_refused_naming_its_shape(
        self, value: Any
    ) -> None:
        kind = "tensor" if isinstance(value, torch.Tensor) else "NumPy array"
        message = (
            f"c6 must be a single finite number > 0, not a {kind} of shape {tuple(value.shape)}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            AtomRegister.blockade_radius(value, OMEGA_REF)

    @pytest.mark.parametrize(
        "value", [np.float64(OMEGA_REF), np.float32(OMEGA_REF), np.int64(12)], ids=repr
    )
    def test_numpy_scalars_are_numbers(self, value: Any) -> None:
        """``(C6/Ω)^(1/6)`` of the float the scalar holds."""
        expected = (DEFAULT_C6 / float(value)) ** (1 / 6)
        assert AtomRegister.blockade_radius(DEFAULT_C6, value) == pytest.approx(
            expected, rel=1e-15
        )


class TestScalarArgumentsAreNumbers:
    """#527 (D2): every ``_finite_number`` argument refuses a 0-d tensor, naming ``.item()``."""

    FIVE = torch.tensor(5.0, dtype=torch.float64)

    @staticmethod
    def _refusal(name: str, requirement: str, value: Any) -> str:
        return re.escape(
            f"{name} must be a {requirement}, not a tensor; got {value!r}. Pass "
            f"{name}.item() to use its value: no derivative with respect to {name} is taken."
        )

    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda a: AtomRegister.chain(3, a), id="chain"),
            pytest.param(lambda a: AtomRegister.ring(3, a), id="ring"),
            pytest.param(lambda a: AtomRegister.grid(1, 3, a), id="grid"),
        ],
    )
    def test_spacing(self, build: Callable[[Any], AtomRegister]) -> None:
        """With ``.item()``: atom 1 one spacing from atom 0, ``V_01 = C6/5^6 = 1`` for ``C6 = 5^6``."""
        with pytest.raises(
            ValueError, match=f"^{self._refusal('spacing', 'finite number > 0', self.FIVE)}$"
        ):
            build(self.FIVE)
        register = build(self.FIVE.item())
        positions = register.positions.tolist()
        assert math.dist(positions[0], positions[1]) == pytest.approx(5.0, rel=1e-14)
        assert register.interaction_matrix(5.0**6)[0, 1].item() == pytest.approx(1.0, rel=1e-14)

    def test_c6_of_interaction_matrix(self) -> None:
        """With ``.item()``: ``V_01 = 15625 / 5^6 = 1``, ``V_02 = 1/64``, as in the class docstring."""
        c6 = torch.tensor(15625.0, dtype=torch.float64)
        register = AtomRegister.chain(3, 5.0)
        with pytest.raises(ValueError, match=f"^{self._refusal('c6', 'finite number', c6)}$"):
            register.interaction_matrix(c6)  # type: ignore[arg-type]
        v = register.interaction_matrix(c6.item())
        assert (v[0, 1].item(), v[0, 2].item()) == (1.0, 1 / 64)

    def test_blockade_radius_of_the_graph(self) -> None:
        """With ``.item()``: a chain at 5 µm has its neighbours, not atoms 10 µm apart, inside 6 µm."""
        radius = torch.tensor(6.0)
        register = AtomRegister.chain(3, 5.0)
        message = self._refusal("blockade_radius", "finite number > 0", radius)
        with pytest.raises(ValueError, match=f"^{message}$"):
            register.interaction_graph(radius)  # type: ignore[arg-type]
        assert register.interaction_graph(radius.item()) == [(0, 1), (1, 2)]


def _names(violations: list[str]) -> list[str]:
    """The field each message starts with."""
    return [v.split(":")[0] for v in violations]


class TestDeviceViolations:
    """
    ``AtomRegister.device_violations`` against the register bounds of a device (#783).

    Aquila's numbers are typed in from the datasheet of Wurtz et al. (2023): user-defined
    sites at least 4 µm apart, a site pattern at most 75 µm wide and 76 µm high, which the
    Braket device schema defines as the largest difference between the x coordinates, and
    between the y coordinates, of two sites.  Distances are worked out by hand or by
    ``scipy.spatial.distance.pdist``, extents by ``numpy.ptp``.
    """

    #: The register fields of a device alone; the pulse fields play no part here.
    LIMITS = DeviceLimits(
        omega_max=math.inf,
        detuning_max=math.inf,
        duration_max=math.inf,
        omega_slew_max=math.inf,
        min_spacing=4.0,
        region=(75.0, 76.0),
    )

    def test_aquila_is_these_bounds(self) -> None:
        assert (AQUILA_LIMITS.min_spacing, AQUILA_LIMITS.region) == (4.0, (75.0, 76.0))
        # #794: rows 4 µm apart (Wurtz et al. 2023, §1.5; spacingVerticalMin = 4e-6 m) and
        # positions specified to 1e-8 m (positionResolution of Aquila's device properties).
        assert (AQUILA_LIMITS.min_row_spacing, AQUILA_LIMITS.position_resolution) == (4.0, 0.01)

    def test_a_pair_closer_than_the_spacing_is_named_with_its_distance(self) -> None:
        """Atoms 0 and 1 are 3.99 µm apart; 1 and 2 are 6.01 µm, 0 and 2 are 10 µm."""
        register = AtomRegister([[0.0, 0.0], [3.99, 0.0], [10.0, 0.0]])
        assert register.device_violations(self.LIMITS) == [
            "min_spacing: min |r_i − r_j| = 3.99 µm (atoms 0 and 1) is below 4 µm"
        ]

    def test_the_closest_pair_is_named_also_off_the_axes(self) -> None:
        """A 3-4-5 triangle scaled by 0.75: sides 2.25, 3 and 3.75 µm; atoms 0 and 1 closest."""
        register = AtomRegister([[10.0, 10.0], [12.25, 10.0], [10.0, 13.0]])
        assert register.device_violations(self.LIMITS) == [
            "min_spacing: min |r_i − r_j| = 2.25 µm (atoms 0 and 1) is below 4 µm"
        ]
        # 3² + 4² = 5², exact in float64: a diagonal pair at the bound passes; at (3, 3.99),
        # √(9 + 15.9201) = 4.99200 µm, it does not.
        five = dataclasses.replace(self.LIMITS, min_spacing=5.0)
        assert AtomRegister([[0.0, 0.0], [3.0, 4.0]]).device_violations(five) == []
        closer = AtomRegister([[0.0, 0.0], [3.0, 3.99]])
        assert closer.device_violations(five) == [
            "min_spacing: min |r_i − r_j| = 4.992 µm (atoms 0 and 1) is below 5 µm"
        ]

    def test_of_equally_close_pairs_the_first_is_named(self) -> None:
        """Pairs ``(i, j)``, ``i < j``, in lexicographic order: ``(0, 1)`` before ``(1, 2)``."""
        assert AtomRegister.chain(3, 3.5).device_violations(self.LIMITS) == [
            "min_spacing: min |r_i − r_j| = 3.5 µm (atoms 0 and 1) is below 4 µm"
        ]
        # Here the closest pair holds the last two rows.
        later = AtomRegister([[0.0, 0.0], [5.0, 0.0], [8.5, 0.0]])
        assert "(atoms 1 and 2)" in later.device_violations(self.LIMITS)[0]

    @pytest.mark.parametrize(
        ("spacing", "names"),
        [(4.0, []), (math.nextafter(4.0, 0.0), ["min_spacing"]), (math.nextafter(4.0, 5.0), [])],
    )
    def test_a_pair_exactly_at_the_spacing_passes(self, spacing: float, names: list[str]) -> None:
        """``d < min_spacing`` breaks the bound; the distances here are exact in float64."""
        assert _names(AtomRegister.chain(2, spacing).device_violations(self.LIMITS)) == names

    def test_too_wide_is_named_with_the_extent_in_x(self) -> None:
        register = AtomRegister([[-10.0, 0.0], [0.0, 30.0], [65.01, 5.0]])
        assert register.device_violations(self.LIMITS) == [
            "region: max x − min x = 75.01 µm exceeds the width 75 µm"
        ]

    def test_too_high_is_named_with_the_extent_in_y(self) -> None:
        register = AtomRegister([[0.0, -40.0], [5.0, 36.01], [-5.0, 0.0]])
        assert register.device_violations(self.LIMITS) == [
            "region: max y − min y = 76.01 µm exceeds the height 76 µm"
        ]

    @pytest.mark.parametrize(
        ("positions", "names"),
        [
            # Just inside and just outside each side, with both ends exact in float64.
            ([[0.0, 0.0], [75.0, 0.0]], []),
            ([[0.0, 0.0], [math.nextafter(75.0, 76.0), 0.0]], ["region"]),
            ([[0.0, 0.0], [0.0, 76.0]], []),
            ([[0.0, 0.0], [0.0, math.nextafter(76.0, 77.0)]], ["region"]),
            # Width is x and height is y: 75.5 µm fits along y but not along x.
            ([[0.0, 0.0], [0.0, 75.5]], []),
            ([[0.0, 0.0], [75.5, 0.0]], ["region"]),
            # Both sides at once: one message each, x first.
            ([[0.0, 0.0], [80.0, 80.0]], ["region", "region"]),
        ],
    )
    def test_each_side_of_the_region_alone(
        self, positions: list[list[float]], names: list[str]
    ) -> None:
        found = AtomRegister(positions).device_violations(self.LIMITS)
        assert _names(found) == names
        if len(found) == 2:
            assert "width" in found[0] and "height" in found[1]

    def test_every_bound_at_once_in_field_order(self) -> None:
        register = AtomRegister([[0.0, 0.0], [1.0, 0.0], [80.0, 80.0]])
        assert _names(register.device_violations(self.LIMITS)) == [
            "min_spacing",
            "region",
            "region",
        ]

    def test_a_shift_of_the_register_changes_nothing(self) -> None:
        """Both bounds are on differences of coordinates, so the origin does not matter."""
        rows = torch.tensor([[0.0, 0.0], [3.0, 0.0], [80.0, 80.0]], dtype=torch.float64)
        shifted = rows + torch.tensor([-1024.0, 512.0], dtype=torch.float64)
        found = AtomRegister(rows).device_violations(self.LIMITS)
        assert AtomRegister(shifted).device_violations(self.LIMITS) == found
        assert _names(found) == ["min_spacing", "region", "region"]

    def test_one_atom_has_no_pair_and_no_extent(self) -> None:
        tight = DeviceLimits(1.0, 1.0, 1.0, 1.0, min_spacing=1e9, region=(0.0, 0.0))
        assert AtomRegister([[3.0, -7.0]]).device_violations(tight) == []

    def test_without_register_fields_nothing_is_bounded(self) -> None:
        """The defaults, ``0`` and ``(inf, inf)``, keep any register."""
        loose = DeviceLimits(1.0, 1.0, 1.0, 1.0)
        register = AtomRegister([[0.0, 0.0], [1e-3, 0.0], [1e6, -1e6]])
        assert register.device_violations(loose) == []

    @pytest.mark.parametrize("seed", range(6))
    def test_against_scipy_on_random_registers(self, seed: int) -> None:
        """The flags and the numbers named, from ``pdist`` and ``ptp`` of the same positions."""
        rng = np.random.default_rng(seed)
        positions = rng.uniform(0.0, 90.0, size=(8, 2))
        found = AtomRegister(positions).device_violations(self.LIMITS)
        distances = scipy.spatial.distance.pdist(positions)
        pairs = list(itertools.combinations(range(8), 2))  # the order of pdist
        closest = int(np.argmin(distances))
        width, height = np.ptp(positions, axis=0)
        expected = []
        if distances[closest] < 4.0:
            i, j = pairs[closest]
            expected.append(
                f"min_spacing: min |r_i − r_j| = {distances[closest]:.6g} µm "
                f"(atoms {i} and {j}) is below 4 µm"
            )
        if width > 75.0:
            expected.append(f"region: max x − min x = {width:.6g} µm exceeds the width 75 µm")
        if height > 76.0:
            expected.append(f"region: max y − min y = {height:.6g} µm exceeds the height 76 µm")
        assert found == expected

    def test_the_random_registers_cover_both_outcomes_of_each_bound(self) -> None:
        """So that the comparison above is not one of empty lists."""
        flags = set()
        for seed in range(6):
            positions = np.random.default_rng(seed).uniform(0.0, 90.0, size=(8, 2))
            width, height = np.ptp(positions, axis=0)
            close = scipy.spatial.distance.pdist(positions).min() < 4.0
            flags |= {("spacing", close), ("width", width > 75.0), ("height", height > 76.0)}
        assert len(flags) == 6

    @pytest.mark.parametrize("geometry", ["chain", "ring", "grid"])
    @pytest.mark.parametrize("ratio", [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    def test_the_benchmark_grid_fits_aquila(self, geometry: str, ratio: float) -> None:
        """
        Four atoms at ``a = R_b · (V/Ω)^(−1/6)``, 12.76 to 4.03 µm (*Geometry* of the model
        page): every pair at least ``a`` apart, and at most ``3a = 38.3`` µm across.  The
        chain is one row and the grid's two rows are ``a`` apart; the ring of 4, whose rows
        are ``a/√2`` apart, keeps the row bound only up to ``V/Ω = 13.2``
        (:class:`TestRowSpacing`), so at 30 and 100 it breaks that bound alone.
        """
        a = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF) * ratio ** (-1 / 6)
        register = {
            "chain": AtomRegister.chain(4, a),
            "ring": AtomRegister.ring(4, a),
            "grid": AtomRegister.grid(2, 2, a),
        }[geometry]
        positions = register.positions.numpy()
        assert a > 4.03
        assert scipy.spatial.distance.pdist(positions).min() == pytest.approx(a, rel=1e-13)
        assert np.ptp(positions, axis=0).max() <= 3 * a + 1e-12 < 39.0
        rows_too_close = geometry == "ring" and ratio >= 30.0
        expected = ["min_row_spacing"] if rows_too_close else []
        assert _names(register.device_violations(AQUILA_LIMITS)) == expected

    def test_the_model_pages_bounds_on_v_over_omega(self) -> None:
        """
        *Hardware realism*: ``0.04 ≤ V/Ω ≤ 105`` at the reference Ω for a row of 6 atoms.
        ``a = R_b (V/Ω)^(−1/6)`` is 4 µm at ``V/Ω = (R_b/4)⁶ = 105.3``, and the row of 6,
        ``5a`` long, is 75 µm at ``(R_b/15)⁶ = 0.0379``.
        """
        radius = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        assert (radius / 4) ** 6 == pytest.approx(105.3, abs=0.05)
        assert (radius / 15) ** 6 == pytest.approx(0.0379, abs=5e-5)
        cases = [(105.0, []), (106.0, ["min_spacing"]), (0.04, []), (0.037, ["region"])]
        for ratio, names in cases:
            row = AtomRegister.chain(6, radius * ratio ** (-1 / 6))
            assert _names(row.device_violations(AQUILA_LIMITS)) == names


class TestRowSpacing:
    """
    The row bound of ``AtomRegister.device_violations`` (#794).

    Aquila's rule, from Wurtz et al. (2023, §1.2): "every site be set in a row, which means
    that the Y coordinate must be either equal or at least 4µm away from all other sites".
    "Equal" is equal as the device takes a coordinate, a multiple of its position resolution
    (``positionResolution`` of the Braket device properties, 1e-8 m), to which the Braket
    SDK's ``AtomArrangement.discretize`` rounds every coordinate.  The expected rows are
    worked out by hand, or by that rounding in :mod:`decimal` as the SDK does it, and the
    gaps by brute force over all pairs.
    """

    #: The two row fields alone; every other bound is open.
    ROWS = DeviceLimits(
        omega_max=math.inf,
        detuning_max=math.inf,
        duration_max=math.inf,
        omega_slew_max=math.inf,
        min_row_spacing=4.0,
        position_resolution=0.01,
    )

    def test_two_rows_closer_than_the_bound_are_named_with_their_gap(self) -> None:
        """Rows ``y = 0`` (atoms 0 and 2) and ``y = 3.99`` (atom 1); every pair > 4 µm apart."""
        register = AtomRegister([[0.0, 0.0], [10.0, 3.99], [20.0, 0.0]])
        assert register.device_violations(self.ROWS) == [
            "min_row_spacing: min |y_i − y_j| of two rows = 3.99 µm (atoms 0 and 1) is below 4 µm"
        ]

    def test_of_equally_close_rows_the_lowest_pair_is_named(self) -> None:
        """Rows at 0, 3 and 6 µm: both gaps are 3 µm, and the one at the bottom is named."""
        register = AtomRegister([[0.0, 6.0], [10.0, 3.0], [20.0, 0.0]])
        assert register.device_violations(self.ROWS) == [
            "min_row_spacing: min |y_i − y_j| of two rows = 3 µm (atoms 1 and 2) is below 4 µm"
        ]

    @pytest.mark.parametrize(
        ("gap", "names"),
        [
            (4.0, []),
            (math.nextafter(4.0, 0.0), ["min_row_spacing"]),
            (math.nextafter(4.0, 5.0), []),
        ],
    )
    def test_rows_exactly_at_the_bound_pass(self, gap: float, names: list[str]) -> None:
        """``gap < min_row_spacing`` breaks it, on the nominal ``y``, as for ``min_spacing``."""
        register = AtomRegister([[0.0, 0.0], [10.0, gap]])
        assert _names(register.device_violations(self.ROWS)) == names

    def test_one_row_never_breaks_it(self) -> None:
        one_row = AtomRegister([[0.0, 5.0], [7.0, 5.0], [50.0, 5.0]])
        assert one_row.device_violations(self.ROWS) == []
        assert AtomRegister([[1.0, 2.0]]).device_violations(self.ROWS) == []
        assert AtomRegister.chain(6, 4.0335).device_violations(self.ROWS) == []

    @pytest.mark.parametrize(
        ("ys", "names", "gap"),
        [
            # 0.004 and 0 both round to 0: one row.
            ((0.0, 0.004), [], None),
            # 0.006 rounds to 0.01: two rows, 0.006 µm apart.
            ((0.0, 0.006), ["min_row_spacing"], "0.006"),
            # Rounding, not a tolerance: 0.004 and 0.006 are 0.002 µm apart but round to
            # 0 and 0.01, two rows; 0.006 and 0.014 are 0.008 µm apart and both round to 0.01.
            ((0.004, 0.006), ["min_row_spacing"], "0.002"),
            ((0.006, 0.014), [], None),
        ],
    )
    def test_a_row_is_the_sites_whose_y_rounds_to_one_multiple_of_the_resolution(
        self, ys: tuple[float, float], names: list[str], gap: str | None
    ) -> None:
        register = AtomRegister([[0.0, ys[0]], [10.0, ys[1]]])
        found = register.device_violations(self.ROWS)
        assert _names(found) == names
        if gap is not None:
            assert f"= {gap} µm (atoms 0 and 1)" in found[0]

    def test_the_resolution_absorbs_the_rounding_of_the_rings_sines(self) -> None:
        """
        ``AtomRegister.ring(4, a)`` puts atom 2 at ``y = R sin π ≈ 5e-16`` µm, not at 0.  On
        the device's grid of 0.01 µm that is atom 0's row, and the ring at ``V/Ω = 10`` has
        rows ``a/√2 = 4.19`` µm apart.  With ``position_resolution = 0`` every ``y`` is
        compared exactly, atoms 0 and 2 are two rows, and the bound breaks.
        """
        a = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF) * 10.0 ** (-1 / 6)
        ring = AtomRegister.ring(4, a)
        y = ring.positions[:, 1].tolist()
        assert y[0] == 0.0 and 0.0 < y[2] < 1e-15
        assert ring.device_violations(self.ROWS) == []
        exact = dataclasses.replace(self.ROWS, position_resolution=0.0)
        (found,) = ring.device_violations(exact)
        assert found.startswith("min_row_spacing:") and "(atoms 0 and 2)" in found

    def test_every_bound_at_once_in_field_order(self) -> None:
        """Spacing, then width and height, then rows: the field order of ``DeviceLimits``."""
        limits = dataclasses.replace(
            TestDeviceViolations.LIMITS, min_row_spacing=4.0, position_resolution=0.01
        )
        register = AtomRegister([[0.0, 0.0], [1.0, 0.0], [40.0, 2.0], [80.0, 80.0]])
        assert _names(register.device_violations(limits)) == [
            "min_spacing",
            "region",
            "region",
            "min_row_spacing",
        ]

    def test_without_the_row_fields_rows_are_not_bounded(self) -> None:
        """Both default to 0, so a ``DeviceLimits`` written before #794 means what it did."""
        loose = DeviceLimits(1.0, 1.0, 1.0, 1.0, min_spacing=4.0, region=(75.0, 76.0))
        assert (loose.min_row_spacing, loose.position_resolution) == (0.0, 0.0)
        assert AtomRegister([[0.0, 0.0], [10.0, 1e-3]]).device_violations(loose) == []

    @pytest.mark.parametrize(
        ("ratio", "gap"),
        [(10.0, 4.18751), (13.1, 4.00323), (13.2, 3.99816), (30.0, 3.48687), (100.0, 2.85292)],
    )
    def test_the_ring_of_four_keeps_the_bound_up_to_v_over_omega_13_2(
        self, ratio: float, gap: float
    ) -> None:
        """
        The ring of 4 is a square on a corner, atoms at ``y = 0, ±R`` with ``R = a/√2``.  Its
        rows are ``R`` apart, and ``R >= 4`` µm while ``V/Ω = (R_b/a)⁶ <= (R_b/(4√2))⁶``,
        13.16 at the reference Ω (#794's table: 4.19, 3.49 and 2.85 µm at 10, 30 and 100).
        """
        radius = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        assert (radius / (4 * math.sqrt(2))) ** 6 == pytest.approx(13.16, abs=5e-3)
        a = radius * ratio ** (-1 / 6)
        assert a / math.sqrt(2) == pytest.approx(gap, abs=5e-6)
        found = AtomRegister.ring(4, a).device_violations(AQUILA_LIMITS)
        if gap >= 4.0:
            assert found == []
        else:
            (message,) = found
            pair = re.search(r"\(atoms (\d) and (\d)\)", message)
            assert pair is not None
            # Atom 1 is the top row and atom 3 the bottom; the middle row holds 0 and 2.
            assert {int(pair[1]), int(pair[2])} in ({0, 3}, {2, 3}, {0, 1}, {1, 2})
            assert message == (
                f"min_row_spacing: min |y_i − y_j| of two rows = {gap:.6g} µm "
                f"(atoms {pair[1]} and {pair[2]}) is below 4 µm"
            )

    @pytest.mark.parametrize(
        ("ratio", "names"), [(10.0, []), (30.0, []), (100.0, ["min_row_spacing"])]
    )
    def test_the_ring_of_six(self, ratio: float, names: list[str]) -> None:
        """
        A hexagon with a corner on the x axis has rows at ``y = 0, ±a√3/2``: 5.13, 4.27 and
        3.49 µm apart at ``V/Ω = 10, 30, 100`` (#794's table), so only 100 breaks the bound;
        the threshold is ``(R_b √3/8)⁶ = 44.4``.
        """
        radius = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF)
        assert (radius * math.sqrt(3) / 8) ** 6 == pytest.approx(44.43, abs=5e-3)
        a = radius * ratio ** (-1 / 6)
        found = AtomRegister.ring(6, a).device_violations(AQUILA_LIMITS)
        assert _names(found) == names
        if found:
            assert f"= {a * math.sqrt(3) / 2:.5g}" in found[0]

    def test_the_ring_of_four_turned_onto_rows_keeps_the_bound(self) -> None:
        """
        Turned by 45°, the square stands on a side: two rows ``a`` apart, 4.03 µm at
        ``V/Ω = 100``, with the same pairwise distances and so the same couplings.
        """
        a = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF) * 100.0 ** (-1 / 6)
        ring = AtomRegister.ring(4, a)
        c = s = math.sqrt(0.5)
        turn = torch.tensor([[c, s], [-s, c]], dtype=torch.float64)  # rows r ↦ (R(45°) r)ᵀ
        turned = AtomRegister(ring.positions @ turn)
        v_ring = ring.interaction_matrix(DEFAULT_C6)
        assert torch.allclose(turned.interaction_matrix(DEFAULT_C6), v_ring, rtol=1e-12)
        assert _names(ring.device_violations(AQUILA_LIMITS)) == ["min_row_spacing"]
        assert turned.device_violations(AQUILA_LIMITS) == []
        # Shifted to the origin, the turned square is the 2 × 2 grid's, ``(c · a, r · a)``,
        # with the ring's atoms 0, 1, 2, 3 at the grid's 3, 2, 0, 1 (#797: the benchmark's
        # preset refuses the ring rather than turning it into the grid's positions).
        shifted = turned.positions - turned.positions.min(dim=0).values
        grid = AtomRegister.grid(2, 2, a).positions
        assert torch.allclose(shifted, grid[[3, 2, 0, 1]], rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("rows", "cols"), [(2, 2), (2, 3), (3, 2)])
    def test_the_grids_rows_are_a_apart(self, rows: int, cols: int) -> None:
        """At ``V/Ω = 100`` the rows are ``a = 4.03`` µm apart; at ``a = 3.99`` they are not."""
        a = AtomRegister.blockade_radius(DEFAULT_C6, OMEGA_REF) * 100.0 ** (-1 / 6)
        assert AtomRegister.grid(rows, cols, a).device_violations(AQUILA_LIMITS) == []
        close = AtomRegister.grid(rows, cols, 3.99).device_violations(AQUILA_LIMITS)
        assert _names(close) == ["min_spacing", "min_row_spacing"]
        assert "min |y_i − y_j| of two rows = 3.99 µm" in close[1]

    @staticmethod
    def _rows_as_the_sdk_rounds(ys: list[float]) -> list[int]:
        """Row keys as ``AtomArrangement.discretize`` rounds: ``round(Decimal(y) / res)``."""
        step = decimal.Decimal("0.01")
        return [round(decimal.Decimal(y) / step) for y in ys]

    @staticmethod
    def _random_rows(seed: int) -> np.ndarray:
        """8 atoms on 3 random rows in ``[0, 40]`` µm, each ``y`` within 0.004 µm of its row."""
        rng = np.random.default_rng(seed)
        levels = rng.uniform(0.0, 40.0, size=3)
        y = levels[rng.integers(0, 3, size=8)] + rng.uniform(-0.004, 0.004, size=8)
        return np.stack([10.0 * np.arange(8), y], axis=1)

    @classmethod
    def _gap_over_all_pairs(cls, ys: list[float]) -> float:
        """The smallest ``|y_i − y_j|`` of two atoms in different rows; ``inf`` for one row."""
        keys = cls._rows_as_the_sdk_rounds(ys)
        across = [
            abs(ys[i] - ys[j])
            for i, j in itertools.combinations(range(len(ys)), 2)
            if keys[i] != keys[j]
        ]
        return min(across, default=math.inf)

    @pytest.mark.parametrize("seed", range(8))
    def test_against_the_sdks_rounding_and_all_pairs(self, seed: int) -> None:
        positions = self._random_rows(seed)
        ys = positions[:, 1].tolist()
        keys = self._rows_as_the_sdk_rounds(ys)
        gap = self._gap_over_all_pairs(ys)
        found = AtomRegister(positions).device_violations(self.ROWS)
        if gap >= 4.0:
            assert found == []
            return
        (message,) = found
        pair = re.search(r"\(atoms (\d+) and (\d+)\)", message)
        assert pair is not None
        i, j = int(pair[1]), int(pair[2])
        assert i < j and keys[i] != keys[j] and abs(ys[i] - ys[j]) == gap
        assert message == (
            f"min_row_spacing: min |y_i − y_j| of two rows = {gap:.6g} µm "
            f"(atoms {i} and {j}) is below 4 µm"
        )

    def test_the_random_registers_cover_both_outcomes(self) -> None:
        """So that the comparison above is not one of empty lists, nor of one row only."""
        gaps = [self._gap_over_all_pairs(self._random_rows(s)[:, 1].tolist()) for s in range(8)]
        assert all(math.isfinite(g) for g in gaps)
        assert {g < 4.0 for g in gaps} == {True, False}
