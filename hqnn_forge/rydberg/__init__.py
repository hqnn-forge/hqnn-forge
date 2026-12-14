"""
hqnn_forge.rydberg
==================
A small simulated array of neutral atoms, evolving continuously in time under
the Rydberg Hamiltonian.  The model, its units and every convention are
specified in ``docs/rydberg-model.md``; this package implements it.

Units: ħ = 1, angular frequencies in rad/µs, lengths in µm, times in µs.

The matrices are dense and built in torch (``float64`` / ``complex128``),
without a PennyLane device: PennyLane's own ``qml.pulse.rydberg_interaction``
and ``rydberg_drive`` (up to PennyLane 0.45; 0.46 removes ``qml.pulse``) need
JAX, which this library does not depend on.

Exported symbols
----------------
AtomRegister          Atom positions in µm; chain, ring and grid constructors, C6/r^6 couplings, blockade radius, device limits.
rydberg_hamiltonian   Dense 2^n x 2^n Hamiltonian of a register, for one or a batch of pulses.
evolve                ρ(t) from all atoms in |g⟩: exact without dephasing, Strang splitting with it.
readout               ⟨n_i⟩ of every atom, optionally ⟨n_i n_j⟩ of every pair, from the diagonal of ρ, over any batch axes.
step_count            A count of splitting steps for evolve whose estimated feature or state error is at most tol.
PulseEncoding         Inputs to bounded detunings, Δ_i = Δ_max · σ(x_i), with the fixed Ω and T.
GlobalDrivePulseEncoding  Device-compatible variant: quantised pattern Δ_i = Δ_local · h_i, ramped global Ω.
DeviceLimits          Bounds on Ω, |Δ|, the duration, the slew of Ω and its shortest time step, and on a register's spacing, region and rows.
AQUILA_LIMITS         QuEra Aquila's DeviceLimits from docs/rydberg-model.md.
RydbergFeatureMap     Fixed map from a batch of inputs to ⟨n_i⟩ (optionally ⟨n_i n_j⟩), exact or from shots, at one or several readout times.
DEFAULT_C6            C6 of two 87Rb atoms in 70S, 2π × 862 690 MHz µm^6, in rad/µs · µm^6.
MAX_ATOMS             Largest register rydberg_hamiltonian, evolve, readout and the feature map accept (10).
to_braket_ahs         The map's programs (one per sample and readout time) as Braket AnalogHamiltonianSimulation objects; the braket extra.
features_from_braket_ahs  The map's features from the shots of those programs, erasures dropped.
shortest_drive_step_ns  The shortest step of a program's Ω in ns once the SDK rounds it to Aquila's 1 ns grid.
"""

from hqnn_forge.rydberg.braket_ahs import (
    features_from_braket_ahs,
    shortest_drive_step_ns,
    to_braket_ahs,
)
from hqnn_forge.rydberg.feature_map import (
    AQUILA_LIMITS,
    DeviceLimits,
    GlobalDrivePulseEncoding,
    PulseEncoding,
    RydbergFeatureMap,
)
from hqnn_forge.rydberg.hamiltonian import DEFAULT_C6, MAX_ATOMS, rydberg_hamiltonian
from hqnn_forge.rydberg.lindblad import evolve, readout, step_count
from hqnn_forge.rydberg.register import AtomRegister

__all__: list[str] = [
    "AQUILA_LIMITS",
    "DEFAULT_C6",
    "MAX_ATOMS",
    "AtomRegister",
    "DeviceLimits",
    "GlobalDrivePulseEncoding",
    "PulseEncoding",
    "RydbergFeatureMap",
    "evolve",
    "features_from_braket_ahs",
    "readout",
    "rydberg_hamiltonian",
    "shortest_drive_step_ns",
    "step_count",
    "to_braket_ahs",
]
