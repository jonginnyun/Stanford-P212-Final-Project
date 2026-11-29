# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Central boson Hamiltonian checks
#
# Mode 0 is the central mode and the remaining modes are leaves. Each matrix
# element uses the supplied Fock basis, with the bra labeling the row and the
# ket labeling the column. The examples use real couplings.

# %%
from pathlib import Path
import sys

import numpy as np

working_directory = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for directory in (working_directory, *working_directory.parents):
    if (directory / "Numerics" / "hamiltonian.py").is_file():
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        break
else:
    raise FileNotFoundError("Open the notebook from within the project directory.")

from Numerics.hamiltonian import (
    a_i_dagger_op,
    a_i_op,
    central_boson_hamiltonian,
    complete_fock_basis,
    g_ij,
    n_i_k_pow,
)

# %% [markdown]
# ## Ladder, number, and hopping operators
#
# Creating a boson in mode 0 of $|1,1\rangle$ gives $\sqrt{2}|2,1\rangle$.
# Annihilating a boson in mode 1 gives $|1,0\rangle$. Annihilation of an
# empty mode returns zero amplitude. In the two-boson sector, $n_0^2$ has
# diagonal entries 0, 1, and 4. The hopping term moves one boson at a time
# and has amplitude $g\sqrt{2}$ between adjacent states in this basis.

# %%
creation_amplitude, created_state = a_i_dagger_op((1, 1), mode_index=0)
annihilation_amplitude, reduced_state = a_i_op((1, 1), mode_index=1)
empty_mode_amplitude, _ = a_i_op((2, 0), mode_index=1)

assert created_state == (2, 1)
assert reduced_state == (1, 0)
np.testing.assert_allclose(
    [creation_amplitude, annihilation_amplitude, empty_mode_amplitude],
    [np.sqrt(2), 1, 0],
)

basis = complete_fock_basis(N=2, number_of_modes=2)
assert basis == [(0, 2), (1, 1), (2, 0)]
number_squared = n_i_k_pow(basis, mode_index=0, k=2)
np.testing.assert_array_equal(number_squared, np.diag([0, 1, 4]))

coupling = 2.0
hopping_amplitude = coupling * np.sqrt(2)
hopping = g_ij(basis, coupling)
expected_hopping = hopping_amplitude * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
np.testing.assert_allclose(hopping, expected_hopping)
print("Basis", basis)
print("Hopping matrix")
print(hopping)

# %% [markdown]
# ## Two bosons and one leaf
#
# Take $K=5$, $\delta=-3$, and $g=2$. In the basis above, the Kerr term
# contributes $[0,0,5]$ and the leaf energy contributes $[-6,-3,0]$ to the
# diagonal. Together with hopping, these give
#
# $$
# H=\begin{pmatrix}
# -6 & 2\sqrt{2} & 0 \\
# 2\sqrt{2} & -3 & 2\sqrt{2} \\
# 0 & 2\sqrt{2} & 5
# \end{pmatrix}.
# $$

# %%
basis, hamiltonian = central_boson_hamiltonian(
    N=2, number_of_leaves=1, g_list=[2], K=5, delta_list=[-3]
)
expected_hamiltonian = np.array(
    [
        [-6, hopping_amplitude, 0],
        [hopping_amplitude, -3, hopping_amplitude],
        [0, hopping_amplitude, 5],
    ]
)
assert basis == [(0, 2), (1, 1), (2, 0)]
np.testing.assert_allclose(hamiltonian, expected_hamiltonian)
print(hamiltonian)

# %% [markdown]
# ## Separate photon-number sectors
#
# Hopping conserves total photon number. Including lower sectors gives a
# vacuum block, a one-photon block, and the two-photon block above, in that
# order. All matrix elements between different sectors vanish.

# %%
combined_basis, combined_hamiltonian = central_boson_hamiltonian(
    N=2,
    number_of_leaves=1,
    g_list=[2],
    K=5,
    delta_list=[-3],
    include_lower_sectors=True,
)
assert combined_basis == [(0, 0), (0, 1), (1, 0), *basis]
expected_combined = np.zeros((6, 6))
expected_combined[1:3, 1:3] = [[-3, 2], [2, 0]]
expected_combined[3:, 3:] = expected_hamiltonian
np.testing.assert_allclose(combined_hamiltonian, expected_combined)
print(combined_hamiltonian)

# %% [markdown]
# ## One photon and two resonant leaves
#
# With zero detunings, the central mode couples to a single linear combination
# of the two leaf modes. The orthogonal leaf combination has zero energy. The
# nonzero eigenvalues are $\pm\sqrt{g_1^2+g_2^2}$. The Kerr term vanishes because
# the central mode has at most one photon.

# %%
resonant_hamiltonian = central_boson_hamiltonian(
    N=1, number_of_leaves=2, g_list=[3, 4], K=5, return_basis=False
)
eigenvalues = np.linalg.eigvalsh(resonant_hamiltonian)
np.testing.assert_allclose(eigenvalues, [-5, 0, 5], atol=1e-12)
print("Eigenvalues", eigenvalues)
