"""Tableaux for non-linearly partitioned Runge-Kutta (NPRK) methods"""
import math
from functools import cached_property
from numbers import Integral, Real

import numpy as np

# For readability and generality, the tableaux are defined as dictionaries, but
# converted to Numpy arrays in practice.

_Tensor = dict[tuple[int, ...], float]


def _check_tensor(tensor: _Tensor, num_indices: int, name: str = "Tensor"):
    """Checks Butcher tensor (a_ijk) or weighting matrix (b_jk)."""

    if not isinstance(tensor, dict):
        raise TypeError(f"{name} must be a dictionary")
    if not tensor:
        raise ValueError(f"{name} must contain at least one entry")

    for indices, value in tensor.items():
        if not isinstance(indices, tuple):
            raise TypeError(f"{name} keys must be tuples")
        if len(indices) != num_indices:
            raise ValueError(f"{name} keys must have {num_indices} indices")
        if not all(isinstance(ind, Integral) and not isinstance(ind, bool)
                   for ind in indices):
            raise TypeError(f"{name} keys must be composed of integers")
        if any(ind < 0 for ind in indices):
            raise ValueError(f"{name} indices must be nonnegative")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} values must be real numbers")
        if not math.isfinite(value):
            raise ValueError(f"{name} values must be finite")


def _convert_tensor(tensor: _Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Converts keys and values to two NumPy arrays."""

    num_entries = len(tensor)
    num_indices = len(tuple(tensor.keys())[0])

    tensor_indices = np.zeros((num_entries, num_indices), dtype=int)
    tensor_values = np.zeros(num_entries, dtype=float)

    for i, (key, value) in enumerate(tensor.items()):
        tensor_indices[i, :] = key
        tensor_values[i] = value

    # Remove zeros
    zero_locs = np.where(np.abs(tensor_values) <= 1e-15)[0]
    tensor_indices = np.delete(tensor_indices, zero_locs, 0)
    tensor_values = np.delete(tensor_values, zero_locs, 0)

    # Sort by indices i, then j, then k
    sort_ord = np.lexsort(np.flip(tensor_indices, 1).T)
    tensor_indices = tensor_indices[sort_ord]
    tensor_values = tensor_values[sort_ord]

    return tensor_indices, tensor_values


class NPRKTableau:
    """Tableau for non-linearly partitioned Runge-Kutta (NPRK) methods.
    Since the Butcher tensors, a, and weight matrices, b, each have an extra dimension, they will
    typically be sparse and are stored accordingly.

    The tableau itself is general, but the stepper currently supports only sequentially
    coupled tableaux. The properties marked "sequential" below are helpers for the stepper and
    assume each stage i >= 1 has exactly one implicit term and no dependence on later stages.

    :arg a: Butcher tensor as a :class:`dict`. The keys are tuples of three integers
            (i,j,k) and the values are a_ijk.
    :arg b: Weighting matrix as a :class:`dict`. The keys are tuples of two integers (j,k) and
            the values are b_jk. The indices j and k must refer to stages
            that exist in a.
    :arg order: The order of accuracy of the scheme.
    """

    def __init__(self, a: _Tensor, b: _Tensor, order: int):

        if isinstance(order, bool) or not isinstance(order, Integral):
            raise TypeError("order must be an integer")
        if order < 1:
            raise ValueError("order must be positive")
        self.order = int(order)

        _check_tensor(a, 3, "Butcher tensor")
        self.a_indices, self.a_values = _convert_tensor(a)
        if not self.a_indices.size:
            raise ValueError("Butcher tensor must contain a nonzero coefficient")

        self.c_values = self._abscissae()

        _check_tensor(b, 2, "Weighting matrix")
        self.b_indices, self.b_values = _convert_tensor(b)
        if not self.b_indices.size:
            raise ValueError("Weighting matrix must contain a nonzero coefficient")
        if np.any(self.b_indices >= self.num_stages):
            raise ValueError("Weighting matrix indices must refer to stages in the "
                             f"Butcher tensor (0 to {self.num_stages - 1})")

    def _abscissae(self) -> np.ndarray:
        """Sum the coefficients for each stage, including stage zero."""

        c = np.zeros(self.num_stages)

        for ijk, a_ijk in zip(self.a_indices, self.a_values):

            c[ijk[0]] += a_ijk

        return c

    @cached_property
    def all_indices(self):
        """All indices (j,k) for which the operator F(Y_j,Y_k) needs to be evaluated"""

        pair_list = np.vstack((self.a_indices[:, 1:], self.b_indices))

        unique_pairs = np.unique(pair_list, axis=0)

        return unique_pairs

    @cached_property
    def _impl_locs(self):
        """Mask of entries a_ijk that are implicit (j == i or k == i)"""
        a_indices = self.a_indices
        mask = (a_indices[:, 0] == a_indices[:, 1]) | (a_indices[:, 0] == a_indices[:, 2])
        return mask

    @cached_property
    def impl_indices(self):
        """Sequential: pairs (j,k) of the implicit terms, one per stage starting at stage 1"""
        pairs = self.a_indices[self._impl_locs, 1:]
        return pairs

    @cached_property
    def expl_indices(self):
        """Sequential: pairs (j,k) that are not an implicit term of any stage"""
        impl_indices = self.impl_indices
        all_indices = self.all_indices

        # Determine which indices are not found via implicit solves and negate
        mask_inv = np.array([np.any(np.all(impl_indices == row, axis=1))
                             for row in all_indices])
        pairs = all_indices[~mask_inv]

        pairs = np.unique(pairs, axis=0)

        return pairs

    @cached_property
    def impl_coeffs(self):
        """Sequential: implicit coefficients a_ijk, aligned with impl_indices"""
        coeffs = self.a_values[self._impl_locs]
        return coeffs

    @cached_property
    def impl_args(self):
        """Sequential: implicit argument (0 if j == i, 1 if k == i), aligned with impl_indices"""
        stage = self.a_indices[self._impl_locs, 0]
        args = np.array(self.impl_indices[:, 1] == stage, dtype=int)
        return args

    @cached_property
    def a_list(self):
        """Sequential: for each stage, the explicit terms as a tuple (jk, a_ijk)"""
        a_indices = self.a_indices
        a_values = self.a_values

        unique_i = np.unique(a_indices[:, 0])

        a_list_ = []

        for i in unique_i:
            # Filter out implicit part
            locs = np.where((a_indices[:, 0] == i)
                            & (a_indices[:, 1] != i)
                            & (a_indices[:, 2] != i))[0]
            # Store as tuple of jk, a_ijk (for fixed i)
            a_list_.append((a_indices[locs, 1:], a_values[locs]))

        return a_list_

    @cached_property
    def expl_solve_dict(self):
        """Sequential: expl_indices grouped by the stage after which both arguments are known"""
        pairs_by_stage = {}
        for pair in self.expl_indices:
            pairs_by_stage.setdefault(max(pair), []).append(pair)
        return pairs_by_stage

    @cached_property
    def num_stages(self):
        """Number of stages, including stage zero"""
        ns = np.max(self.a_indices[:, 0]) + 1
        return ns

    @cached_property
    def is_stiffly_accurate(self):
        """Return whether the last stage equals the weighted output."""
        last_row = self.a_indices[:, 0] == self.num_stages - 1

        return bool(np.array_equal(self.a_indices[last_row, 1:], self.b_indices)
                    and np.allclose(self.a_values[last_row], self.b_values,
                                    rtol=1e-12, atol=1e-14))

    @cached_property
    def is_imex(self):
        """Sequential: indicator if all implicit terms are in the same argument"""
        is_imex_ = len(np.unique(self.impl_args)) == 1
        return is_imex_

    @cached_property
    def is_seq_coupled(self):
        """Indicator if the tableau is sequentially coupled"""
        pairs = self.all_indices
        return bool(np.all(np.abs(pairs[:, 0] - pairs[:, 1]) <= 1))


# Midpoint and Crank-Nicolson (5.19)
mp_a = {(1, 1, 0): 0.5,
        (2, 1, 0): 0.0, (2, 1, 2): 0.5}
mp_b = {(1, 0): 0.0, (1, 2): 1.0}
mp_order = 2

cn_a = {(1, 1, 0): 0.5,
        (2, 1, 0): 0.5, (2, 1, 2): 0.5}
cn_b = {(1, 0): 0.5, (1, 2): 0.5}
cn_order = 2

# Second-order stiffly accurate scheme
stiff2_a = {(1, 0, 0): 0.5, (1, 1, 0): 0.5,
            (2, 0, 0): 0.5, (2, 1, 2): 0.5}
stiff2_b = {(0, 0): 0.5, (1, 2): 0.5}
stiff2_order = 2

imim_tableau_dict = {"mp": (mp_a, mp_b, mp_order),
                     "cn": (cn_a, cn_b, cn_order),
                     "stiff2": (stiff2_a, stiff2_b, stiff2_order)}


class IMIMNPRKTableau(NPRKTableau):
    """Implements various IMIM NPRK tableaux.

    :arg name: Tableau name. Must be 'mp', 'cn', or 'stiff2'."""

    def __init__(self, name: str):
        try:
            a, b, order = imim_tableau_dict[name]
        except KeyError:
            raise NotImplementedError("No IMIM NPRK tableau for that name. "
                                      f"Valid options are: {list(imim_tableau_dict.keys())}")

        super().__init__(a, b, order)


# Eqn. (5.2), also called Euler
imex_121_a = {(1, 1, 0): 1.0}
imex_121_b = {(1, 0): 1.0}
imex_121_order = 1

# Eqn. (5.3), also called Midpoint
imex_231_a = {(1, 1, 0): 0.5}
imex_231_b = {(1, 1): 1.0}
imex_231_order = 2

# Eqn. (5.6)
imex_232a_a = {(1, 1, 0): 1.0 + 1/np.sqrt(2), (2, 1, 0): -2.0 - 3/np.sqrt(2),
               (2, 2, 1): 1.0 + 1/np.sqrt(2)}
imex_232a_b = {(1, 0): 1/np.sqrt(2), (2, 1): 1.0 - 1/np.sqrt(2)}
imex_232a_order = 2

imex_232b_a = {(1, 1, 0): 1.0 - 1/np.sqrt(2), (2, 1, 0): -2.0 + 3/np.sqrt(2),
               (2, 2, 1): 1.0 - 1/np.sqrt(2)}
imex_232b_b = {(1, 0): -1/np.sqrt(2), (2, 1): 1.0 + 1/np.sqrt(2)}
imex_232b_order = 2

# (NOTE): Eqn. (5.9) lists two 4 stage methods but they are not included as they
# required a fully explicit stage and are incompatible with the stepper

# Eqn. (5.11)
imex_243si_a = {(1, 1, 0): 0.553658000000000,
                (2, 1, 0): 1.565480078356882, (2, 2, 1): 0.553658000000000,
                (3, 1, 0): 0.258254432834781, (3, 2, 1): -0.448126696979816,
                (3, 3, 2): 0.553658000000000}
imex_243si_b = {(1, 0): 0.768106900000000, (2, 1): -0.005484900000000,
                (3, 2): 0.237378000000000}
imex_243si_order = 2

# Eqn. (5.13)
imex_243sisa_a = {(1, 1, 0): 0.386585000000000,
                  (2, 1, 0): 1.027233588987035, (2, 2, 1): 0.386585000000000,
                  (3, 1, 0): 0.733856970649542, (3, 2, 1): -0.120441970649542,
                  (3, 3, 2): 0.386585000000000}
imex_243sisa_b = {(1, 0): 0.733856970649542, (2, 1): -0.120441970649542,
                  (3, 2): 0.386585000000000}
imex_243sisa_order = 2

# Eqn. (5.14)
imex_354sa_a = {(1, 1, 0): 1.0,
                (2, 1, 0): -2/3, (2, 2, 1): 2/3,
                (3, 1, 0): 5/12, (3, 2, 1): -5/12, (3, 3, 2): 1/2,
                (4, 1, 0): -1/2, (4, 2, 1): 1/6, (4, 3, 2): 2/3, (4, 4, 3): 2/3}
imex_354sa_b = {(1, 0): -1/2, (2, 1): 1/6, (3, 2): 2/3, (4, 3): 2/3}
imex_354sa_order = 3

# Eqn. (5.15)
imex_354si_a = {(1, 1, 0): 0.54000000000000000000,
                (2, 1, 0): 0.10402085874596586377, (2, 2, 1): 0.54000000000000000000,
                (3, 1, 0): -1.2409681743028102473, (3, 2, 1): 0.42383482979738431001,
                (3, 3, 2): 0.54000000000000000000,
                (4, 1, 0): 0.42903447708369521671, (4, 2, 1): -1.0829950086155536734,
                (4, 3, 2): 0.24651165580639138296, (4, 4, 3): 0.54000000000000000000}
imex_354si_b = {(1, 0): -0.32058288115984556996, (2, 1): 1.0095140978756513629,
                (3, 2): 0.044585281470753018014, (4, 3): 0.26648350181344118903}
imex_354si_order = 3

imex_tableau_dict = {"1[21]": (imex_121_a, imex_121_b, imex_121_order),
                     "euler": (imex_121_a, imex_121_b, imex_121_order),
                     "2[31]": (imex_231_a, imex_231_b, imex_231_order),
                     "2[32]a": (imex_232a_a, imex_232a_b, imex_232a_order),
                     "2[32]b": (imex_232b_a, imex_232b_b, imex_232b_order),
                     "2[43]-Si": (imex_243si_a, imex_243si_b, imex_243si_order),
                     "2[43]-SiSa": (imex_243sisa_a, imex_243sisa_b, imex_243sisa_order),
                     "3[54]-Sa": (imex_354sa_a, imex_354sa_b, imex_354sa_order),
                     "3[54]-Si": (imex_354si_a, imex_354si_b, imex_354si_order)}


class IMEXNPRKTableau(NPRKTableau):
    """Implements various IMEX NPRK tableaux.

    :arg name: Tableau name. Must be one of '1[21]' ('euler'), '2[31]', '2[32]a', '2[32]b',
               '2[43]-Si', '2[43]-SiSa', '3[54]-Sa', or '3[54]-Si'."""

    def __init__(self, name: str):
        try:
            a, b, order = imex_tableau_dict[name]
        except KeyError:
            raise NotImplementedError("No IMEX NPRK tableau for that name. "
                                      f"Valid options are: {list(imex_tableau_dict.keys())}")

        super().__init__(a, b, order)
