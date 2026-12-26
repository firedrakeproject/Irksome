"""DOLFINx backend for Irksome"""

from __future__ import annotations
from collections.abc import Sequence
import contextlib
from irksome.tools import get_sub

from mpi4py import MPI
from petsc4py import PETSc

try:
    import dolfinx.fem.petsc
except ModuleNotFoundError:
    raise ImportError(
        "DOLFINx is not installed. Please install DOLFINx to use the DOLFINx backend of Irksome."
    )
import ufl
import ufl.functionspace
from ufl.core.ufl_type import UFLObject
import typing
import numpy as np
import numpy.typing as npt


def extract_dtype(expr: ufl.core.expr.Expr) -> npt.DTypeLike:
    """Extract the dtype from an expression.

    Looks for any constants or coefficients and returning their dtype.
    This is necessary for determining which DOLFINx DirichletBC constructor
    to use when packing UFL expressions into DOLFINx Expressions for use in
    BC reconstruction.
    """
    consts = ufl.algorithms.analysis.extract_constants(expr)
    for c in consts:
        if hasattr(c, "dtype"):
            return c.dtype
    coeffs = ufl.algorithms.extract_coefficients(expr)
    for c in coeffs:
        if hasattr(c, "dtype"):
            return c.dtype
    raise ValueError(
        "Could not extract dtype from expression, please ensure that all constants and coefficients have a dtype attribute"
    )


def extract_scalar_value(scalar_expr):
    """Extract float from a scalar UFL expression."""
    if isinstance(scalar_expr, (ufl.classes.IntValue, ufl.classes.FloatValue)):
        return float(scalar_expr)
    elif isinstance(scalar_expr, dolfinx.fem.Function):
        # Check if it's a RealElement (constant stored as Function)
        if (
            scalar_expr.function_space.ufl_element().is_real
            and scalar_expr.ufl_shape == ()
        ):
            return float(scalar_expr.x.array[0])
        else:
            raise ValueError(
                f"Cannot extract scalar from spatial Function: {scalar_expr}"
            )
    elif isinstance(scalar_expr, dolfinx.fem.Constant) and scalar_expr.ufl_shape == ():
        val = scalar_expr.value
        return float(val) if hasattr(val, "__float__") else float(val.item())
    elif isinstance(scalar_expr, ufl.classes.ScalarValue):
        return float(scalar_expr._value)
    elif isinstance(scalar_expr, ufl.classes.Product):
        result = 1.0
        for op in scalar_expr.ufl_operands:
            result *= extract_scalar_value(op)
        return result
    elif isinstance(scalar_expr, ufl.classes.Division):
        num, den = scalar_expr.ufl_operands
        return extract_scalar_value(num) / extract_scalar_value(den)
    else:
        raise ValueError(
            f"Cannot extract scalar from {type(scalar_expr)}: {scalar_expr}"
        )


def extract_function(expr) -> tuple[bool, dolfinx.fem.Function | None]:
    """Recursively extract a Function from nested UFL expressions.

    :returns: A tuple (is_real, func) where is_real=True means func is on RealElement (a constant)

    .. note::
        Returns (False, None) for RealElement functions so they get handled
        as scalars by extract_scalar_value, preserving any multipliers.
    """
    if isinstance(expr, dolfinx.fem.Function):
        is_real = expr.function_space.ufl_element().is_real
        if is_real:
            # Don't return RealElement functions - let them be handled as scalars
            return (False, None)
        return (False, expr)
    elif isinstance(expr, (ufl.classes.Indexed, ufl.classes.ComponentTensor)):
        # Indexed or ComponentTensor wraps the actual function
        # Get the operand and recurse
        return extract_function(expr.ufl_operands[0])
    elif hasattr(expr, "ufl_operands"):
        # Try each operand
        for op in expr.ufl_operands:
            is_real, func = extract_function(op)
            if func is not None:
                return (is_real, func)
    return (False, None)


def extract_term(term):
    """Extract (weight, function) from a single term."""
    if isinstance(term, dolfinx.fem.Function):
        is_real = term.ufl_element().is_real
        if is_real:
            return None  # RealElement is a constant, not a spatial function
        return (1.0, term)
    elif isinstance(term, ufl.classes.ComponentTensor):
        # ComponentTensor(Product(Indexed(func), scalar), index)
        # Extract from the inner product
        inner_expr = term.ufl_operands[0]
        return extract_term(inner_expr)
    elif isinstance(term, ufl.classes.Indexed):
        # Indexed(func, index) - just extract the function
        is_real, func = extract_function(term)
        if func is None:
            return None
        return (1.0, func)
    elif isinstance(term, ufl.classes.Product):
        weight = 1.0
        func = None
        for op in term.ufl_operands:
            is_real, extracted_func = extract_function(op)
            if extracted_func is not None:
                # It's a spatial function (RealElement functions return None)
                func = extracted_func
            else:
                # Not a function, or is a RealElement - extract as scalar
                weight *= extract_scalar_value(op)
        return (weight, func) if func is not None else None
    elif isinstance(term, ufl.classes.Division):
        num, den = term.ufl_operands
        denom_val = extract_scalar_value(den)
        if isinstance(num, dolfinx.fem.Function):
            is_real = num.function_space.ufl_element().family() == "Real"
            if is_real:
                return None
            return (1.0 / denom_val, num)
        elif isinstance(num, ufl.classes.Product):
            result = extract_term(num)
            return (result[0] / denom_val, result[1]) if result else None
    return None


def extract_linear_combination(
    expr: ufl.core.expr.Expr,
) -> list[tuple[float, "dolfinx.fem.Function"]]:
    """Extract (weight, function) pairs from a UFL linear combination.

    Analyzes expressions like: 0.5*u + 0.3*v + 0.2*w
    Returns: [(0.5, u), (0.3, v), (0.2, w)]

    :param expr: UFL expression (Sum, Product, or single Function)
    :returns: List of (weight, function) tuples
    """

    # Parse the expression, flattening nested Sums recursively
    if isinstance(expr, ufl.classes.Sum):
        summands = expr.ufl_operands
    else:
        summands = [expr]
    terms = []
    for summand in summands:
        if isinstance(summand, ufl.classes.Sum):
            # Recursively flatten nested Sum structures
            terms.extend(extract_linear_combination(summand))
        else:
            result = extract_term(summand)
            if result is not None:
                terms.append(result)
    return terms


def function_iadd(func: "dolfinx.fem.Function", expr: ufl.core.expr.Expr) -> None:
    """Add a UFL expression to a DOLFINx Function in-place (func += expr).

    Extracts the linear combination structure and adds terms directly using
    PETSc vector operations. Works with mixed spaces and subfunction views.

    :param func: DOLFINx Function or subfunction view to update in-place
    :param expr: UFL expression (linear combination of Functions)

    .. code-block:: python

        function_iadd(u, 0.5 * v + 0.3 * w)  # equivalent to u += 0.5*v + 0.3*w
    """
    # Extract the linear combination: [(weight1, func1), (weight2, func2), ...]
    terms = extract_linear_combination(expr)

    # Add each term using array operations (works with mixed spaces when dofmaps match)
    for weight, term_func in terms:
        func.x.array[:] += weight * term_func.x.array[:]


# Patching of DOLFINx objects to mimick firedrake naming and properties.


def function_space_length(self):
    return 1


def mixed_space_length(self):
    return len(self.ufl_sub_spaces())


def function_subfunctions(self):
    """Get subfunctions for a DOLFINx function, which may be in a mixed space.

    This function is called when updating `u0` in time-stepping problems.
    """
    return [self]


def function_iadd_method(self, other):
    """In-place addition for DOLFINx functions (self += other).

    This method is monkey-patched onto :py:class:`dolfinx.fem.Function` to enable
    Firedrake-style arithmetic operations.

    :param self: The function to be modified
    :param other: The expression to add. Can be a UFL expression, Function, Constant, or scalar.

    :returns: self (for chaining)
    """
    # Delegate to the standalone function_iadd which handles all the complexity
    function_iadd(self, other)
    return self


dolfinx.fem.FunctionSpace.__len__ = function_space_length
dolfinx.fem.Function.subfunctions = property(function_subfunctions)
dolfinx.fem.Function.__iadd__ = function_iadd_method
ufl.MixedFunctionSpace.__len__ = mixed_space_length


class ListTensor(ufl.tensors.ListTensor):
    """A list tensor that exposes subfunctions for DOLFINx functions"""

    @property
    def subfunctions(self):
        sub_funcs = []
        for i in range(self.ufl_shape[0]):
            func = self.ufl_operands[i]
            sub_funcs.append(func)
        return sub_funcs

    def function_space(self):
        return ufl.MixedFunctionSpace(
            *[
                self.ufl_operands[i].ufl_function_space()
                for i in range(self.ufl_shape[0])
            ]
        )


def _components(objs: Sequence[ufl.core.expr.Expr]) -> list[ufl.core.expr.Expr]:
    """Scalar components of a sequence of UFL expressions, in order."""
    components = []
    for obj in objs:
        if obj.ufl_shape == ():
            components.append(obj)
        else:
            components.extend(obj[idx] for idx in np.ndindex(obj.ufl_shape))
    return components


def _flatten(objs: Sequence[ufl.core.expr.Expr]) -> ufl.core.expr.Expr:
    """Stack the scalar components of a sequence of UFL expressions into one vector."""
    return ufl.as_vector(_components(objs))


class _SymbolicMixedSpace(ufl.functionspace.AbstractFunctionSpace, UFLObject):
    """The stacked components of a :class:`ufl.MixedFunctionSpace` of independent DOLFINx spaces.

    A single space with the value shape of the stacked components of the sub-spaces, so that
    a coefficient or argument on it is one object. It is not a :class:`ufl.MixedFunctionSpace`,
    whose arguments are one per sub-space. The space is symbolic only: it has no element or
    dofmap, and coefficients and arguments on it are replaced by the stacked components of
    per-space objects before assembly.
    """

    def __init__(self, *spaces: ufl.FunctionSpace):
        super().__init__()
        self._mixed_space = ufl.MixedFunctionSpace(*spaces)
        self._primal = self._mixed_space._primal
        self._dual = self._mixed_space._dual

    @property
    def mixed_space(self) -> ufl.MixedFunctionSpace:
        """The mixed space of the sub-spaces."""
        return self._mixed_space

    def ufl_sub_spaces(self) -> tuple[ufl.FunctionSpace, ...]:
        return self._mixed_space.ufl_sub_spaces()

    def ufl_sub_space(self, i: int) -> ufl.FunctionSpace:
        return self._mixed_space.ufl_sub_space(i)

    def num_sub_spaces(self) -> int:
        return self._mixed_space.num_sub_spaces()

    def __len__(self) -> int:
        return self.num_sub_spaces()

    def ufl_elements(self):
        return self._mixed_space.ufl_elements()

    def ufl_element(self):
        return self._mixed_space.ufl_element()

    def ufl_domains(self):
        return self._mixed_space.ufl_domains()

    def ufl_domain(self):
        return self._mixed_space.ufl_domain()

    def dual(self) -> _SymbolicMixedSpace:
        return type(self)(*self._mixed_space.dual().ufl_sub_spaces())

    @property
    def value_size(self) -> int:
        return sum(V.value_size for V in self.ufl_sub_spaces())

    @property
    def value_shape(self) -> tuple[int]:
        return (self.value_size,)

    @classmethod
    def from_mixed_space(cls, W: ufl.MixedFunctionSpace) -> _SymbolicMixedSpace:
        """Get the symbolic space of ``W``.

        The symbolic spaces of the same ``W`` compare equal, as they compare by their
        mixed spaces.
        """
        if isinstance(W, cls):
            return W
        return cls(*W.ufl_sub_spaces())

    def is_cellwise_constant(self) -> bool:
        return all(
            V.ufl_element().is_cellwise_constant() for V in self.ufl_sub_spaces()
        )

    def _ufl_hash_data_(self) -> typing.Hashable:
        return ("SymbolicMixedSpace", self._mixed_space)

    def _ufl_signature_data_(self, renumbering):
        return ("SymbolicMixedSpace", self._mixed_space._ufl_signature_data_(renumbering))

    def __repr__(self) -> str:
        return f"_SymbolicMixedSpace(*{self.ufl_sub_spaces()!r})"

    def __str__(self) -> str:
        return repr(self)


class MixedFunction(ufl.Coefficient):
    """A function on a :class:`ufl.MixedFunctionSpace` of independent DOLFINx spaces.

    The values are stored in :attr:`subfunctions`, one :class:`dolfinx.fem.Function` per
    sub-space. Use :func:`split` to get the components when writing forms.

    :param function_space: The mixed function space.
    :param name: Optional name, used as prefix for the sub-function names.
    """

    def __init__(self, function_space: ufl.MixedFunctionSpace, name: str | None = None):
        space = _SymbolicMixedSpace.from_mixed_space(function_space)
        super().__init__(space)
        self._subfunctions = [
            dolfinx.fem.Function(V, name=None if name is None else f"{name}_{j}")
            for j, V in enumerate(space.ufl_sub_spaces())
        ]

    @property
    def subfunctions(self) -> list[dolfinx.fem.Function]:
        return self._subfunctions

    def is_cellwise_constant(self) -> bool:
        return self.ufl_function_space().is_cellwise_constant()


class MixedArgument(ufl.Argument):
    """An argument on a :class:`ufl.MixedFunctionSpace` of independent DOLFINx spaces.

    Use :func:`TestFunctions` rather than creating it directly.
    """

    def __init__(self, function_space: ufl.MixedFunctionSpace, number: int):
        super().__init__(_SymbolicMixedSpace.from_mixed_space(function_space), number)

    def is_cellwise_constant(self) -> bool:
        return self.ufl_function_space().is_cellwise_constant()


def split(v: ufl.core.expr.Expr) -> tuple[ufl.core.expr.Expr, ...]:
    """Split a function or argument into its components.

    Extends :func:`ufl.split` to :class:`MixedFunction` and :class:`MixedArgument`, giving one
    component per sub-space.
    """
    if not isinstance(v, (MixedFunction, MixedArgument)):
        return ufl.split(v)
    components = []
    offset = 0
    for V in v.ufl_function_space().ufl_sub_spaces():
        values = [v[offset + k] for k in range(V.value_size)]
        if V.value_shape == ():
            components.append(values[0])
        else:
            components.append(ufl.as_tensor(np.reshape(values, V.value_shape)))
        offset += V.value_size
    return tuple(components)


def TestFunctions(
    function_space: ufl.MixedFunctionSpace,
) -> tuple[ufl.core.expr.Expr, ...]:
    """Create the test functions of a :class:`ufl.MixedFunctionSpace` for an Irksome form.

    Unlike :func:`ufl.TestFunctions`, the components share a single argument, as the
    time steppers require.
    """
    return split(MixedArgument(function_space, 0))


class _StageSpace(ufl.MixedFunctionSpace):
    """Stage space of a mixed problem, where part ``nf * i + j`` is field ``j`` of stage ``i``."""


class MixedStages:
    """Stage functions or arguments of a mixed problem, stacked into one vector.

    The vector holds the scalar components of every part in order: stage by stage, and within
    a stage field by field. Each stage is thus a contiguous block of ``value_size`` components,
    laid out like a :class:`MixedFunction` of the single-stage problem.

    :param function_space: The mixed function space of all stages, with one sub-space per
        part, where part ``nf * i + j`` is field ``j`` of stage ``i``.
    :param parts: One function or argument per sub-space of ``function_space``, in the same
        order.
    """

    def __init__(
        self, function_space: _StageSpace, parts: Sequence[ufl.core.expr.Expr]
    ):
        self._subfunctions = list(parts)
        self._function_space = function_space
        self._components = _components(self._subfunctions)
        self.ufl_shape = (len(self._components),)

    @property
    def subfunctions(self) -> list[ufl.core.expr.Expr]:
        return self._subfunctions

    def __getitem__(self, index):
        (k,) = index if isinstance(index, tuple) else (index,)
        return self._components[k]

    def function_space(self) -> _StageSpace:
        return self._function_space


def _stage_arguments(V: _StageSpace, number: int) -> MixedStages:
    return MixedStages(
        V, [ufl.Argument(Vk, number, part=k) for k, Vk in enumerate(V.ufl_sub_spaces())]
    )


def _expand_mixed_functions(form: ufl.Form | None) -> ufl.Form | None:
    """Replace each :class:`MixedFunction` by the stacked components of its sub-functions."""
    if form is None:
        return form
    mapping = {
        c: _flatten(c.subfunctions)
        for c in form.coefficients()
        if isinstance(c, MixedFunction)
    }
    return ufl.replace(form, mapping) if mapping else form


def _contains_bc_space(V: dolfinx.fem.FunctionSpace, bc) -> bool:
    """Whether the space of the boundary condition ``bc`` is contained in ``V``."""
    # DOLFINx 0.11 gives the boundary condition space as a C++ object
    W = getattr(bc.function_space, "_cpp_object", bc.function_space)
    return V._cpp_object.contains(W)


def _add_bc_diagonal_blocks(
    F: ufl.Form, u: Sequence[dolfinx.fem.Function], bcs, rank: int
) -> ufl.Form:
    """Add a zero diagonal block for each block of a mixed stage problem with a Dirichlet BC.

    A Dirichlet BC needs the diagonal of its block in the sparsity pattern. A field that does
    not appear in its own equation, such as the pressure in Stokes, has no diagonal block, and
    DOLFINx would then silently drop the BC's diagonal entries. Whether a block vanishes cannot
    be decided reliably on the stacked stage expressions, so the zero block is always added.
    """
    for k, uk in enumerate(u):
        V = uk.function_space
        if not any(_contains_bc_space(V, bc) for bc in bcs):
            continue
        trial = uk if rank == 1 else ufl.Argument(V, 1, part=k)
        zero = dolfinx.fem.Constant(V.mesh, uk.x.array.dtype.type(0))
        F += zero * ufl.inner(trial, ufl.Argument(V, 0, part=k)) * ufl.dx(domain=V.mesh)
    return F


@contextlib.contextmanager
def _inserted_options(prefix: str, options: dict):
    """Insert ``options`` with ``prefix`` into the PETSc options database for the duration
    of the context.

    Objects created while solving, such as the sub-solvers of a fieldsplit preconditioner,
    read their options only then, so the options must stay in the database during a solve.
    """
    opts = PETSc.Options()
    # Use the full option names, as delValue does not respect prefixPush
    for k, v in options.items():
        opts.setValue(f"{prefix}{k}", v)
    try:
        yield
    finally:
        for k in options:
            opts.delValue(f"{prefix}{k}")


class NonlinearProblem(dolfinx.fem.petsc.NonlinearProblem):
    """Overloaded nonlinear problem that pack BCs before solving.

    Does each  Newton iteration or line search step by overriding the
    SNES function and Jacobian assembly routines to pack BCs before assembly.
    """

    def __init__(
        self,
        F: ufl.form.Form | Sequence[ufl.form.Form],
        u: dolfinx.fem.Function | Sequence[dolfinx.fem.Function],
        *,
        petsc_options_prefix: str,
        bcs: Sequence[dolfinx.fem.DirichletBC] | None = None,
        J: ufl.form.Form | Sequence[Sequence[ufl.form.Form]] | None = None,
        P: ufl.form.Form | Sequence[Sequence[ufl.form.Form]] | None = None,
        kind: str | Sequence[Sequence[str]] | None = None,
        petsc_options: dict | None = None,
        form_compiler_options: dict | None = None,
        jit_options: dict | None = None,
        entity_maps: Sequence[dolfinx.mesh.EntityMap] | None = None,
    ):
        super().__init__(
            F,
            u,
            petsc_options_prefix=petsc_options_prefix,
            bcs=bcs,
            J=J,
            P=P,
            kind=kind,
            petsc_options=petsc_options,
            form_compiler_options=form_compiler_options,
            jit_options=jit_options,
            entity_maps=entity_maps,
        )
        self._bcs = bcs
        # DOLFINx removes the options from the database after construction. They are
        # inserted again for every solve, so that objects created while solving, such as
        # fieldsplit sub-solvers, see them.
        self._solver_options = (petsc_options_prefix, dict(petsc_options or {}))

        def assemble_residual(
            _snes: PETSc.SNES,  # type: ignore[name-defined]
            x: PETSc.Vec,  # type: ignore[name-defined]
            b: PETSc.Vec,  # type: ignore[name-defined]
            u: dolfinx.fem.Function | Sequence[dolfinx.fem.Function],
            residual: dolfinx.fem.Form | Sequence[dolfinx.fem.Form],
            jacobian: dolfinx.fem.Form | Sequence[Sequence[dolfinx.fem.Form]],
            bcs: Sequence[dolfinx.fem.DirichletBC],
            _blocks: tuple[tuple[int, int, int], ...] | None = None,
        ):

            [bc.pack() for bc in bcs]
            # Cover single stage problems where _blocks is None
            dolfinx.fem.petsc.assemble_residual(
                _snes, x, b, u, residual, jacobian, bcs, _blocks
            )

        kargs = {
            "u": u,
            "residual": self.F,
            "jacobian": self.J,
            "bcs": self._bcs,
            "_blocks": self.b.getAttr("_blocks"),
        }
        jac_kargs = {
            "u": u,
            "jacobian": self.J,
            "bcs": self._bcs,
            "preconditioner": self._preconditioner,
        }
        self.solver.setFunction(assemble_residual, self.b, kargs=kargs)

        def assemble_jacobian(
            _snes: PETSc.SNES,  # type: ignore[name-defined]
            x: PETSc.Vec,  # type: ignore[name-defined]
            J: PETSc.Mat,  # type: ignore[name-defined]
            P_mat: PETSc.Mat,  # type: ignore[name-defined]
            u: Sequence[dolfinx.fem.Function] | dolfinx.fem.Function,
            jacobian: dolfinx.fem.Form | Sequence[Sequence[dolfinx.fem.Form]],
            preconditioner: dolfinx.fem.Form
            | Sequence[Sequence[dolfinx.fem.Form]]
            | None,
            bcs: Sequence[dolfinx.fem.DirichletBC],
        ):
            [bc.pack() for bc in bcs]
            dolfinx.fem.petsc.assemble_jacobian(
                _snes, x, J, P_mat, u, jacobian, preconditioner, bcs
            )

        self.solver.setJacobian(assemble_jacobian, self.A, self.P_mat, kargs=jac_kargs)

    def solve(self, bounds=None):
        if bounds is not None:
            raise NotImplementedError(
                "Bounds-constrained solves are not implemented for DOLFINx"
            )
        with _inserted_options(*self._solver_options):
            super().solve()

    @property
    def snes(self) -> PETSc.SNES:  # type: ignore[name-defined]
        return self.solver


def get_stage_space(V: ufl.FunctionSpace, num_stages: int) -> ufl.FunctionSpace:
    if num_stages == 1:
        space_list = [V]
    else:
        space_list = [V.clone() for _ in range(num_stages)]
    return ufl.MixedFunctionSpace(*space_list)


class DirichletBC(dolfinx.fem.DirichletBC):
    _pack_expression: dolfinx.fem.Expression | None
    _ufl_expr: ufl.core.expr.Expr | None  # Store original UFL expression

    def __init__(
        self,
        g: ufl.core.expr.Expr,
        dofs: npt.NDArray[np.int32],
        V: dolfinx.fem.FunctionSpace,
    ):
        """
        Create an Irksome compatible DirichletBC from an existing DOLFINx bc.

        .. note::
            This is not a user-facing class, but rather an internal class used for BC reconstruction in time-stepping problems.
            Use: :func:`irksome.backends.dolfinx.dirichletbc`.

        :param g: The boundary condition expression
        :param dofs: An array of degree-of-freedom indices in V
        :param V: The space to construct the BC on.
        """

        # Keep the dofs as given: for a blocked space, dof_indices() returns unrolled dofs,
        # which cannot be passed back to this constructor
        self._input_dofs = dofs

        # Store original UFL expression for time-varying BCs
        if not isinstance(
            g, (dolfinx.fem.Function, dolfinx.fem.Constant, int, float, complex)
        ):
            self._ufl_expr = g  # Save the symbolic expression
        else:
            self._ufl_expr = None

        # If reconstructing with a sub space, we need to get the subspace dof indices
        # If working with a subspace of a single stage, we need to create the (parent_dof, sub_dof) mapping
        if V.component() != []:
            V_sub, sub_to_parent = V.collapse()
            if len(sub_to_parent) != 1:
                raise NotImplementedError(
                    "Mixed topology is not supported for reconstructing BCs with UFL expressions"
                )
            else:
                sub_to_parent = sub_to_parent[0]
                parent_to_sub = np.full(
                    (V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
                    * V.dofmap.index_map_bs,
                    -1,
                    dtype=np.int32,
                )
                parent_to_sub[sub_to_parent] = np.arange(len(sub_to_parent))
                sub_dofs = parent_to_sub[dofs]
                dofs = (dofs, sub_dofs)

        # If we are not reconstructing the BC with a new value, we can reuse existing C++ objects
        self._pack_expression = None

        # If we are reconstructing the BC with a new value, we need to check if the new value is a DOLFINx function or Constant.
        # If True, we do not need to do anything for reconstruction.
        if isinstance(g, (dolfinx.fem.Function, dolfinx.fem.Constant)):
            val = g
            self._pack_expression = None
        else:
            # If not, we need to take the ufl.core.expr.Expr and pack it into a DOLFINx Expression
            if V.component() != []:
                val = dolfinx.fem.Function(V_sub, name=f"bc_{str(g)}")._cpp_object
            else:
                val = dolfinx.fem.Function(V, name=f"bc_{str(g)}")._cpp_object
            self._pack_expression = dolfinx.fem.Expression(
                g, V.element.interpolation_points
            )

        # Get correct C++ implementation based on dtype of expression
        dtype = extract_dtype(g)
        if np.issubdtype(dtype, np.float32):
            bctype = dolfinx.cpp.fem.DirichletBC_float32
        elif np.issubdtype(dtype, np.float64):
            bctype = dolfinx.cpp.fem.DirichletBC_float64
        elif np.issubdtype(dtype, np.complex64):
            bctype = dolfinx.cpp.fem.DirichletBC_complex64
        elif np.issubdtype(dtype, np.complex128):
            bctype = dolfinx.cpp.fem.DirichletBC_complex128
        else:
            raise NotImplementedError(f"Type {dtype} not supported.")

        if (
            isinstance(
                val,
                (
                    dolfinx.cpp.fem.Function_complex128,
                    dolfinx.cpp.fem.Function_complex64,
                    dolfinx.cpp.fem.Function_float32,
                    dolfinx.cpp.fem.Function_float64,
                ),
            )
            and val.function_space == V._cpp_object
        ):
            new_cpp_object = bctype(val, dofs)
        else:
            # Depending on your FEniCSx version, the C++ constructor might strictly
            # expect the C++ FunctionSpace instead of the Python FunctionSpace wrapper.
            try:
                new_cpp_object = bctype(val, dofs, V._cpp_object)
            except TypeError:
                new_cpp_object = bctype(val._cpp_object, dofs, V._cpp_object)

        # 4. Initialize the parent dolfinx.fem.DirichletBC wrapper with the newly minted C++ object
        try:
            super().__init__(new_cpp_object)
            # Attach UFL function space (to be able to reconstruct functions and constants on the same UFL domain)
            self._ufl_space = V.ufl_function_space()
            self._orig_g = val
        except TypeError:
            # In newer versions of DOLFINx, both the V and the original expression is
            # required to construct the DirichletBC
            # Long-term we can remove _orig_g and _ufl_space and _ufl_space and use
            # bc.function_space and bc.g
            super().__init__(new_cpp_object, V=V, g=val)
            self._ufl_space = self.function_space
            self._orig_g = self.g

    def pack(self):
        if self._pack_expression is not None:
            self.g.interpolate_expr(self._pack_expression._cpp_object, None, None)

    @property
    def _original_arg(self):
        # If we stored the original UFL expression, return it for time substitution
        if hasattr(self, "_ufl_expr") and self._ufl_expr is not None:
            return self._ufl_expr

        # Otherwise return the wrapped Function/Constant
        if isinstance(
            self._orig_g,
            (
                dolfinx.cpp.fem.Function_complex128,
                dolfinx.cpp.fem.Function_complex64,
                dolfinx.cpp.fem.Function_float32,
                dolfinx.cpp.fem.Function_float64,
            ),
        ):
            return dolfinx.fem.Function(
                self._ufl_space,
                dolfinx.la.Vector(self._orig_g.x),
                name=f"orig_{self._orig_g.name:s}",
            )
        elif isinstance(
            self._orig_g,
            (
                dolfinx.cpp.fem.Constant_complex64,
                dolfinx.cpp.fem.Constant_complex128,
                dolfinx.cpp.fem.Constant_float32,
                dolfinx.cpp.fem.Constant_float64,
            ),
        ):
            return dolfinx.fem.Constant(
                self._ufl_space.ufl_domain(), self._orig_g.value
            )
        return self._orig_g

    def reconstruct(self, V, g):
        return DirichletBC(g, self._input_dofs, V=V)


def dirichletbc(
    value: ufl.core.expr.Expr,
    dofs: npt.NDArray[np.int32],
    V: dolfinx.fem.FunctionSpace | None = None,
) -> DirichletBC:
    """Overloaded DirichletBC so that we can reconstruct BCs with UFL expressions.

    .. note::
        This class is user-facing.

    :param value: A UFL expression representing the boundary condition.
    :param dofs: An array of degree-of-freedom indices in `V` where the BC should be applied.
    :param V: The function space on which the BC applies. It can be a subspace of a mixed/blocked space.
    """
    return DirichletBC(value, dofs, V)


def _field_index(bc, V: _SymbolicMixedSpace) -> int:
    """Index of the sub-space of ``V`` that the boundary condition is posed on."""
    fields = [j for j, Vj in enumerate(V.ufl_sub_spaces()) if _contains_bc_space(Vj, bc)]
    if len(fields) != 1:
        raise ValueError(
            "The boundary condition space must belong to exactly one sub-space of the "
            f"mixed function space, but belongs to {len(fields)}."
        )
    return fields[0]


def bc2space(bc, V):
    if isinstance(V, MixedFunction):
        V = V.subfunctions[_field_index(bc, V.ufl_function_space())]
    elif isinstance(V, _SymbolicMixedSpace):
        V = V.ufl_sub_space(_field_index(bc, V))
    return get_sub(V, bc.function_space.component())


def stage2spaces4bc(bc, V, Vbig, i):
    """used to figure out how to apply Dirichlet BC to each stage"""
    comp = bc.function_space.component()
    if isinstance(V, _SymbolicMixedSpace):
        i = len(V) * i + _field_index(bc, V)
    Vbig_i = Vbig.ufl_sub_spaces()[i]
    return get_sub(Vbig_i, comp)


def extract_bcs(bcs: typing.Any) -> tuple[typing.Any]:
    """Extract boundary conditions"""
    return bcs


def _extract_blocks(form: ufl.Form, num_blocks: int):
    """Split a form into the blocks of a problem with ``num_blocks`` unknowns.

    As Firedrake checks ``len(V)``, a problem with a single unknown is not split:
    DOLFINx creates non-blocked matrices and vectors for a single form, which
    must match how the form is assembled.
    """
    blocks = ufl.extract_blocks(form)
    if num_blocks > 1:
        return blocks
    rank = len({arg.number() for arg in form.arguments()})
    return blocks[0] if rank == 1 else blocks[0][0]


class _DeferredProblem:
    """A stage problem whose DOLFINx problem is built once the solver parameters are known.

    The options prefix, the PETSc options, the matrix kind and the entity maps only reach
    :func:`create_variational_solver`.

    :param args: Positional arguments of :class:`NonlinearProblem`.
    :param kwargs: Keyword arguments of :class:`NonlinearProblem`, except
        ``petsc_options_prefix``, ``petsc_options``, ``kind`` and ``entity_maps``.
    :param blocked: Whether the problem has more than one block, so that a kind applies.
    :param petsc_defaults: PETSc options of the problem, which the solver parameters
        override, e.g. ``snes_type: ksponly`` for a linear problem.
    """

    def __init__(self, args: tuple, kwargs: dict, blocked: bool, petsc_defaults: dict):
        self._args = args
        self._kwargs = kwargs
        self._blocked = blocked
        self._petsc_defaults = petsc_defaults

    def build(
        self,
        options_prefix: str,
        petsc_options: dict,
        kind: str | None,
        entity_maps: Sequence[dolfinx.mesh.EntityMap] | None,
    ) -> NonlinearProblem:
        """Build the DOLFINx problem, with ``kind`` if the problem is blocked.

        :param options_prefix: Options prefix of the solver.
        :param petsc_options: PETSc options, applied on top of the problem's defaults.
        :param kind: Matrix kind of a blocked problem.
        :param entity_maps: Entity maps for forms coupling functions on different meshes.

        DOLFINx names fieldsplit block ``k`` after its solution function as ``{name}_{k}``,
        except for a function with the default name ``"f"``, which gives ``k`` alone. The
        problem is built with default names and its field decomposition frozen, so that the
        blocks have the options prefixes ``fieldsplit_0_``, ``fieldsplit_1_``, ... as in
        Firedrake, and the functions then get their names back.
        """
        u = self._args[1]
        functions = u if isinstance(u, Sequence) else [u]
        names = [f.name for f in functions]
        for f in functions:
            f.name = "f"
        problem = NonlinearProblem(
            *self._args,
            petsc_options_prefix=options_prefix,
            petsc_options={**self._petsc_defaults, **petsc_options},
            kind=kind if self._blocked else None,
            entity_maps=entity_maps,
            **self._kwargs,
        )
        # Newer DOLFINx gives the preconditioner a DM that computes the field decomposition,
        # and so the block names, lazily on the first fieldsplit set-up. Compute it now,
        # while the functions have default names, and always return it, so that renaming
        # them does not change the blocks. DOLFINx 0.11 attaches no DM (a null DM is falsy).
        dm = problem.solver.getKSP().getPC().getDM()
        if dm:
            split_names, split_ises, _ = dm.createFieldDecomposition()
            dm.setCreateFieldDecomposition(lambda _dm: (split_names, split_ises, None))
        for f, name in zip(functions, names):
            f.name = name
        return problem


def _matrix_kind(mat_type: str | None) -> str | None:
    """DOLFINx matrix kind for the Firedrake-style ``mat_type`` solver parameter."""
    if mat_type in (None, "aij"):
        return None
    if mat_type == "nest":
        return "nest"
    raise ValueError(
        f"mat_type '{mat_type}' is not supported by the DOLFINx backend, use 'aij' or 'nest'."
    )


def create_variational_problem(
    F, u, bcs=None, J=None, Jp=None, **kwargs
) -> _DeferredProblem:
    """Create a variational problem.

    The DOLFINx problem is built by :func:`create_variational_solver`, which knows the
    matrix kind from the solver parameters.

    :param F: The variational form as a residual.
    :param u: The unknown function.
    :param bcs: List of Dirichlet boundary conditions.
    :param J: Optional bilinear form for the Jacobian of the stage problem.
    :param Jp: Optional bilinear form used to assemble the preconditioner.
    """
    rank = len(np.unique([arg.number() for arg in F.arguments()]))
    form_compiler_options = kwargs.get("form_compiler_parameters")
    mixed = isinstance(u, MixedStages)
    if isinstance(u, (ListTensor, MixedStages)):
        u = u.subfunctions
    F, J, Jp = (_expand_mixed_functions(form) for form in (F, J, Jp))
    if mixed and bcs:
        F = _add_bc_diagonal_blocks(F, u, bcs, rank)
    petsc_defaults = {}
    if rank == 2:
        # As Firedrake's LinearVariationalProblem: solve the residual ``F(u)`` with
        # ``J = a`` (any user-supplied ``J`` is ignored) and ``snes_type: ksponly``.
        a, _ = ufl.system(F)
        trial = sorted(
            (arg for arg in F.arguments() if arg.number() == 1),
            key=lambda arg: arg.part() or 0,
        )
        parts = {arg.part() or 0 for arg in trial}
        if len(trial) != len(u) or parts != set(range(len(u))):
            missing = [f"{k} ({u[k].name})" for k in range(len(u)) if k not in parts]
            raise ValueError(
                f"A linear stage problem needs one trial function per block, but the "
                f"bilinear form has {len(trial)} trial function(s) for {len(u)} block(s). "
                f"Blocks without a trial function: {', '.join(missing) or 'none'}."
            )
        F = ufl.replace(F, dict(zip(trial, u)))
        J = a
        petsc_defaults = {"snes_type": "ksponly"}
    elif rank != 1:
        raise RuntimeError(
            f"Forms of rank {rank} are not supported in create_variational_problem"
        )
    blocked = len(u) > 1
    F = _extract_blocks(F, len(u))
    J = None if J is None else _extract_blocks(J, len(u))
    Jp = None if Jp is None else _extract_blocks(Jp, len(u))
    u = u if blocked else u[0]
    return _DeferredProblem(
        (F, u),
        {
            "bcs": bcs,
            "J": J,
            "P": Jp,
            "form_compiler_options": form_compiler_options,
        },
        blocked,
        petsc_defaults,
    )


def create_variational_solver(
    problem: _DeferredProblem, **kwargs
) -> NonlinearProblem:
    """Create a variational solver that uses PETSc SNES (``ksponly`` for linear problems).

    :param problem: The stage problem from :func:`create_variational_problem`.
    :param solver_parameters: A flat :class:`dict` of PETSc options, set under
        ``options_prefix``. They override the problem's defaults, e.g. ``snes_type:
        ksponly`` for a linear problem. Two keys are used by the backend rather than passed
        to PETSc:

        - ``mat_type`` selects the matrix of a blocked stage problem: ``"aij"`` (default)
          for a monolithic matrix, ``"nest"`` for a ``MATNEST`` with one block per part.
        - ``entity_maps`` is a list of :class:`dolfinx.mesh.EntityMap`, passed to the form
          compiler for forms coupling functions on different meshes, e.g. on a submesh.
    :param options_prefix: The PETSc options prefix of the solver (default
        ``"IrkSomeSolver"``).
    :param nullspace: Optional :class:`petsc4py.PETSc.NullSpace` of the stage operator.
    :param transpose_nullspace: Optional nullspace of the transposed stage operator.
    :param near_nullspace: Optional near nullspace of the stage operator, e.g. for AMG.
    """
    solver_parameters = kwargs.get("solver_parameters") or {}
    if "petsc_options_prefix" in solver_parameters:
        raise ValueError(
            "'petsc_options_prefix' is not a solver parameter: pass the prefix as the "
            "'options_prefix' keyword argument of the time stepper instead."
        )
    problem = problem.build(
        kwargs.get("options_prefix", "IrkSomeSolver"),
        # PETSc options, without the backend's own keys
        {k: v for k, v in solver_parameters.items() if k not in ("mat_type", "entity_maps")},
        _matrix_kind(solver_parameters.get("mat_type")),
        solver_parameters.get("entity_maps"),
    )

    nullspace = kwargs.get("nullspace", None)
    transpose_nullspace = kwargs.get("transpose_nullspace", None)
    near_nullspace = kwargs.get("near_nullspace", None)
    has_nullspace = any(
        n is not None for n in (nullspace, transpose_nullspace, near_nullspace)
    )
    if has_nullspace and problem.A.getType() == PETSc.Mat.Type.NEST:
        raise NotImplementedError(
            "Nullspaces are not yet supported with mat_type 'nest'"
        )
    if nullspace is not None:
        problem.A.setNullSpace(nullspace)
    if transpose_nullspace is not None:
        problem.A.setTransposeNullSpace(transpose_nullspace)
    if near_nullspace is not None:
        problem.A.setNearNullSpace(near_nullspace)
    return problem


def get_function_space(u: ufl.Coefficient | ufl.Argument) -> ufl.FunctionSpace:
    if isinstance(u, ufl.Argument) and u.part() is not None:
        raise ValueError(
            "Forms on a ufl.MixedFunctionSpace need a single test function: use "
            "irksome.backends.dolfinx.TestFunctions instead of ufl.TestFunctions."
        )
    if isinstance(u, (ufl.Coefficient, ufl.Argument)):
        return u.ufl_function_space()
    else:
        raise ValueError(f"Cannot get function space for object of type {type(u)}")


def get_stages(V: dolfinx.fem.FunctionSpace, num_stages: int) -> ListTensor:
    """
    Given a function space for a single time-step, get a duplicate of this space,
    repeated `num_stages` times.

    :param V: Space for single step
    :param num_stages: Number of stages
    :returns: A coefficient in the new function space

    The stage functions are named ``stage_{i}`` or, for a mixed space, ``stage_{i}_{j}`` for
    field ``j`` of stage ``i``. The fieldsplit blocks of the stage problem are named by their
    index alone, see :meth:`_DeferredProblem.build`.
    """
    if isinstance(V, _SymbolicMixedSpace):
        num_fields = len(V)
        Vbig = _StageSpace(
            *[Vj.clone() for _ in range(num_stages) for Vj in V.ufl_sub_spaces()]
        )
        return MixedStages(
            Vbig,
            [
                dolfinx.fem.Function(
                    Vk, name=f"stage_{k // num_fields}_{k % num_fields}"
                )
                for k, Vk in enumerate(Vbig.ufl_sub_spaces())
            ],
        )
    _Vbig = [V.clone() for _ in range(num_stages)]
    Vbig = ufl.MixedFunctionSpace(*_Vbig)
    return ListTensor(
        *[
            dolfinx.fem.Function(Vi, name=f"stage_{i}")
            for i, Vi in enumerate(Vbig.ufl_sub_spaces())
        ]
    )


class FloatConstantFunction(dolfinx.fem.Function):
    def __float__(self):
        if len(self.x.array) != 1:
            raise ValueError(
                "Can only convert a FloatConstantFunction to float if it has exactly one degree of freedom"
            )
        return float(self.x.array[0])

    def assign(self, value):
        self.x.array[0] = self.x.array.dtype.type(value)
        self.x.scatter_forward()


class MeshConstant:
    def __init__(self, msh):
        self.msh = msh
        import basix.ufl

        r_el = basix.ufl.real_element(
            msh.basix_cell(), value_shape=(), dtype=dolfinx.default_scalar_type
        )
        self.V = dolfinx.fem.functionspace(msh, r_el)

    def Constant(self, val=0.0) -> ufl.Coefficient:
        v = FloatConstantFunction(self.V)
        v.x.array[:] = val
        return v


def get_mesh_constant(MC: MeshConstant | None) -> ufl.core.expr.Expr:
    return MC.Constant if MC is not None else ufl.constantvalue.ComplexValue


def norm(
    v: ufl.core.expr.Expr, norm_type: str = "L2", mesh: ufl.Mesh | None = None
) -> float:
    """Compute the norm of a function in the backend language."""
    if mesh is not None:
        dx = ufl.Measure("dx", domain=mesh)
    else:
        dx = ufl.dx
    p = 2
    if norm_type.startswith("L"):
        p = int(norm_type[1:])
        if p < 1:
            raise ValueError(f"Invalid norm type {norm_type}")
        expr = ufl.inner(v, v) ** (p / 2)
        form = dolfinx.fem.form(expr * dx)
    else:
        raise NotImplementedError(f"Norm type {norm_type} not implemented")
    norm_loc = dolfinx.fem.assemble_scalar(form)
    norm_global = form.mesh.comm.allreduce(norm_loc, op=MPI.SUM)
    return norm_global ** (1 / p)


def assemble(expr: ufl.core.expr.Expr | float):
    """Assemble a UFL expression in the backend language."""
    if isinstance(expr, float):
        return expr
    else:
        form = dolfinx.fem.form(expr)
        if form.rank == 0:
            return dolfinx.fem.assemble_scalar(form)
        elif form.rank == 1:
            return dolfinx.fem.assemble_vector(form)
        elif form.rank == 2:
            return dolfinx.fem.assemble_matrix(form)
        else:
            raise ValueError(f"Cannot assemble form of rank {form.rank}")


def TrialFunction(function_space):
    """Create a trial function in the backend language.

    This is required as :func:`ufl.TrialFunctions` returns a tuple of trial functions,
    which we need to convert to a tensor for consistency with the Firedrake backend.
    """
    if isinstance(function_space, _StageSpace):
        return _stage_arguments(function_space, 1)
    return ListTensor(*ufl.TrialFunctions(function_space))


def Function(V: ufl.FunctionSpace | ufl.MixedFunctionSpace, name=None):
    """Create a function in the backend language."""
    if isinstance(V, _SymbolicMixedSpace):
        return MixedFunction(V, name=name)
    if isinstance(V, ufl.MixedFunctionSpace):
        return ListTensor(
            *[
                dolfinx.fem.Function(Vi, name=f"{name}_{i}")
                for i, Vi in enumerate(V.ufl_sub_spaces())
            ]
        )
    else:
        return dolfinx.fem.Function(V, name=name)


def TestFunction(function_space):
    """Create a test function in the backend language.

    This is required as :func:`ufl.TestFunctions` returns a tuple of test functions,
    which we need to convert to a tensor for consistency with the Firedrake backend.
    """
    if isinstance(function_space, _StageSpace):
        return _stage_arguments(function_space, 0)
    return ufl.as_tensor(ufl.TestFunctions(function_space))


class Constant(ufl.constantvalue.ScalarValue):
    # NOTE: If dolfinx ever get's meshless constants we should change this
    def assign(self, value):
        self._value = value


class EquationBCSplit:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("DOLFINx does not support EquationBCSplit")


class EquationBC:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("DOLFINx does not support EquationBC")


def invalidate_jacobian(solver: dolfinx.fem.petsc.NonlinearProblem):
    """Invalidate the Jacobian matrix in the backend language."""
    pass


def create_bounds_constrained_bc(V, g, sub_domain, bounds, solver_parameters=None):
    raise NotImplementedError("Bounds-constrained BCs are not implemented for DOLFINx")


def getNullspace(V, Vbig, num_stages, nullspace):
    """
    Computes the nullspace for a multi-stage method.

    :param V: The :class:`ufl.FunctionSpace` on which the original time-dependent PDE is posed.
    :param Vbig: The multi-stage :class:`ufl.MixedFunctionSpace` for the stage problem
    :param num_stages: The number of stages in the RK method
    :param nullspace: The nullspace for the original problem.

    On output, we produce a PETSc nullspace defining the nullspace for the multistage problem.
    Each nullspace vector (and the constant, if present) is placed in each stage separately,
    giving `num_stages` orthonormal vectors per original vector.
    """
    if nullspace is None:
        return None
    if isinstance(V, _SymbolicMixedSpace):
        raise NotImplementedError(
            "Nullspaces are not yet supported for mixed function spaces"
        )

    stage_funcs = []
    if nullspace.hasConstant():
        constant = dolfinx.fem.Function(V)
        constant.x.array[:] = 1.0
        stage_funcs.append(constant)
    for vec in nullspace.getVecs():
        func = dolfinx.fem.Function(V)
        vec.copy(func.x.petsc_vec)
        func.x.scatter_forward()
        stage_funcs.append(func)

    zero = dolfinx.fem.Function(V)
    new_vecs = []
    for func in stage_funcs:
        for i in range(num_stages):
            new_vec = dolfinx.fem.petsc.create_vector(Vbig.ufl_sub_spaces())
            dolfinx.fem.petsc.assign(
                [func if j == i else zero for j in range(num_stages)], new_vec
            )
            new_vec.normalize()
            new_vecs.append(new_vec)
    return PETSc.NullSpace().create(vectors=new_vecs, comm=nullspace.getComm())


derivative = ufl.derivative
