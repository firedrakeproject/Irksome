from functools import singledispatchmethod
from importlib import metadata
from inspect import signature
import sys

from packaging.version import Version
from ufl.constantvalue import as_ufl
from ufl.core.ufl_type import ufl_type
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.algorithms.map_integrands import map_integrands
from ufl.algorithms.apply_derivatives import GenericDerivativeRuleset
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.form import BaseForm
from ufl.classes import (Argument, Coefficient, Conj, Curl, ConstantValue, Derivative,
                         Div, Expr, Grad, Indexed, ReferenceGrad,
                         ReferenceValue, SpatialCoordinate, Variable)


class IrksomeImportOrderException(Exception):
    pass


def check_irksome_import_order():
    """Check that irksome has been imported early enough.

    Due to the inadequacies of the UFL type system, before UFL 2026.3 it is
    not possible to define a new UFL type once any ufl MultiFunction has been
    used. Later versions of UFL do not implement any algorithm as a
    MultiFunction, and will eventually remove it.

    This function can be removed once we require UFL 2026.3, which is
    the case for Firedrake releases after 2026.10."""

    # Compare with .dev0 to include development versions
    if Version(metadata.version("fenics-ufl")) >= Version("2026.3.0.dev0"):
        return

    from ufl.corealg.multifunction import MultiFunction

    try:
        firedrake_version = Version(metadata.version("firedrake"))
    except metadata.PackageNotFoundError:
        # Firedrake not yet imported, the handler cache should be clean.
        expected_cache_size = 0
    else:
        if firedrake_version < Version("2026.4.0.dev0"):
            expected_cache_size = 2
        else:
            expected_cache_size = 1

    if len(MultiFunction._handlers_cache) > expected_cache_size:
        raise IrksomeImportOrderException(
            """A UFL multifunction has already run.
            Irksome needs to be imported earlier.
            """
        )
    if expected_cache_size:
        # In the cases where Firedrake/UFL has already instantiated
        # multifunctions, clear the cache and reinstantiate them now that
        # TimeDerivative has been added to the UFL typecode list.
        MultiFunction._handlers_cache = {}
    if "ufl.formatting.ufl2unicode" in sys.modules:
        from ufl.formatting import ufl2unicode
        ufl2unicode._precrules = ufl2unicode.PrecedenceRules()
    if expected_cache_size > 1:
        from firedrake.formmanipulation import ExtractSubBlock
        ExtractSubBlock.index_inliner = ExtractSubBlock.IndexInliner()


# Check the signature because UFL changed this API without changing its version.
if "num_ops" in signature(ufl_type).parameters:
    time_derivative_type = ufl_type(num_ops=1)
else:
    time_derivative_type = ufl_type


@time_derivative_type
class TimeDerivative(Derivative):
    """UFL node representing a time derivative of some quantity/field.
    Note: Currently form compilers do not understand how to process
    these nodes.  Instead, Irksome pre-processes forms containing
    `TimeDerivative` nodes."""
    __slots__ = ()

    def __new__(cls, f):
        return Derivative.__new__(cls)

    def __init__(self, f):
        Derivative.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the operand."""
        return self.ufl_operands[0].ufl_shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the dimensions of the free indices of the operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def __str__(self):
        return "d{%s}/dt" % (self.ufl_operands[0],)


def Dt(f, order=1):
    """Short-hand function to produce a :class:`TimeDerivative` of a given order."""
    for k in range(order):
        f = TimeDerivative(f)
    return f


class TimeDerivativeRuleset(GenericDerivativeRuleset):
    """Apply AD rules to time derivative expressions."""
    def __init__(self, t=None, timedep_coeffs=None):
        GenericDerivativeRuleset.__init__(self, ())
        self.t = t
        self._Id = as_ufl(1.0)
        self.timedep_coeffs = timedep_coeffs

    # Work around singledispatchmethod inheritance issue;
    # see https://bugs.python.org/issue36457.
    @singledispatchmethod
    def process(self, o):
        return super().process(o)

    @process.register(ConstantValue)
    def constant(self, o):
        if self.t is not None and o is self.t:
            return self._Id
        else:
            return self.independent_terminal(o)

    @process.register(Argument)
    @process.register(Coefficient)
    @process.register(SpatialCoordinate)
    def terminal(self, o):
        if self.t is not None and o is self.t:
            return self._Id
        elif self.timedep_coeffs is None or o in self.timedep_coeffs:
            return TimeDerivative(o)
        else:
            return self.independent_terminal(o)

    @process.register(TimeDerivative)
    @DAGTraverser.postorder
    def time_derivative(self, o, f):
        if isinstance(f, TimeDerivative):
            return TimeDerivative(f)
        else:
            return self(f)

    @process.register(Conj)
    @process.register(Curl)
    @process.register(Derivative)
    @process.register(Div)
    @process.register(Grad)
    @process.register(Indexed)
    @process.register(ReferenceGrad)
    @process.register(ReferenceValue)
    @process.register(Variable)
    @DAGTraverser.postorder
    def terminal_modifier(self, o, *operands):
        return o._ufl_expr_reconstruct_(*operands)


class TimeDerivativeRuleDispatcher(DAGTraverser):
    '''
    Mapping rules to splat out time derivatives so that replacement should
    work on more complex problems.
    '''
    def __init__(self, t=None, timedep_coeffs=None, **kwargs):
        super().__init__(**kwargs)
        self.rules = TimeDerivativeRuleset(t=t, timedep_coeffs=timedep_coeffs)

    # Work around singledispatchmethod inheritance issue;
    # see https://bugs.python.org/issue36457.
    @singledispatchmethod
    def process(self, o):
        return super().process(o)

    @process.register(TimeDerivative)
    def time_derivative(self, o):
        f, = o.ufl_operands
        return self.rules(f)

    @process.register(Expr)
    @process.register(BaseForm)
    def _generic(self, o):
        return self.reuse_if_untouched(o)


def apply_time_derivatives(expression, t=None, timedep_coeffs=None):
    rules = TimeDerivativeRuleDispatcher(t=t, timedep_coeffs=timedep_coeffs)
    return map_integrands(rules, expression)


def expand_time_derivatives(expression, t=None, timedep_coeffs=None):
    expression = apply_algebra_lowering(expression)
    expression = apply_time_derivatives(expression, t=t, timedep_coeffs=timedep_coeffs)
    return expression
