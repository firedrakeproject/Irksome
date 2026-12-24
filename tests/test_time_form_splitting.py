import pytest
from irksome import Dt
from irksome.ufl.manipulation import check_integrals, split_time_derivative_terms
from ufl import (Coefficient, FunctionSpace, Mesh,
                 TestFunction, as_tensor, diff, dx, grad, indices, inner, sin, triangle, variable)
from finat.ufl import FiniteElement, MixedElement, VectorElement
from ufl.algorithms.domain_analysis import group_form_integrals
try:
    from ufl import MeshSequence
except ImportError:
    MeshSequence = lambda meshes: meshes[0]


def sig(form):
    form = group_form_integrals(form, form.ufl_domains(),
                                do_append_everywhere_integrals=True)
    return form.signature()


@pytest.fixture
def mesh():
    return Mesh(VectorElement("P", triangle, 1))


@pytest.fixture
def V(mesh):
    return FunctionSpace(mesh, VectorElement("DP", triangle, 1))


@pytest.fixture
def Q(mesh):
    return FunctionSpace(mesh, FiniteElement("RT", triangle, 1))


@pytest.fixture
def W(V, Q):
    mesh = MeshSequence((V.ufl_domain(), Q.ufl_domain()))
    return FunctionSpace(mesh, MixedElement(V.ufl_element(), Q.ufl_element()))


def test_can_split(V):
    u = Coefficient(V)

    v = TestFunction(V)

    c = Coefficient(V)

    F = (inner(c, c)*inner(Dt(u), v) + inner(grad(u), grad(v))
         + inner(c, v) + inner(Dt(u), v))*dx

    split = split_time_derivative_terms(F, timedep_coeffs=(u,))

    expect_t = (inner(c, c)*inner(Dt(u), v) + inner(Dt(u), v))*dx
    expect_no_t = inner(grad(u), grad(v))*dx + inner(c, v)*dx

    assert sig(expect_t) == sig(split.time), f"{expect_t} \n!= {split.time}"
    assert sig(expect_no_t) == sig(split.remainder), f"{expect_no_t} \n!= {split.remainder}"


def test_can_split_mixed(W):
    u = Coefficient(W)

    v = TestFunction(W)

    c = Coefficient(W)

    F = (inner(c, c)*inner(Dt(u), v) + inner(grad(u), grad(v))
         + inner(c, v) + inner(Dt(u), v))*dx

    split = split_time_derivative_terms(F, timedep_coeffs=(u,))

    expect_t = (inner(c, c)*inner(Dt(u), v) + inner(Dt(u), v))*dx
    expect_no_t = inner(grad(u), grad(v))*dx + inner(c, v)*dx

    assert sig(expect_t) == sig(split.time), f"{expect_t} \n!= {split.time}"
    assert sig(expect_no_t) == sig(split.remainder), f"{expect_no_t} \n!= {split.remainder}"


def test_can_split_mixed_split(W):
    u = Coefficient(W)
    from ufl import split as splt
    u0, u1 = splt(u)

    v = TestFunction(W)
    v0, v1 = splt(v)

    c = Coefficient(W)

    F = (inner(c, c)*inner(Dt(u0), v0) + inner(grad(u), grad(v))
         + inner(c, v) + inner(Dt(u), v))*dx

    split = split_time_derivative_terms(F, timedep_coeffs=(u,))

    expect_t = (inner(c, c)*inner(Dt(u0), v0) + inner(Dt(u), v))*dx
    expect_no_t = inner(grad(u), grad(v))*dx + inner(c, v)*dx

    assert sig(expect_t) == sig(split.time), f"{expect_t} \n!= {split.time}"
    assert sig(expect_no_t) == sig(split.remainder), f"{expect_no_t} \n!= {split.remainder}"


def test_only_first_order(V):
    u = Coefficient(V)

    v = TestFunction(V)

    c = Coefficient(V)

    F = (inner(c, c)*inner(Dt(Dt(u)), v)
         + inner(grad(u), grad(v))
         + inner(c, v)
         + inner(Dt(u), v))*dx

    with pytest.raises(ValueError):
        check_integrals(F.integrals(), timedep_coeffs=(u,), expect_time_derivative=True)


@pytest.mark.parametrize("typ", ["mul", "div", "sin"])
def test_Dt_linear(V, typ):
    u = Coefficient(V)

    v = TestFunction(V)

    c = Coefficient(V)

    F = (inner(grad(u), grad(v)) + inner(c, v) + inner(Dt(u), v))*dx

    if typ == "mul":
        F += inner(Dt(u), c)*inner(Dt(u), v)*dx
    elif typ == "div":
        F += inner(Dt(u), v)/Dt(u)[0]*dx
    elif typ == "sin":
        F += inner(sin(Dt(u)[0]), v[0])*dx

    with pytest.raises(ValueError):
        check_integrals(F.integrals(), timedep_coeffs=(u,), expect_time_derivative=True)


def test_expecting_time_derivative(V):
    u = Coefficient(V)

    v = TestFunction(V)

    c = Coefficient(V)

    F = (inner(grad(u), grad(v)) + inner(c, v))*dx

    with pytest.raises(ValueError):
        check_integrals(F.integrals(), timedep_coeffs=(u,), expect_time_derivative=True)

    check_integrals(F.integrals(), timedep_coeffs=(u,), expect_time_derivative=False)

    F += inner(Dt(u), v)*dx
    with pytest.raises(ValueError):
        check_integrals(F.integrals(), timedep_coeffs=(u,), expect_time_derivative=False)


def test_mixed_summand_split(V):
    u = Coefficient(V)
    v = TestFunction(V)
    F = inner(Dt(u) + u, v)*dx + inner(grad(u), grad(v))*dx
    split = split_time_derivative_terms(F, timedep_coeffs=(u,))
    time_terms = split_time_derivative_terms(split.time, timedep_coeffs=(u,))
    assert time_terms.remainder.empty()
    assert len(split_time_derivative_terms(split.remainder, timedep_coeffs=(u,)).time.integrals()) == 0


def test_indexed_and_variable_time_terms_split(V):
    u = Coefficient(V)
    v = TestFunction(V)
    i, = indices(1)
    F = inner(as_tensor(Dt(u[i]), (i,)), v)*dx + inner(variable(Dt(u)), v)*dx + inner(grad(u), grad(v))*dx
    split = split_time_derivative_terms(F, timedep_coeffs=(u,))
    assert len(split.time.integrals()) == 2
    assert len(split.remainder.integrals()) == 1


def test_variable_derivative_of_time_derivative_split(V):
    u = Coefficient(V)
    v = TestFunction(V)
    q = variable(Dt(u[0]))
    for expr in (diff(q, q), diff(u[0]**2, q)):
        split = split_time_derivative_terms(inner(expr, v[0])*dx, timedep_coeffs=(u,))
        assert split.remainder.empty()
        assert not split.time.empty()
