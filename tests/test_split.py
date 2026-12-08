import numpy
import pytest
from firedrake import (Constant, DirichletBC, FiniteElement, Function,
                       FunctionSpace, MixedElement, MixedVectorSpaceBasis, SpatialCoordinate,
                       TestFunction, TestFunctions, TrialFunctions, UnitIntervalMesh,
                       UnitSquareMesh, VectorElement, VectorSpaceBasis, action,
                       as_vector, assemble, derivative, div, dot, dx,
                       errornorm, grad, inner, pi, sin, split)
from irksome import Dt, MeshConstant, RadauIIA, TimeStepper
from irksome.tools import AI, IA
from irksome.labeling import explicit


@pytest.mark.parametrize('splitting', (AI, IA))
def test_diffreact(splitting):
    N = 16
    msh = UnitIntervalMesh(N)
    V = FunctionSpace(msh, "CG", 2)
    v = TestFunction(V)

    k = 2
    bt = RadauIIA(k)

    MC = MeshConstant(msh)
    dt = MC.Constant(1.0 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    uIC = 2 + sin(2 * pi * x)

    u_imp = Function(V)
    u_split = Function(V)
    u_imp.interpolate(uIC)
    u_split.interpolate(uIC)

    bcs = DirichletBC(V, Constant(2), "on_boundary")

    Ffull = (
        inner(Dt(u_imp), v) * dx + inner(grad(u_imp), grad(v)) * dx
        - inner(u_imp * (1-u_imp), v) * dx)

    Fimp = (
        inner(Dt(u_split), v) * dx + inner(grad(u_split), grad(v)) * dx)
    Fexp = -inner(u_split * (1 - u_split), v) * dx

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    rk_stepper = TimeStepper(
        Ffull, bt, t, dt, u_imp, bcs=bcs,
        solver_parameters=luparams,
        stage_type="value")

    imex_stepper = TimeStepper(
        Fimp+explicit(Fexp), bt, t, dt, u_split,
        stage_type="imex",
        bcs=bcs, splitting=splitting,
        it_solver_parameters=luparams,
        prop_solver_parameters=luparams,
        num_its_initial=10,
        num_its_per_step=5)

    t_end = 10 * float(dt)
    while float(t) < t_end:
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        rk_stepper.advance()
        imex_stepper.advance()
        t.assign(float(t) + float(dt))

    assert errornorm(u_split, u_imp) < 1.e-10


# next two functions used for splitting the full nonlinear term off.
def FimpSt(z, test):
    u, p = split(z)
    v, q = split(test)
    Re = Constant(1.0)
    return (inner(Dt(u), v)*dx
            + 1/Re * inner(grad(u), grad(v))*dx
            - inner(p, div(v))*dx
            - inner(q, div(u))*dx)


def FexpSt(z, test):
    u, _ = split(z)
    v, _ = split(test)
    return inner(dot(u, grad(u)), v) * dx


# these functions are used for a linearly implicit method, keeping the
# Jacobian of the nonlinear term implicit.
def linterm(z, test):
    u, p = split(z)
    v, q = split(test)
    return action(derivative(inner(dot(u, grad(u)), v) * dx, z), z)


def FimpLI(z, test):
    u, p = split(z)
    v, q = split(test)
    u0, p0 = TrialFunctions(z.function_space())
    Re = Constant(1.0)

    return (inner(Dt(u), v)*dx
            + 1/Re * inner(grad(u), grad(v))*dx
            - inner(p, div(v))*dx
            - inner(q, div(u))*dx
            + linterm(z, test))


def FexpLI(z, test):
    u, _ = split(z)
    v, _ = split(test)
    return inner(dot(u, grad(u)), v) * dx - linterm(z, test)


def NavierStokesSplitTest(N, num_stages, Fimp, Fexp):
    mesh = UnitSquareMesh(N, N)
    butcher_tableau = RadauIIA(num_stages)

    Ve = VectorElement("CG", mesh.ufl_cell(), 2)
    Pe = FiniteElement("CG", mesh.ufl_cell(), 1)
    Ze = MixedElement([Ve, Pe])
    Z = FunctionSpace(mesh, Ze)

    MC = MeshConstant(mesh)
    t = MC.Constant(0.0)
    dt = MC.Constant(1.0 / N)

    z_imp = Function(Z)
    z_split = Function(Z)
    test_z = TestFunction(Z)

    x, y = SpatialCoordinate(mesh)

    def Ffull(z, test):
        return Fimp(z, test) + Fexp(z, test)

    bcs = [DirichletBC(Z.sub(0), as_vector([x*(1-x), 0]), (4,)),
           DirichletBC(Z.sub(0), 0, (1, 2, 3))]

    nsp = MixedVectorSpaceBasis(Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)])

    lunl = {
        "snes_type": "newtonls",
        "snes_rtol": 1e-10,
        "snes_atol": 1e-10,
        "snes_converged_reason": None,
        "snes_linesearch_type": "l2",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps"
    }

    lulin = {
        "mat_type": "aij",
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps"
    }

    F_full = Ffull(z_imp, test_z)
    F_imp = Fimp(z_split, test_z)
    F_exp = Fexp(z_split, test_z)

    imp_stepper = TimeStepper(
        F_full, butcher_tableau, t, dt, z_imp,
        stage_type="value",
        bcs=bcs, solver_parameters=lunl, nullspace=nsp)

    imex_stepper = TimeStepper(
        F_imp, butcher_tableau, t, dt, z_split,
        stage_type="imex", nullspace=nsp,
        bcs=bcs,
        it_solver_parameters=lulin,
        prop_solver_parameters=lulin,
        Fexp=F_exp,
        num_its_initial=10,
        num_its_per_step=4)

    nsteps = 6
    for _ in range(nsteps):
        imp_stepper.advance()
        imex_stepper.advance()
        t.assign(float(t) + float(dt))
        uimp, pimp = z_imp.subfunctions
        pimp -= assemble(pimp*dx)
        usplit, psplit = z_split.subfunctions
        psplit -= assemble(psplit*dx)
        print(errornorm(uimp, usplit), errornorm(pimp, psplit))

    return errornorm(uimp, usplit) + errornorm(pimp, psplit)


@pytest.mark.skip(reason="solver parameters :(")
@pytest.mark.parametrize('N', [16])
@pytest.mark.parametrize('num_stages', [2])
@pytest.mark.parametrize('Fimp,Fexp', [(FimpSt, FexpSt),
                                       (FimpLI, FexpLI)])
def test_SplitNavierStokes(N, num_stages, Fimp, Fexp):
    error = NavierStokesSplitTest(N, num_stages, Fimp, Fexp)
    print(abs(error))
    assert abs(error) < 4e-7


@pytest.mark.parametrize('aux', (False, True))
@pytest.mark.parametrize('splitting', (AI, IA))
def test_stage_values(splitting, aux):
    """The stage values of the stage-derivative stepper are u0 + dt A1 w,
    and dt A2^{-1} w for the auxiliary fields."""
    msh = UnitIntervalMesh(4)
    V = FunctionSpace(msh, "CG", 1)
    W = V * V
    MC = MeshConstant(msh)
    t, dt = MC.Constant(0.0), MC.Constant(0.25)
    z = Function(W)
    z.subfunctions[0].assign(1.0)
    z.subfunctions[1].assign(2.0)
    a, b = split(z)
    v, q = TestFunctions(W)
    F = inner(Dt(a), v) * dx + inner(Dt(b), q) * dx + inner(a, v) * dx
    bt = RadauIIA(2)
    stepper = TimeStepper(F, bt, t, dt, z, stage_type="deriv",
                          splitting=splitting,
                          aux_indices=[1] if aux else None)

    rng = numpy.random.default_rng(0)
    for zs in stepper.stages.subfunctions:
        zs.dat.data[:] = rng.random(zs.dat.data_ro.shape)
    A1, A2 = splitting(numpy.asarray(bt.A, dtype=float))
    A2inv = numpy.linalg.inv(A2)
    # The stage unknowns are ordered by stage, then by field.
    w = [zs.dat.data_ro for zs in stepper.stages.subfunctions]
    s = bt.num_stages
    for i, U in enumerate(stepper.stage_values()):
        Ui = Function(W).interpolate(U)
        for f in range(2):
            if aux and f == 1:
                expected = 0.25 * sum(A2inv[i, j] * w[2 * j + f] for j in range(s))
            else:
                expected = (z.subfunctions[f].dat.data_ro
                            + 0.25 * sum(A1[i, j] * w[2 * j + f] for j in range(s)))
            assert numpy.allclose(Ui.subfunctions[f].dat.data_ro, expected)


if __name__ == "__main__":
    NavierStokesSplitTest(4, 2)
