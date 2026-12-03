from contextlib import contextmanager, nullcontext

import numpy
from scipy.linalg import solve_sylvester
from ufl.algorithms import expand_derivatives

from firedrake import (
    Constant, Function, PCBase, as_vector, assemble, derivative, dmhooks,
    replace
)
from firedrake.dmhooks import get_appctx
from firedrake.formmanipulation import split_form
from firedrake.petsc import PETSc

from .stage_derivative import StageDerivativeTimeStepper
from .stage_value import StageValueTimeStepper
from .ufl.deriv import expand_time_derivatives
from .ufl.manipulation import (
    remove_time_derivatives, split_time_derivative_terms
)

# Preconditioning by the solution of a Sylvester equation
#
# With a single Jacobian Jbar for all stages, the stage Jacobian of an
# s-stage method is I x M + dt A x Jbar. Premultiplied by (dt A1)^{-1} x I
# (A = A2 A1 is the splitting of the stepper), it is the Sylvester operator
# X -> K X + M X S^T with S = (dt A)^{-1} - sigma I and K = Jbar + sigma M,
# where X is the n x s matrix of the stage blocks. The equation is solved
# with the extended Krylov subspace method (EKSM), which needs only solves
# with K (a backward Euler matrix) and with M.


def _get_stages(x, vecs):
    """Copy the stage blocks of the stage vector x into the single-stage
    Vecs vecs. The local part of x is [stage 0, stage 1, ...]."""
    n = vecs[0].getLocalSize()
    arr = x.getArray(readonly=True)
    for i, v in enumerate(vecs):
        v.array[:] = arr[i * n:(i + 1) * n]


def _set_stages(vecs, x):
    """Inverse of _get_stages."""
    n = vecs[0].getLocalSize()
    with x as arr:
        for i, v in enumerate(vecs):
            arr[i * n:(i + 1) * n] = v.array_r


class _OrthonormalBasis:
    """A list of orthonormal Vecs."""

    def __init__(self):
        self.vectors = []

    def __len__(self):
        return len(self.vectors)

    def __getitem__(self, i):
        return self.vectors[i]

    def append(self, w):
        """Orthonormalize a copy of w against the basis (classical
        Gram-Schmidt, twice) and append it.

        :returns: the coefficients h of w in the basis and the norm of the
            orthogonal part.
        """
        v = w.copy()
        h = numpy.zeros(len(self.vectors))
        if self.vectors:
            for _ in range(2):
                hk = numpy.asarray(v.mDot(self.vectors)).real
                v.maxpy(-hk, self.vectors)
                h += hk
        norm = v.normalize()
        self.vectors.append(v)
        return h, norm

    def combine(self, y, result):
        """result = sum_j y[j] V[j]."""
        result.zeroEntries()
        result.maxpy(y, self.vectors[:len(y)])
        return result


def _extend_basis(op, V, vecs, offset, H, L=None, block_op=None):
    """Append op(v) for v in vecs to V. The coefficients of op(v) in the
    basis go to the columns offset, offset + 1, ... of H, and L gets ones on
    the diagonal of those columns. block_op, if given, maps the list vecs to
    the list of op(v) in one call."""
    if block_op is not None:
        ws = block_op(vecs)
    else:
        work = vecs[0].duplicate()
    for j, v in enumerate(vecs):
        if block_op is not None:
            w = ws[j]
        else:
            work.zeroEntries()
            op(v, work)
            w = work
        h, norm = V.append(w)
        H[:len(h), offset + j] = h
        H[len(h), offset + j] = norm
        if L is not None:
            L[offset + j, offset + j] = 1


class SylvesterOperator:
    """Python Mat context for the operator x -> vec(K X + M X S^T), where
    X is the n x s matrix of the stage blocks of x.

    The mass matrix is M = D M1 D, with D = diag(I, beta I), where beta
    scales the entries alg_dofs of a single-stage vector. M1 is the matrix
    that is assembled and solved with, so a change of beta needs no new
    assembly and no new solver set-up.

    :arg K: the single-stage matrix K.
    :arg M1: the single-stage matrix M1.
    :arg S: the (s, s) array S.
    :arg dm: optional single-stage DM; it is attached to the inner solvers
        of :class:`SylvesterEKSP` with the application contexts Kctx and
        Mctx, so that DM-aware preconditioners (e.g. geometric multigrid)
        can be used for the solves with K and M1.
    :arg alg_dofs: the local indices that D scales (None: D = I).
    """

    def __init__(self, K, M1, S, dm=None, Kctx=None, Mctx=None, alg_dofs=None):
        self.K = K
        self.M = M1
        self.S = numpy.asarray(S, dtype=float)
        self.dm = dm
        self.Kctx = Kctx
        self.Mctx = Mctx
        s = self.S.shape[0]
        self._x = [K.createVecRight() for _ in range(s)]
        self._Kx = [K.createVecLeft() for _ in range(s)]
        self._Mx = [K.createVecLeft() for _ in range(s)]
        self._tmp = K.createVecRight()
        self.alg_dofs = alg_dofs
        self.D = self.Dinv = None
        if alg_dofs is not None:
            self.D = K.createVecRight()
            self.Dinv = K.createVecRight()
            self.set_beta(1.0)

    def set_beta(self, beta):
        for d, value in ((self.D, beta), (self.Dinv, 1 / beta)):
            d.set(1.0)
            with d as arr:
                arr[self.alg_dofs] = value

    def scale(self, v, d):
        """v <- d v (pointwise), with d = D or D^{-1}."""
        if d is not None:
            v.pointwiseMult(v, d)

    def scale_dense(self, X, d):
        """Scale the rows of the dense matrix X by d."""
        if d is not None:
            X.diagonalScale(L=d)

    def Mmult(self, v, y):
        """y = M v = D M1 D v"""
        v.copy(self._tmp)
        self.scale(self._tmp, self.D)
        self.M.mult(self._tmp, y)
        self.scale(y, self.D)

    def mult(self, mat, x, y):
        _get_stages(x, self._x)
        for xi, Kxi, Mxi in zip(self._x, self._Kx, self._Mx):
            self.K.mult(xi, Kxi)
            self.Mmult(xi, Mxi)
        for i, Kxi in enumerate(self._Kx):
            Kxi.maxpy(self.S[i], self._Mx)
        _set_stages(self._Kx, y)


@contextmanager
def _temporary_options(prefix, values):
    """Set options in the global database for the duration of the
    context, restoring the previous values afterwards."""
    opts = PETSc.Options()
    old = {}
    for name, value in values.items():
        key = prefix + name
        old[key] = opts.getString(key) if opts.hasName(key) else None
        opts[key] = value
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                opts.delValue(key)
            else:
                opts[key] = value


# KSP type -> (HPDDM pseudo-block type, HPDDM variant)
_PSEUDO_BLOCK_KSP = {
    PETSc.KSP.Type.CG: ("cg", None),
    PETSc.KSP.Type.GMRES: ("gmres", None),
    PETSc.KSP.Type.FGMRES: ("gmres", "flexible"),
}


def _vecs_to_dense(vecs, D):
    for j, v in enumerate(vecs):
        c = D.getDenseColumnVec(j, mode="w")
        v.copy(c)
        D.restoreDenseColumnVec(j, mode="w", V=c)


def _dense_to_vecs(D, vecs=None):
    ncols = D.getSize()[1]
    if vecs is None:
        vecs = [None] * ncols
    for j in range(ncols):
        c = D.getDenseColumnVec(j, mode="r")
        if vecs[j] is None:
            vecs[j] = c.copy()
        else:
            c.copy(vecs[j])
        D.restoreDenseColumnVec(j, mode="r", V=c)
    return vecs


class _InnerSolver:
    """The solves with one matrix (K or M1) of a :class:`SylvesterOperator`.

    It owns a KSP with the options prefix ``<prefix of parent>name_``,
    which defaults to a sparse direct solver. If a DM is given, every
    set-up and solve pushes the Firedrake application context ``appctx``
    onto it, so that DM-aware preconditioners such as geometric multigrid
    can be used. The object is the owner of the DM hooks
    (:class:`firedrake.dmhooks.add_hooks`), as a Firedrake preconditioner
    is for its inner solver.
    """

    def __init__(self, parent: PETSc.KSP, mat: PETSc.Mat, name: str,
                 dm: PETSc.DM | None = None, appctx=None):
        self.dm = dm
        self.appctx = appctx
        ksp = PETSc.KSP().create(comm=parent.comm)
        ksp.setOperators(mat, mat)
        ksp.setOptionsPrefix((parent.getOptionsPrefix() or "") + name + "_")
        ksp.setType(PETSc.KSP.Type.PREONLY)
        ksp.getPC().setType(PETSc.PC.Type.LU)
        if PETSc.Sys.hasExternalPackage("mumps"):
            ksp.getPC().setFactorSolverType("mumps")
        if dm is not None:
            ksp.setDM(dm)
            # the operator is ours: the DM is only used by the PC
            ksp.setDMActive(PETSc.KSP.DMActive.ALL, False)
        ksp.incrementTabLevel(1, parent=parent)
        self.ksp = ksp

    def _hooks(self, save: bool = True):
        if self.dm is None:
            return nullcontext()
        return dmhooks.add_hooks(self.dm, self, appctx=self.appctx, save=save)

    def setUp(self, fuse: bool = False) -> None:
        """Configure the KSP from the options and set it up. With fuse,
        an iterative KSP is replaced by its HPDDM pseudo-block variant, so
        that :meth:`matSolve` solves all the columns at once."""
        # first use: only configure (see firedrake.dmhooks.add_hooks)
        with self._hooks(save=False):
            self.ksp.setFromOptions()
            if fuse:
                self._use_pseudo_block_ksp()
        with self._hooks():
            self.ksp.setUp()

    def _use_pseudo_block_ksp(self) -> None:
        ksp_type = self.ksp.getType()
        if ksp_type in (PETSc.KSP.Type.HPDDM, PETSc.KSP.Type.PREONLY):
            return
        if ksp_type not in _PSEUDO_BLOCK_KSP:
            raise ValueError(f"Cannot apply a KSP of type {ksp_type} to"
                             " blocks of vectors")
        if not PETSc.Sys.hasExternalPackage("hpddm"):
            raise RuntimeError("Applying iterative solves to blocks of"
                               " vectors needs PETSc with HPDDM")
        hpddm_type, variant = _PSEUDO_BLOCK_KSP[ksp_type]
        values = {"ksp_type": PETSc.KSP.Type.HPDDM,
                  "ksp_hpddm_type": hpddm_type}
        if variant is not None:
            values["ksp_hpddm_variant"] = variant
        with _temporary_options(self.ksp.getOptionsPrefix(), values):
            self.ksp.setFromOptions()

    def solve(self, b: PETSc.Vec, x: PETSc.Vec) -> None:
        with self._hooks():
            self.ksp.solve(b, x)

    def matSolve(self, B: PETSc.Mat, X: PETSc.Mat) -> None:
        with self._hooks():
            self.ksp.matSolve(B, X)

    def view(self, viewer: PETSc.Viewer) -> None:
        self.ksp.view(viewer)

    def destroy(self) -> None:
        self.ksp.destroy()


class SylvesterEKSP:
    """A Python KSP that solves the Sylvester equation K X + M X S^T = B
    with the extended Krylov subspace method.

    The operator of the KSP must be a Python Mat with a
    :class:`SylvesterOperator` context, which gives K, M and S. EKSP
    (extended Krylov subspace, by analogy with PETSc's KSP) builds an
    orthonormal basis of the block extended Krylov subspace
    span{B', Kh^{-1} B', Kh B', Kh^{-2} B', ...} with Kh = M^{-1} K and
    B' = M^{-1} B, and solves the projected Sylvester equation with the
    Bartels-Stewart method (:func:`scipy.linalg.solve_sylvester`). Each
    iteration needs one block solve with K and one with M. The initial
    guess is zero, and the method keeps the whole basis, so the maximum
    number of iterations sets its memory.

    The residual passed to the convergence test is the residual of the
    Sylvester equation, relative per column of B' (projected, so it costs
    nothing). Unless a convergence test has been set with
    :meth:`petsc4py.PETSc.KSP.setConvergenceTest`, the solve stops when it
    is below the relative tolerance of the KSP. A custom test can call
    :meth:`petsc4py.PETSc.KSP.buildSolution` to get the current iterate.

    Options, after the prefix of the KSP:

    - ``ksp_eksp_fuse`` (default false): apply the solves with K and M to
      whole blocks of vectors (iterative solvers need PETSc with HPDDM).
    - ``ksp_eksp_adaptive_tol`` (default true): increase the relative
      tolerance of iterative solves with K as the residual decreases.
    - ``K_*``, ``M_*``: the solves with K and with M. Default: sparse
      direct.
    """

    # largest relative tolerance of the K solves with adaptive_tol
    max_K_rtol = 0.1
    # singular values of B' below this times the largest are round-off
    rank_tol = 1e3 * numpy.finfo(float).eps

    def __init__(self):
        self.fuse = False
        self.adaptive_tol = True
        # block size of the last solve
        self.rank = None
        self.op = None
        self.K_solver = None
        self.M_solver = None
        # basis of the extended Krylov subspace, and the projected
        # quantities of the current solve: V^T M^{-1} K V = H L^{-1},
        # c = V^T B' and the solution Y of the projected equation
        self.basis = None
        self.H = None
        self.L = None
        self.c = None
        self.Y = None
        self._rhs = None
        self._work = None
        self._work_left = None
        self._dense = {}
        self._rnorm_abs = None

    def setFromOptions(self, ksp: PETSc.KSP) -> None:
        opts = PETSc.Options(ksp.getOptionsPrefix() or "")
        self.fuse = opts.getBool("ksp_eksp_fuse", self.fuse)
        self.adaptive_tol = opts.getBool("ksp_eksp_adaptive_tol",
                                         self.adaptive_tol)

    def setUp(self, ksp: PETSc.KSP) -> None:
        op = ksp.getOperators()[0].getPythonContext()
        self.op = op
        self.K_solver = _InnerSolver(ksp, op.K, "K", dm=op.dm, appctx=op.Kctx)
        self.M_solver = _InnerSolver(ksp, op.M, "M", dm=op.dm, appctx=op.Mctx)
        self.K_solver.setUp(fuse=self.fuse)
        self.M_solver.setUp(fuse=self.fuse)
        s = op.S.shape[0]
        self._rhs = [op.K.createVecRight() for _ in range(s)]
        self._work = [op.K.createVecRight() for _ in range(s)]
        self._work_left = op.K.createVecLeft()
        self._dense = {}
        if ksp.getConvergenceTest() is None:
            ksp.setConvergenceTest(self._converged)

    def _converged(self, ksp: PETSc.KSP, its: int, rnorm: float):
        """The default convergence test, on the Sylvester residual."""
        if self._rnorm_abs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rnorm < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if rnorm > ksp.divtol:
            return PETSc.KSP.ConvergedReason.DIVERGED_DTOL
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    # The operators that generate the extended Krylov subspace

    def _apply_Minv_K(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """y = M^{-1} K v"""
        op, w = self.op, self._work_left
        op.K.mult(v, w)
        op.scale(w, op.Dinv)
        self.M_solver.solve(w, y)
        op.scale(y, op.Dinv)

    def _apply_Kinv_M(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """y = K^{-1} M v"""
        self.op.Mmult(v, self._work_left)
        self.K_solver.solve(self._work_left, y)

    # The same operators applied to blocks of vectors at once (fuse)

    def _dense_work(self, nb: int) -> dict:
        work = self._dense.get(nb)
        if work is None:
            K = self.op.K
            (nloc, n), _ = K.getSizes()

            def dense():
                D = PETSc.Mat().createDense(
                    size=((nloc, n), (PETSc.DECIDE, nb)), comm=K.comm)
                D.setUp()
                D.assemble()
                return D

            work = {"in": dense(), "out": dense(), "K": None, "M": None}
            self._dense[nb] = work
        return work

    def _block_Minv_K(self, vecs: list) -> list:
        """[M^{-1} K v for v in vecs]"""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_dense(vecs, work["in"])
        work["K"] = op.K.matMult(work["in"], result=work["K"])
        op.scale_dense(work["K"], op.Dinv)
        self.M_solver.matSolve(work["K"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        return _dense_to_vecs(work["out"])

    def _block_Kinv_M(self, vecs: list) -> list:
        """[K^{-1} M v for v in vecs]"""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_dense(vecs, work["in"])
        op.scale_dense(work["in"], op.D)
        work["M"] = op.M.matMult(work["in"], result=work["M"])
        op.scale_dense(work["M"], op.D)
        self.K_solver.matSolve(work["M"], work["out"])
        return _dense_to_vecs(work["out"])

    def _block_Minv(self, vecs: list, out: list) -> None:
        """out[i] = M^{-1} vecs[i]"""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_dense(vecs, work["in"])
        op.scale_dense(work["in"], op.Dinv)
        self.M_solver.matSolve(work["in"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        _dense_to_vecs(work["out"], out)

    # The steps of the solve

    def _solve_with_M(self, b: PETSc.Vec) -> None:
        """Set self._rhs to the stage blocks of B' = M^{-1} B."""
        op = self.op
        _get_stages(b, self._work)
        if self.fuse:
            self._block_Minv(self._work, self._rhs)
            return
        for wi, bi in zip(self._work, self._rhs):
            op.scale(wi, op.Dinv)
            self.M_solver.solve(wi, bi)
            op.scale(bi, op.Dinv)

    def _start_basis(self, max_it: int) -> int:
        """Start the basis with the range of B' and return the block size
        nb, the numerical rank of B'. Singular values at round-off level
        are dropped, as each column of the block costs one solve with K and
        one with M per iteration."""
        p = len(self._rhs)
        # B' = Q G (Gram-Schmidt), G = U Sigma W^T
        Q = _OrthonormalBasis()
        G = numpy.zeros((p + 1, p))
        _extend_basis(lambda v, w: v.copy(w), Q, self._rhs, 0, G)
        U, sv, Wt = numpy.linalg.svd(G[:p])
        nb = int(numpy.count_nonzero(sv > self.rank_tol * sv[0])) if sv[0] > 0 else 0
        if nb == 0:
            return 0
        m = max_it + 1
        self.H = numpy.zeros((nb * (2 * m + 1), nb * 2 * m))
        self.L = numpy.zeros((nb * (2 * m + 1), nb * 2 * m))
        self.c = numpy.zeros((nb * (2 * m + 1), p))
        self.c[:nb] = sv[:nb, None] * Wt[:nb]
        self.basis = _OrthonormalBasis()
        for j in range(nb):
            self.basis.append(Q.combine(U[:, j], self.op.K.createVecRight()))
        return nb

    def _extend_with_Kinv_M(self, nb: int, offset: int) -> None:
        """Append K^{-1} M times the last block to the basis."""
        _extend_basis(self._apply_Kinv_M, self.basis, self.basis[-nb:],
                      offset, self.L, self.H,
                      block_op=self._block_Kinv_M if self.fuse else None)

    def _extend_with_Minv_K(self, nb: int, offset: int) -> None:
        """Append M^{-1} K times the last block to the basis."""
        _extend_basis(self._apply_Minv_K, self.basis, self.basis[-nb:],
                      offset, self.H, self.L,
                      block_op=self._block_Minv_K if self.fuse else None)

    def _solve_projected(self, nb: int, nvec: int):
        """Solve the projected equation T Y + Y S^T = c on the first nvec
        basis vectors, T = V^T M^{-1} K V, and return the residual norms
        relative per column of c.

        T, S and c are small dense matrices built from inner products of
        distributed vectors, so every rank has the same copy and solves the
        same projected equation."""
        H, L, c = self.H, self.L, self.c
        T = numpy.linalg.solve(L[:nvec, :nvec].T, H[:nvec + nb, :nvec].T).T
        self.Y = solve_sylvester(T[:nvec, :nvec], self.op.S.T, c[:nvec])
        r = T[nvec:nvec + nb, :nvec] @ self.Y
        cnorm = numpy.linalg.norm(c[:nb], axis=0)
        cnorm[cnorm == 0] = numpy.linalg.norm(c[:nb])
        eps = numpy.finfo(float).eps
        rnorms = numpy.linalg.norm(r, axis=0) / (cnorm * (1 + 2 * eps))
        self._rnorm_abs = numpy.linalg.norm(r)
        return rnorms

    def _check_convergence(self, ksp: PETSc.KSP, rnorm: float) -> bool:
        ksp.its += 1
        ksp.norm = rnorm
        ksp.logConvergenceHistory(rnorm)
        ksp.monitor(ksp.its - 1, rnorm)
        reason = ksp.callConvergenceTest(ksp.its, rnorm)
        if reason == PETSc.KSP.ConvergedReason.CONVERGED_ITERATING and ksp.its >= ksp.max_it:
            reason = PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT
        ksp.setConvergedReason(reason)
        return reason != PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def solve(self, ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        ksp.its = 0
        ksp.setConvergedReason(PETSc.KSP.ConvergedReason.CONVERGED_ITERATING)
        self._solve_with_M(b)
        nb = self._start_basis(ksp.max_it)
        self.rank = nb
        if nb == 0:
            x.zeroEntries()
            ksp.norm = 0.0
            ksp.setConvergedReason(PETSc.KSP.ConvergedReason.CONVERGED_ATOL)
            return

        rtol_K = self.K_solver.ksp.rtol
        self._extend_with_Kinv_M(nb, 0)
        for i in range(ksp.max_it):
            # The K^{-1} M block that pairs with this one is only built if
            # the solve goes on.
            self._extend_with_Minv_K(nb, (2 * i + 1) * nb)
            rnorms = self._solve_projected(nb, (2 * i + 2) * nb)
            if self._check_convergence(ksp, numpy.linalg.norm(rnorms)):
                break
            self._extend_with_Kinv_M(nb, (2 * i + 2) * nb)
            if self.adaptive_tol:
                # inexact Krylov: late basis vectors need less accuracy
                self.K_solver.ksp.setTolerances(rtol=max(
                    rtol_K, min(rtol_K / numpy.max(rnorms), self.max_K_rtol)))
        if self.adaptive_tol:
            self.K_solver.ksp.setTolerances(rtol=rtol_K)
        self.buildSolution(ksp, x)

    def buildSolution(self, ksp: PETSc.KSP, x: PETSc.Vec) -> None:
        for i, xi in enumerate(self._work):
            self.basis.combine(self.Y[:, i], xi)
        _set_stages(self._work, x)

    def view(self, ksp: PETSc.KSP, viewer: PETSc.Viewer | None = None) -> None:
        if viewer is None or viewer.type != PETSc.Viewer.Type.ASCII:
            return
        viewer.printfASCII("Extended Krylov subspace method for the Sylvester"
                           " equation K X + M X S^T = B\n")
        if self.rank is not None:
            viewer.printfASCII(f"Block size of the last solve: {self.rank}\n")
        if self.fuse:
            viewer.printfASCII("Solves with K and M applied to blocks\n")
        for name, inner in (("K", self.K_solver), ("M", self.M_solver)):
            if inner is None:
                continue
            viewer.printfASCII(f"KSP for the solves with {name}:\n")
            viewer.pushASCIITab()
            inner.view(viewer)
            viewer.popASCIITab()

    def destroy(self, ksp: PETSc.KSP) -> None:
        for inner in (self.K_solver, self.M_solver):
            if inner is not None:
                inner.destroy()


class IRKSylvesterPC(PCBase):
    """Preconditioner for the stage system of a fully implicit Runge-Kutta
    method that solves a Sylvester equation.

    The stage Jacobian is I x M + dt A x J, with one Jacobian J per stage.
    The preconditioner uses one Jacobian Jbar for all the stages. After
    premultiplication by (dt A)^{-1} x I, it is the Sylvester equation
    K X + M X S^T = B with X the n x s matrix of the stage unknowns,
    S = (dt A)^{-1} - sigma I and K = Jbar + sigma M, where sigma is the
    smallest real part of the eigenvalues of (dt A)^{-1}. K is a backward
    Euler matrix with time step 1/sigma. The equation is solved with
    :class:`SylvesterEKSP`, which needs only solves with K and with M. For a
    linear problem with constant coefficients Jbar = J, and the
    preconditioner is a solver.

    For a nonlinear problem, Jbar is the Jacobian at a combination of the
    stage values (option ``linearisation``), and it is computed again at
    each Newton iteration.

    If some fields have no time derivative (a DAE, e.g. the pressure of
    the incompressible Navier-Stokes equations), M is singular. The
    preconditioner then changes the algebraic unknowns and the constraint
    equations with C = I + beta S, and M is replaced by the invertible
    matrix M_beta = M + beta (the blocks of K that couple to the algebraic
    fields). This needs the algebraic-algebraic block of K to be zero.
    C is invertible, so the transformed equation is equivalent to the
    original one, not an approximation of it: for a linear problem with
    constant coefficients the preconditioner is still a solver.
    M_beta = D M_1 D with D = diag(I, beta I), so the solver is set up for
    M_1, which does not depend on beta or on the time step, and beta enters
    through diagonal scalings.

    Before the solve, the right-hand side (the n x s matrix R) is replaced
    by its truncated singular value decomposition. The singular values
    below 0.1 times the tolerance of the Sylvester solve, relative to the
    largest one, are dropped. The solve then works with blocks of the
    remaining rank.

    The time step, the shift and S are taken from the stepper at each
    update, so the preconditioner follows changes of the time step.

    Options (prefix ``sylvester_``):

    - ``linearisation`` (``mean``, ``last`` or ``start``): where Jbar is
      evaluated: at the mean of the stage values (default), at the last
      stage value, or at the start of the time step.
    - ``residual`` (``outer`` or ``sylvester``): the residual for the
      convergence test of the Sylvester solve. ``outer`` (default) is the
      residual of the stage system, so that ``sylvester_ksp_rtol`` compares
      with the tolerance of the outer Krylov method; the solve also stops
      when it has not decreased for three iterations, and returns the
      iterate with the smallest one. ``sylvester`` is the residual of the
      Sylvester equation, which costs nothing.
    - ``constraint_scale`` (default 1e-2): beta = constraint_scale
      ||M||_F / ||K||_F for DAEs.
    - ``ksp_*``: the Sylvester solve. The default is
      :class:`SylvesterEKSP` with ``ksp_max_it`` 100 and ``ksp_rtol``
      1e-8; see there for its options (``ksp_eksp_fuse``,
      ``ksp_eksp_adaptive_tol``).
    - ``K_*``, ``K_mat_type``: the solves with K, configured like any
      Firedrake solver (e.g. geometric multigrid). Default: sparse direct.
    - ``M_*``, ``M_mat_type``: the solves with M (or M_1). Default:
      sparse direct.

    The inner solvers share the application context of the stepper with
    the additional entries ``sylvester_shift`` (sigma) and
    ``sylvester_state`` (the Function at which Jbar is evaluated), for use
    by preconditioners of the inner solves.
    """

    _prefix = "sylvester_"

    # tolerance of the truncation of R, relative to the Sylvester tolerance
    rank_tol_factor = 0.1
    # with residual "outer": stop when the residual has not decreased for
    # this many iterations
    stagnation_its = 3

    def __init__(self):
        super().__init__()
        self.stepper = None
        self.num_stages = None
        self.linearisation = None
        self.residual = None
        self.state = None
        self.sigma = None
        self.dt = None
        self.S = None
        self.A1inv = None
        self.algebraic_fields = []
        self.constraint_scale = None
        self.beta = 0.0
        self.C = None
        self.Kctx = None
        self.Mctx = None
        self.K = None
        self.M = None
        self._assemble_K = None
        self._assemble_M = None
        self.op = None
        self.ksp = None
        # numerical rank of the last right-hand side
        self.rank = None
        self._M_fixed = False
        self._normM = None
        self._alg_dofs = None
        self._stage_vecs = None
        self._work = None
        self._J = None
        self._rhs = None
        self._rhs_norm = None
        self._best = None
        self._best_rnorm = None
        self._best_its = None

    def initialize(self, pc: PETSc.PC) -> None:
        _, P = pc.getOperators()
        octx = get_appctx(pc.getDM())
        stepper = octx.appctx["stepper"]
        if not isinstance(stepper, (StageDerivativeTimeStepper,
                                    StageValueTimeStepper)):
            raise TypeError("IRKSylvesterPC needs a stage-derivative or"
                            " stage-value time stepper")
        self.stepper = stepper
        self.num_stages = stepper.butcher_tableau.num_stages
        prefix = (pc.getOptionsPrefix() or "") + self._prefix
        self._read_options(PETSc.Options(prefix), prefix)

        u0 = stepper.u0
        V = u0.function_space()
        bcs = stepper.orig_bcs
        Mform, Jform = self._mass_and_jacobian_forms()
        if self.linearisation == "start":
            self.state = u0
        else:
            self.state = Function(V)
            self._update_state()
            Jform = replace(Jform, {u0: self.state})
        self.sigma = Constant(0.0)
        Kform = Jform + self.sigma * Mform

        self.algebraic_fields = self._find_algebraic_fields(V, Mform)
        if self.algebraic_fields:
            self._normM = assemble(Mform, bcs=bcs, mat_type="aij").petscmat.norm(
                PETSc.NormType.FROBENIUS)
            # M_1; M_beta = D M_1 D is applied by scaling
            Mform = Mform + self._algebraic_coupling(V, Jform)

        self._create_matrices(pc, octx, prefix, Kform, Mform, bcs)
        if self.algebraic_fields:
            rstart = self.K.petscmat.getOwnershipRange()[0]
            _, field_ises, _ = V.dm.createFieldDecomposition()
            self._alg_dofs = numpy.concatenate(
                [field_ises[i].getIndices() - rstart
                 for i in self.algebraic_fields])

        self._assemble_M(tensor=self.M)
        self._set_time_step()
        self._assemble_K(tensor=self.K)
        self.op = SylvesterOperator(
            self.K.petscmat, self.M.petscmat, self.S, dm=V.dm, Kctx=self.Kctx,
            Mctx=self.Mctx, alg_dofs=self._alg_dofs)
        if self.algebraic_fields:
            self.op.set_beta(self.beta)
        self.ksp = self._create_ksp(pc, P, prefix)
        self._stage_vecs = [self.K.petscmat.createVecRight()
                            for _ in range(self.num_stages)]

    def _read_options(self, opts: PETSc.Options, prefix: str) -> None:
        self.linearisation = opts.getString("linearisation", "mean")
        if self.linearisation not in ("start", "last", "mean"):
            raise ValueError(f"-{prefix}linearisation must be start, last"
                             " or mean")
        self.residual = opts.getString("residual", "outer")
        if self.residual not in ("outer", "sylvester"):
            raise ValueError(f"-{prefix}residual must be outer or sylvester")
        self.constraint_scale = opts.getReal("constraint_scale", 1e-2)

    def _mass_and_jacobian_forms(self):
        """The Jacobians of the time-derivative part of the stepper's form
        (M) and of the rest (J), with respect to u0."""
        stepper = self.stepper
        u0 = stepper.u0
        split = split_time_derivative_terms(stepper.F, stepper.t,
                                            timedep_coeffs=(u0,))
        Mform = derivative(remove_time_derivatives(split.time), u0)
        # time derivatives of given functions of t (e.g. a forcing term)
        remainder = expand_time_derivatives(split.remainder, t=stepper.t,
                                            timedep_coeffs=(u0,))
        Jform = derivative(remainder, u0)
        return Mform, Jform

    @staticmethod
    def _find_algebraic_fields(V, Mform) -> list:
        """The fields of V without a time derivative: their diagonal block
        of M is empty. (split_form gives the indices (None, None) for a
        single field.)"""
        has_dt = {idx[0] or 0 for idx, f in split_form(Mform)
                  if idx[0] == idx[1] and not f.empty()}
        return [i for i in range(len(V)) if i not in has_dt]

    def _algebraic_coupling(self, V, Jform):
        """The blocks of J that couple to the algebraic fields. They are
        built from the algebraic test function and from the algebraic trial
        function, so that UFL drops the other terms."""
        alg = self.algebraic_fields
        if any(idx[0] in alg and idx[1] in alg and not f.empty()
               for idx, f in split_form(expand_derivatives(Jform))):
            raise NotImplementedError(
                "IRKSylvesterPC needs the algebraic-algebraic block of"
                " the Jacobian to be zero")
        field_of = numpy.repeat(numpy.arange(len(V)),
                                [Vi.value_size for Vi in V])

        def restrict(w, fields):
            return as_vector([w[k] if field_of[k] in fields else 0
                              for k in range(len(field_of))])

        test, trial = Jform.arguments()
        diff = [i for i in range(len(V)) if i not in alg]
        return (replace(Jform, {test: restrict(test, alg)})
                + replace(Jform, {test: restrict(test, diff),
                                  trial: restrict(trial, alg)}))

    def _create_matrices(self, pc, octx, prefix, Kform, Mform, bcs) -> None:
        opts = PETSc.Options(prefix)
        appctx = dict(octx.appctx,
                      sylvester_shift=self.sigma,
                      sylvester_state=self.state)
        Kmat_type = opts.getString("K_mat_type", "aij")
        Mmat_type = opts.getString("M_mat_type", "aij")
        self.Kctx = self.new_snes_ctx(pc, Kform, bcs, Kmat_type, fcp=octx.fcp,
                                      options_prefix=prefix + "K_",
                                      appctx=appctx)
        self.Mctx = self.new_snes_ctx(pc, Mform, bcs, Mmat_type, fcp=octx.fcp,
                                      options_prefix=prefix + "M_",
                                      appctx=appctx)
        self.K = self.Kctx._assembler_jac.allocate()
        self._assemble_K = self.Kctx._assembler_jac.assemble
        self.M = self.Mctx._assembler_jac.allocate()
        self._assemble_M = self.Mctx._assembler_jac.assemble
        # M is assembled again only if it can change
        self._M_fixed = self._is_fixed(Mform)

    def _create_ksp(self, pc, P, prefix) -> PETSc.KSP:
        opmat = PETSc.Mat().createPython(P.getSizes(), self.op, comm=pc.comm)
        opmat.setUp()
        ksp = PETSc.KSP().create(comm=pc.comm)
        ksp.setOperators(opmat)
        ksp.setOptionsPrefix(prefix)
        ksp.setType(PETSc.KSP.Type.PYTHON)
        ksp.setPythonType(f"{__name__}.SylvesterEKSP")
        ksp.getPC().setType(PETSc.PC.Type.NONE)
        ksp.setTolerances(rtol=1e-8, max_it=100)
        ksp.incrementTabLevel(1, parent=pc)
        ksp.setFromOptions()
        if self.residual == "outer":
            ksp.setConvergenceTest(self._converged_outer)
        return ksp

    def _is_fixed(self, form):
        """True if the form has no coefficients and no constants, so that
        it does not change."""
        form = expand_derivatives(form)
        return not form.coefficients() and not form.constants()

    def _stage_weights(self):
        """(w0, w) such that the linearisation state is
        w0 u0 + sum_j w[j] Z_j, with Z_j the stage unknowns."""
        stepper = self.stepper
        s = self.num_stages
        # stage values U = W0 u0 + W Z
        if isinstance(stepper, StageDerivativeTimeStepper):
            W0 = numpy.ones(s)
            W = float(stepper.dt) * numpy.asarray(stepper.butcher_tableau.A,
                                                  dtype=float)
        elif stepper.vandermonde is None:
            W0, W = numpy.zeros(s), numpy.eye(s)
        else:
            vdm = numpy.asarray(stepper.vandermonde, dtype=float)
            W0, W = vdm[1:, 0], vdm[1:, 1:]
        c = numpy.eye(s)[-1] if self.linearisation == "last" else numpy.full(s, 1 / s)
        return float(c @ W0), c @ W

    def _update_state(self):
        w0, w = self._stage_weights()
        u0 = self.stepper.u0
        Z = self.stepper.stages.subfunctions
        nf = len(u0.function_space())
        for i, si in enumerate(self.state.subfunctions):
            data = w0 * u0.subfunctions[i].dat.data_ro
            for j, wj in enumerate(w):
                data = data + wj * Z[nf * j + i].dat.data_ro
            si.dat.data[:] = data

    def _set_time_step(self):
        """Compute S, sigma, beta and the stage transformations for the
        current time step."""
        stepper = self.stepper
        dt = float(stepper.dt)
        if dt == self.dt:
            return False
        self.dt = dt
        A = numpy.asarray(stepper.butcher_tableau.A, dtype=float)
        A1, _ = stepper.splitting(A)
        Ainv = numpy.linalg.inv(dt * A)
        sigma = numpy.min(numpy.linalg.eigvals(Ainv).real)
        self.sigma.assign(sigma)
        self.S = Ainv - sigma * numpy.eye(self.num_stages)
        # the stage system is premultiplied by (dt A1)^{-1} x I
        self.A1inv = numpy.linalg.inv(dt * numpy.asarray(A1, dtype=float))
        if self.algebraic_fields:
            # beta = constraint_scale ||M||_F / ||K||_F; K changes with sigma
            self._assemble_K(tensor=self.K)
            self.beta = (self.constraint_scale * self._normM
                         / self.K.petscmat.norm(PETSc.NormType.FROBENIUS))
            self.C = numpy.eye(self.num_stages) + self.beta * self.S
        if self.op is not None:
            self.op.S = self.S
            if self.algebraic_fields:
                self.op.set_beta(self.beta)
        return True

    def update(self, pc):
        if self.linearisation != "start":
            self._update_state()
        self._set_time_step()
        if not self._M_fixed:
            self._assemble_M(tensor=self.M)
        self._assemble_K(tensor=self.K)

    def _stage_matmul(self, B, x, dofs=None):
        """x <- (B x I) x, on the given local dofs of each stage only."""
        s = self.num_stages
        with x as arr:
            a = arr.reshape(s, -1)
            if dofs is None:
                a[:] = B @ a
            else:
                a[:, dofs] = B @ a[:, dofs]

    def _stage_residual(self, xt):
        """Relative and absolute residual of the stage system for the
        candidate solution xt of the Sylvester equation."""
        x, r = self._work[1], self._work[2]
        xt.copy(x)
        if self.algebraic_fields:
            self._stage_matmul(self.C, x, self._alg_dofs)
        self._J.mult(x, r)
        r.aypx(-1.0, self._rhs)
        rabs = r.norm()
        return rabs / self._rhs_norm, rabs

    def _converged_outer(self, ksp, its, rnorm):
        """Convergence test of the Sylvester solve on the residual of the
        stage system. It keeps the iterate with the smallest residual in
        self._best."""
        x = ksp.buildSolution(self._work[3])
        rel, rabs = self._stage_residual(x)
        if rel < self._best_rnorm:
            self._best_rnorm, self._best_its = rel, its
            x.copy(self._best)
        if rabs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rel < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if its - self._best_its >= self.stagnation_its:
            # no progress: the residual is at its attainable level
            return PETSc.KSP.ConvergedReason.CONVERGED_ITS
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def _truncate(self, x, y):
        """y = vec(R_r), with R_r the truncated singular value
        decomposition of R, x = vec(R)."""
        vecs = self._stage_vecs
        s = len(vecs)
        _get_stages(x, vecs)
        Q = _OrthonormalBasis()
        G = numpy.zeros((s + 1, s))
        _extend_basis(lambda v, w: v.copy(w), Q, vecs, 0, G)
        U, sv, Wt = numpy.linalg.svd(G[:s])
        tau = self.rank_tol_factor * self.ksp.rtol
        r = int(numpy.count_nonzero(sv > tau * sv[0])) if sv[0] > 0 else 0
        self.rank = r
        if r in (0, s):
            x.copy(y)
            return
        coef = U[:, :r] @ (sv[:r, None] * Wt[:r])
        for j, v in enumerate(vecs):
            Q.combine(coef[:, j], v)
        _set_stages(vecs, y)

    def apply(self, pc, x, y):
        if self._work is None:
            self._work = [x.duplicate() for _ in range(4)]
            self._best = x.duplicate()
        self._J = pc.getOperators()[0]
        self._rhs = x
        self._rhs_norm = x.norm() or 1.0
        self._best_rnorm, self._best_its = numpy.inf, 0
        b = self._work[0]
        self._truncate(x, b)
        self._stage_matmul(self.A1inv, b)
        if self.algebraic_fields:
            # constraint equations times C^T
            self._stage_matmul(self.C, b, self._alg_dofs)
        self.ksp.solve(b, y)
        if self.residual == "outer" and 0 < self._best_its < self.ksp.its:
            # return the iterate with the smallest residual
            self._best.copy(y)
        if self.algebraic_fields:
            # algebraic unknowns: Z = Zt C^T
            self._stage_matmul(self.C, y, self._alg_dofs)

    def applyTranspose(self, pc, x, y):
        raise NotImplementedError("IRKSylvesterPC has no transpose")

    def view(self, pc, viewer=None):
        super().view(pc, viewer)
        viewer.printfASCII("Sylvester equation K X + M X S^T = B for the"
                           " IRK stages\n")
        viewer.printfASCII(f"Jacobian evaluated at: {self.linearisation}\n")
        viewer.printfASCII(f"Shift sigma: {float(self.sigma)}\n")
        if self.algebraic_fields:
            viewer.printfASCII(f"Algebraic fields {self.algebraic_fields},"
                               f" beta: {self.beta}\n")
        if self.rank is not None:
            viewer.printfASCII(f"Rank of the last right-hand side: {self.rank}\n")
        viewer.printfASCII("KSP for the Sylvester equation:\n")
        viewer.pushASCIITab()
        self.ksp.view(viewer)
        viewer.popASCIITab()
