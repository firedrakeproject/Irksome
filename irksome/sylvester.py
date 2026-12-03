from contextlib import nullcontext

import numpy
from scipy.linalg import solve_sylvester
from ufl import Form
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
from .tools import fields_to_components
from .ufl.deriv import expand_time_derivatives
from .ufl.manipulation import (
    remove_time_derivatives, split_time_derivative_terms
)

# This module preconditions the stage system of a fully implicit Runge-Kutta
# method by the solution of a Sylvester equation. The method is described in
# the manual page docs/source/sylvester.rst. In short: with a single Jacobian
# Jbar for all the stages, the stage Jacobian is I x M + dt A x Jbar. After
# premultiplication by (dt A1)^{-1} x I, where A1 is the first factor of the
# splitting of the stepper, the stage system is the Sylvester equation
# K X + M X S^T = B, where X is the n x s matrix whose columns are the stage
# unknowns, S = (dt A)^{-1} - sigma I and K = Jbar + sigma M. The equation is
# solved with the extended Krylov subspace method, which needs only solves
# with K (a backward Euler matrix) and with M.


def _get_stages(x: PETSc.Vec, vecs: list) -> None:
    """Copy the stage blocks of a stage vector into single-stage vectors.

    The local part of a stage vector is the local part of stage 0, followed
    by the local part of stage 1, and so on.

    :arg x: the stage vector.
    :arg vecs: one single-stage vector per stage, overwritten.
    """
    n = vecs[0].getLocalSize()
    arr = x.getArray(readonly=True)
    for i, v in enumerate(vecs):
        v.array[:] = arr[i * n:(i + 1) * n]


def _set_stages(vecs: list, x: PETSc.Vec) -> None:
    """Copy single-stage vectors into the stage blocks of a stage vector.

    This is the inverse of :func:`_get_stages`.

    :arg vecs: one single-stage vector per stage.
    :arg x: the stage vector, overwritten.
    """
    n = vecs[0].getLocalSize()
    with x as arr:
        for i, v in enumerate(vecs):
            arr[i * n:(i + 1) * n] = v.array_r


class _OrthonormalBasis:
    """A list of orthonormal PETSc vectors that grows one vector at a time."""

    def __init__(self):
        self.vectors = []

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, i):
        return self.vectors[i]

    def orthonormalize_and_append(self, w: PETSc.Vec) -> tuple[numpy.ndarray, float]:
        """Append to the basis the normalized component of a vector that is
        orthogonal to the basis.

        The orthogonal component is computed by classical Gram-Schmidt,
        applied twice, on a copy of ``w``. The vector ``w`` itself is not
        modified.

        :arg w: the vector to append.
        :returns: a tuple ``(coefficients, norm)``. ``coefficients`` are the
            coefficients of ``w`` in the basis before the new vector was
            appended, and ``norm`` is the norm of the orthogonal component,
            so that ``w`` is the sum of ``coefficients[j]`` times basis
            vector ``j`` plus ``norm`` times the new basis vector.
        """
        v = w.copy()
        coefficients = numpy.zeros(len(self.vectors))
        if self.vectors:
            for _ in range(2):
                h = numpy.asarray(v.mDot(self.vectors)).real
                v.maxpy(-h, self.vectors)
                coefficients += h
        norm = v.normalize()
        self.vectors.append(v)
        return coefficients, norm

    def linear_combination(self, coefficients: numpy.ndarray,
                           result: PETSc.Vec) -> PETSc.Vec:
        """Compute a linear combination of the first basis vectors.

        :arg coefficients: the coefficients of the first
            ``len(coefficients)`` basis vectors.
        :arg result: the vector in which the combination is stored.
        :returns: ``result``.
        """
        result.zeroEntries()
        result.maxpy(coefficients, self.vectors[:len(coefficients)])
        return result


def _append_to_basis(basis: _OrthonormalBasis, vecs: list, offset: int,
                     H: numpy.ndarray, L: numpy.ndarray | None = None) -> None:
    """Orthonormalize vectors against a basis, one at a time, and append them.

    The coefficients of ``vecs[j]`` in the basis, followed by the norm of its
    orthogonal component, are stored in column ``offset + j`` of ``H``.

    :arg basis: the basis, extended in place.
    :arg vecs: the vectors to append. They are not modified.
    :arg offset: the column of ``H`` that corresponds to ``vecs[0]``.
    :arg H: the array that receives the coefficients.
    :arg L: if given, the entry ``(offset + j, offset + j)`` of ``L`` is
        set to one for each ``j``. The extended Krylov method stores the
        projection of M^{-1} K as H L^{-1}, and this records that the
        appended vectors are images under the operator of the columns
        described by ``H``.
    """
    for j, w in enumerate(vecs):
        coefficients, norm = basis.orthonormalize_and_append(w)
        k = len(coefficients)
        H[:k, offset + j] = coefficients
        H[k, offset + j] = norm
        if L is not None:
            L[offset + j, offset + j] = 1


class SylvesterOperator:
    """The context of a PETSc Python matrix that applies the Sylvester
    operator.

    The operator maps the stage vector ``x`` to ``vec(K X + M X S^T)``,
    where ``X`` is the n x s matrix whose columns are the stage blocks of
    ``x``. The matrix gives :class:`SylvesterEKSP` the matrices K, M and S.

    For a differential-algebraic equation, the mass matrix is
    M = D M1 D. D is the diagonal matrix that multiplies the algebraic
    degrees of freedom of a single-stage vector by beta and leaves the other
    degrees of freedom unchanged. M1 is the matrix that is assembled and
    that the inner solver factors, so that a change of beta needs neither a
    new assembly nor a new set-up of the solver. Without algebraic degrees
    of freedom, D is the identity and M = M1.

    :arg K: the single-stage matrix K.
    :arg M1: the single-stage matrix M1.
    :arg S: the s x s array S.
    :arg dm: an optional single-stage DM. It is attached to the inner
        solvers of :class:`SylvesterEKSP`, together with the application
        contexts ``Kctx`` and ``Mctx``, so that DM-aware preconditioners such
        as geometric multigrid can be used for the solves with K and M1.
    :arg Kctx: the Firedrake application context of the solves with K.
    :arg Mctx: the Firedrake application context of the solves with M1.
    :arg algebraic_dofs: the local indices of the degrees of freedom of the
        algebraic fields, i.e. the fields whose diagonal block of the mass
        matrix is zero, or ``None`` if there are no algebraic fields.
    """

    def __init__(self, K: PETSc.Mat, M1: PETSc.Mat, S: numpy.ndarray,
                 dm: PETSc.DM | None = None, Kctx=None, Mctx=None,
                 algebraic_dofs: numpy.ndarray | None = None):
        self.K = K
        self.M1 = M1
        self.S = numpy.asarray(S, dtype=float)
        self.dm = dm
        self.Kctx = Kctx
        self.Mctx = Mctx
        s = self.S.shape[0]
        self._x = [K.createVecRight() for _ in range(s)]
        self._Kx = [K.createVecLeft() for _ in range(s)]
        self._Mx = [K.createVecLeft() for _ in range(s)]
        self._tmp = K.createVecRight()
        self.algebraic_dofs = algebraic_dofs
        self.D = self.Dinv = None
        if algebraic_dofs is not None:
            self.D = K.createVecRight()
            self.Dinv = K.createVecRight()
            self.set_beta(1.0)

    def set_beta(self, beta: float) -> None:
        """Set the scaling of the algebraic degrees of freedom in D.

        :arg beta: the new value of beta.
        """
        for d, value in ((self.D, beta), (self.Dinv, 1 / beta)):
            d.set(1.0)
            with d as arr:
                arr[self.algebraic_dofs] = value

    def scale(self, v: PETSc.Vec, d: PETSc.Vec | None) -> None:
        """Multiply a vector pointwise by a diagonal.

        :arg v: the vector, overwritten.
        :arg d: the diagonal, ``D`` or ``Dinv``. If ``None`` (no algebraic
            degrees of freedom), ``v`` is not changed.
        """
        if d is not None:
            v.pointwiseMult(v, d)

    def scale_dense(self, X: PETSc.Mat, d: PETSc.Vec | None) -> None:
        """Multiply the rows of a dense matrix by a diagonal.

        :arg X: the dense matrix, overwritten.
        :arg d: the diagonal, ``D`` or ``Dinv``. If ``None``, ``X`` is not
            changed.
        """
        if d is not None:
            X.diagonalScale(L=d)

    def mult_M(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = M v = D M1 D v.

        :arg v: the input vector.
        :arg y: the output vector.
        """
        v.copy(self._tmp)
        self.scale(self._tmp, self.D)
        self.M1.mult(self._tmp, y)
        self.scale(y, self.D)

    def mult(self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = vec(K X + M X S^T), the PETSc ``MatMult`` callback.

        :arg mat: the Python matrix.
        :arg x: the stage vector vec(X).
        :arg y: the stage vector that receives the result.
        """
        _get_stages(x, self._x)
        for xi, Kxi, Mxi in zip(self._x, self._Kx, self._Mx):
            self.K.mult(xi, Kxi)
            self.mult_M(xi, Mxi)
        for i, Kxi in enumerate(self._Kx):
            Kxi.maxpy(self.S[i], self._Mx)
        _set_stages(self._Kx, y)


def _vecs_to_matdense(vecs: list, X: PETSc.Mat) -> None:
    """Copy vectors into the columns of a dense matrix."""
    for j, v in enumerate(vecs):
        c = X.getDenseColumnVec(j, mode="w")
        v.copy(c)
        X.restoreDenseColumnVec(j, mode="w", V=c)


def _matdense_to_vecs(X: PETSc.Mat, vecs: list | None = None) -> list:
    """Copy the columns of a dense matrix into vectors.

    :arg X: the dense matrix.
    :arg vecs: the vectors that receive the columns. If ``None``, new
        vectors are created.
    :returns: the list of vectors.
    """
    ncols = X.getSize()[1]
    if vecs is None:
        vecs = [None] * ncols
    for j in range(ncols):
        c = X.getDenseColumnVec(j, mode="r")
        if vecs[j] is None:
            vecs[j] = c.copy()
        else:
            c.copy(vecs[j])
        X.restoreDenseColumnVec(j, mode="r", V=c)
    return vecs


def nonzero_blocks(form: Form) -> set[tuple[int, int]]:
    """Return the indices of the blocks of a bilinear form that are not zero.

    :arg form: a bilinear form on a function space that can be mixed. The
        derivatives in the form must already be applied, for example with
        :func:`ufl.algorithms.expand_derivatives`. :func:`split_form`
        restricts the arguments to each block before it applies the
        derivatives, and UFL does not always simplify the result to zero.
    :returns: the pairs ``(i, j)`` of test and trial field indices for which
        the block of the form is not empty. The index of a function space
        with one field is 0.
    """
    return {(i or 0, j or 0) for (i, j), f in split_form(form)
            if not f.empty()}


class _InnerSolver:
    """The solves with one matrix (K or M1) of a :class:`SylvesterOperator`.

    The object owns a KSP with the options prefix ``<prefix of parent>name_``,
    which defaults to a sparse direct solver. If a DM is given, every set-up
    and every solve pushes the Firedrake application context ``appctx`` onto
    the DM, so that DM-aware preconditioners such as geometric multigrid can
    be used. The object is the owner of the DM hooks
    (:func:`firedrake.dmhooks.add_hooks`), as a Firedrake preconditioner is
    for its inner solver.

    :arg parent: the KSP that uses this solver.
    :arg mat: the matrix to solve with.
    :arg name: the name of the matrix in the options prefix.
    :arg dm: an optional DM for the preconditioner.
    :arg appctx: the Firedrake application context attached to ``dm``.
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
            # The operator is set above; the DM is only used by the PC.
            ksp.setDMActive(PETSc.KSP.DMActive.ALL, False)
        ksp.incrementTabLevel(1, parent=parent)
        self.ksp = ksp

    def _hooks(self, save: bool = True):
        if self.dm is None:
            return nullcontext()
        return dmhooks.add_hooks(self.dm, self, appctx=self.appctx, save=save)

    def setUp(self) -> None:
        """Configure the KSP from the options database and set it up."""
        # On first use the hooks are only pushed, not saved; see
        # firedrake.dmhooks.add_hooks.
        with self._hooks(save=False):
            self.ksp.setFromOptions()
        with self._hooks():
            self.ksp.setUp()

    def solve(self, b: PETSc.Vec, x: PETSc.Vec) -> None:
        """Solve with the matrix for one right-hand side."""
        with self._hooks():
            self.ksp.solve(b, x)

    def matSolve(self, B: PETSc.Mat, X: PETSc.Mat) -> None:
        """Solve with the matrix for the columns of a dense matrix."""
        with self._hooks():
            self.ksp.matSolve(B, X)

    def view(self, viewer: PETSc.Viewer) -> None:
        self.ksp.view(viewer)

    def destroy(self) -> None:
        self.ksp.destroy()


class SylvesterEKSP:
    """A PETSc Python KSP that solves the Sylvester equation
    K X + M X S^T = B with the extended Krylov subspace method.

    The operator of the KSP must be a Python matrix whose context is a
    :class:`SylvesterOperator`. Each iteration needs one block solve with K
    and one with M, and the whole basis is kept, so that ``ksp_max_it`` also
    bounds the memory. The initial guess is zero. The residual passed to the
    convergence test is the residual of the Sylvester equation, relative per
    column of M^{-1} B. The method, its convergence test and its options
    (``ksp_eksp_fuse``, ``ksp_eksp_adaptive_tol``, ``K_*`` and ``M_*``) are
    described in the manual page :doc:`/sylvester`.

    A convergence test set with :meth:`petsc4py.PETSc.KSP.setConvergenceTest`
    replaces the default one, and can get the current iterate with
    :meth:`petsc4py.PETSc.KSP.buildSolution`.
    """

    # The largest relative tolerance of the solves with K when the
    # tolerance is adapted to the residual.
    max_K_rtol = 0.1
    # Singular values of M^{-1} B below this times the largest one are at
    # the level of round-off, and are dropped.
    rank_tol = 1e3 * numpy.finfo(float).eps

    def __init__(self):
        self.fuse = False
        self.adaptive_tol = True
        # The number of columns of the blocks in the last solve, i.e. the
        # numerical rank of M^{-1} B.
        self.block_size = None
        self.op = None
        self.K_solver = None
        self.M_solver = None
        # The orthonormal basis Q of the extended Krylov subspace, and the
        # projected quantities of the current solve: Q^T M^{-1} K Q = H L^{-1},
        # c = Q^T M^{-1} B, and the solution Y of the projected equation.
        self.basis = None
        self.H = None
        self.L = None
        self.c = None
        self.Y = None
        # The stage blocks of M^{-1} B.
        self._MinvB = None
        self._work = None
        self._work_left = None
        # Images under M^{-1} K or K^{-1} M of the last block of the basis,
        # when the solves are applied one vector at a time.
        self._images = None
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
        self.M_solver = _InnerSolver(ksp, op.M1, "M", dm=op.dm, appctx=op.Mctx)
        self.K_solver.setUp()
        self.M_solver.setUp()
        s = op.S.shape[0]
        self._MinvB = [op.K.createVecRight() for _ in range(s)]
        self._work = [op.K.createVecRight() for _ in range(s)]
        self._images = [op.K.createVecRight() for _ in range(s)]
        self._work_left = op.K.createVecLeft()
        self._dense = {}
        if ksp.getConvergenceTest() is None:
            ksp.setConvergenceTest(self._converged)

    def _converged(self, ksp: PETSc.KSP, its: int, rnorm: float):
        """The default convergence test, on the residual of the Sylvester
        equation."""
        if self._rnorm_abs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rnorm < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if rnorm > ksp.divtol:
            return PETSc.KSP.ConvergedReason.DIVERGED_DTOL
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    # The operators that generate the extended Krylov subspace, applied to
    # one vector.

    def _apply_Minv_K(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = M^{-1} K v."""
        op, w = self.op, self._work_left
        op.K.mult(v, w)
        op.scale(w, op.Dinv)
        self.M_solver.solve(w, y)
        op.scale(y, op.Dinv)

    def _apply_Kinv_M(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = K^{-1} M v."""
        self.op.mult_M(v, self._work_left)
        self.K_solver.solve(self._work_left, y)

    # The same operators applied to a block of vectors at once, with
    # KSP.matSolve (option ksp_eksp_fuse).

    def _dense_work(self, nb: int) -> dict:
        """Return the dense work matrices with ``nb`` columns."""
        work = self._dense.get(nb)
        if work is None:
            K = self.op.K
            (nloc, n), _ = K.getSizes()

            def dense():
                X = PETSc.Mat().createDense(
                    size=((nloc, n), (PETSc.DECIDE, nb)), comm=K.comm)
                X.setUp()
                X.assemble()
                return X

            work = {"in": dense(), "out": dense(), "K": None, "M": None}
            self._dense[nb] = work
        return work

    def _block_Minv_K(self, vecs: list) -> list:
        """Return ``[M^{-1} K v for v in vecs]``, computed with one block
        solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        work["K"] = op.K.matMult(work["in"], result=work["K"])
        op.scale_dense(work["K"], op.Dinv)
        self.M_solver.matSolve(work["K"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        return _matdense_to_vecs(work["out"])

    def _block_Kinv_M(self, vecs: list) -> list:
        """Return ``[K^{-1} M v for v in vecs]``, computed with one block
        solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        op.scale_dense(work["in"], op.D)
        work["M"] = op.M1.matMult(work["in"], result=work["M"])
        op.scale_dense(work["M"], op.D)
        self.K_solver.matSolve(work["M"], work["out"])
        return _matdense_to_vecs(work["out"])

    def _block_Minv(self, vecs: list, out: list) -> None:
        """Compute ``out[i] = M^{-1} vecs[i]`` with one block solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        op.scale_dense(work["in"], op.Dinv)
        self.M_solver.matSolve(work["in"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        _matdense_to_vecs(work["out"], out)

    def _apply_to_vecs(self, apply, apply_block, vecs: list) -> list:
        """Apply an operator to each vector of a list.

        :arg apply: the operator applied to one vector, ``apply(v, y)``.
        :arg apply_block: the operator applied to a list of vectors at once,
            which is used if the solves are fused.
        :arg vecs: the vectors.
        :returns: the list of results, one for each vector.
        """
        if self.fuse:
            return apply_block(vecs)
        images = self._images[:len(vecs)]
        for v, y in zip(vecs, images):
            y.zeroEntries()
            apply(v, y)
        return images

    # The steps of the solve

    def _compute_MinvB(self, b: PETSc.Vec) -> None:
        """Compute the stage blocks of M^{-1} B into ``self._MinvB``."""
        op = self.op
        _get_stages(b, self._work)
        if self.fuse:
            self._block_Minv(self._work, self._MinvB)
            return
        for wi, yi in zip(self._work, self._MinvB):
            op.scale(wi, op.Dinv)
            self.M_solver.solve(wi, yi)
            op.scale(yi, op.Dinv)

    def _start_basis(self, max_it: int) -> int:
        """Start the basis with the range of M^{-1} B.

        Singular values at the level of round-off are dropped, because each
        column of the block costs one solve with K and one with M per
        iteration.

        :arg max_it: the maximum number of iterations, which sets the size
            of the projected matrices.
        :returns: the block size nb, the numerical rank of M^{-1} B.
        """
        p = len(self._MinvB)
        # M^{-1} B = Q_B G by Gram-Schmidt, and G = U Sigma W^T.
        rhs_basis = _OrthonormalBasis()
        G = numpy.zeros((p + 1, p))
        _append_to_basis(rhs_basis, self._MinvB, 0, G)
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
            self.basis.orthonormalize_and_append(
                rhs_basis.linear_combination(U[:, j], self.op.K.createVecRight()))
        return nb

    def _extend_with_Kinv_M(self, nb: int, offset: int) -> None:
        """Append K^{-1} M times the last block of the basis to the basis."""
        images = self._apply_to_vecs(self._apply_Kinv_M, self._block_Kinv_M,
                                     self.basis[-nb:])
        _append_to_basis(self.basis, images, offset, self.L, self.H)

    def _extend_with_Minv_K(self, nb: int, offset: int) -> None:
        """Append M^{-1} K times the last block of the basis to the basis."""
        images = self._apply_to_vecs(self._apply_Minv_K, self._block_Minv_K,
                                     self.basis[-nb:])
        _append_to_basis(self.basis, images, offset, self.H, self.L)

    def _solve_projected(self, nb: int, nvec: int) -> numpy.ndarray:
        """Solve the projected equation T Y + Y S^T = c on the first basis
        vectors, with T = Q^T M^{-1} K Q.

        T, S and c are small dense matrices computed from inner products of
        distributed vectors, so every rank has the same copy and solves the
        same projected equation.

        :arg nb: the block size.
        :arg nvec: the number of basis vectors to use.
        :returns: the norms of the columns of the residual, relative to the
            norms of the columns of c.
        """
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
        """Count an iteration, call the monitors and the convergence test,
        and return whether the solve stops."""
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
        self._compute_MinvB(b)
        nb = self._start_basis(ksp.max_it)
        self.block_size = nb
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
                # Inexact Krylov: later basis vectors need less accuracy.
                self.K_solver.ksp.setTolerances(rtol=max(
                    rtol_K, min(rtol_K / numpy.max(rnorms), self.max_K_rtol)))
        if self.adaptive_tol:
            self.K_solver.ksp.setTolerances(rtol=rtol_K)
        self.buildSolution(ksp, x)

    def buildSolution(self, ksp: PETSc.KSP, x: PETSc.Vec) -> None:
        """Compute the current iterate vec(Q Y) into ``x``."""
        for i, xi in enumerate(self._work):
            self.basis.linear_combination(self.Y[:, i], xi)
        _set_stages(self._work, x)

    def view(self, ksp: PETSc.KSP, viewer: PETSc.Viewer | None = None) -> None:
        if viewer is None or viewer.type != PETSc.Viewer.Type.ASCII:
            return
        viewer.printfASCII("Extended Krylov subspace method for the Sylvester"
                           " equation K X + M X S^T = B\n")
        if self.block_size is not None:
            viewer.printfASCII(f"Block size of the last solve: {self.block_size}\n")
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
    """A preconditioner for the stage system of a fully implicit Runge-Kutta
    method that solves a Sylvester equation.

    The preconditioner uses one Jacobian for all the stages. The stage
    system is then equivalent to a Sylvester equation, which is solved with
    :class:`SylvesterEKSP` and needs only solves with a backward Euler
    matrix K and with the mass matrix M. For a linear problem with constant
    coefficients the preconditioner is a solver. Fields without a time
    derivative (differential-algebraic equations) are supported if their
    diagonal block of the Jacobian is zero.

    It works with the stage-derivative and stage-value time steppers, and
    takes the time step from the stepper at each update. The method and its
    options (prefix ``sylvester_``) are described in the manual page
    :doc:`/sylvester`.
    """

    _prefix = "sylvester_"

    # The truncation tolerance of the right-hand side, relative to the
    # tolerance of the Sylvester solve.
    rank_tol_factor = 0.1
    # With the residual "outer": stop when the residual has not decreased
    # for this many iterations.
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
        # The numerical rank of the last right-hand side.
        self.rank = None
        # True if M does not change, so that it is assembled only once.
        self._M_constant = False
        self._normM = None
        self._algebraic_dofs = None
        self._stage_vecs = None
        # Work vectors of the apply: the right-hand side of the Sylvester
        # equation, a candidate solution, the residual of the stage system,
        # an iterate of the Sylvester solve, and the iterate with the
        # smallest residual.
        self._sylvester_rhs = None
        self._candidate = None
        self._residual = None
        self._iterate = None
        self._best = None
        # The stage system of the current apply: the Jacobian, the
        # right-hand side and its norm.
        self._stage_jacobian = None
        self._outer_rhs = None
        self._outer_rhs_norm = None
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
            # This is M_1; M_beta = D M_1 D is applied by scaling.
            Mform = Mform + self._algebraic_coupling(V, Jform)

        self._create_matrices(pc, octx, prefix, Kform, Mform, bcs)
        if self.algebraic_fields:
            rstart = self.K.petscmat.getOwnershipRange()[0]
            _, field_ises, _ = V.dm.createFieldDecomposition()
            self._algebraic_dofs = numpy.concatenate(
                [field_ises[i].getIndices() - rstart
                 for i in self.algebraic_fields])

        self._assemble_M(tensor=self.M)
        self._set_time_step()
        self._assemble_K(tensor=self.K)
        self.op = SylvesterOperator(
            self.K.petscmat, self.M.petscmat, self.S, dm=V.dm, Kctx=self.Kctx,
            Mctx=self.Mctx, algebraic_dofs=self._algebraic_dofs)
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

    def _mass_and_jacobian_forms(self) -> tuple[Form, Form]:
        """Return the mass and Jacobian forms of the stepper's problem.

        M is the Jacobian, with respect to u0, of the time-derivative part of
        the stepper's form, and J is the Jacobian of the rest of it. The
        derivatives are applied, so that :func:`nonzero_blocks` finds the
        zero blocks and the coefficients of the forms are only those that
        the Jacobians depend on.

        :returns: the tuple ``(Mform, Jform)``.
        """
        stepper = self.stepper
        u0 = stepper.u0
        split = split_time_derivative_terms(stepper.F, stepper.t,
                                            timedep_coeffs=(u0,))
        Mform = derivative(remove_time_derivatives(split.time), u0)
        # Time derivatives of given functions of t, e.g. of a forcing term.
        remainder = expand_time_derivatives(split.remainder, t=stepper.t,
                                            timedep_coeffs=(u0,))
        Jform = derivative(remainder, u0)
        return expand_derivatives(Mform), expand_derivatives(Jform)

    @staticmethod
    def _find_algebraic_fields(V, Mform: Form) -> list:
        """Return the fields of V that have no time derivative, i.e. the
        fields whose diagonal block of M is zero."""
        blocks = nonzero_blocks(Mform)
        return [i for i in range(len(V)) if (i, i) not in blocks]

    def _algebraic_coupling(self, V, Jform: Form) -> Form:
        """Return the blocks of J that couple to the algebraic fields.

        The form is built by restricting the test function and the trial
        function to the algebraic fields, so that UFL drops the other terms.
        """
        alg = self.algebraic_fields
        if any(i in alg and j in alg for i, j in nonzero_blocks(Jform)):
            raise NotImplementedError(
                "IRKSylvesterPC needs the algebraic-algebraic block of"
                " the Jacobian to be zero")
        ncomp = sum(Vi.value_size for Vi in V)

        def restrict(w, fields):
            keep = fields_to_components(V, fields)
            return as_vector([w[k] if k in keep else 0
                              for k in range(ncomp)])

        test, trial = Jform.arguments()
        diff = [i for i in range(len(V)) if i not in alg]
        coupling = (replace(Jform, {test: restrict(test, alg)})
                    + replace(Jform, {test: restrict(test, diff),
                                      trial: restrict(trial, alg)}))
        # The restricted arguments can occur under derivatives, e.g.
        # grad([0, 0, q]). Applying the derivatives removes the zero
        # components, so that the coefficients of the form are only those
        # that the coupling blocks depend on.
        return expand_derivatives(coupling)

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
        # The derivatives in Mform are applied (see _mass_and_jacobian_forms).
        # M does not change if Mform has no coefficients and no constants.
        self._M_constant = not Mform.coefficients() and not Mform.constants()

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

    def _stage_weights(self) -> tuple[float, numpy.ndarray]:
        """Return the weights of the linearisation state.

        :returns: a tuple ``(w0, w)`` such that the state at which the
            Jacobian is evaluated is w0 u0 + sum_j w[j] Z_j, where Z_j are
            the stage unknowns.
        """
        stepper = self.stepper
        s = self.num_stages
        # The stage values are U = W0 u0 + W Z.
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

    def _update_state(self) -> None:
        """Compute the state at which the Jacobian is evaluated."""
        w0, w = self._stage_weights()
        u0 = self.stepper.u0
        Z = self.stepper.stages.subfunctions
        nf = len(u0.function_space())
        for i, si in enumerate(self.state.subfunctions):
            data = w0 * u0.subfunctions[i].dat.data_ro
            for j, wj in enumerate(w):
                data = data + wj * Z[nf * j + i].dat.data_ro
            si.dat.data[:] = data

    def _set_time_step(self) -> None:
        """Compute S, sigma, beta and the stage transformations for the
        current time step, if it has changed."""
        stepper = self.stepper
        dt = float(stepper.dt)
        if dt == self.dt:
            return
        self.dt = dt
        A = numpy.asarray(stepper.butcher_tableau.A, dtype=float)
        A1, _ = stepper.splitting(A)
        Ainv = numpy.linalg.inv(dt * A)
        sigma = numpy.min(numpy.linalg.eigvals(Ainv).real)
        self.sigma.assign(sigma)
        self.S = Ainv - sigma * numpy.eye(self.num_stages)
        # The stage system is premultiplied by (dt A1)^{-1} x I.
        self.A1inv = numpy.linalg.inv(dt * numpy.asarray(A1, dtype=float))
        if self.algebraic_fields:
            # beta = constraint_scale ||M||_F / ||K||_F, and K changes with
            # sigma.
            self._assemble_K(tensor=self.K)
            self.beta = (self.constraint_scale * self._normM
                         / self.K.petscmat.norm(PETSc.NormType.FROBENIUS))
            self.C = numpy.eye(self.num_stages) + self.beta * self.S
        if self.op is not None:
            self.op.S = self.S
            if self.algebraic_fields:
                self.op.set_beta(self.beta)

    def update(self, pc: PETSc.PC) -> None:
        if self.linearisation != "start":
            self._update_state()
        self._set_time_step()
        if not self._M_constant:
            self._assemble_M(tensor=self.M)
        self._assemble_K(tensor=self.K)

    def _stage_matmul(self, B: numpy.ndarray, x: PETSc.Vec,
                      dofs: numpy.ndarray | None = None) -> None:
        """Compute x <- (B x I) x, on the given local degrees of freedom of
        each stage only."""
        s = self.num_stages
        with x as arr:
            a = arr.reshape(s, -1)
            if dofs is None:
                a[:] = B @ a
            else:
                a[:, dofs] = B @ a[:, dofs]

    def _stage_residual(self, xt: PETSc.Vec) -> tuple[float, float]:
        """Return the relative and the absolute residual of the stage system
        for a candidate solution of the Sylvester equation.

        :arg xt: the candidate solution, before the change of the algebraic
            unknowns.
        """
        x, r = self._candidate, self._residual
        xt.copy(x)
        if self.algebraic_fields:
            self._stage_matmul(self.C, x, self._algebraic_dofs)
        self._stage_jacobian.mult(x, r)
        r.aypx(-1.0, self._outer_rhs)
        rabs = r.norm()
        return rabs / self._outer_rhs_norm, rabs

    def _converged_outer(self, ksp: PETSc.KSP, its: int, rnorm: float):
        """The convergence test of the Sylvester solve on the residual of the
        stage system. It keeps the iterate with the smallest residual in
        ``self._best``."""
        x = ksp.buildSolution(self._iterate)
        rel, rabs = self._stage_residual(x)
        if rel < self._best_rnorm:
            self._best_rnorm, self._best_its = rel, its
            x.copy(self._best)
        if rabs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rel < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if its - self._best_its >= self.stagnation_its:
            # No progress: the residual is at its attainable level.
            return PETSc.KSP.ConvergedReason.CONVERGED_ITS
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def _truncate_rhs(self, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = vec(R_r), where x = vec(R) and R_r is the truncated
        singular value decomposition of R."""
        vecs = self._stage_vecs
        s = len(vecs)
        _get_stages(x, vecs)
        rhs_basis = _OrthonormalBasis()
        G = numpy.zeros((s + 1, s))
        _append_to_basis(rhs_basis, vecs, 0, G)
        U, sv, Wt = numpy.linalg.svd(G[:s])
        tau = self.rank_tol_factor * self.ksp.rtol
        r = int(numpy.count_nonzero(sv > tau * sv[0])) if sv[0] > 0 else 0
        self.rank = r
        if r in (0, s):
            x.copy(y)
            return
        coefficients = U[:, :r] @ (sv[:r, None] * Wt[:r])
        for j, v in enumerate(vecs):
            rhs_basis.linear_combination(coefficients[:, j], v)
        _set_stages(vecs, y)

    def apply(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        if self._sylvester_rhs is None:
            self._sylvester_rhs = x.duplicate()
            self._candidate = x.duplicate()
            self._residual = x.duplicate()
            self._iterate = x.duplicate()
            self._best = x.duplicate()
        self._stage_jacobian = pc.getOperators()[0]
        self._outer_rhs = x
        self._outer_rhs_norm = x.norm() or 1.0
        self._best_rnorm, self._best_its = numpy.inf, 0
        b = self._sylvester_rhs
        self._truncate_rhs(x, b)
        self._stage_matmul(self.A1inv, b)
        if self.algebraic_fields:
            # The constraint equations are multiplied by C^T.
            self._stage_matmul(self.C, b, self._algebraic_dofs)
        self.ksp.solve(b, y)
        if self.residual == "outer" and 0 < self._best_its < self.ksp.its:
            # Return the iterate with the smallest residual.
            self._best.copy(y)
        if self.algebraic_fields:
            # The algebraic unknowns are Z = Zt C^T.
            self._stage_matmul(self.C, y, self._algebraic_dofs)

    def applyTranspose(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        raise NotImplementedError("IRKSylvesterPC has no transpose")

    def view(self, pc: PETSc.PC, viewer: PETSc.Viewer | None = None) -> None:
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
