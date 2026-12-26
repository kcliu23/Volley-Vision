import numpy as np
import pytest

from core.scene3d.chainsolve import block_normal_equations, block_tridiagonal_solve


def _dense_from_blocks(diag, offdiag):
    sizes = [d.shape[0] for d in diag]
    n = sum(sizes)
    A = np.zeros((n, n))
    starts = np.cumsum([0] + sizes)
    for i, d in enumerate(diag):
        a = starts[i]
        A[a:a + sizes[i], a:a + sizes[i]] = d
    for i, c in enumerate(offdiag):
        a, b = starts[i], starts[i + 1]
        A[a:a + sizes[i], b:b + sizes[i + 1]] = c
        A[b:b + sizes[i + 1], a:a + sizes[i]] = c.T
    return A, starts, sizes


def _random_chain(rng, n_blocks, block_size):
    """A random symmetric positive-definite block-tridiagonal system (built from a random
    rectangular J per block pair, like Gauss-Newton normal equations, so it's always well-posed)."""
    diag, offdiag, rhs = [], [], []
    for _ in range(n_blocks):
        J = rng.normal(size=(block_size * 3, block_size))
        diag.append(J.T @ J + np.eye(block_size) * 0.1)   # +damping: always invertible
        rhs.append(rng.normal(size=block_size))
    for _ in range(n_blocks - 1):
        offdiag.append(rng.normal(size=(block_size, block_size)) * 0.1)
    return diag, offdiag, rhs


@pytest.mark.parametrize("n_blocks", [1, 2, 3, 10, 45])
@pytest.mark.parametrize("block_size", [6, 7])
def test_matches_dense_solve(n_blocks, block_size):
    rng = np.random.default_rng(0)
    diag, offdiag, rhs = _random_chain(rng, n_blocks, block_size)
    x = block_tridiagonal_solve(diag, offdiag, rhs)
    A, starts, sizes = _dense_from_blocks(diag, offdiag)
    b = np.concatenate(rhs)
    x_dense = np.linalg.solve(A, b)
    x_cat = np.concatenate(x)
    assert np.allclose(x_cat, x_dense, atol=1e-8, rtol=1e-6)


def test_mixed_block_sizes():
    """Flights with a spin number are 7-wide, others 6-wide: sizes can differ block to block."""
    rng = np.random.default_rng(1)
    sizes = [6, 7, 6, 6, 7, 7, 6]
    diag, offdiag, rhs = [], [], []
    for s in sizes:
        J = rng.normal(size=(s * 3, s))
        diag.append(J.T @ J + np.eye(s) * 0.1)
        rhs.append(rng.normal(size=s))
    for a, b in zip(sizes[:-1], sizes[1:]):
        offdiag.append(rng.normal(size=(a, b)) * 0.1)
    x = block_tridiagonal_solve(diag, offdiag, rhs)
    A, starts, _ = _dense_from_blocks(diag, offdiag)
    x_dense = np.linalg.solve(A, np.concatenate(rhs))
    assert np.allclose(np.concatenate(x), x_dense, atol=1e-8, rtol=1e-6)


def test_single_block():
    rng = np.random.default_rng(2)
    J = rng.normal(size=(20, 6))
    diag = [J.T @ J + np.eye(6) * 0.1]
    rhs = [rng.normal(size=6)]
    x = block_tridiagonal_solve(diag, [], rhs)
    assert np.allclose(x[0], np.linalg.solve(diag[0], rhs[0]), atol=1e-8, rtol=1e-6)


def test_empty():
    assert block_tridiagonal_solve([], [], []) == []


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        block_tridiagonal_solve([np.eye(6), np.eye(6)], [], [np.zeros(6), np.zeros(6)])


def _naive_normal_equations(Jb, r):
    """The obvious, one-block-at-a-time way to compute the same numbers block_normal_equations
    does - the reference these batched/grouped results must match exactly."""
    n = len(Jb)
    diag = [Jb[k].T @ Jb[k] for k in range(n)]
    offdiag = [Jb[k].T @ Jb[k + 1] for k in range(n - 1)]
    rhs = [Jb[k].T @ r for k in range(n)]
    return diag, offdiag, rhs


@pytest.mark.parametrize("sizes", [
    [7] * 10,                                   # the common case: every block the same width
    [7, 7, 7, 7, 6],                             # fit_rally_chain's actual shape: last block narrower
    [7, 8, 7, 7, 6],                             # one spin-flagged flight (+1 wide) in the middle
    [6, 7, 8, 6, 7, 8, 7],                       # no two consecutive blocks the same width
    [5],                                         # a single block: no offdiag at all
    [6, 6],                                      # two blocks, one offdiag pair
])
def test_block_normal_equations_matches_naive(sizes):
    rng = np.random.default_rng(3)
    rows = 50
    Jb = [rng.normal(size=(rows, s)) for s in sizes]
    r = rng.normal(size=rows)
    diag, offdiag, rhs = block_normal_equations(Jb, r)
    ndiag, noffdiag, nrhs = _naive_normal_equations(Jb, r)
    for a, b in zip(diag, ndiag):
        assert np.allclose(a, b, atol=1e-10)
    for a, b in zip(offdiag, noffdiag):
        assert np.allclose(a, b, atol=1e-10)
    for a, b in zip(rhs, nrhs):
        assert np.allclose(a, b, atol=1e-10)


def test_block_normal_equations_feeds_tridiagonal_solve():
    """The batched path's output must be usable by block_tridiagonal_solve exactly like the
    naive per-block one - this is how fit_rally_chain actually uses it."""
    rng = np.random.default_rng(4)
    sizes = [7, 7, 7, 6]
    rows = 40
    Jb = [rng.normal(size=(rows, s)) for s in sizes]
    r = rng.normal(size=rows)
    diag, offdiag, rhs = block_normal_equations(Jb, r)
    damped = [d + np.eye(d.shape[0]) * 1e-3 for d in diag]
    x = block_tridiagonal_solve(damped, offdiag, rhs)
    A, _, _ = _dense_from_blocks(damped, offdiag)
    x_dense = np.linalg.solve(A, np.concatenate(rhs))
    assert np.allclose(np.concatenate(x), x_dense, atol=1e-8, rtol=1e-6)
