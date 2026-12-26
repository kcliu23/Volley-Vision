"""Solve a block-tridiagonal linear system exactly, in one pass over the chain.

The Gauss-Newton normal equations for a rally (flights linked only to their immediate neighbour,
never further) are block-tridiagonal: block k's row only has nonzero entries in blocks k-1, k, k+1.
A generic sparse solver (lsmr) doesn't know this and iterates; this is the direct, O(chain length)
way to solve exactly that shape - the same recursion used by a Kalman/RTS smoother or by
eliminating a pose-graph chain in order (GTSAM). Forward pass eliminates each block in terms of
the next; backward pass substitutes back.

    x = block_tridiagonal_solve(diag, offdiag, rhs)

diag[i]: (n_i, n_i) symmetric - the system's own block i (e.g. J_i^T J_i, plus any LM damping).
offdiag[i]: (n_i, n_{i+1}) - the coupling between block i and i+1 (e.g. J_i^T J_{i+1}); the
    system's (i+1, i) block is offdiag[i].T (the matrix is assumed symmetric, as normal equations
    always are).
rhs[i]: (n_i,) - the right-hand side for block i.
Returns x: list of (n_i,) arrays with A x = rhs, blockwise, where A is the full block-tridiagonal
matrix these blocks describe.
"""
from __future__ import annotations

import numpy as np


def block_tridiagonal_solve(diag: list[np.ndarray], offdiag: list[np.ndarray],
                             rhs: list[np.ndarray]) -> list[np.ndarray]:
    n = len(diag)
    if n == 0:
        return []
    if len(offdiag) != n - 1 or len(rhs) != n:
        raise ValueError(f"block_tridiagonal_solve: {n} diag blocks need {n - 1} offdiag and {n} rhs, "
                          f"got {len(offdiag)} and {len(rhs)}")
    # forward sweep: Y[i], g[i] fold blocks 0..i into an equivalent single block i
    Y = [None] * n
    g = [None] * n
    Y[0] = diag[0]
    g[0] = rhs[0]
    for i in range(1, n):
        C = offdiag[i - 1]                            # (n_{i-1}, n_i): couples block i-1 to block i
        M = np.linalg.solve(Y[i - 1], C)               # Y_{i-1}^{-1} C
        v = np.linalg.solve(Y[i - 1], g[i - 1])        # Y_{i-1}^{-1} g_{i-1}
        Y[i] = diag[i] - C.T @ M
        g[i] = rhs[i] - C.T @ v
    # backward sweep: substitute back from the last block to the first
    x = [None] * n
    x[n - 1] = np.linalg.solve(Y[n - 1], g[n - 1])
    for i in range(n - 2, -1, -1):
        x[i] = np.linalg.solve(Y[i], g[i] - offdiag[i] @ x[i + 1])
    return x
