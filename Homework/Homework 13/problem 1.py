import numpy as np
from numpy import linalg


def qr_eigenvalues(A, tol=1e-13, max_iter=3000):
    Ak = A.copy().astype(float)
    n = Ak.shape[0]

    # Iterate A_{k} = R_k @ Q_k until convergence[cite: 3, 4]
    for _ in range(max_iter):
        Q, R = linalg.qr(Ak)
        A_next = R @ Q
        if np.max(np.abs(np.abs(A_next) - np.abs(Ak))) < tol:
            Ak = A_next
            break
        Ak = A_next

    # Extract eigenvalues from 1x1 and 2x2 diagonal blocks
    evals = []
    i = 0
    while i < n:
        if i < n - 1 and abs(Ak[i + 1, i]) > 1e-10:
            # 2x2 block (occurs for +/- eigenvalue pairs when alpha = 0.5)
            block = Ak[i : i + 2, i : i + 2]
            tr = block[0, 0] + block[1, 1]
            det = block[0, 0] * block[1, 1] - block[0, 1] * block[1, 0]
            disc = np.sqrt(max(0.0, tr**2 - 4 * det))
            evals.extend([0.5 * (tr + disc), 0.5 * (tr - disc)])
            i += 2
        else:
            evals.append(Ak[i, i])
            i += 1

    return np.array(evals)


def driver():
    m = 11
    n = m - 1

    for alpha in [0.25, 0.5, 0.75]:
        # Build the (m - 1) x (m - 1) tridiagonal matrix
        A = np.zeros((n, n))
        for i in range(n):
            A[i, i] = 1 - (2 * alpha)
            if i != n - 1:
                A[i, i + 1] = alpha
            if i != 0:
                A[i, i - 1] = alpha

        evals = qr_eigenvalues(A)
        rho = np.max(np.abs(evals))

        print(f"alpha = {alpha}")
        print("eigenvalues =", np.sort(np.round(evals, 4)))
        print(f"{'Stable' if rho < 1 else 'Unstable'}\n")


driver()