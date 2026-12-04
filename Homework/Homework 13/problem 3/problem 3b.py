import numpy as np

def driver():
    Nmax = 1000
    tol = 1e-14
    n = 16
    A = np.zeros((n, n))

    # creating A
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            A[i - 1, j - 1] = 1 / (i + j - 1)

    lamdas, v, it = invPowerIt(A, Nmax, tol)
    lam_min = lamdas[it - 1].real

    if v[0] < 0:
        v = -v

    print(f"n = {n}")
    print(f"Iterations: {it}")
    print(f"Smallest eigenvalue: {lam_min:.14e}")
    print(f"Corresponding eigenvector: {v}")

# inverse power iteration
def invPowerIt(A, Nmax, tol):
    n = A.shape[0]

    q = np.random.rand(n)
    q = q / np.linalg.norm(q)
    lam = np.zeros(Nmax, dtype=complex)

    for j in range(Nmax):
        z = np.linalg.solve(A, q)   # Solve A*z = q instead of A^{-1}*q
        q = z / np.linalg.norm(z)
        lam[j] = 1.0 / np.vdot(q, np.linalg.solve(A, q))
        if j > 0 and (np.abs(lam[j] - lam[j - 1]) / np.abs(lam[j]) < tol):
            return [lam, q, j + 1]

    v = q
    return [lam, v, j + 1]

driver()