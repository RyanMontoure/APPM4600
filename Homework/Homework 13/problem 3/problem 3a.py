import numpy as np

def driver():
    Nmax = 1000
    tol = 1e-14

    for n in [4, 20]:
        A = np.zeros((n, n))

        # creating A
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                A[i - 1, j - 1] = 1 / (i + j - 1)

        lamdas, v, it = powerIt(A, Nmax, tol)

        # Extract the converged eigenvalue (last filled entry) and drop +0j
        lam1 = lamdas[it - 1].real

        # Optional: standardize sign since -v is also a valid eigenvector
        if v[0] < 0:
            v = -v

        print(f"n = {n}")
        print(f"Iterations: {it}")
        print(f"Dominant eigenvalue: {lam1:.14f}")
        print(f"Dominant eigenvector: {v}")

# power iteration
def powerIt(A, Nmax, tol):
    n = A.shape[0]

    q = np.random.rand(n)
    q = q / np.linalg.norm(q)
    lam = np.zeros(Nmax, dtype=complex)

    for j in range(Nmax):
        z = A @ q
        q = z / np.linalg.norm(z)
        lam[j] = np.vdot(q, A @ q)
        if j > 0 and (np.abs(lam[j] - lam[j - 1]) / np.abs(lam[j]) < tol):
            return [lam, q, j + 1]

    v = q
    return [lam, v, j + 1]

driver()