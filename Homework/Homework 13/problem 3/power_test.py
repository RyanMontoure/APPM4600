########################################################################
# This python script tests the power method for finding the largest
# eigenvalue of a matrix and compares its run time to a full
# eigenvalue solve.
# (equivalent to power_test.m)
# APPM 4600
########################################################################
import time
import matplotlib.pyplot as plt
import numpy as np


def driver():

    # fix the random seed so every run gives the same results
    np.random.seed(1)

# example 1
    '''
    n = 1000
    X = np.random.randn(n, n)

    dd = np.ones(n)
    dd[0] = 4000
    dd[1] = 4000-500
    dd[2] = 10

    # X*diag(dd)*inv(X): eigenvalues are the entries of dd
    A = X @ np.diag(dd) @ np.linalg.inv(X)
    '''
# example 2
    '''
    n = 4
    dd = np.array([5, 1, 3+1j, 3-1j])
    X = np.random.randn(n, n)
# example 3: |3+4i| = |3-4i| = 5, no dominant eigenvalue -> power method fails
#    dd = np.array([-2, 1, 3+4j, 3-4j])
    A = X @ np.diag(dd) @ np.linalg.inv(X)
    '''
# example 4: matrix given explicitly; eigenvalues computed with eig
#    '''
    A = np.array([[3.7420, -0.4750, 2.5242, -1.0283, -2.6608],
                  [0.6938,  2.8460, 0.5575, -0.8231, -0.7512],
                  [1.4757, -0.2727, 3.8457, -1.7247, -1.2700],
                  [0.9196, -0.2261, 0.8760,  1.8985, -1.1276],
                  [1.6295, -0.6236, 2.9369, -2.0581, -0.3322]])
    dd = np.linalg.eigvals(A)
#    '''

    # dominant eigenvalue and convergence rate |lambda_2|/|lambda_1|
    mags = np.sort(np.abs(dd))[::-1]
    lam1 = dd[np.argmax(np.abs(dd))]
    rate = mags[1]/mags[0]

    tol = 1e-14
    t = time.perf_counter()
    [lambdas, X] = np.linalg.eig(A)
    print('eig time: %g seconds' % (time.perf_counter() - t))
#    print('lambdas = ', lambdas)
    print('rate = ', rate)

    Nmax = 1000 

    t = time.perf_counter()
    [lam, v,it] = powerIt(A, Nmax,tol)
    print('power method time: %g seconds' % (time.perf_counter() - t))
    print('power method number of iteration:', it)
    print('power method: eigenvalue found:', lam[it-1])

    # only keep the iterations actually used
    err = np.abs(lam[:it] - lam1)

    N = np.arange(1, it+1)

    plt.semilogy(N, err, 'o-', label='error')
    plt.semilogy(N, rate**N, 'r', label='(|lambda_2|/|lambda_1|)^N')
    plt.xlabel('iteration')
    plt.legend()
    plt.show()


def powerIt(A, Nmax,tol):

    n = A.shape[0]

    q = np.random.rand(n)
    q = q/np.linalg.norm(q)
    lam = np.zeros(Nmax, dtype=complex)

    for j in range(Nmax):
        z = A @ q
        q = z/np.linalg.norm(z)
        lam[j] = np.vdot(q, A @ q)
        if (np.abs(lam[j]-lam[j-1])/np.abs(lam[j])<tol):
           return [lam, q,j+1]

    v = q

    return [lam, v,j+1]


driver()
