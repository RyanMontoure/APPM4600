import numpy as np

def driver():

    m = 11
    lambdas = np.zeros(m-1)

    for alpha in [0.25, 0.5, 0.75]:

        for i in range(1, m, 1):
            lambdas[i-1] = 1 - (4*alpha)*(np.sin((np.pi * i)/(2*m)))**2

        rho = max(np.abs(lambdas))

        print ('alpha =', alpha)
        print(np.sort(np.round(lambdas, 4)))
        if rho < 1:
            print('stable')
        else:
            print('unstable')


driver()