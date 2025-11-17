import numpy as np

# Lagrange
def lagrange_interpolate(x_data, y_data):
    """
    Retorna o polinômio de Lagrange.
    """
    def L(k, x):
        return np.prod([(x - xj)/(x_data[k] - xj) for j, xj in enumerate(x_data) if j != k])
    def P(x):
        return sum(y_data[k]*L(k, x) for k in range(len(x_data)))
    return P

# Newton por diferenças divididas
def newton_divided_diff(x_data, y_data):
    """
    Polinômio interpolador de Newton (diferenças divididas).
    """
    n = len(x_data)
    a = np.copy(y_data).astype(float)
    for k in range(1, n):
        a[k:n] = (a[k:n] - a[k-1:n-1])/(x_data[k:n] - x_data[0:n-k])
    def P(x):
        val = a[0]
        for k in range(1, n):
            val += a[k]*np.prod([x - x_data[j] for j in range(k)])
        return val
    return P

def gregory_newton_forward(x_data, y_data):
    """
    Polinômio de Gregory-Newton (diferenças finitas diretas).
    x_data: pontos igualmente espaçados.
    """
    n = len(x_data)
    h = x_data[1] - x_data[0]  # Assume espaçamento uniforme
    # Calcula tabela de diferenças finitas
    diffs = np.zeros((n, n))
    diffs[:,0] = y_data
    for j in range(1, n):
        for i in range(n-j):
            diffs[i,j] = diffs[i+1,j-1] - diffs[i,j-1]
    
    def P(x):
        s = (x - x_data[0])/h
        total = diffs[0,0]
        mult = 1.0
        for k in range(1, n):
            mult *= (s - (k-1))/k
            total += mult * diffs[0,k]
        return total
    return P

