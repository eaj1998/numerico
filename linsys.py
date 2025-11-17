import numpy as np

# Gauss Clássico
def gauss(A, b):
    """
    Resolve Ax=b por eliminação de Gauss.
    """
    A, b = np.array(A, dtype=float), np.array(b, dtype=float)
    n = len(b)
    for k in range(n-1):
        for i in range(k+1, n):
            m = A[i, k]/A[k, k]
            A[i, k:] -= m*A[k, k:]
            b[i] -= m*b[k]
    x = np.zeros_like(b)
    for i in reversed(range(n)):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:]))/A[i, i]
    return x

# Gauss-Jordan
def gauss_jordan(A, b):
    """
    Resolve Ax=b por Gauss-Jordan (matriz reduzida).
    """
    A, b = np.array(A, dtype=float), np.array(b, dtype=float)
    n = len(b)
    for k in range(n):
        A[k] /= A[k, k]
        b[k] /= A[k, k]
        for i in range(n):
            if i != k:
                factor = A[i, k]
                A[i] -= factor*A[k]
                b[i] -= factor*b[k]
    return b

# Jacobi
def jacobi(A, b, x0=None, tol=1e-8, max_iter=100):
    """
    Resolve Ax=b pelo método de Jacobi.
    """
    n = len(b)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    for it in range(max_iter):
        x_new = np.zeros_like(x)
        for i in range(n):
            s = np.dot(A[i, :], x) - A[i, i]*x[i]
            x_new[i] = (b[i] - s)/A[i, i]
        if np.linalg.norm(x_new - x) < tol:
            return x_new, it+1
        x = x_new
    raise RuntimeError('Não convergiu.')

# Gauss-Seidel
def gauss_seidel(A, b, x0=None, tol=1e-8, max_iter=100):
    """
    Resolve Ax=b pelo método de Gauss-Seidel.
    """
    n = len(b)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    for it in range(max_iter):
        x_new = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x_new[:i])
            s2 = np.dot(A[i, i+1:], x[i+1:])
            x_new[i] = (b[i] - s1 - s2)/A[i, i]
        if np.linalg.norm(x_new - x) < tol:
            return x_new, it+1
        x = x_new
    raise RuntimeError('Não convergiu.')
