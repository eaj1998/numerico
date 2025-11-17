import numpy as np

# Linear simples (mínimos quadrados)
def linear_fit(x, y):
    """
    Ajuste linear y = a*x + b.
    """
    x, y = np.array(x), np.array(y)
    A = np.vstack([x, np.ones_like(x)]).T
    p, res, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return p  # [a, b]

# Linear múltiplo
def multilinear_fit(X, y):
    """
    Ajuste linear múltiplo.
    """
    X, y = np.array(X), np.array(y)
    X_aug = np.column_stack([X, np.ones(len(X))])
    p, res, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return p  # coeficientes + intercepto

# Ajuste polinomial de grau n
def poly_fit(x, y, deg):
    """
    Ajuste polinomial de grau n.
    """
    p = np.polyfit(x, y, deg)
    return p  # coeficientes
