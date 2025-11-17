import numpy as np

# Trapézios (simples/composto)
def trapezoidal(f, a, b, n=1):
    """
    Integra f(x) de a a b por trapézios.
    """
    x = np.linspace(a, b, n+1)
    y = f(x)
    dx = (b - a)/n
    return dx * (0.5*y[0] + np.sum(y[1:-1]) + 0.5*y[-1])

# Simpson (simples/composto)
def simpson(f, a, b, n=2):
    """
    Integra f(x) pelo método de Simpson.
    n precisa ser par!
    """
    if n % 2 != 0:
        raise ValueError("n deve ser par para Simpson.")
    x = np.linspace(a, b, n+1)
    y = f(x)
    dx = (b - a)/n
    return dx/3 * (y[0] + y[-1] + 4*np.sum(y[1::2]) + 2*np.sum(y[2:-1:2]))
