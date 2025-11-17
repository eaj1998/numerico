import numpy as np
from scipy import optimize

# Método da Bisseção
def bisection(f, a, b, tol=1e-8, max_iter=100):
    """
    Busca raiz de f(x)=0 pelo método da bisseção.
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Intervalo inválido: f(a) e f(b) têm mesmo sinal.")
    for i in range(max_iter):
        c = (a + b)/2
        fc = f(c)
        if abs(fc) < tol or (b - a) < tol:
            return c, i+1
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    raise RuntimeError("Não convergiu.")

# Método das Cordas (Regula-Falsi)
def regula_falsi(f, a, b, tol=1e-8, max_iter=100):
    """
    Busca raiz de f(x)=0 pelo método das cordas (regula falsi).
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Intervalo inválido.")
    for i in range(max_iter):
        c = b - fb * (b - a)/(fb - fa)
        fc = f(c)
        if abs(fc) < tol:
            return c, i+1
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    raise RuntimeError("Não convergiu.")

# Newton-Raphson
def newton_raphson(f, df, x0, tol=1e-8, max_iter=100):
    """
    Busca raiz via Newton-Raphson.
    """
    x = x0
    for i in range(max_iter):
        fx, dfx = f(x), df(x)
        if abs(fx) < tol:
            return x, i+1
        if dfx == 0:
            raise ValueError("Derivada zero.")
        x -= fx/dfx
    raise RuntimeError("Não convergiu.")

# Secante
def secant(f, x0, x1, tol=1e-8, max_iter=100):
    """
    Busca raiz por método da secante.
    """
    for i in range(max_iter):
        fx0, fx1 = f(x0), f(x1)
        if abs(fx1) < tol:
            return x1, i+1
        if fx1 == fx0:
            raise ValueError("Denominador zero.")
        x2 = x1 - fx1 * (x1 - x0)/(fx1 - fx0)
        x0, x1 = x1, x2
    raise RuntimeError("Não convergiu.")
