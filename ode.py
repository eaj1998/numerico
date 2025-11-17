import numpy as np

# Euler
def euler(f, x0, y0, h, n):
    """
    PVI: y' = f(x, y), y(x0)=y0, passo h, n pontos.
    """
    xs = [x0]
    ys = [y0]
    for i in range(n):
        y0 += h*f(x0, y0)
        x0 += h
        xs.append(x0)
        ys.append(y0)
    return np.array(xs), np.array(ys)

# Runge-Kutta de 2ª ordem (Heun)
def runge_kutta2(f, x0, y0, h, n):
    """
    RK2: método de Heun.
    """
    xs = [x0]
    ys = [y0]
    for i in range(n):
        k1 = f(x0, y0)
        k2 = f(x0 + h, y0 + h*k1)
        y0 += h*(k1 + k2)/2
        x0 += h
        xs.append(x0)
        ys.append(y0)
    return np.array(xs), np.array(ys)

# Runge-Kutta de 4ª ordem
def runge_kutta4(f, x0, y0, h, n):
    """
    RK4: método clássico.
    """
    xs = [x0]
    ys = [y0]
    for i in range(n):
        k1 = f(x0, y0)
        k2 = f(x0 + h/2, y0 + h/2*k1)
        k3 = f(x0 + h/2, y0 + h/2*k2)
        k4 = f(x0 + h, y0 + h*k3)
        y0 += h*(k1 + 2*k2 + 2*k3 + k4)/6
        x0 += h
        xs.append(x0)
        ys.append(y0)
    return np.array(xs), np.array(ys)

# PVI/PVC por diferenças finitas
# Exemplos para implementar: equação de Poisson 1D (Ax = b construído por discretização)
# Fornecendo estrutura base:
def pvi_finites(f, y0, a, b, n):
    """
    PVI por diferenças finitas (exemplo: y' = f(x), y(a)=y0, y(x_i) ≈ ...)
    """
    x = np.linspace(a, b, n+1)
    h = (b - a)/n
    y = np.zeros(n+1)
    y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h*f(x[i], y[i])
    return x, y

def pvc_finites(L, a, b, ya, yb, n):
    """
    PVC por diferenças finitas para ODE linear, por exemplo -y'' = f(x).
    L: função f(x) conhecida.
    """
    x = np.linspace(a, b, n+1)
    h = (b - a)/n
    A = np.zeros((n-1, n-1))
    bvec = np.zeros(n-1)
    for i in range(n-1):
        xi = x[i+1]
        A[i, i] = -2
        if i > 0:
            A[i, i-1] = 1
        if i < n-2:
            A[i, i+1] = 1
        bvec[i] = h**2*L(xi)
    # Condições de contorno
    bvec[0] -= ya
    bvec[-1] -= yb
    y_interior = np.linalg.solve(A, bvec)
    y = np.zeros(n+1)
    y[0], y[-1] = ya, yb
    y[1:-1] = y_interior
    return x, y
