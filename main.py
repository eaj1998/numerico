# main.py
import numpy as np
import matplotlib.pyplot as plt
# Importe os métodos dos arquivos criados (ajuste o caminho conforme sua organização)
from roots import bisection, regula_falsi, newton_raphson, secant
from linsys import gauss, gauss_jordan, jacobi, gauss_seidel
from interp import lagrange_interpolate, newton_divided_diff, gregory_newton_forward
from fit import linear_fit, multilinear_fit, poly_fit
from integration import trapezoidal, simpson
from ode import euler, runge_kutta2, runge_kutta4, pvi_finites, pvc_finites

print("## 1. Cálculo de raízes")
# f(x) = x^2 - 2, raiz √2
f = lambda x: x**2 - 2
f_prime = lambda x: 2*x
print("Bisseção:", bisection(f, 0, 2))
print("Regula Falsi:", regula_falsi(f, 0, 2))
print("Newton-Raphson:", newton_raphson(f, f_prime, 1.5))
print("Secante:", secant(f, 1, 2))

print("\n## 2. Sistemas lineares")
A = np.array([[3, 1], [1, 2]], dtype=float)
b = np.array([9, 8], dtype=float)
print("Gauss:", gauss(A, b))
print("Gauss-Jordan:", gauss_jordan(A.copy(), b.copy()))
print("Jacobi:", jacobi(A, b))
print("Gauss-Seidel:", gauss_seidel(A, b))

print("\n## 3. Interpolação")
x_pts = np.array([0, 1, 2])
y_pts = np.array([1, 3, 2])
lag_f = lagrange_interpolate(x_pts, y_pts)
print("Lagrange em 1.5:", lag_f(1.5))
newt_f = newton_divided_diff(x_pts, y_pts)
print("Newton Div Dif em 1.5:", newt_f(1.5))
greg_f = gregory_newton_forward(x_pts, y_pts)
print("Gregory-Newton em 1.5:", greg_f(1.5))

print("\n## 4. Ajuste de curvas")
x = np.array([0,1,2,3,4])
y = np.array([1,2,1,3,7])
print("Ajuste Linear:", linear_fit(x, y))
Xmulti = np.column_stack([x, x**2])
print("Ajuste Linear Múltiplo:", multilinear_fit(Xmulti, y))
print("Ajuste Polinomial:", poly_fit(x, y, 2))

print("\n## 5. Integração numérica")
fint = np.sin
print("Trapézios:", trapezoidal(fint, 0, np.pi, n=100))
print("Simpson:", simpson(fint, 0, np.pi, n=100))

print("\n## 6. Equações Diferenciais (PVI/PVC)")
# y' = y, y(0) = 1. Solução: y(x) = exp(x)
odef = lambda x, y: y
xs, ys = euler(odef, 0, 1, 0.1, 10)
print("Euler y(1):", ys[-1], "vs exato:", np.exp(1))
xs2, ys2 = runge_kutta2(odef, 0, 1, 0.1, 10)
print("RK2 y(1):", ys2[-1])
xs4, ys4 = runge_kutta4(odef, 0, 1, 0.1, 10)
print("RK4 y(1):", ys4[-1])

# PVC por diferenças finitas exemplo: -y'' = 1, y(0)=y(1)=0 em [0,1] (solução analítica y(x)=-(x^2-x)/2)
def L(x): return 1
xv, yv = pvc_finites(L, 0, 1, 0, 0, 10)
print("PVC -y''=1, y(0)=y(1)=0, y no centro:", yv[5])

# Visualização opcional (para relatórios):
plt.figure()
plt.plot(xs, ys, label="Euler")
plt.plot(xs2, ys2, label="RK2")
plt.plot(xs4, ys4, label="RK4")
plt.plot(xs, np.exp(xs), 'k--', label="Solução exata")
plt.legend(); plt.title("Soluções y' = y, y(0)=1")
plt.show()
