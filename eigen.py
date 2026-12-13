import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve

# parametres

N = 200
xmin, xmax = -6.0, 6.0
hbar = 1.0
m = 1.0
omega = 1.0

# bump potential (set C1=0 for pure harmonic oscillator)
C1 = 0.0 
C2 = 0.5

# GRID

x = np.linspace(xmin, xmax, N)
h = x[1] - x[0]
\
# BUILD HAMILTONIAN
def build_hamiltonian():
    H = np.zeros((N, N))

    c0 = -30.0 / (12.0 * h**2)
    c1 = 16.0 / (12.0 * h**2)
    c2 = -1.0 / (12.0 * h**2)

    pref = -hbar**2 / (2.0 * m)

    for i in range(N):
        V = 0.5 * m * omega**2 * x[i]**2 + C1 * np.exp(-x[i]**2 / C2)

        H[i, i] = pref * c0 + V

        if i > 0:
            H[i, i-1] = pref * c1
        if i < N-1:
            H[i, i+1] = pref * c1
        if i > 1:
            H[i, i-2] = pref * c2
        if i < N-2:
            H[i, i+2] = pref * c2

    return H

H = build_hamiltonian()


# NORMALIZATION

def normalize(v):
    return v / np.sqrt(np.sum(v**2) * h)


"""Gaussian eleimination solver = LU decompoosition proivded 

def solve_linear(A, b):
    A = A.copy()
    b = b.copy()
    n = len(b)

    # forward elimination
    for i in range(n):
        pivot = A[i, i]
        for j in range(i+1, n):
            factor = A[j, i] / pivot
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]

    # back substitution
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]

    return x"""

#Inverse power iteration using shift

def inverse_power_iteration(H, shift, tol=1e-10, max_iter=100):
    n = H.shape[0]
    A = H - shift * np.eye(n)

    # LU factorization (ONLY ONCE!)
    lu, piv = lu_factor(A)

    # initial guess
    y = np.ones(n)
    y = normalize(y)

    E_old = 0.0

    for k in range(max_iter):
        # solve A y_new = y
        y = lu_solve((lu, piv), y)

        # normalize
        y = normalize(y)

        # Rayleigh quotient
        E = np.dot(y, H @ y) / np.dot(y, y)

        # convergence check
        if abs(E - E_old) < tol:
           # print(f"Shift {shift}: converged in {k} iterations")
            #break
            return E, y, k   # return k

        E_old = E

    return E, y, max_iter


# Find lowest states

shifts = [1.1, 1.3, 1.4, 1.45, 1.5]
states = []
energies = []
iterations_list = [] #for small shifts

for s in shifts:
    E, psi, it = inverse_power_iteration(H, s)
    energies.append(E)
    states.append(psi)
    iterations_list.append(it)
# Orthonormalisation

def orthonormalize(vectors):
    ortho = []
    for v in vectors:
        for u in ortho:
            v -= np.dot(v, u) * u * h
        v = normalize(v)
        ortho.append(v)
    return ortho

states = orthonormalize(states)


# Analutical energies

def analytical(n):
    return hbar * omega * (n + 0.5)


# =========================
# results section

print("n   Numerical     Analytical")
for i, E in enumerate(energies):
    print(f"{i}   {E:.6f}     {analytical(i):.6f}")


#visualisation

for i, psi in enumerate(states[:4]):
    plt.plot(x, psi, label=f"n={i}")

plt.legend()
plt.title("Eigenfunctions")
plt.xlabel("x")
plt.ylabel("ψ(x)")
plt.grid()
plt.show()

#for small shifts
print("Shift   Iterations   Energy")
for s, it, E in zip(shifts, iterations_list, energies):
    print(f"{s:.2f}     {it}        {E:.6f}")


plt.figure()
plt.plot(shifts, iterations_list, 'o-')
plt.xlabel("Shift ξ")
plt.ylabel("Iterations")
plt.title("Convergence vs Shift")
plt.grid()
plt.show()