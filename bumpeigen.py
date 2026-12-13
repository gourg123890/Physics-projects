import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve


# Parametres
N = 200
xmin, xmax = -6.0, 6.0
hbar = 1.0
m = 1.0
omega = 1.0
C2 = 0.5

x = np.linspace(xmin, xmax, N)
h = x[1] - x[0]

# ----------------------------
# HAMILTONIAN BUILDER
# ----------------------------
def build_hamiltonian(C1):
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


# Normalisation
def normalize(v):
    return v / np.sqrt(np.sum(v**2) * h)


# INVERSE POWER ITERATION
def inverse_power_iteration(H, shift, prev_states, tol=1e-10, max_iter=100):

    n = H.shape[0]
    A = H - shift * np.eye(n)

    lu, piv = lu_factor(A)

    #y = np.ones(n)
    y = np.random.rand(n) # Use random start to avoid missing odd states
    
    # Pre-orthogonalize starting vector
    for u in prev_states:
        y -= np.dot(y, u) * u * h
    
    y = normalize(y)

    E_old = 0.0

    for k in range(max_iter):
        y = lu_solve((lu, piv), y)
        # CRITICAL STEP: Subtract projections of previously found states
        # This prevents converging to the same state (n=0) again.
        for u in prev_states:
            y -= np.dot(y, u) * u * h
        y = normalize(y)

        E = np.dot(y, H @ y) / np.dot(y, y)

        if abs(E - E_old) < tol:
            return E, y, k

        E_old = E

    return E, y, max_iter

# ----------------------------
# SHIFTS (for eigenstates)
# ----------------------------
#shifts = [0.5, 1.5, 2.4, 3.5, 4.5]

# RUN FOR BOTH SYSTEMS
# Choose shifts closer to the expected E_n = 0.5, 1.5, 2.5, etc.
ho_shifts = [0.5, 1.5, 2.5, 3.5] 
bump_shifts = ho_shifts

def compute_system(C1, shifts):
    H = build_hamiltonian(C1)
    energies, states, iterations = [], [], []

    for s in shifts:
        E, psi, it = inverse_power_iteration(H, s, prev_states=states)
        
        # Phase alignment (ensure the largest absolute value is positive)
        if psi[np.argmax(np.abs(psi))] < 0:
            psi = -psi
            
        energies.append(E)
        states.append(psi)
        iterations.append(it)

    return H, energies, states, iterations

# run the computation
H_ho, E_ho, psi_ho, it_ho = compute_system(0.0, ho_shifts)
H_bump, E_bump, psi_bump, it_bump = compute_system(2.0, bump_shifts)

# ----------------------------
# Bump
print("\nShift dependence (BUMP system)")
print("Shift   Iterations   Energy")
for s, it, E in zip(bump_shifts, it_bump, E_bump):
    print(f"{s:.2f}     {it}        {E:.6f}")

# shoft convergence
plt.figure()
plt.plot(bump_shifts,it_bump, 'o-')
plt.xlabel("Shift ξ")
plt.ylabel("Iterations")
plt.title("Convergence vs Shift (Bump potential)")
plt.grid()
plt.show()


# Compare psi

plt.figure()

for i in range(3):
    plt.plot(x, np.abs(psi_ho[i])**2, label=f"HO n={i}")
    plt.plot(x, np.abs(psi_bump[i])**2, '--', label=f"Bump n={i}")

# run the computation
H_ho, E_ho, psi_ho, it_ho = compute_system(0.0, ho_shifts)
H_bump, E_bump, psi_bump, it_bump = compute_system(2.0, bump_shifts)

# ----------------------------
# results for bump

print("\nShift dependence (BUMP system)")
print("Shift   Iterations   Energy")

for s, it, E in zip(bump_shifts, it_bump, E_bump):
    print(f"{s:.2f}     {it}        {E:.6f}")



# Wavefunctions
plt.figure()

for i in range(3):
    plt.plot(x, np.abs(psi_ho[i])**2, label=f"HO n={i}")
    plt.plot(x, np.abs(psi_bump[i])**2, '--', label=f"Bump n={i}")

plt.legend()
plt.title("Effect of bump on eigenstates")
plt.xlabel("x")
plt.ylabel(r"$|\psi(x)|^2$")
plt.grid()
plt.show()


# Potential plot for visualisation
V_ho = 0.5 * m * omega**2 * x**2
V_bump = V_ho + 2.0 * np.exp(-x**2 / C2)

plt.figure()
plt.plot(x, V_ho, label="HO")
plt.plot(x, V_bump, label="HO + bump")
plt.legend()
plt.title("Potential comparison")
plt.grid()
plt.show()
