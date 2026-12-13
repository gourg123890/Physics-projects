import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
from scipy.linalg import solve

# -------------------------
# GLOBAL PARAMETERS
# -------------------------
k_order = 4                # "Order k=4" in assignment = Degree 3 (Cubic)
degree = k_order - 1       # Scipy uses polynomial degree
r_max = 20.0               # Extended for excited states
Q = 1.0                    # Total charge (atomic units)
N_knots =60               # Number of knots

# -------------------------
# KNOTS & COLLOCATION POINTS
# -------------------------
def create_knot_sequence(boundaries, delta=1e-5):
    # Base uniform grid
    interior = np.linspace(0, r_max, N_knots - 2*k_order + 2)[1:-1]
    # Add clusters at discontinuities (delta Strategy)
    clusters = []
    for b in boundaries:
        clusters.extend([b - delta, b, b + delta])
    full_interior = np.unique(np.concatenate((interior, clusters)))
    full_interior = full_interior[(full_interior > 0) & (full_interior < r_max)]
    # Clamped sequence (k knots at boundaries)
    return np.concatenate((np.zeros(k_order), full_interior, np.ones(k_order) * r_max))

def get_collocation_points(t, k):
    x = np.zeros(len(t) - k)
    for i in range(len(x)):
        x[i] = np.sum(t[i+1 : i+k]) / (k-1)
    return x

# -------------------------
# CHARGE DISTRIBUTIONS
# -------------------------
def rho_sphere(r, R=2.0):
    vol = (4/3) * np.pi * R**3
    return np.where(r <= R, Q/vol, 0.0)

def rho_shell(r, R1=2.0, R2=4.0):
    vol = (4/3) * np.pi * (R2**3 - R1**3)
    return np.where((r >= R1) & (r <= R2), Q/vol, 0.0)

def rho_hydrogen_1s(r):
    return (1.0/np.pi) * np.exp(-2*r)

def rho_hydrogen_2s(r):
    return (1.0 / (32.0 * np.pi)) * (2.0 - r)**2 * np.exp(-r)

# -------------------------
# ANALYTICAL SOLUTIONS
# -------------------------
def V_sphere_exact(r, R=2.0):
    V = np.zeros_like(r)
    mask = r <= R
    V[mask] = (Q / (2 * R)) * (3 - (r[mask] / R)**2)
    V[~mask] = Q / r[~mask]
    return V

def V_shell_exact(r, R1=2.0, R2=4.0):
    V = (Q/(R2**3-R1**3)) * np.where(r < R1, 1.5*R2**2 - 1.5*R1**2, 
                                     np.where(r <= R2, 1.5*R2**2 - 0.5*r**2 - R1**3/r, Q*(R2**3-R1**3)/(r*Q)))
    return np.where(r > R2, Q/r, V)

def V_hydrogen_1s_exact(r):
    return (1.0 - (1.0 + r)*np.exp(-2*r)) / r

def V_hydrogen_2s_exact(r):
    term = 1.0 + 0.75*r + 0.25*r**2 + 0.125*r**3
    return (1.0 - np.exp(-r) * term) / r

# -------------------------
# THE SOLVER
# -------------------------
def solve_system(rho_func, boundaries):
    t = create_knot_sequence(boundaries)
    n_basis = len(t) - k_order
    x_coll = get_collocation_points(t, k_order)
    
    A = np.zeros((n_basis, n_basis))
    B_rhs = np.zeros(n_basis)
    
    # Row 0: Boundary Condition phi(0) = 0
    A[0, 0] = 1.0
    B_rhs[0] = 0.0
    
    # Row Last: Boundary Condition phi(r_max) = Q
    A[-1, -1] = 1.0
    B_rhs[-1] = Q
    
    # Interior Rows: Evaluate Poisson Equation at collocation points
    for i in range(1, n_basis - 1):
        r_i = x_coll[i]
        for n in range(n_basis):
            coeffs = np.zeros(n_basis)
            coeffs[n] = 1.0
            # A[i,n] = d2/dr2 of the n-th B-spline at point r_i
            A[i, n] = BSpline(t, coeffs, degree).derivative(2)(r_i)
        
        B_rhs[i] = -4.0 * np.pi * r_i * rho_func(r_i)
    
    C = solve(A, B_rhs)
    return BSpline(t, C, degree)

# -------------------------
# VISUALIZATION
# -------------------------
cases = [
    ("Sphere", rho_sphere, [2.0], V_sphere_exact, 10.0),
    ("Shell", rho_shell, [2.0, 4.0], V_shell_exact, 20.0),
    ("Hydrogen 1s", rho_hydrogen_1s, [], V_hydrogen_1s_exact, 10.0),
    ("Hydrogen 2s", rho_hydrogen_2s, [], V_hydrogen_2s_exact, 15.0)
]

r_plot = np.linspace(1e-5, r_max, 1000)

for name, rho_f, bounds, exact_f, case_rmax in cases:
    current_rmax = case_rmax
    phi_spline = solve_system(rho_f, bounds)
    V_num = phi_spline(r_plot) / r_plot
    V_exact = exact_f(r_plot)
    
    plt.figure(figsize=(8, 5))
    plt.plot(r_plot, V_num, 'r-', lw=2, label="Numerical (B-Spline)")
    plt.plot(r_plot, V_exact, 'k--', lw=1, label="Analytical")
    plt.title(f"Electrostatic Potential: {name}")
    plt.xlabel("r")
    plt.ylabel("V(r)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
