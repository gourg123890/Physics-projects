import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
import matplotlib.pyplot as plt

def solve_radia_hydrogen(Z=1, l=0, k=4, n_knots=60, r_max=50.0):
    """
    Hartree units used: m_e = e = h_bar = 1.
    """
    # 1. Knot sequence: k knots at boundaries to confine the basis.
    inner_knots = np.linspace(0, r_max, n_knots - 2 * k + 2)
    knots = np.concatenate(([0] * (k - 1), inner_knots, [r_max] * (k - 1)))
    
    n_basis = len(knots) - k
    # Remove first and last B-splines to enforce P(0) = 0 and P(Rmax) = 0.
    active_indices = np.arange(1, n_basis - 1)
    n_active = len(active_indices)
    
    H = np.zeros((n_active, n_active))
    B = np.zeros((n_active, n_active))
    
    # k-point Gaussian quadrature for exact integration.
    x_gauss, w_gauss = np.polynomial.legendre.leggauss(k)
    
    # 2. Outer Loop: Segment-by-segment integration.
    for m in range(len(knots) - 1):
        ta, tb = knots[m], knots[m+1]
        if ta == tb: continue 
        
        # Transform Gauss abscissas to fit the current interval [ta, tb].
        r_q = 0.5 * (tb - ta) * x_gauss + 0.5 * (ta + tb)
        weights = 0.5 * (tb - ta) * w_gauss
        
        # Stability: avoid division by zero at the origin.
        r_safe = np.where(r_q < 1e-15, 1e-15, r_q)
        
        # Inner Loop: All B-splines non-zero in this specific segment.
        splines_in_segment = [i for i in range(max(0, m - k + 1), m + 1) if i in active_indices]
        
        for i in splines_in_segment:
            mi = i - 1 # Matrix row index
            bi = BSpline.basis_element(knots[i : i + k + 1])(r_q)
            dbi = BSpline.basis_element(knots[i : i + k + 1]).derivative()(r_q)
            
            for j in splines_in_segment:
                mj = j - 1 # Matrix column index
                bj = BSpline.basis_element(knots[j : j + k + 1])(r_q)
                dbj = BSpline.basis_element(knots[j : j + k + 1]).derivative()(r_q)
                
                # Assemble Hamiltonian and Overlap matrices segment-by-segment.
                overlap = np.sum(weights * bi * bj)
                # Kinetic energy term integrated by parts.
                kin = 0.5 * np.sum(weights * dbi * dbj)
                # Centrifugal and Coulomb potential terms.
                cent = 0.5 * l * (l + 1) * np.sum(weights * bi * bj / r_safe**2)
                coul = -Z * np.sum(weights * bi * bj / r_safe)
                
                B[mi, mj] += overlap
                H[mi, mj] += (kin + cent + coul)

    # 3. Solve the Generalized Eigenvalue Problem: Hc = EBc.
    eigenvalues, eigenvectors = eigh(H, B)
    return knots, eigenvalues, eigenvectors, k

#  Run, Print, and Plot
Z_val, L_val = 1,0
knots, E, C, k_val = solve_radia_hydrogen(Z=Z_val, l=L_val)

# PRINTING EIGENVALUES
print(f"{'n':<5}  {'Calculated (Ha)':<18}  {'Exact (Ha)':<15} ")
for n_idx in range(5):
    n_principal = n_idx + 1 + L_val
    exact_e = -0.5 * (Z_val**2) / (n_principal**2) # E_n in Hartree units
    calc_e = E[n_idx]
    print(f"{n_principal:<5}  {calc_e:<18.8f}  {exact_e:<15.8f} ")

# Plots
r_eval = np.linspace(0.01, 25, 600)
wavefunctions, densities, labels = [], [], []

for n_idx in range(3):
    p_r = np.zeros_like(r_eval)
    for idx_c, spline_idx in enumerate(range(1, len(C[:, n_idx]) + 1)):
        # Reconstruct P(r) as a sum of coefficients and basis functions.
        spline_func = BSpline.basis_element(knots[spline_idx : spline_idx + k_val + 1], extrapolate=False)
        p_r += C[idx_c, n_idx] * np.nan_to_num(spline_func(r_eval))
    
    # Normalize wavefunctions.
    norm = np.sqrt(np.trapezoid(p_r**2, r_eval))
    p_norm = p_r / norm
    
    wavefunctions.append(p_norm)
    densities.append(p_norm**2)
    labels.append(f"n={n_idx + 1 + L_val}")

# Figure 1: radial wave functions
plt.figure(figsize=(9, 4.5))
for i in range(3):
    plt.plot(r_eval, wavefunctions[i], label=labels[i])
plt.title(f"Radial Wave Functions $P_{{nl}}(r)$ (l={L_val})")
plt.xlabel("r (Bohr radii)")
plt.ylabel("P(r)")
plt.axhline(0, color='black')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Figure 2: radial probability ddnsities (P^2)
plt.figure(figsize=(9, 4.5))
for i in range(3):
    plt.plot(r_eval, densities[i], label=f"{labels[i]} Density")
plt.title(f"Radial Probability Density $|P_{{nl}}(r)|^2$ (l={L_val})")
plt.xlabel("r (Bohr radii)")
plt.ylabel("|P(r)|^2")
plt.axhline(0, color='black')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
