import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Trial wavefunction
# -----------------------------
def psi(R, alpha, lam):
    x1, y1, x2, y2 = R

    r12 = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    psi1 = np.exp(-0.5 * (x1**2 + y1**2 + x2**2 + y2**2))
    psi2 = np.exp(lam * r12 / (1 + alpha * r12))

    return psi1 * psi2


def psi_squared(R, alpha, lam):
    val = psi(R, alpha, lam)
    return val * val


# -----------------------------
# Local energy
# -----------------------------
def local_energy(R, alpha, lam):
    x1, y1, x2, y2 = R

    dx = x1 - x2
    dy = y1 - y2
    r12 = np.sqrt(dx**2 + dy**2) + 1e-10  # avoid division by zero

    # This implements Equation 
    def deriv_term(qi, qj, r, a, l):
        denom2 = (1 + a * r)**2
        denom3 = (1 + a * r)**3
        
        term1 = -1
        term2 = l / (denom2 * r)
        term3 = - (l * (qi - qj)**2 / (denom3 * r**3)) * (1 + 3 * a * r)
        term4 = (-qi + (l * (qi - qj)) / (denom2 * r))**2
        
        return term1 + term2 + term3 + term4

    # Sum the second derivatives for all four coordinates 
    # Note: for particle 2, qi and qj are swapped (x2 - x1) 
    sum_d2 = (deriv_term(x1, x2, r12, alpha, lam) + 
              deriv_term(y1, y2, r12, alpha, lam) + 
              deriv_term(x2, x1, r12, alpha, lam) + 
              deriv_term(y2, y1, r12, alpha, lam))

    # Potential Energy: External (Harmonic) + Internal (Coulomb) 
    V_ext = 0.5 * (x1**2 + y1**2 + x2**2 + y2**2)
    V_int = lam / r12

    # Local Energy = -0.5 * (1/Psi * nabla^2 Psi) + V 
    return -0.5 * sum_d2 + V_ext + V_int


# -----------------------------
# Metropolis algorithm
# -----------------------------
def metropolis_2e(alpha, lam, n_steps=200000, step_size=1.0, discard=20000):
    R = np.random.randn(4)

    E_sum = 0.0
    E2_sum = 0.0
    n_samples = 0

    accepted = 0

    for i in range(n_steps + discard):

        idx = np.random.randint(0, 4)

        R_new = R.copy()
        R_new[idx] += step_size * (np.random.rand() - 0.5)

        p = psi_squared(R_new, alpha, lam) / psi_squared(R, alpha, lam)

        if np.random.rand() < p:
            R = R_new
            accepted += 1

        if i >= discard:
            E_L = local_energy(R, alpha, lam)
            E_sum += E_L
            E2_sum += E_L**2
            n_samples += 1

    E_avg = E_sum / n_samples
    variance = E2_sum / n_samples - E_avg**2
    acc_ratio = accepted / (n_steps + discard)

    return E_avg, variance, acc_ratio


# -----------------------------
# Golden Section Search
# -----------------------------
def golden_section_search(f, a, b, tol=1e-3):
    gr = (np.sqrt(5) + 1) / 2

    c = b - (b - a) / gr
    d = a + (b - a) / gr

    while abs(c - d) > tol:
        if f(c)[0] < f(d)[0]:
            b = d
        else:
            a = c

        c = b - (b - a) / gr
        d = a + (b - a) / gr

    return (a + b) / 2


# -----------------------------
# Scan over alpha
# -----------------------------
def scan_alpha(lam):
    alphas = np.linspace(0.05, 1.0, 15)
    energies = []
    variances = []

    for alpha in alphas:
        E, var, acc = metropolis_2e(alpha, lam)
        energies.append(E)
        variances.append(var)

        print(f"alpha={alpha:.3f}, E={E:.5f}, var={var:.5f}, acc={acc:.2f}")

    return alphas, energies, variances


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    np.random.seed()

    # -------------------------
    # Test cases
    # -------------------------
    lam = 1.0   # change to 0, 1, 2, ...

    print(f"Running scan for lambda = {lam}")
    alphas, energies, variances = scan_alpha(lam)

    # -------------------------
    # Optimization
    # -------------------------
    print("\nOptimizing alpha...")
    optimal_alpha = golden_section_search(
        lambda a: metropolis_2e(a, lam),
        0.05,
        1.0
    )

    E_opt, var_opt, acc = metropolis_2e(optimal_alpha, lam)

    print("\nResults:")
    print(f"Optimal alpha = {optimal_alpha:.5f}")
    print(f"Energy = {E_opt:.5f}")
    print(f"Variance = {var_opt:.5e}")
    print(f"Acceptance ratio = {acc:.2f}")

    # -------------------------
    # Plots
    # -------------------------
    plt.figure()
    plt.plot(alphas, energies, 'o-')
    plt.xlabel("alpha")
    plt.ylabel("Energy")
    plt.title(f"Energy vs alpha (lambda={lam})")

    plt.figure()
    plt.plot(alphas, variances, 'o-')
    plt.xlabel("alpha")
    plt.ylabel("Variance")
    plt.title(f"Variance vs alpha (lambda={lam})")

    plt.show()