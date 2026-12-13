import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Trial wavefunction
# -----------------------------
def psi(z, alpha):
    return np.exp(-alpha * z**2)

def psi_squared(z, alpha):
    return np.exp(-2 * alpha * z**2)


# -----------------------------
# Local energy
# -----------------------------
def local_energy(z, alpha):
    return alpha + z**2 * (0.5 - 2 * alpha**2)


# -----------------------------
# Metropolis algorithm
# -----------------------------
def metropolis(alpha, n_steps=100000, step_size=1.0, discard=10000):
    z = 0.0  # initial position

    E_sum = 0.0
    E2_sum = 0.0
    n_samples = 0

    accepted = 0

    # list to store positions for the histogram
    positions = []

    for i in range(n_steps + discard):
        z_new = z + step_size * (np.random.rand() - 0.5)

        p = psi_squared(z_new, alpha) / psi_squared(z, alpha)

        if np.random.rand() < p:
            z = z_new
            accepted += 1

        if i >= discard:
            E_L = local_energy(z, alpha)
            E_sum += E_L
            E2_sum += E_L**2
            n_samples += 1

            # store the position
            positions.append(z)

    E_avg = E_sum / n_samples
    E2_avg = E2_sum / n_samples
    variance = E2_avg - E_avg**2

    acceptance_ratio = accepted / (n_steps + discard)

    return E_avg, variance, acceptance_ratio, positions


# -----------------------------
# Golden Section Search
# -----------------------------
def golden_section_search(f, a, b, tol=1e-4):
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

    return (b + a) / 2


# -----------------------------
# Run scan over alpha
# -----------------------------
def scan_alpha():
    alphas = np.linspace(0.1, 1.0, 20)
    energies = []
    variances = []

    for alpha in alphas:
        E, var, acc,_ = metropolis(alpha)
        energies.append(E)
        variances.append(var)
        print(f"alpha={alpha:.3f}, E={E:.5f}, var={var:.5f}, acc={acc:.2f}")

    return alphas, energies, variances


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    np.random.seed()

    print("Scanning alpha...")
    alphas, energies, variances = scan_alpha()

    print("\nOptimizing alpha...")
    optimal_alpha = golden_section_search(metropolis, 0.1, 1.0)

    E_opt, var_opt, acc, final_positions = metropolis(optimal_alpha)

    print(f"\nOptimal alpha: {optimal_alpha:.5f}")
    print(f"Energy: {E_opt:.5f}")
    print(f"Variance: {var_opt:.5e}")
    print(f"Acceptance ratio: {acc:.2f}")
    
    
   

plt.figure()
plt.plot(alphas, energies, 'o-')
plt.xlabel("alpha")
plt.ylabel("Energy")
plt.title("Energy vs alpha")

plt.figure()
plt.plot(alphas, variances, 'o-')
plt.xlabel("alpha")
plt.ylabel("Variance")
plt.title("Variance vs alpha")

plt.show()

# Run the final simulation with optimal alpha to get positions
# (Update your call to match the new return signature)
E_opt, var_opt, acc, final_positions = metropolis(optimal_alpha)

# Histogram Plot
plt.figure(figsize=(8, 6))

# Plot the sampled histogram (density=True normalizes the area to 1)
plt.hist(final_positions, bins=100, density=True, alpha=0.6, color='skyblue', label='MC Sampled Distribution')

# Calculate the normalized analytical probability density: P(z) = |Psi|^2 / Integral(|Psi|^2)
# For exp(-2 * alpha * z^2), the normalization constant is sqrt(2 * alpha / pi)
z_range = np.linspace(min(final_positions), max(final_positions), 400)
normalization = np.sqrt(2 * optimal_alpha / np.pi)
analytical_psi2 = normalization * np.exp(-2 * optimal_alpha * z_range**2)

plt.plot(z_range, analytical_psi2, 'r-', lw=2, label=f'Analytical $|\Psi|^2$ ($\\alpha={optimal_alpha:.3f}$)')

plt.xlabel("z")
plt.ylabel("Probability Density")
plt.title("Sampled Random Walk vs. Analytical Ground State")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()