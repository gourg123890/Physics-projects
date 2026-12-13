import numpy as np
import matplotlib.pyplot as plt

# --- Physical Constants ---
HBAR_C = 197.327      # MeV * fm
ALPHA = 1 / 137.036   # Fine structure constant
AMU_C2 = 931.494      # MeV/c^2
C_LIGHT = 3.0e23      # fm/s (Speed of light)

def complex_gaussian_solve(A, b):
    """Solves AX = B using Gaussian elimination with partial pivoting."""
    n = len(b) #numner of eq
    Ab = np.hstack([A, b.reshape(-1, 1)]) #create combined matrix
    for i in range(n):
        pivot = np.argmax(np.abs(Ab[i:, i])) + i #pivot for numerical stability
        Ab[[i, pivot]] = Ab[[pivot, i]]
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:] #eliminate lower entries , matrix triangular
    x = np.zeros(n, dtype=complex)
    for i in range(n - 1, -1, -1): #back substitution
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i] #solve starting from bottom
    return x

def run_alpha_decay(name, Z_p, A_p, mass_excess_p, mass_excess_d, R0=1.48, V0=-134, N=400):
    # 1. Kinematics & Energy
    Z_d, A_d = Z_p - 2, A_p - 4
    Q = mass_excess_p - mass_excess_d - 2.4249 # Mass excess of Alpha is 2.4249
    m_alpha = 4.0026 * AMU_C2
    m_d = A_d * AMU_C2
    mu = (m_alpha * m_d) / (m_alpha + m_d)
    
    # 2. Geometry
    R = R0 * (A_d**(1/3))
    rc = (2 * Z_d * ALPHA * HBAR_C) / Q  # Classical turning point
    dr = (rc - R) / N
    
    # Wave numbers
    k_in = np.sqrt(2 * mu * (Q - V0) + 0j) / HBAR_C #inside oscillating wave 
    k_out = np.sqrt(2 * mu * Q + 0j) / HBAR_C #outside free particle
    
    # Discretize Barrier
    r_bounds = np.linspace(R, rc, N + 1) #divide barrier in segments
    V_steps = (2 * Z_d * ALPHA * HBAR_C) / (r_bounds[:-1] + dr/2) #VC at midpoints of segments
    k_barrier = np.sqrt(2 * mu * (V_steps - Q) + 0j) / HBAR_C #Imaginary wave number inside barrier, exponential decay

    # 3. Build Matrix
    dim = 2 * N + 2
    mat = np.zeros((dim, dim), dtype=complex)
    vec = np.zeros(dim, dtype=complex)

    # Well Boundary (r=R)
    ex_in, ex_in_m = np.exp(1j * k_in * R), np.exp(-1j * k_in * R) #incoming wave
    k1 = k_barrier[0]
    e1, e1_m = np.exp(k1 * R), np.exp(-k1 * R)
    mat[0, 0:3] = [ex_in_m, -e1, -e1_m] #continuity of wavefunction
    vec[0] = -ex_in
    mat[1, 0:3] = [-1j * k_in * ex_in_m, -k1 * e1, k1 * e1_m] #continuity of derivative
    vec[1] = -1j * k_in * ex_in

    # Barrier Internal Boundaries
    for i in range(N - 1):
        rb = r_bounds[i+1]
        ki, kip = k_barrier[i], k_barrier[i+1]
        ei, ei_m = np.exp(ki * rb), np.exp(-ki * rb)
        eip, eip_m = np.exp(kip * rb), np.exp(-kip * rb)
        r, c = 2 + 2*i, 1 + 2*i
        mat[r, c:c+4] = [ei, ei_m, -eip, -eip_m]
        mat[r+1, c:c+4] = [ki*ei, -ki*ei_m, -kip*eip, kip*eip_m]

    # Exit Boundary (r=rc)
    kn = k_barrier[-1]
    en, en_m = np.exp(kn * rc), np.exp(-kn * rc)
    ex_out = np.exp(1j * k_out * rc)
    rf, cf = 2 * N, 2 * N - 1
    mat[rf, cf:cf+3] = [en, en_m, -ex_out]
    mat[rf+1, cf:cf+3] = [kn * en, -kn * en_m, -1j * k_out * ex_out]

    # 4. Solve
    sol = complex_gaussian_solve(mat, vec)
    T = (k_out.real / k_in.real) * (np.abs(sol[-1])**2) #transmission coefficient
    
    # 5. Half-life
    v_well = np.sqrt(2 * (Q - V0) / mu) * C_LIGHT #vel in nucleus
    freq = v_well / (2 * R)
    half_life = np.log(2) / (freq * T)
    
    print(f"\n--- {name} Results ---")
    print(f"Q-value: {Q:.4f} MeV")
    print(f"Tunneling Probability (T): {T:.2e}")
    print(f"Calculated Half-life: {half_life:.2e} s")

    # 6. Visualization
    r_plt_well = np.linspace(0, R, 100)
    r_plt_bar = np.linspace(R, rc, 500)
    r_plt_out = np.linspace(rc, rc + 15, 100)
    
    psi_well = np.exp(1j * k_in * r_plt_well) + sol[0] * np.exp(-1j * k_in * r_plt_well) #inside
    psi_bar = []
    for r in r_plt_bar:
        idx = min(int((r - R) / dr), N - 1)
        psi_bar.append(sol[1 + 2*idx] * np.exp(k_barrier[idx] * r) + sol[2 + 2*idx] * np.exp(-k_barrier[idx] * r))
    psi_out = sol[-1] * np.exp(1j * k_out * r_plt_out) #outside
    
    r_total = np.concatenate([r_plt_well, r_plt_bar, r_plt_out])
    prob_density = np.abs(np.concatenate([psi_well, psi_bar, psi_out]))**2

    plt.figure(figsize=(9, 5))
    plt.semilogy(r_total, prob_density, label=f'{name} Prob Density')
    plt.axvspan(R, rc, color='orange', alpha=0.15, label='Barrier')
    plt.title(f"Alpha-Decay Tunneling: {name}")
    plt.xlabel("r (fm)")
    plt.ylabel(r"$log|\Psi(r)|^2$ ")
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.show()

# --- Run Tests ---
# Po-212: mass_excess_p = -10.3694, mass_excess_d (Pb-208) = -21.7480
run_alpha_decay("212Po", 84, 212, -10.3694, -21.7480)

# U-238: mass_excess_p = 47.3089, mass_excess_d (Th-234) = 40.6140
run_alpha_decay("238U", 92, 238, 47.3089, 40.6140)