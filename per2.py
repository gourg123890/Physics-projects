import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
from scipy.linalg import eigh, solve
from scipy.integrate import simpson

def get_clamped_knots(r_max, n_basis, k):
    """places many points near r=0 to capture the sharp 1s orbital."""
    internal = np.linspace(0, 1, n_basis - k + 1)**1.8 * r_max 
    return np.concatenate(([0]*k, internal, [r_max]*k)) #clamp spline ends so basis behaves properly at boundaries

def get_basis(knots, k, index, deriv=0):
    """extracts a B-spline basis function or its derivative."""
    coeffs = np.zeros(len(knots) - k - 1) # coefficient vector selecting one spline
    coeffs[index] = 1
    spl = BSpline(knots, coeffs, k)
    return spl.derivative(deriv) if deriv > 0 else spl #optionally return derivative

def solve_poisson_collocation(rho_vals, r_grid, knots, k, n_elec):
    """Solves radial Poisson equation for phi(r) = r*V_dir(r)."""

    n_basis = len(knots) - k - 1
    # Greville abscissae used as collocation points
    coll_points = np.array([np.mean(knots[i+1:i+k+1]) for i in range(1, n_basis-1)])
    n_active = len(coll_points)

    # linear system A*chi = rhs
    A, rhs = np.zeros((n_active, n_active)), np.zeros(n_active)
    
    rho_at_coll = np.interp(coll_points, r_grid, rho_vals)
    
    for i, tau in enumerate(coll_points):
        rhs[i] = -4 * np.pi * tau * rho_at_coll[i]

        # enforce boundary condition phi(rmax)=N_electrons
        phi_max_basis_dn2 = get_basis(knots, k, n_basis-1, deriv=2)
        rhs[i] -= n_elec * phi_max_basis_dn2(tau)
        for j in range(n_active):
            A[i, j] = get_basis(knots, k, j+1, deriv=2)(tau)
    # solve for spline coefficients      
    chi = np.zeros(n_basis)
    chi[1:-1] = solve(A, rhs)
    chi[-1] = n_elec #final coefficient gives asymptotic charge
    return BSpline(knots, chi, k)

def run_atomic_scf(Z, occupation, r_max=18.0, n_basis=140):
    k = 4 #cubic
    knots = get_clamped_knots(r_max, n_basis, k)
    active_idx = np.arange(1, n_basis - 1) #reo=move first last spline for bc
    n_active = len(active_idx)
    n_elec = sum(occ[2] for occ in occupation) #number of e
    
    basis_vals = [get_basis(knots, k, i) for i in range(n_basis)]
    dbasis_vals = [get_basis(knots, k, i, deriv=1) for i in range(n_basis)]
    
    unique_l = sorted(list(set(occ[1] for occ in occupation))) #unique l channels
    H_cores = {l: np.zeros((n_active, n_active)) for l in unique_l} #one H for each channel
    B_mat = np.zeros((n_active, n_active)) #ovelrap matrix
    
    # Pre-build Hamiltonian core and Overlap
    r_q, w_q = np.polynomial.legendre.leggauss(12) #gauss points

    #kinetix and nuclear H
    for i_idx, i in enumerate(active_idx): 
        for j_idx, j in enumerate(active_idx):
            t_s, t_e = max(knots[i], knots[j]), min(knots[i+k+1], knots[j+k+1])

            if t_s < t_e:
                pts = 0.5*(t_e-t_s)*r_q + 0.5*(t_e+t_s)
                wts = 0.5*(t_e-t_s)*w_q
                bi, bj, dbi, dbj = basis_vals[i](pts), basis_vals[j](pts), dbasis_vals[i](pts), dbasis_vals[j](pts)
                B_mat[i_idx, j_idx] += np.sum(wts * bi * bj)
                for l in unique_l:
                    centrifugal = 0.5 * l * (l + 1) / pts**2 #barrier
                    H_cores[l][i_idx, j_idx] += np.sum(wts * (0.5*dbi*dbj + bi*bj*(-Z/pts + centrifugal)))

    #initial e-e potential =0
    v_ee = lambda r: np.zeros_like(r)
    eta = 0.4 #density mixing parameter
    e_prev = np.zeros(len(occupation))
    
    print(f"\n--- Running SCF for Z={Z} ---")
    '''SCF loop'''
    for it in range(60):
        evecs_dict, evals_dict = {}, {} #dicts to store eigenvector/values
        
        for l in unique_l:
            V_mat = np.zeros((n_active, n_active))
            for i_idx, i in enumerate(active_idx):
                for j_idx, j in enumerate(active_idx):
                    t_s, t_e = max(knots[i], knots[j]), min(knots[i+k+1], knots[j+k+1])
                    if t_s < t_e:
                        pts = 0.5*(t_e-t_s)*r_q + 0.5*(t_e+t_s)
                        wts = 0.5*(t_e-t_s)*w_q
                        #matrix element of e-e potential
                        V_mat[i_idx, j_idx] += np.sum(wts * basis_vals[i](pts) * v_ee(pts) * basis_vals[j](pts))
            
            #generalised eigenvalue problem
            evals, evecs = eigh(H_cores[l] + V_mat, B_mat)
            evecs_dict[l], evals_dict[l] = evecs, evals #store solutions

        r_fine = np.linspace(1e-6, r_max, 2000)
        rho_new = np.zeros_like(r_fine) #e density
        #construct density from occupied orbitals
        for n, l, N in occupation:
            idx = n - l - 1
            P = np.zeros_like(r_fine) #P_nl(r)
            for c_i, i in enumerate(active_idx):
                P += evecs_dict[l][c_i, idx] * basis_vals[i](r_fine)
            rho_new += (N / (4 * np.pi)) * (P / r_fine)**2 # add orbital contribution to density

        #solve poisson eq
        phi_spline = solve_poisson_collocation(rho_new, r_fine, knots, k, n_elec)
        
        #for total potential
        def v_next_total(r, rf=r_fine, rn=rho_new, ps=phi_spline):
            v_dir = np.where(r < 1e-10, 0, ps(r)/r) #hartree
            rho_i = np.interp(r, rf, rn)
            v_xc = -3 * (3 * rho_i / (8 * np.pi))**(1/3) #exchange
            return v_dir + v_xc
        
        v_old = v_ee #mixing for stability
        v_ee = lambda r, vn=v_next_total, vo=v_old: (1-eta)*vn(r) + eta*vo(r)

        e_current = np.array([evals_dict[l][n-l-1] for n, l, _ in occupation]) #occupied orbital energies
        #convergence test
        if it > 0:
            diff = np.max(np.abs(e_current - e_prev))
            if it % 5 == 0:
                charge = simpson(y=4*np.pi*rho_new*r_fine**2, x=r_fine)
                print(f"Iter {it:2d}: dE={diff:.2e}, Charge={charge:.4f}")
            if diff < 1e-6:
                print(f"Converged in {it} iterations.")
                break
        e_prev = e_current.copy()

    # --- Plotting ---
    r_plt = np.linspace(0.001, r_max/2, 1000)
    rho_plt = np.interp(r_plt, r_fine, rho_new)
    prob_dist = 4 * np.pi * r_plt**2 * rho_plt

    # Plot 1: Radial Probability Distribution
    
    plt.figure(figsize=(8, 5))
    plt.plot(r_plt, prob_dist, color='blue', lw=2, label=f'Z={Z}')
    plt.fill_between(r_plt, prob_dist, alpha=0.2, color='blue')
    plt.title(f"Radial Probability Distribution (Z={Z})")
    plt.xlabel(r"Radius $r$ ($a_0$)")
    plt.ylabel(r"$4\pi r^2 \rho(r)$ ($e/a_0$)")
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.show()

    # Plot 2: Effective Potential
    
    plt.figure(figsize=(8, 5))
    v_eff = -Z/r_plt + v_ee(r_plt)
    plt.plot(r_plt, v_eff, color='red', lw=2, label='Total Effective Potential')
    plt.plot(r_plt, -Z/r_plt, 'k--', alpha=0.4, label='Nuclear Potential (-Z/r)')
    plt.title(f" Effective Atomic Potential (Z={Z})")
    plt.xlabel(r"Radius $r$ ($a_0$)")
    plt.ylabel(r"Potential Energy $V(r)$ ($E_h$)")
    plt.ylim(-Z*1.5, 5)
    plt.xlim(0, r_max/4)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.show()

    return e_current

#Helium (Z=2)
# Simplest many-electron system
helium_occ = [(1, 0, 2)]  # 1s2
run_atomic_scf(2, helium_occ, r_max=10.0)

#Neon (Z=10)
neon_occ = [(1,0,2), (2,0,2), (2,1,6)]
run_atomic_scf(10, neon_occ)

#Argon (Z=18) Nxt closed cells
argon_occ = [(1,0,2), (2,0,2), (2,1,6), (3,0,2), (3,1,6)]
run_atomic_scf(18, argon_occ)

#Potassium (Z=19)
#4s fills before 3d
potassium_occ = [
    (1, 0, 2), # 1s2
    (2, 0, 2), # 2s2
    (2, 1, 6), # 2p6
    (3, 0, 2), # 3s2
    (3, 1, 6), # 3p6
    (4, 0, 1)  # 4s1
]
run_atomic_scf(19, potassium_occ, r_max=25.0, n_basis=160)