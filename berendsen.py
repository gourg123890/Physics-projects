import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# CONSTANTS


ANGSTROM = 1e-10
kB = 1.380649e-23

# Argon parameters
sigma = 3.405 * ANGSTROM
epsilon = 120 *kB
m = 39.95 * 1.660539e-27 # amu to kg

# Krypton parametres
sigma_Kr = 3.6 * ANGSTROM
epsilon_Kr = 167 * kB
m_Kr = 83.80 * 1.660539e-27

# thermostat parameter
tau = 0.5e-12   # 0.5 ps

#Lorentz Berthelot mixing rules
chi = 0.5

sigma_ArKr = (sigma + sigma_Kr) / 2
epsilon_ArKr = chi * np.sqrt(epsilon * epsilon_Kr)

# -------------------------------
# LENNARD JONES FORCE
# -------------------------------

@njit
def LJV_and_F(epsilon,sigma,r,box_length,species):

    N=r.shape[0]
    forces=np.zeros_like(r)
    LJV=0.0

    for i in range(N):
        for j in range(i+1,N):

            if species[i] == 0 and species[j] == 0:
                sigma_pair = sigma
                epsilon_pair = epsilon

            elif species[i] == 1 and species[j] == 1:
                sigma_pair = sigma_Kr
                epsilon_pair = epsilon_Kr

            else:
                sigma_pair = sigma_ArKr
                epsilon_pair = epsilon_ArKr

            rij= r[j] -r[i]
            rij = rij - np.rint(rij / box_length) * box_length

            rd = np.sqrt(rij[0]**2 + rij[1]**2 + rij[2]**2)

            LJV += 4*epsilon_pair*((sigma_pair/rd)**12 - (sigma_pair/rd)**6)

            F = 24*epsilon_pair * (2*(sigma_pair/rd)**12 - (sigma_pair/rd)**6) /rd**2

            Fij=F*rij

            forces[i] -=Fij
            forces[j] +=Fij

    return LJV,forces


# -------------------------------
# BERENDSEN THERMOSTAT
# -------------------------------
@njit
def berendsen_thermostat(v,T_target,dt,masses):

    N = v.shape[0]

    K = 0.5*np.sum(masses[:,None]*v**2)
    T_current = (2*K)/(3*N*kB)

    lam = np.sqrt(1 + (dt/tau)*(T_target/T_current - 1))

    v = lam*v

    return v


# -------------------------------
# VELOCITY VERLET
# -------------------------------

def velocity_verlet(v,dt,r,m,nsteps,epsilon,sigma,box_length,species,T_target=None):

    r_list=[]
    v_list=[]
    V_list=[]
    K_list=[]

    V,F = LJV_and_F(epsilon,sigma,r,box_length,species)
    a = F/masses[:,None]

    for step in range(nsteps):

        v_half = v + 0.5*dt*a

        r = r + dt*v_half

        r = r - np.floor(r/box_length)*box_length

        V,F = LJV_and_F(epsilon,sigma,r,box_length,species)
        a_new = F/masses[:,None]

        v = v_half + 0.5*dt*a_new

        if T_target is not None:
            v = berendsen_thermostat(v,T_target,dt,masses)

        K = 0.5*np.sum(masses[:,None]*v**2)

        r_list.append(r.copy())
        v_list.append(v.copy())
        V_list.append(V)
        K_list.append(K)

        a = a_new

    return np.array(r_list),np.array(v_list),np.array(V_list),np.array(K_list)


# -------------------------------
# INITIAL POSITIONS
# -------------------------------

def init_positions(n,d):

    N = n**3
    r = np.zeros((N,3))

    idx=0
    for x in range(n):
        for y in range(n):
            for z in range(n):

                r[idx]=np.array([x,y,z])*d
                idx+=1

    L=n*d

    return r,L


# -------------------------------
# INITIAL VELOCITIES
# -------------------------------

def init_velocities(N,T,m):

    v=np.random.rand(N,3)-0.5
    v-=np.mean(v,axis=0)

    K=0.5*np.sum(masses[:,None]*v**2)/N
    K_target=1.5*kB*T

    scale=np.sqrt(K_target/K)

    v*=scale

    return v


# -------------------------------
# RADIAL DISTRIBUTION FUNCTION
# -------------------------------
@njit
def compute_rdf(r,L,n_bins):

    N=r.shape[0]
    rho=N/L**3

    dr=L/(2*n_bins)
    hist=np.zeros(n_bins)

    for i in range(N):
        for j in range(i+1,N):

            rij=r[j]-r[i]
            rij-=np.rint(rij/L)*L

            dist = np.sqrt(rij[0]**2 + rij[1]**2 + rij[2]**2)

            if dist<L/2:

                idx=int(dist/dr)
                hist[idx]+=2

    r_vals=(np.arange(n_bins)+0.5)*dr

    shell=4*np.pi*r_vals**2*dr

    g=hist/(rho*N*shell)

    return r_vals,g


# -------------------------------
# VACF (QUESTION 3)
# -------------------------------
@njit
def compute_vacf(vel):

    nsteps=vel.shape[0]
    N=vel.shape[1]

    vacf=np.zeros(nsteps)

    v0=vel[0]

    for t in range(nsteps):

        dot=0.0

        for i in range(N):
            dot+=v0[i,0]*vel[t,i,0] +v0[i,1]*vel[t,i,1] + v0[i,2]*vel[t,i,2]

        vacf[t]=dot

    return vacf


# -------------------------------
# SIMULATION
# -------------------------------

rho=1400
T=94.4
N=125

species = np.zeros(N)
species[N//2:] = 1   # 0 = Argon, 1 = Krypton
masses = np.zeros(N)

for i in range(N):
    if species[i] == 0:
        masses[i] = m
    else:
        masses[i] = m_Kr

n=int(round(N**(1/3)))

m_avg = 0.5*(m + m_Kr)
d=(m_avg/rho)**(1/3)

r,L=init_positions(n,d)
v=init_velocities(N,T,m_avg)

dt=1e-15
nsteps=20000
eq_steps = 5000

traj,vel,Vt,Kt=velocity_verlet(v,dt,r,m,nsteps,epsilon,sigma,L,species,T_target=T)

t=np.arange(nsteps)*dt

# temperature
T_inst=2*Kt/(3*N*kB)

plt.plot(t[eq_steps:]*1e12, T_inst[eq_steps:], color='orange')

plt.axhline(y=94.4, color = 'red', label='Target T = 94.4 K', linestyle = '--')
plt.ylim(75,105)
plt.xlabel("time (ps)")
plt.ylabel("Temperature (K)")
plt.title("Berendsen Thermostat")
plt.show()

# RDF
temperatures = [10, 94.4, 290, 550]

plt.figure()
for T_target in temperatures:

    v = init_velocities(N, T_target, m_avg)

    traj, vel, Vt, Kt = velocity_verlet(
        v, dt, r, m, nsteps,
        epsilon, sigma, L,species,
        T_target=T_target
    )
    r_vals,g=compute_rdf(traj[eq_steps],L,100)

    plt.plot(r_vals/ANGSTROM, g, label=f"T={T_target} K")
    #plt.ylim(-0.1,8)
plt.xlabel("r (Å)")
plt.ylabel("g(r)")
plt.legend()
plt.show()

# VACF
T_target = 94.4
densities = [500, 1000, 1400]  # kg/m^3
plt.figure()

for rho in densities:

    # recompute lattice spacing
    d = (m_avg/rho)**(1/3)

    # recompute positions and box size
    r, L = init_positions(n, d)

    # initialize velocities
    v = init_velocities(N, T_target, m_avg)

    # run simulation
    traj, vel, Vt, Kt = velocity_verlet(
        v, dt, r, m, nsteps,
        epsilon, sigma, L,species,
        T_target=T_target
    )

    # compute VACF
    vacf = compute_vacf(vel[eq_steps:])
    vacf = vacf / vacf[0] #normalization to get axis y(0,1)


    #plot vacf
    plt.plot(t[eq_steps:]*1e12, vacf, label=f"ρ = {rho} kg/m³")

plt.xlabel("time (ps)")
plt.ylabel("VACF")
plt.title("Velocity Autocorrelation Function at 94.4 K")
plt.legend()
plt.show()
    
    
 

#phase seperation plot
plt.figure()

plt.scatter(traj[-1][species==0,0],
            traj[-1][species==0,1],
            color='blue', s=20, label='Argon')

plt.scatter(traj[-1][species==1,0],
            traj[-1][species==1,1],
            color='red', s=20, label='Krypton')

plt.xlabel("x")
plt.ylabel("y")
plt.title("Phase Separation: Ar-Kr Mixture")
plt.legend()
plt.show()