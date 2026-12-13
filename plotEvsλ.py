import matplotlib.pyplot as plt

# Interaction strength
lam = [0, 1, 2, 3, 4, 5, 6]

# Corresponding optimized energies
E = [2.00000, 3.00171, 3.72131, 4.32546, 4.86086, 5.35044, 5.80917]

plt.figure()
plt.plot(lam, E, 'o-', linewidth=2)

plt.xlabel("λ")
plt.ylabel("Energy (ħω units)")
plt.title("Ground State Energy vs Interaction Strength (2-electron quantum dot)")
plt.grid(True)

plt.show()