import math
import numpy as np
import matplotlib.pyplot as plt

def ising_JK(J: float = 1.0, K: float = 0.2):
    """H = -J sum_<ij> s_i s_j - K sum_plaquettes s_i s_j s_k s_l (periodic), as in the notebook.
    Returns (energy, delta_energy): total energy, and energy change when flipping s[i, j]."""
    def energy(Spins):
        r0, r1 = np.roll(Spins, -1, axis=0), np.roll(Spins, -1, axis=1)
        return float(-J * np.sum(Spins * (r0 + r1)) - K * np.sum(Spins * r0 * r1 * np.roll(r0, -1, axis=1)))

    def delta_energy(Spins, i, j):
        L = Spins.shape[0]; ip, jp = (i + 1) % L, (j + 1) % L
        dJ = Spins[i-1, j] + Spins[ip, j] + Spins[i, j-1] + Spins[i, jp]
        dK = (Spins[i-1, j-1]*Spins[i-1, j]*Spins[i, j-1] + Spins[i-1, j]*Spins[i-1, jp]*Spins[i, jp]
              + Spins[i, j-1]*Spins[ip, j-1]*Spins[ip, j] + Spins[i, jp]*Spins[ip, j]*Spins[ip, jp])
        return float(2 * Spins[i, j] * (J * dJ + K * dK))
    return energy, delta_energy

def metropolis_hastings(energy, n_configs: int, L: int, T: float, rng: np.random.Generator,
                        delta_energy=None, n_warmup: int = 1000, length_cycle: int | None = None):
    """Step (i) of SLMC: local-update Metropolis-Hastings simulation with the original Hamiltonian H.

    energy(Spins)            -> total energy of the L x L spin array Spins (entries +-1), i.e. H.
    delta_energy(Spins,i,j)  -> energy change if Spins[i,j] is flipped (fast, O(1))
    n_warmup             -> sweeps (L*L moves) discarded to reach equilibrium.
    length_cycle         -> single-spin moves between two stored configurations (default: one sweep, L*L).
    Returns configs (n_configs, L, L) of +-1 and their energies (n_configs,).
    """
    beta = 1.0 / T
    length_cycle = L * L if length_cycle is None else length_cycle
    Spins = rng.choice([-1, 1], size=(L, L))
    E = energy(Spins)

    def run(n_moves):
        nonlocal E
        sites = rng.integers(L, size=(n_moves, 2)).tolist()   # all random numbers drawn at once
        uniforms = rng.random(n_moves).tolist()
        for (i, j), u in zip(sites, uniforms):
            if delta_energy is not None:
                dE = delta_energy(Spins, i, j)
            else:                                              # generic H: flip, measure, flip back
                Spins[i, j] *= -1
                dE = energy(Spins) - E
                Spins[i, j] *= -1
            if dE <= 0 or u < math.exp(-beta * dE):            # accept with min(1, e^{-beta dE})
                Spins[i, j] *= -1
                E += dE

    run(n_warmup * L * L)
    configs = np.empty((n_configs, L, L), dtype=np.int8)
    energies = np.empty(n_configs)
    for n in range(n_configs):
        run(length_cycle)
        configs[n], energies[n] = Spins, E
    assert abs(E - energy(Spins)) < 1e-6 * max(1, abs(E)), "the running energy drifted"
    return configs, energies

J = 1
K = 0
n_configs = 20000
seeds = np.random.SeedSequence(2026).spawn(300)
i = 0
L = [8, 12, 20]
N = 11
T = np.linspace(2.26, 2.28, N)
n_warmup = 1000
U = []
energy, delta_energy = ising_JK(J,K)

for l in L:
    u = []
    for t in T:
        rng = np.random.default_rng(seeds[i])
        configs, energies = metropolis_hastings(energy, n_configs, l, t, rng, delta_energy, n_warmup)
        m = []
        for config in configs:
            m.append(np.sum(config))
        m = np.array(m, dtype=float)                           # CORRIGÉ : en flottants, pour m**4 sans risque
        u.append(1 - np.mean(m**4)/(3*np.mean(m**2)**2))       # CORRIGÉ : il manquait le carré de <m^2>
        i += 1
        print(f"Simulation pour T={t} et L={l} terminée, {i}/{len(L)*len(T)}")
    U.append(np.array(u))
    plt.plot(T, u, label=f"Grille {l}")
plt.legend()
plt.xlabel('Température')
plt.ylabel('Binder ratio')
plt.title(label="Simulation première")
plt.savefig(f"Simulation-MH-K0.png", dpi=300, bbox_inches="tight")
plt.show()


intersections = []
for a, b in [(0, 1), (1, 2), (0, 2)]:
    diff = U[a] - U[b]
    racines = np.roots(np.polyfit(T - T.mean(), diff, 2)) + T.mean()
    racines = racines[np.isreal(racines)].real
    racines = racines[(racines >= T.min()) & (racines <= T.max())]
    x_int = racines[np.argmin(abs(racines - T.mean()))]
    y_int = np.interp(x_int, T, U[a])
    intersections.append((L[a], L[b], float(x_int), float(y_int)))

for la, lb, x_int, y_int in intersections:
    print(f"L = {la} / {lb} : Tc = {x_int:.3f}  (U* = {y_int:.3f})")