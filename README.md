# Self-Learning Monte Carlo (SLMC)

Two notebooks exploring the Self-Learning Monte Carlo idea: learn a cheap effective Hamiltonian $H_\text{eff}$ from exact samples, use it to propose large moves, and correct with an exact Metropolis-Hastings acceptance step so the sampling stays exact.

The notebooks are self-contained and commented, so this file only gives the big picture.

## `ising-model.ipynb`: 2D Ising model with plaquette term

Ising model with nearest-neighbour coupling $J$ and plaquette coupling $K$.

1. Metropolis-Hastings sampling and warm-up study
2. Least-squares training of $H_\text{eff}$ on the nearest-neighbour correlations
3. Wolff cluster algorithm built from $H_\text{eff}$, with the exact acceptance correction
4. Autocorrelation times of Metropolis-Hastings, Naive Wolff ($J_\text{eff}=J$) and Wolff with $H_\text{eff}$, in computation time and in Monte Carlo steps, with error bars from independent chains
5. Application: estimate of $T_c$ from the crossing of the Binder cumulant for several lattice sizes. Previous results of the calculation of the curves are in the folder `results/`

In this notebook, you can modify the hyperparameters **L, T, J, and K** and observe how the choice of **N_WARMUP** and **LENGTH_CYCLE** (the correlation time, expressed in steps) affects the fit of each model. The optimal values of these two parameters must be determined manually by examining the resulting curves.

Once suitable values have been identified, they can be used to calculate $T_c$. You will see that each parameter matters: even relatively small changes can have a measurable impact on the final result.

## `slmc_fermions_en.ipynb`: double-exchange model (fermions)

Reproduction of Liu *et al.*, [Phys. Rev. B **95**, 241104(R) (2017)](https://arxiv.org/abs/1611.09364): free fermions coupled to classical spins on a 3D lattice, where each exact weight needs a diagonalization (ED).

1. Model and local Monte Carlo (one ED per step), with ED cost vs. system size
2. Learning $H_\text{eff}$ over several neighbor shells
3. Cumulative update: many cheap local moves on $H_\text{eff}$, then a single ED for the exact acceptance
4. Autocorrelation of the magnetization, counted in number of EDs (Fig. 3 of the paper)
5. Quality of $H_\text{eff}$: residuals and energy distributions (Fig. 2)
6. Iterative retraining of $H_\text{eff}$ on SLMC samples

## Requirements

Python 3, `numpy`, `matplotlib`, `joblib` (Ising notebook only). The fermion notebook and ising-model save figures in a `result/` folder, which must exist.
Using `uv` can greatly simplify the setup, as all the required libraries are listed in the `pyproject.toml` file.
Run `uv sync` to synchronise your virtual environment, then select the kernel from the `.venv/` folder in your repository.