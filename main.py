#!/usr/bin/env python
#
# Grad-Shafranov solver example
# Fixed boundary (square domain) with no X-points
#

# Plasma equilibrium (Grad-Shafranov) solver
import os
import numpy as np
import freegs

# Boundary conditions
from freegs import boundary

Rmin, Rmax, Zmin, Zmax = 0.5, 1.5, -0.6, 0.6
eq = freegs.Equilibrium(
    Rmin=Rmin,
    Rmax=Rmax,
    Zmin=Zmin,
    Zmax=Zmax,
    nx=65,
    ny=129,
    boundary=boundary.fixedBoundary,
)

# profiles = freegs.jtor.ConstrainBetapIp(
#     eq,
#     0.27,  # Plasma pressure on axis [Pascals]
#     390,  # Plasma current [Amps]
#     1.0,
#     alpha_m=0.0,
# )  # fvac = R*Bt

A1, A2 = 0.5, 0.1
profiles = freegs.jtor.SolovevProfile(
    A1=A1, A2=A2
)

# Nonlinear solver for Grad-Shafranov equation
save_fig_path = 'solovev_numerical'
freegs.solve(
    eq,  # The equilibrium to adjust
    profiles,  # The toroidal current profile function
    show=False,
    save_fig_path=save_fig_path,
)
breakpoint()

print("Done!")

if hasattr(profiles, 'true_solution'):
    import matplotlib.pyplot as plt
    R = eq.R
    Z = eq.Z
    psi_true = profiles.true_solution(R, Z)

    fig, ax = plt.subplots(figsize=(8, 8))
    c0 = ax.imshow(psi_true.T, extent=(Rmin, Rmax, Zmin, Zmax), origin='lower')
    fig.colorbar(c0, ax=ax, label='True solution')
    if hasattr(profiles, 'epsilon'):
        tau = np.linspace(0, 2 * np.pi, 100)
        Rb = 1.0 + profiles.epsilon * np.cos(tau + np.arcsin(profiles.delta) * np.sin(tau))
        Zb = profiles.epsilon * profiles.kappa * np.sin(tau)
        ax.plot(Rb, Zb, linestyle='--', color='red', label='Target boundary')
        levels = [0.0]
    fig.savefig(os.path.join('img', save_fig_path, 'true.png'), dpi=300)

# Some diagnostics
print(f'A1: {A1}, A2: {A2}, Ip: {profiles.Ip(eq):.4f}, betap: {profiles.betap(eq):.4f}')

# print(f"Poloidal beta: {eq.poloidalBeta()}")
# print(f"Pressure on axis: {eq.pressure(0.0)} Pa")

# Plot equilibrium
# from freegs.plotting import plotEquilibrium

# plotEquilibrium(eq)
