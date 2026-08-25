"""
DESCRIPTION
Reader for a vortex-particle-field HDF5 file (Gamma/sigma/circulation/X format) from a FLOWUnsteady
simulation output folder, and plot it in 3D colored by log10(|Gamma|).

This script is intended for visualizing the cruise regime of a propeller simulation, but can be adapted for
other simulations by changing the DATA_DIR and TIMESTEP variables.

AUTHORSHIP
    * Author            : Alen Jakupek Strbad
    * E-mail            : a.j.strbad@gmail.com (0135260246@fpz.hr)
    * Created           : Aug 2026
    * Last updated      : Aug 2026
"""

import os
import h5py
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import matplotlib.pyplot as plt
import cmocean

# ------------ DATA PATH -------------------------------------------------------------------------------------
DATA_DIR = r"C:\Users\AJS\Documents\FLOWUnsteady\Bachelors_Thesis_Propeller_Simulation\cruise_regime_final_01"

TIMESTEP = 1079                             # timestep to read from the HDF5 file (e.g. 0, 1, 2, ..., nt-1)

# ------------ PLOTTING PARAMETERS ---------------------------------------------------------------------------

VMIN            = -13
VMAX            = 0

CMAP_CUTOFF     = 0.96
_base           = plt.colormaps["nipy_spectral"]
GREEN_CMAP      = LinearSegmentedColormap.from_list(
                "nipy_spectral_green", _base(np.linspace(0.0, CMAP_CUTOFF, 256))
                )

FILE = os.path.join(DATA_DIR, f"cruise_regime_final_01_pfield.{TIMESTEP}.h5")

with h5py.File(FILE, "r") as f:
    X           = f["X"][:]                 # (N, 3) positions
    Gamma       = f["Gamma"][:]             # (N, 3) vortex strength vectors
    n_particles = int(f["np"][()])
    nt          = int(f["nt"][()])
    t           = f["t"][()]

x, y, z         = X[:, 0], X[:, 1], X[:, 2]
gamma_mag       = np.linalg.norm(Gamma, axis=1)
log_vort        = np.log10(np.clip(gamma_mag, 1e-300, None))

fig             = plt.figure(figsize=(11, 8))
ax              = fig.add_subplot(111, projection="3d")
sc              = ax.scatter(x, y, z, c=log_vort,
                cmap=GREEN_CMAP, s=0.5, alpha=0.6, linewidths=0, vmin=VMIN, vmax=VMAX)

cbar            = plt.colorbar(sc, label="log10(|Gamma|)", shrink=0.8)
cbar.set_label("log10(|Gamma|)", fontsize=16)
cbar.ax.tick_params(labelsize=14)

xlim            = np.array([0, np.percentile(x, 99.9)])
ylim            = np.percentile(y, [0.1, 99.9])
zlim            = np.percentile(z, [0.1, 99.9])
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.set_zlim(zlim)

# NOTE: Without this, mplot3d stretches the cube's x/y/z shape to match whatever rectangle the axes sits in,
#       so resizing/repositioning that rectangle (via set_position below) would visually squash one axis
#       relative to the others.
#       This locks the cube's proportions to the REAL data range instead, so its shape stays physically
#       correct no matter what box it's placed in; any leftover space just becomes blank margin, not axis
#       distortion.

ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))

ax.set_xlabel("x [m]", fontsize=16, labelpad=20)
ax.set_ylabel("y [m]", fontsize=16, labelpad=5)
ax.set_zlabel("z [m]", fontsize=16, labelpad=10)

x_ticks = np.arange(0, xlim[1], 1.0)
ax.set_xticks(x_ticks[:-1])         # drop the last tick -- it collides with y's min tick at that corner

y_ticks = np.arange(np.floor(ylim[0] / 0.5) * 0.5, ylim[1], 1.0)
ax.set_yticks(y_ticks)

z_ticks = np.arange(np.floor(zlim[0] / 0.5) * 0.5, zlim[1], 1.0)
ax.set_zticks(z_ticks[1:])          # drop the first tick -- it collides with y's min tick at that corner

# NOTE: np.floor(...) rounds the lower bound DOWN to the nearest 0.5 first, so if ylim[0] is e.g. -0.83, this
#       starts the tick list at -1.0 rather than at 0, guaranteeing negative ticks appear rather than
#       depending on where MultipleLocator happens to decide to start counting from.

ax.tick_params(axis="x", labelsize=14, pad=2)
ax.tick_params(axis="y", labelsize=14, pad=2)
ax.tick_params(axis="z", labelsize=14, pad=8)
#plt.tight_layout()

ax.set_position([-0.08, 0.0, 0.75, 1.0])

# NOTE: ax.get_position() only returns the axes' nominal rectangular box, not where the 3D content is actually
#       drawn inside it (mplot3d always leaves uneven internal padding). To center on what's REALLY visible,
#       force a draw first and read back the true rendered bounding boxes instead.

fig.canvas.draw()
renderer        = fig.canvas.get_renderer()
inv             = fig.transFigure.inverted()

ax_tightbbox    = ax.get_tightbbox(renderer)
cbar_tightbbox  = cbar.ax.get_tightbbox(renderer)
ax_left         = inv.transform((ax_tightbbox.x0, 0))[0]
ax_bottom       = inv.transform((0, ax_tightbbox.y0))[1]
cbar_right      = inv.transform((cbar_tightbbox.x1, 0))[0]
title_center_x  = (ax_left + cbar_right) / 2

fig.suptitle(f"Vizualizacija čestičnog vrtložnog polja - režim krstarenja (nt={nt})",
             fontsize=20, x=title_center_x)

# NOTE: Anchored to ax_left (the TRUE rendered left edge, computed above) instead of a hardcoded 0.0.
#       0.0 refers to the original canvas corner, which no longer matches the real left edge once set_position
#       + tight cropping shift everything. This keeps the caption genuinely flush-left.

plt.figtext(ax_left, ax_bottom - 0.02, f"Izlaz: cruise_regime_pfield.{TIMESTEP}.h5 | Broj čestica: {n_particles}",
             fontsize=14, verticalalignment="top")

# Saves next to THIS SCRIPT FILE specifically, regardless of what folder
# the terminal itself happens to be sitting in when you run it.

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(SCRIPT_DIR, f"cruise_regime_pfield_{TIMESTEP}.png")
plt.savefig(out_path, dpi=600, bbox_inches="tight", pad_inches=0.1)

print(f"Saved {out_path}")
print("Particle count:", n_particles, "| timestep:", nt, "| t:", t)
print("log10(|Gamma|) range:", log_vort.min(), log_vort.max())
print(f"x span: {xlim[1]-xlim[0]:.3f} m | y span: {ylim[1]-ylim[0]:.3f} m "
      f"| z span: {zlim[1]-zlim[0]:.3f} m")