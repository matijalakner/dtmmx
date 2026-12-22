"""Relaxed pillar cell on silver, seen in reflection between crossed polarizers."""
import matplotlib.pyplot as plt
import numpy as np

from dtmmx import FIVE_CB, PillarCell

cell = PillarCell(pitch=10_000, pillar_radius=2500, pillar_height=3000, lc_thickness=5000,
                  n_cells=1, pixels=64, nz=20, top="homeotropic", **FIVE_CB)
info = cell.relax(steps=20_000)
print("relaxation:", info)

# cover glass on top and three passes through the glass/LC/silver cavity
cell.n_in, cell.npass = 1.5, 3
rgb = cell.image(np.linspace(400, 700, 12), na_condenser=0.2, na_objective=0.4, max_directions=9)
plt.imshow(rgb)
plt.title("pillar cell, crossed polarizers")
plt.show()
