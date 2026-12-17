import numpy as np
import matplotlib.pyplot as plt
from dtmmx import PillarCell

geo = dict(pitch=10_000.0, pillar_radius=2500.0, pillar_height=3000.0, lc_thickness=5000.0,
           nz=20, pixels=64, no=1.5, ne=1.7, n_pillar=1.46, mirror=0.055 + 3.32j, top="homeotropic")

# relax ONE unit cell ...
one = PillarCell(n_cells=1, **geo)
print(one.relax())                        # ~12 s on 2 cores

# ... and tile it: the array is periodic, so 2×2 cells are copies of the unit cell
relaxed = np.tile(one.director_field(), (1, 2, 2, 1))
cell = PillarCell(n_cells=2, director=relaxed, **geo)

wl = np.linspace(400, 700, 16)
plt.imshow(cell.image(wl), origin="lower")
plt.show()