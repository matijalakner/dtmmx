import numpy as np
import matplotlib.pyplot as plt
from dtmmx import PillarCell

# example values: replace with the parameters of Kara et al. and of your samples
cell = PillarCell(
    pitch=10_000.0, pillar_radius=2500.0, pillar_height=3000.0, lc_thickness=5000.0,
    n_cells=2, pixels=64, nz=20,
    no=1.5, ne=1.7, n_pillar=1.46, mirror=0.055 + 3.32j,
    top="homeotropic",
)
print(cell)

wl = np.linspace(400, 700, 16)
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].imshow(cell.pillar_mask()[-1], origin="lower", cmap="gray"); axs[0].set_title("pillars")
axs[1].imshow(cell.image(wl), origin="lower"); axs[1].set_title("crossed polarizers, reflection")
plt.show()