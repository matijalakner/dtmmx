import numpy as np
import matplotlib.pyplot as plt
from dtmmx import PillarCell

cell = PillarCell(
    pitch=10_000.0, pillar_radius=2500.0, pillar_height=3000.0, lc_thickness=5000.0,
    n_cells=2, pixels=64, nz=20,
    no=1.5, ne=1.7, n_pillar=1.46, mirror=0.055 + 3.32j,
    top="homeotropic",
)
print(cell)

wl = np.linspace(400, 700, 16)
ideal = cell.image(wl)                                                        # ideal
real = cell.image(wl, na_condenser=0.3, na_objective=0.4, max_directions=9)  # real microscope
out_of_focus = cell.image(wl, na_condenser=0.3, na_objective=0.4, max_directions=9, focus=6000.0)
fig, axs = plt.subplots(1, 3, figsize=(8, 9))
axs[0].imshow(ideal, origin="lower"); axs[0].set_title("ideal")
axs[1].imshow(real, origin="lower"); axs[1].set_title("real")
axs[1].imshow(out_of_focus, origin="lower"); axs[1].set_title("out of focus")
fig.suptitle("Image with crossed polarizers in reflection")
plt.show()