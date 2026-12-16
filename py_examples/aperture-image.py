import numpy as np
import matplotlib.pyplot as plt
import dtmmx

n_grid, d, wl = 256, 100.0, 500.0           # 256 × 256 grid, 100 nm pixels, 500 nm light
x = (np.arange(n_grid) - n_grid / 2) * d
X, Y = np.meshgrid(x, x)
field = (X**2 + Y**2 < 3000.0**2).astype(complex)   # circular aperture, radius 3 µm

zs = np.linspace(0, 150_000, 300)           # 0 … 150 µm
side = np.array([abs(dtmmx.propagate_scalar(field, d, wl, 1.0, z)[n_grid // 2])**2 for z in zs])

plt.imshow(side.T, aspect="auto", origin="lower", extent=[0, 150, x[0] / 1000, x[-1] / 1000],
           cmap="inferno", vmax=side.max() * 0.6)
plt.xlabel("z [µm]")
plt.ylabel("x [µm]")
plt.ylim(-10, 10)
plt.show()