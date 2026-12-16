import numpy as np
import matplotlib.pyplot as plt
import dtmmx

n, d, wl = 256, 100.0, 500.0
x = (np.arange(n) - n / 2) * d
X, Y = np.meshgrid(x, x)
g = np.exp(-(X**2 + Y**2) / 3000.0**2)
field = np.array([g, g]).astype(complex) / np.sqrt(2)     # polarized at 45°

eps = [2.25, 2.25, 2.89]
angles = (0.0, np.pi / 4, 0.0)                             # optic axis in the xz plane, tilted 45°
out = dtmmx.propagate_vector(field, d, wl, eps, angles, 40_000.0)

ext = [x[0] / 1000, x[-1] / 1000, x[0] / 1000, x[-1] / 1000]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, img, title in zip(axs,
        [abs(field[0])**2 + abs(field[1])**2, abs(out[0])**2, abs(out[1])**2],
        ["input (polarized at 45°)", "after 40 µm: x-polarized (e)", "after 40 µm: y-polarized (o)"]):
    ax.imshow(img, extent=ext, origin="lower", cmap="inferno")
    ax.set_title(title)
    ax.set_xlabel("x [µm]")
plt.show()