import numpy as np
import matplotlib.pyplot as plt
import dtmmx

n, d = 128, 150.0                                  # 19 µm field of view
no, ne, n_ag = 1.5, 1.65, 0.055 + 3.32j
x = (np.arange(n) - n / 2 + 0.5) * d
X, Y = np.meshgrid(x, x)

psi = 0.5 * np.arctan2(Y, X)                       # +1/2 defect, planar director
nz, thickness = 8, 1500.0
director = np.zeros((nz, n, n, 3))
director[..., 0] = np.cos(psi)
director[..., 1] = np.sin(psi)

wls = np.linspace(400, 700, 16)
field = np.zeros((2, n, n), complex)
field[0] = 1.0                                     # x-polarized illumination

spec_crossed = np.empty((n * n, len(wls)))
spec_parallel = np.empty((n * n, len(wls)))
for k, wl in enumerate(wls):
    out = dtmmx.reflect_director(field, d, wl, director, no, ne, thickness / nz, n_ag)
    spec_crossed[:, k] = (abs(out[1])**2).ravel()  # analyzer along y
    spec_parallel[:, k] = (abs(out[0])**2).ravel() # analyzer along x

rgb_c = dtmmx.spectrum_to_rgb(wls, spec_crossed).reshape(n, n, 3)
rgb_p = dtmmx.spectrum_to_rgb(wls, spec_parallel).reshape(n, n, 3)

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].imshow(rgb_c, origin="lower"); axs[0].set_title("crossed polarizers")
axs[1].imshow(rgb_p, origin="lower"); axs[1].set_title("parallel polarizers")
plt.show()