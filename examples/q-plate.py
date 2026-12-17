import numpy as np
import matplotlib.pyplot as plt
import dtmmx

n, d, wl = 512, 100.0, 550.0                     # 51 µm window, 100 nm pixels
no, ne = 1.5, 1.6
x = (np.arange(n) - n / 2 + 0.5) * d
X, Y = np.meshgrid(x, x)

# +1 defect: the director points radially, at the azimuth angle
nz, thickness = 10, wl / (2 * 0.1)               # 10 sublayers, half-wave plate
director = np.zeros((nz, n, n, 3))
director[..., 0] = np.cos(np.arctan2(Y, X))
director[..., 1] = np.sin(np.arctan2(Y, X))

g = np.exp(-(X**2 + Y**2) / 4000.0**2)           # Gaussian beam, 4 µm

# between crossed polarizers: x in, look at y
out_x = dtmmx.propagate_director(np.array([g, 0 * g]).astype(complex), d, wl, director, no, ne, thickness / nz)

# circular in → the other handedness comes out with a vortex phase e^{2iφ}
fc = (np.array([g, 1j * g]) / np.sqrt(2)).astype(complex)
out_c = dtmmx.propagate_director(fc, d, wl, director, no, ne, thickness / nz)
converted = (out_c[0] + 1j * out_c[1]) / np.sqrt(2)
print("converted:", (abs(converted)**2).sum() / (abs(out_c)**2).sum())

# 100 µm of free space afterwards: the vortex turns into a donut
far = dtmmx.propagate_vector(out_c, d, wl, [1.0, 1.0, 1.0], (0, 0, 0), 100_000.0)
plt.imshow(abs(far[0])**2 + abs(far[1])**2, cmap="inferno")
plt.show()