import time
import numpy as np
import dtmmx

n, d, wl = 256, 100.0, 550.0
no, ne = 1.5, 1.6
x = (np.arange(n) - n / 2 + 0.5) * d
X, Y = np.meshgrid(x, x)
phi = np.arctan2(Y, X)
nz = 10
director = np.zeros((nz, n, n, 3))
director[..., 0] = np.cos(phi)
director[..., 1] = np.sin(phi)
field = np.zeros((2, n, n), complex)
field[0] = np.exp(-(X**2 + Y**2) / 4000.0**2)

for name, f in [
    ("transmission", lambda: dtmmx.propagate_director(field, d, wl, director, no, ne, 275.0)),
    ("reflection  ", lambda: dtmmx.reflect_director(field, d, wl, director, no, ne, 275.0, 0.055 + 3.32j)),
]:
    f()  # warm-up
    t0 = time.perf_counter()
    out = f()
    print(f"{name}: {time.perf_counter() - t0:.2f} s   checksum {abs(out).sum():.6f}")