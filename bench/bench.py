import time
import numpy as np
import dtmmx

no2, ne2 = 1.5**2 + 0j, 1.7**2 + 0j
layers = [
    ([no2, no2, ne2], (0.0, np.pi / 2, k*np.pi / 2 / 19), 250.0) for k in range(20)
]
wl = np.linspace(400, 800, 200_000)


dtmmx.stack_rt(1.0, layers, 1.5, wl[:1000], 0.3, 0.0)
t0 = time.perf_counter()
R, T = dtmmx.stack_rt(1.0, layers, 1.5, wl, 0.3, 0.0)
dt = time.perf_counter() - t0

total = (abs(R)**2).sum(1) + (abs(T)**2).sum(1)
print(f"{dt:.3f} s, {dt / len(wl) / len(layers) * 1e9:.0f} ns per layer-wavelength, "
    f"max |R+T-1| = {abs(total - 1).max():.1e}")