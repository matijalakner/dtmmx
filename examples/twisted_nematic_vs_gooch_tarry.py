import numpy as np
import matplotlib.pyplot as plt
import dtmmx

nz, no, ne, d = 200, 1.5, 1.6, 5000.0
phi = (np.arange(nz) + 0.5) / nz * np.pi / 2          # 90° twist
director = np.stack([np.cos(phi), np.sin(phi), np.zeros(nz)], axis=1)
wl = np.linspace(400, 800, 401)

R, T = dtmmx.stack_rt_director(no, director, no, ne, d / nz, no, wl, 0.0, 0.0)
T_par = abs(T[:, 0, 0])**2
T_cr = abs(T[:, 1, 0])**2

u = 2 * d * (ne - no) / wl                              # Gooch–Tarry
gooch_tarry = np.sin(np.pi / 2 * np.sqrt(1 + u**2))**2 / (1 + u**2)

plt.plot(wl, T_par / (T_par + T_cr), label="dtmmx")
plt.plot(wl, gooch_tarry, "--", label="Gooch–Tarry")
plt.xlabel("wavelength [nm]")
plt.ylabel("transmission, parallel polarizers")
plt.legend()
plt.show()