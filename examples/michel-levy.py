import numpy as np
import matplotlib.pyplot as plt
import dtmmx

wl = np.linspace(380, 780, 81)                # 5 nm steps, the range of the CIE data
no, ne = 1.5, 1.6
d = np.linspace(1e-6, 15000, 600)             # LC thickness in nm
director = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0]])   # planar, 45° to the polarizer

# x-polarized light in, y-polarized out = crossed polarizers
spec = np.array([abs(dtmmx.stack_rt_director(no, director, no, ne, di, no, wl, 0.0, 0.0)[1][:, 1, 0])**2
                 for di in d])
rgb = dtmmx.spectrum_to_rgb(wl, spec)

fig, ax = plt.subplots(figsize=(9, 1.7))
ax.imshow(rgb[None], aspect="auto", extent=[0, 1500, 0, 1])
ax.set_yticks([])
ax.set_xlabel("retardation Δn·d [nm]")
plt.show()