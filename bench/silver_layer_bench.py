import numpy as np
import matplotlib.pyplot as plt
import dtmmx

n_ag = 0.055 + 3.32j                  # silver (approximate, ~550 nm)
no2, ne2 = 1.5**2 + 0j, 1.7**2 + 0j

# planar LC, 5 µm thick, director in the plane at 45° to x
lc = ([no2, no2, ne2], (0.0, np.pi / 2, np.pi / 4), 5000.0)
wl = np.linspace(450, 650, 1001)

R, _ = dtmmx.stack_rt(1.5, [lc], n_ag, wl, 0.0, 0.0)   # from glass, onto silver

plt.plot(wl, abs(R[:, 0, 0])**2, label="x-pol in → x-pol out")
plt.plot(wl, abs(R[:, 1, 0])**2, label="x-pol in → y-pol out")
plt.plot(wl, (abs(R[:, :, 0])**2).sum(1), "k--", label="total")
plt.xlabel("wavelength [nm]")
plt.ylabel("reflectance")
plt.legend()
plt.show()