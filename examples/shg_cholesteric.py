"""SHG of a twisted polar (ferroelectric-nematic-like) cell versus its twist."""
import matplotlib.pyplot as plt
import numpy as np

from dtmmx import shg_image, twisted

ne = lambda wl: 1.618 + 30933 / wl ** 2          # the dispersion used in dtmm2's example
no = lambda wl: 1.47
twists = np.linspace(0, 2 * np.pi, 41)
shg = [shg_image(twisted((100, 1, 1), t), 5000, 1064, no, ne, d33=5e-12, intensity=1e12)[0, 0]
       for t in twists]
plt.plot(np.degrees(twists), shg)
plt.xlabel("twist (deg)")
plt.ylabel("transmitted SH intensity (W/m²)")
plt.show()
