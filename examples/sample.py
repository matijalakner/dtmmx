import numpy as np
import matplotlib.pyplot as plt
import dtmmx
from dtmmx import Sample

n, d = 128, 150.0
x = (np.arange(n) - n / 2 + 0.5) * d
X, Y = np.meshgrid(x, x)
psi = 0.5 * np.arctan2(Y, X)                       # +1/2 defect
director = np.zeros((8, n, n, 3))
director[..., 0] = np.cos(psi)
director[..., 1] = np.sin(psi)

s = Sample(director, thickness=1500.0, pixelsize=d, no=1.5, ne=1.65, mirror=0.055 + 3.32j)
print(s)                                           # dataclass repr: all settings at a glance

wl = np.linspace(400, 700, 16)
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].imshow(s.image(wl), origin="lower");                axs[0].set_title("crossed")
axs[1].imshow(s.image(wl, analyzer=0.0), origin="lower");  axs[1].set_title("parallel")
plt.show()