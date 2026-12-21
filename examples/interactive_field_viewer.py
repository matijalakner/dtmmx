import numpy as np
from dtmmx import FieldViewer, Sample, nematic_droplet

d, m = nematic_droplet((24, 64, 64), 24, "bipolar")
s = Sample(d, thickness=6000.0, pixelsize=100.0, mask=m, n_host=1.5)
v = FieldViewer(s, np.linspace(420, 680, 9), na_condenser=0.15)
v.show()