"""Radial nematic droplet in an isotropic host, in the interactive viewer."""
import numpy as np

from dtmmx import FieldViewer, Sample, nematic_droplet

d, mask = nematic_droplet((40, 64, 64), 16, "radial")
sample = Sample(d, thickness=4000, pixelsize=100, no=1.5, ne=1.65, mask=mask, n_host=1.5)
FieldViewer(sample, np.linspace(400, 700, 12), na_condenser=0.1).show()
