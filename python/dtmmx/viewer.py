"""Interactive microscope viewer (like dtmm's field viewer).

The sample is computed once, for x- and y-polarized light, at every wavelength and
condenser direction. The optics is linear, so the output for any polarizer angle is a
sum of those two results, and the analyzer, focus and objective aperture act only on the
output fields. Moving a slider therefore costs a few FFTs, not a new simulation.

    v = FieldViewer(sample, np.linspace(400, 700, 16), na_condenser=0.2)
    v.show()                     # matplotlib window with sliders
    rgb = v.image(polarizer=0, analyzer=np.pi/2, focus=2000, na_objective=0.5)
"""
import numpy as np

from . import _core
from .microscope import illumination_directions, objective, tilted_wave


class FieldViewer:
    def __init__(self, sample, wavelengths, na_condenser=0.0, max_directions=13, n_medium=1.0):
        self.sample = sample
        self.wavelengths = np.atleast_1d(np.asarray(wavelengths, dtype=float))
        self.n_medium = n_medium
        # fields[k][d] = (output for x-polarized input, output for y-polarized input)
        self.fields = []
        for wl in self.wavelengths:
            dirs = illumination_directions(sample.shape, sample.pixelsize, wl, na_condenser, max_directions)
            inputs = [tilted_wave(sample.shape, sample.pixelsize, kx, ky, pol)
                      for _, _, kx, ky in dirs for pol in (0.0, np.pi / 2)]
            outs = sample.outputs(inputs, wl, [d for d in dirs for _ in (0, 1)])
            self.fields.append(list(zip(outs[0::2], outs[1::2])))

    def intensity(self, k, polarizer=0.0, analyzer=np.pi / 2, focus=0.0, na_objective=None):
        """Image (ny, nx) at wavelength index k."""
        a = np.array([np.cos(analyzer), np.sin(analyzer)])
        p = (np.cos(polarizer), np.sin(polarizer))
        total = np.zeros(self.sample.shape)
        for fx, fy in self.fields[k]:
            out = p[0] * fx + p[1] * fy
            out = objective(out, self.sample.pixelsize, self.wavelengths[k], na_objective, focus, self.n_medium)
            total += abs(a[0] * out[0] + a[1] * out[1]) ** 2
        return total / len(self.fields[k])

    def image(self, polarizer=0.0, analyzer=np.pi / 2, focus=0.0, na_objective=None, gain=1.0):
        """Colour image (ny, nx, 3), sRGB under D65 (a single wavelength gives grey)."""
        ny, nx = self.sample.shape
        spectra = np.stack([self.intensity(k, polarizer, analyzer, focus, na_objective).ravel()
                            for k in range(len(self.wavelengths))], axis=-1) * gain
        if len(self.wavelengths) == 1:
            g = np.clip(spectra.reshape(ny, nx), 0, 1)
            return np.repeat(g[..., None], 3, axis=-1)
        return _core.spectrum_to_rgb(self.wavelengths, spectra).reshape(ny, nx, 3)

    def show(self, polarizer=0.0, analyzer=90.0, focus=0.0, na_objective=0.9, gain=1.0):
        """Opens a matplotlib window with sliders (angles in degrees, focus in nm)."""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider

        fig = plt.figure(figsize=(6, 7))
        ax = fig.add_axes([0.1, 0.32, 0.8, 0.63])
        ax.set_xticks([])
        ax.set_yticks([])
        im = ax.imshow(self.image(np.radians(polarizer), np.radians(analyzer), focus, na_objective, gain))
        specs = [("polarizer", 0, 180, polarizer), ("analyzer", 0, 180, analyzer),
                 ("focus", -10_000, 10_000, focus), ("NA", 0.05, 0.95, na_objective),
                 ("gain", 0.1, 10.0, gain)]
        sliders = {}
        for i, (name, lo, hi, v) in enumerate(specs):
            sliders[name] = Slider(fig.add_axes([0.2, 0.22 - 0.045 * i, 0.6, 0.03]), name, lo, hi, valinit=v)

        def update(_):
            s = {k: w.val for k, w in sliders.items()}
            im.set_data(self.image(np.radians(s["polarizer"]), np.radians(s["analyzer"]),
                                   s["focus"], s["NA"], s["gain"]))
            fig.canvas.draw_idle()

        for w in sliders.values():
            w.on_changed(update)
        self._sliders = sliders          # keep the sliders alive, or they stop responding
        plt.show()
        return fig
