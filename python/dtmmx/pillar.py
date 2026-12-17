"""A liquid-crystal cell on a periodic array of pillars.

Geometry (one unit cell, repeated periodically by the FFT):

        top surface (planar or homeotropic anchoring)
    ┌───────────────────────────────────┐   z = 0
    │            liquid crystal          │
    │        ┌─────┐                     │   z = lc_thickness − pillar_height
    │        │pillar│   liquid crystal   │
    │        │     │                     │
    └────────┴─────┴─────────────────────┘   z = lc_thickness
         wafer / mirror (a half-space)

Lengths in nm. The light enters from the top.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import _core
from .sample import Imaging, Index, _at, director_to_epsilon


@dataclass
class PillarCell(Imaging):
    """Square array of cylindrical pillars under a liquid-crystal layer.

    pitch:          distance between pillar centres
    pillar_radius:  radius of a pillar
    pillar_height:  height of a pillar (from the wafer up)
    lc_thickness:   distance from the top surface to the wafer
    n_cells:        number of unit cells per side in the computed window
    pixels:         pixels per unit cell per side
    nz:             number of layers
    no, ne:         liquid-crystal indices (numbers or dispersion models)
    n_pillar:       pillar index (number or dispersion model)
    mirror:         index of the wafer/mirror half-space under the cell
                    (None: no mirror; the light is transmitted)
    top:            "homeotropic" or "planar" anchoring at the top surface
    planar_angle:   in-plane direction of planar anchoring (radians to x)
    director:       optional function director(x, y, z, cell) -> (..., 3), or an array
                    (nz, ny, nx, 3); if None, `default_director` is used
    """
    pitch: float
    pillar_radius: float
    pillar_height: float
    lc_thickness: float
    n_cells: int = 2
    pixels: int = 64
    nz: int = 20
    no: Index = 1.5
    ne: Index = 1.7
    n_pillar: Index = 1.46
    mirror: Optional[Index] = 0.055 + 3.32j
    top: str = "homeotropic"
    planar_angle: float = 0.0
    director: Optional[object] = None
    betamax: float = 0.9
    _grid: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.top not in ("homeotropic", "planar"):
            raise ValueError("top must be 'homeotropic' or 'planar'")
        if not 0 < self.pillar_radius < self.pitch / 2:
            raise ValueError("need 0 < pillar_radius < pitch / 2 (pillars must not touch)")
        if not 0 <= self.pillar_height < self.lc_thickness:
            raise ValueError("need 0 <= pillar_height < lc_thickness")

        # voxel centers; z = 0 at the top, increasing towards the wafer
        n = self.n_cells * self.pixels
        x = (np.arange(n) + 0.5) * self.pixelsize
        z = (np.arange(self.nz) + 0.5) * self.dz
        self._grid = dict(zip("zyx", np.meshgrid(z, x, x, indexing="ij")))

    # ---- geometry ----------------------------------------------------------

    @property
    def pixelsize(self):
        return self.pitch / self.pixels
    
    @property
    def dz(self):
        return self.lc_thickness / self.nz

    @property
    def shape(self):
        n = self.n_cells * self.pixels
        return (n, n)

    def _pillar_coords(self):
        """In-plane offset (dx, dy) from the nearest pillar centre, and its length."""
        g = self._grid
        # pillar centres at the middle of each unit cell
        dx = (g["x"] % self.pitch) - self.pitch / 2
        dy = (g["y"] % self.pitch) - self.pitch / 2
        return dx, dy, np.hypot(dx, dy)

    def pillar_mask(self):
        """True where a voxel is inside a pillar, shape (nz, ny, nx)."""
        _, _, r = self._pillar_coords()
        inside_circle = r < self.pillar_radius
        z = self._grid["z"]
        at_pillar_height = z > self.lc_thickness - self.pillar_height

        return inside_circle & at_pillar_height
    
    # ---- director --------------------------------------------------------------------

    def default_director(self):
        """A simple *illustrative* director field, not a relaxed equilibrium:
        the far-field director set by the top anchoring, tilted towards the pillar's
        surface normal (homeotropic anchoring on the pillar walls) within about one
        pillar radius of a pillar, fading out above the pillar top.
        For quantitative work, pass a relaxed director field from an LC simulation."""
        dx, dy, r = self._pillar_coords()
        z  = self._grid["z"]
        n0 = np.zeros(z.shape + (3, ))
        if self.top == "homeotropic":
            n0[..., 2] = 1.0
        else:
            n0[..., 0] = np.cos(self.planar_angle)
            n0[..., 1] = np.sin(self.planar_angle)
        # radial unit vector around the nearest pillar
        rr = np.where(r > 0, r, 1.0)
        radial = np.stack([dx / rr, dy / rr, np.zeros_like(r)], axis=-1)
        # weight: strongest at the pillar wall, decaying outwards and above the pillar top
        dist = np.clip(r - self.pillar_radius, 0, None)
        top_of_pillar = self.lc_thickness - self.pillar_height
        above = np.clip(top_of_pillar - z, 0, None)
        w = np.exp(-dist / self.pillar_radius) * np.exp(-above / self.pillar_radius)
        if self.pillar_height == 0:
            w = np.zeros_like(w) # no pillars -> no distortion
        d = n0 * (1 - w[..., None]) + radial * w[..., None]
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def director_field(self):
        """The director in every voxel, (nz, ny, nx, 3)."""
        if self.director is None:
            return self.default_director()
        if callable(self.director):
            g = self._grid
            return np.asarray(self.director(g["x"], g["y"], g["z"], self))
        d = np.asarray(self.director, dtype=float)
        if d.shape != (self.nz,) + self.shape + (3,):
            raise ValueError(f"director must have shape {(self.nz,) + self.shape + (3,)}, got {d.shape}")
        return d
    
    # --- optics -------------------------------------------------------------

    def epsilon(self, wavelength: float):
        """Dielectric tensor in every voxel at a wavelength, (nz, ny, nx, 3, 3)."""
        no, ne = _at(self.no, wavelength), _at(self.ne, wavelength)
        eps = director_to_epsilon(self.director_field(), no, ne)
        n_pillar = _at(self.n_pillar, wavelength)
        eps[self.pillar_mask()] = n_pillar**2 * np.eye(3) 
        return np.ascontiguousarray(eps)

    def output(self, field, wavelength: float, beta: float = 0.0, phi: float = 0.0):
        """Reflected field (with a mirror) or transmitted field (mirror=None)."""
        field = np.ascontiguousarray(field, dtype=complex)
        eps = self.epsilon(wavelength)
        if self.mirror is None:
            return _core.propagate_epsilon(field, self.pixelsize, wavelength, eps, self.dz,
                                           beta, phi, self.betamax)
        return _core.reflect_epsilon(field, self.pixelsize, wavelength, eps, self.dz, _at(self.mirror, wavelength), beta, phi, self.betamax)
 