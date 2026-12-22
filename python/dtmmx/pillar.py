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
from typing import Callable, Optional

import numpy as np

from . import _core
from .sample import Imaging, Index, _at, director_to_epsilon, director_to_q, q_to_director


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
    n_in, n_out, npass: covers and multiple passes (see `Imaging`); with a mirror,
                    n_in = 1.5 and npass > 1 add the glass/LC/silver cavity
    planar_angle:   in-plane direction of planar anchoring (radians to x)
    director:       optional function director(x, y, z, cell) -> (..., 3), or an array
                    (nz, ny, nx, 3); if None, `default_director` is used
    frank:          elastic constants (K11, K22, K33) in pN for `relax`
                    (None: one elastic constant)
    anchoring_strength: Rapini–Papoulias W of the top surface and the wafer in J/m²
                    (None: strong anchoring); needs `frank`. Pillars stay strong.
    helix_pitch:    cholesteric pitch in nm (None: nematic). Positive: the twist grows
                    downwards (+z) in the right-handed (x, y, z) frame of the cell.
    electric_field: (Ex, Ey, Ez) in V/µm, uniform (the field of the electrodes, not
                    corrected for the LC's own dielectric response); needs `frank` and
    delta_eps:      the dielectric anisotropy ε∥ − ε⊥ (5CB ≈ +13)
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
    betamax_inside: float = 0.9
    n_in: Optional[Index] = None
    n_out: Optional[Index] = None
    npass: int = 1
    frank: Optional[tuple] = None
    anchoring_strength: Optional[float] = None
    helix_pitch: Optional[float] = None
    electric_field: Optional[tuple] = None
    delta_eps: float = 0.0
    _grid: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.top not in ("homeotropic", "planar"):
            raise ValueError("top must be 'homeotropic' or 'planar'")
        if not 0 < self.pillar_radius < self.pitch / 2:
            raise ValueError("need 0 < pillar_radius < pitch / 2 (pillars must not touch)")
        if not 0 <= self.pillar_height < self.lc_thickness:
            raise ValueError("need 0 <= pillar_height < lc_thickness")
        # voxel centres; z = 0 at the top, increasing towards the wafer
        n = self.n_cells * self.pixels
        x = (np.arange(n) + 0.5) * self.pixelsize
        z = (np.arange(self.nz) + 0.5) * self.dz
        self._grid = dict(zip("zyx", np.meshgrid(z, x, x, indexing="ij")))

    # --- geometry -----------------------------------------------------------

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
        return (r < self.pillar_radius) & (self._grid["z"] > self.lc_thickness - self.pillar_height)

    # --- director -----------------------------------------------------------

    def default_director(self):
        """A simple *illustrative* director field, not a relaxed equilibrium:
        the far-field director set by the top anchoring, tilted towards the pillar's
        surface normal (homeotropic anchoring on the pillar walls) within about one
        pillar radius of a pillar, fading out above the pillar top.
        For quantitative work, pass a relaxed director field from an LC simulation."""
        dx, dy, r = self._pillar_coords()
        z = self._grid["z"]
        n0 = np.zeros(z.shape + (3,))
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
            w = np.zeros_like(w)  # no pillars, no distortion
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

    # --- relaxation ---------------------------------------------------------

    def anchoring(self, wafer: str = "homeotropic"):
        """Fixed voxels and their directors: the top layer (top anchoring), the bottom
        layer (`wafer` anchoring: "homeotropic" or "planar" along `planar_angle`), and every
        pillar voxel (homeotropic: along the pillar's surface normal — radial on the side,
        z on the flat top)."""
        nz = self.nz
        ny, nx = self.shape
        fixed = np.zeros((nz, ny, nx), bool)
        d = np.zeros((nz, ny, nx, 3))
        planar = np.array([np.cos(self.planar_angle), np.sin(self.planar_angle), 0.0])
        zhat = np.array([0.0, 0.0, 1.0])
        fixed[0] = True
        d[0] = zhat if self.top == "homeotropic" else planar
        fixed[-1] = True
        d[-1] = zhat if wafer == "homeotropic" else planar
        # pillars: side walls radial, the top face (its highest layer) along z
        mask = self.pillar_mask()
        dx, dy, r = self._pillar_coords()
        rr = np.where(r > 0, r, 1.0)
        radial = np.stack([dx / rr, dy / rr, np.zeros_like(r)], axis=-1)
        radial[r == 0] = zhat
        top_layer = np.zeros_like(mask)
        if mask.any():
            first = np.argmax(mask.any(axis=(1, 2)))   # highest layer that contains pillar
            top_layer[first] = mask[first]
        d[mask] = radial[mask]
        d[top_layer] = zhat
        fixed |= mask
        return fixed, d

    def relax(self, steps: int = 20_000, xi: Optional[float] = None, wafer: str = "homeotropic",
              tol: float = 1e-7, chunk: int = 1000):
        """Relaxes the director with a Landau–de Gennes Q-tensor model (elastic constants
        `self.frank`, or one constant if None) from the current director as the starting
        guess. The pillars are anchored strongly; the top and the wafer strongly, or weakly
        if `anchoring_strength` is set. Stores the result in `self.director` and returns
        a dict with the number of steps and the last change.

        xi: elastic length in nm. The physical value (~10 nm) would need far smaller voxels
            and far more steps; by default it is the largest grid spacing, which gives the
            right director far from defects but cores that are too wide."""
        hz, h = self.dz, self.pixelsize
        xi = max(hz, h) if xi is None else xi
        a, b, c = -1.0, 1.0, 4.0
        s_eq = (b + np.sqrt(b * b - 24 * a * c)) / (4 * c)
        fixed, d_fixed = self.anchoring(wafer)
        d0 = self.director_field()
        d0[fixed] = d_fixed[fixed]
        q = np.ascontiguousarray(director_to_q(d0, s_eq))
        weak = {}
        if self.anchoring_strength is not None:
            weak = self._weak_anchoring(fixed, d_fixed, s_eq, xi)
        done, change = 0, np.inf
        while done < steps and change > tol:
            n = min(chunk, steps - done)
            q, change = _core.relax_q(q, fixed, (hz, h, h), xi, n, a, b, c, self.frank,
                                      q0=self._q0(), field=self._field(s_eq, xi), **weak)
            done += n
        director, order = q_to_director(q)
        self.director = director
        return {"steps": done, "change": change, "S_eq": s_eq, "S_min": float(order.min())}

    def extrapolation_length(self):
        """b = K/W in nm, with K the one-constant part 2S²L1 = (3K22 − K11 + K33)/3."""
        if self.frank is None:
            raise ValueError("weak anchoring needs the elastic constants in pN (frank=...), "
                             "because what matters is the extrapolation length b = K/W")
        k11, k22, k33 = self.frank
        k_ref = (3 * k22 - k11 + k33) / 3                       # pN
        return k_ref / self.anchoring_strength * 1e-3           # pN / (J/m²) = 1e-3 nm

    def _q0(self):
        return 0.0 if self.helix_pitch is None else 2 * np.pi / self.helix_pitch

    def _field(self, s_eq, xi):
        """(direction, c_E) for the Rust relaxation: c_E = 2·S·ξ²·ε0·Δε·E² / K_ref, with K_ref
        = 2S²L1 the energy scale of the model (see extrapolation_length)."""
        if self.electric_field is None or self.delta_eps == 0.0:
            return None
        e = np.asarray(self.electric_field, dtype=float) * 1e6          # V/m
        if not np.any(e):
            return None
        if self.frank is None:
            raise ValueError("an electric field needs the elastic constants in pN (frank=...)")
        k11, k22, k33 = self.frank
        k_ref = (3 * k22 - k11 + k33) / 3 * 1e-12                        # N
        eps0 = 8.8541878128e-12
        coupling = 2 * s_eq * (xi * 1e-9) ** 2 * eps0 * self.delta_eps * (e @ e) / k_ref
        return tuple(e / np.linalg.norm(e)), coupling

    def _weak_anchoring(self, fixed, d_fixed, s_eq, xi):
        """Unfixes the two plates (except pillar voxels) and pulls them towards their easy
        axes instead: rate = 2ξ²/(b·hz), see dtmmx_core::relax::Anchoring."""
        b = self.extrapolation_length()
        rate = np.zeros(fixed.shape)
        pillar = self.pillar_mask()
        for k in (0, -1):
            plate = ~pillar[k]
            fixed[k][plate] = False
            rate[k][plate] = 2 * xi ** 2 / (b * self.dz)
        easy = d_fixed.copy()
        easy[rate == 0] = (0.0, 0.0, 1.0)      # unused, but must not be a zero vector (NaN)
        q0 = np.ascontiguousarray(director_to_q(easy, s_eq))
        return {"anchor_q0": q0, "anchor_rate": rate}

    # --- optics -------------------------------------------------------------

    def epsilon(self, wavelength: float):
        """Dielectric tensor in every voxel at a wavelength, (nz, ny, nx, 3, 3)."""
        eps = director_to_epsilon(self.director_field(), _at(self.no, wavelength), _at(self.ne, wavelength))
        eps[self.pillar_mask()] = _at(self.n_pillar, wavelength) ** 2 * np.eye(3)
        return np.ascontiguousarray(eps)

