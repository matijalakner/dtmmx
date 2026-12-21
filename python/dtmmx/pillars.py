"""Arrays of micropillars in a nematic layer: geometry, anchoring and the elastic-dipole state.

    top medium        (water, air, cover glass)            top_material
    ------------------ top anchoring ---------------------  top_anchoring
    LC  |pillar|  LC  |pillar|  LC                          lc
        |      |      |      |   pillar walls and tops      pillar_anchoring
    ------------------ wafer anchoring -------------------  bottom_anchoring
    wafer                                                   substrate_material

A PillarArray holds many pillars on a hexagonal, square or custom lattice, a 2D grid for the
in-plane (top-view) director, and the elastic-dipole state: for every pillar the angular
position `theta` of its companion −1 defect, the pillar's signature and the occupancy (0, 1
or 2 defects).

Conventions: lengths in µm, angles from 12 o'clock clockwise ("clock angles"), a dipole points
from its defect to its pillar. Constructor angles (azimuth, pretilt) are in degrees.

Ported from the `material` package (pillar_cell.py) of the IJS pillar-cell project, after
Kara et al., Nat. Phys. 21, 1404 (2025) and Čopar & Kos, Soft Matter 20, 6894 (2024).
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from . import _core
from .materials import get_lc, get_material

TWO_PI = 2 * np.pi
#: constants of the elastic-dipole (XY) model; every PillarArray gets its own copy in `.xy`
#: U = J Σ_pairs (θi − θj)² − A Σ cos(m θ) − h Σ cos(θ − θflow)
XY_DEFAULTS = dict(
    A=0.5, J=1.0,                       # pinning to the m lattice directions, neighbour coupling
    dt=0.02, max_steps=20000, tol=1e-6, # Euler step, step limit, torque at which to stop
    flow_factor=1.5,                    # default flow h = flow_factor·m²·A (reversal needs h > m²A)
    jitter=0.05,                        # random kick (rad) before a flow is applied
    front_step_fraction=0.5,            # a sliding droplet's front advances this many pitches per stage
    steps_per_front=200,                # relaxation steps per stage
)


# ---------------------------------------------------------------------------
# angles
# ---------------------------------------------------------------------------

def wrap(a):
    """Angles wrapped into (−π, π]."""
    return np.pi - np.mod(np.pi - np.asarray(a), TWO_PI)


def clock_to_angle(hour):
    """Clock hour -> angle from 12 o'clock, clockwise (rad)."""
    return np.deg2rad(np.asarray(hour, dtype=float) * 30.0)


def angle_to_clock(theta):
    """Angle from 12 o'clock, clockwise -> clock hour in (0, 12]."""
    h = np.mod(np.rad2deg(np.asarray(theta)) / 30.0, 12.0)
    return np.where(np.isclose(h, 0.0) | np.isclose(h, 12.0), 12.0, h)


def clock_unit(theta):
    """Unit vector (x, y) pointing at the clock angle theta (12 o'clock = +y, 3 o'clock = +x)."""
    return np.stack([np.sin(theta), np.cos(theta)], axis=-1)


# ---------------------------------------------------------------------------
# anchoring
# ---------------------------------------------------------------------------

@dataclass
class Anchoring:
    """Anchoring of one surface.

    kind:     "homeotropic", "planar" (uniform, easy axis at `azimuth`) or "degenerate"
              (degenerate planar: any in-plane direction)
    azimuth:  easy axis in degrees from x (planar only)
    pretilt:  degrees; for planar kinds the tilt out of the surface, for homeotropic the
              tilt away from the normal
    strength: in-plane aligning strength of a uniformly planar surface in the 2D model
    """
    kind: str = "homeotropic"
    azimuth: float = 0.0
    pretilt: float = 0.0
    strength: float = 0.02

    KINDS = ("homeotropic", "planar", "degenerate")
    ALIASES = {
        "vertical": "homeotropic", 
        "uniform": "planar", 
        "rubbed": "planar",
        "planar_degenerate": "degenerate", 
        "degenerate_planar": "degenerate"
    }

    def __post_init__(self):
        kind = self.kind.lower()
        self.kind = self.ALIASES.get(kind, kind)
        if self.kind not in self.KINDS:
            raise ValueError(f"anchoring kind must be one of {self.KINDS}, not {kind!r}")

    @classmethod
    def parse(cls, x) -> "Anchoring":
        """An Anchoring, a kind ("planar"), or a dict of the fields."""
        if isinstance(x, Anchoring):
            return x
        if isinstance(x, str):
            return cls(kind=x)
        if isinstance(x, dict):
            return cls(**x)
        raise TypeError(f"cannot interpret {x!r} as anchoring")

    @property
    def is_planar(self) -> bool:
        return self.kind in ("planar", "degenerate")

    @property
    def tilt(self) -> float:
        """Tilt of the director out of the surface plane (rad)."""
        if self.kind == "homeotropic":
            return np.pi / 2 - np.deg2rad(self.pretilt)
        return np.deg2rad(self.pretilt)

    def describe(self) -> str:
        s = self.kind + (f"@{self.azimuth:g}°" if self.kind == "planar" else "")
        return s + (f", pretilt {self.pretilt:g}°" if self.pretilt else "")


# ---------------------------------------------------------------------------
# the pillar array
# ---------------------------------------------------------------------------

@dataclass
class PillarArray:
    """Nematic layer with an array of micropillars on a wafer.

    Geometry (µm): pillar_diameter, pillar_height, pitch, lattice ("hexagonal", "square"),
    n_cols, n_rows, positions (custom (N, 2) centres instead of a lattice), cell_thickness
    (LC thickness, default the pillar height; thicker leaves an LC layer above the pillars).
    Materials: lc, pillar_material, substrate_material, top_material (anything get_lc /
    get_material accept). Anchoring: pillar_anchoring, bottom_anchoring, top_anchoring.
    2D model: s0 (order parameter), xi (correlation length, default pitch/20), grid_step
    (default xi/1.5), margin (free border of a non-periodic array, default pitch/2),
    periodic (periodic box: needed for FFT optics without edge artefacts),
    defect_distance (pillar centre to defect, default radius + 0.3 gap),
    Ansatz: image_range (pitches within which a defect gets an image charge in a pillar),
    taper (r1, r2 in pitches: neutral clusters exact within r1, off beyond r2),
    spiral_regularization (weight keeping the spiral charges small).
    """
    pillar_diameter: float = 40.0
    pillar_height: float = 30.0
    pitch: float = 70.0
    lattice: str = "hexagonal"
    n_cols: int = 6
    n_rows: int = 6
    positions: Optional[Any] = None
    cell_thickness: Optional[float] = None
    lc: Any = "5CB"
    pillar_material: Any = "silicon"
    substrate_material: Any = "silicon"
    top_material: Any = "water"
    pillar_anchoring: Any = "homeotropic"
    bottom_anchoring: Any = "homeotropic"
    top_anchoring: Any = "degenerate"
    s0: float = 0.75
    xi: Optional[float] = None
    grid_step: Optional[float] = None
    margin: Optional[float] = None
    periodic: bool = False
    defect_distance: Optional[float] = None
    image_range: float = 1.6
    taper: tuple = (2.0, 3.5)
    spiral_regularization: float = 0.05

    def __post_init__(self):
        if self.positions is not None:
            if self.periodic:
                raise ValueError("periodic=True needs a hexagonal or square lattice")
            self.lattice = "custom"
            self.positions = np.asarray(self.positions, float).reshape(-1, 2)
        if self.lattice not in ("hexagonal", "square", "custom"):
            raise ValueError("lattice must be 'hexagonal', 'square' or 'custom'")
        if self.periodic and self.lattice == "hexagonal" and self.n_cols % 2:
            raise ValueError("a periodic hexagonal lattice needs an even n_cols")
        self.lc = get_lc(self.lc)
        self.pillar_material = get_material(self.pillar_material)
        self.substrate_material = get_material(self.substrate_material)
        self.top_material = get_material(self.top_material)
        self.pillar_anchoring = Anchoring.parse(self.pillar_anchoring)
        self.bottom_anchoring = Anchoring.parse(self.bottom_anchoring)
        self.top_anchoring = Anchoring.parse(self.top_anchoring)
        if self.cell_thickness is None:
            self.cell_thickness = self.pillar_height
        if self.xi is None:
            self.xi = 0.05 * self.pitch
        if self.grid_step is None:
            self.grid_step = self.xi / 1.5
        if self.margin is None:
            self.margin = 0.0 if self.periodic else 0.5 * self.pitch
        if self.defect_distance is None:
            self.defect_distance = self.radius + 0.3 * self.spacing
        n = self.n_pillars
        self.theta = np.zeros(n)
        self.signature = np.ones(n, dtype=int)
        self.occupancy = np.ones(n, dtype=int) if self.has_inplane else np.zeros(n, dtype=int)
        self.Q = None
        self.free_energy = None
        self.xy = dict(XY_DEFAULTS)
        self._layout()

    @classmethod
    def kara2025(cls, **kw) -> "PillarArray":
        """Kara et al., Nat. Phys. 21, 1404 (2025): 5CB in homeotropic (DMOAP) Si pillars,
        40 µm wide, 30 µm high, 70 µm pitch, hexagonal, on Si, with water on top."""
        base = dict(lc="5CB", pillar_material="silicon", substrate_material="silicon",
                    top_material="water", pillar_anchoring="homeotropic",
                    bottom_anchoring="homeotropic", top_anchoring="degenerate",
                    pillar_diameter=40.0, pillar_height=30.0, pitch=70.0, lattice="hexagonal")
        base.update(kw)
        return cls(**base)

    # ---------------------------------------------------------------- geometry
    @property
    def radius(self) -> float:
        return 0.5 * self.pillar_diameter

    @property
    def spacing(self) -> float:
        """Gap between neighbouring pillars."""
        return self.pitch - self.pillar_diameter

    @property
    def n_pillars(self) -> int:
        return len(self.positions) if self.lattice == "custom" else self.n_cols * self.n_rows

    @property
    def m_fold(self) -> int:
        """Number of neighbours: preferred dipole directions."""
        return 4 if self.lattice == "square" else 6

    @property
    def has_inplane(self) -> bool:
        """True if a planar surface gives the director an in-plane part."""
        return self.top_anchoring.is_planar or self.bottom_anchoring.is_planar

    @property
    def box(self):
        """(Lx, Ly) of the lattice in µm."""
        a = self.pitch
        if self.lattice == "hexagonal":
            return self.n_cols * a * np.sqrt(3) / 2, self.n_rows * a
        if self.lattice == "square":
            return self.n_cols * a, self.n_rows * a
        p = self.positions
        return np.ptp(p[:, 0]) + a, np.ptp(p[:, 1]) + a

    def _lattice_points(self):
        """Pillar centres relative to the first one."""
        a = self.pitch
        if self.lattice == "custom":
            return self.positions - self.positions.min(0)
        c, r = np.meshgrid(np.arange(self.n_cols), np.arange(self.n_rows), indexing="ij")
        c, r = c.ravel(), r.ravel()
        if self.lattice == "hexagonal":
            # columns sqrt(3)/2·a apart, every other column shifted up by a/2
            return np.stack([c * a * np.sqrt(3) / 2, r * a + (c % 2) * a / 2], -1)
        return np.stack([c * a, r * a], -1).astype(float)

    def _layout(self):
        """Pillar positions in grid coordinates and the grid points (x, y)."""
        p = self._lattice_points()
        h = self.grid_step
        if self.periodic:
            Lx, Ly = self.box
            nx, ny = max(int(round(Lx / h)), 8), max(int(round(Ly / h)), 8)
            hx, hy = Lx / nx, Ly / ny
            self._pos = p + np.array([0.5 * Lx / self.n_cols, 0.25 * self.pitch])
            self._x = (np.arange(nx) + 0.5) * hx
            self._y = (np.arange(ny) + 0.5) * hy
            self._L = np.array([Lx, Ly])
        else:
            self._pos = p + self.margin + self.radius
            Lx = self._pos[:, 0].max() + self.radius + self.margin
            Ly = self._pos[:, 1].max() + self.radius + self.margin
            self._x = np.arange(0, Lx + 1e-9, h)
            self._y = np.arange(0, Ly + 1e-9, h)
            hx = hy = h
            self._L = None
        self._hx, self._hy = hx, hy
        self._grid = None
        self._pairs = {}

    def _build_grid(self):
        """Pillar mask, nearest pillar and the angle of the wall normal on the grid (lazy)."""
        period = tuple(self._L) if self.periodic else None
        nearest, dx, dy = _core.nearest_center(self._x, self._y, self._pos, period)
        mask = np.hypot(dx, dy) <= self.radius
        wall_angle = np.arctan2(dy, dx)
        self._grid = (mask, nearest, wall_angle)

    @property
    def _mask(self):
        if self._grid is None:
            self._build_grid()
        return self._grid[0]

    @property
    def _nearest(self):
        if self._grid is None:
            self._build_grid()
        return self._grid[1]

    @property
    def _wall_angle(self):
        """Angle (from +x) of the direction from the nearest pillar's centre to each point."""
        if self._grid is None:
            self._build_grid()
        return self._grid[2]

    def pillar_positions(self) -> np.ndarray:
        """Pillar centres (N, 2) in µm."""
        return self._pos.copy()

    def grid(self):
        """x (nx,), y (ny,), pillar mask (ny, nx), index of the nearest pillar (ny, nx)."""
        return self._x, self._y, self._mask, self._nearest

    @property
    def shape(self):
        return (len(self._y), len(self._x))

    def _mi(self, dz):
        """Complex displacement reduced to the nearest periodic image."""
        if not self.periodic:
            return dz
        Lx, Ly = self._L
        return (dz.real - Lx * np.round(dz.real / Lx)) + 1j * (dz.imag - Ly * np.round(dz.imag / Ly))

    def neighbor_pairs(self, periodic: Optional[bool] = None) -> np.ndarray:
        """Nearest-neighbour pairs (M, 2), i < j, at distance pitch."""
        periodic = self.periodic if periodic is None else periodic
        if periodic not in self._pairs:
            self._pairs[periodic] = self._find_pairs(periodic)
        return self._pairs[periodic].copy()

    def _find_pairs(self, periodic):
        p = self._pos
        d = p[:, None, :] - p[None, :, :]
        if periodic and self.lattice != "custom":
            L = np.array(self.box)
            d -= L * np.round(d / L)
        dist = np.hypot(d[..., 0], d[..., 1])
        i, j = np.nonzero(np.triu(np.abs(dist - self.pitch) < 1e-3 * self.pitch, 1))
        return np.stack([i, j], -1)

    # ---------------------------------------------------------------- state
    def set_uniform(self, dipole_clock: float = 6.0, signature: int = 1):
        """Every dipole (defect -> pillar) points towards `dipole_clock`."""
        self.theta = np.full(self.n_pillars, float(wrap(clock_to_angle(dipole_clock) + np.pi)))
        self.signature = np.full(self.n_pillars, signature, dtype=int)
        self.occupancy = np.ones(self.n_pillars, dtype=int)
        return self

    def set_random(self, rng=None):
        """Random defect positions around the pillars."""
        self.theta = np.random.default_rng(rng).uniform(-np.pi, np.pi, self.n_pillars)
        return self

    def set_no_defects(self):
        """No companion defects (e.g. homeotropic top and bottom)."""
        self.occupancy = np.zeros(self.n_pillars, dtype=int)
        return self

    def dipole_angle(self):
        """Clock angle of each dipole: from the defect to the pillar."""
        return wrap(self.theta + np.pi)

    def dipole_clock(self):
        return angle_to_clock(self.dipole_angle())

    def orientation_index(self):
        """Which of the m_fold neighbour directions each dipole is closest to (0 = 12 o'clock)."""
        step = TWO_PI / self.m_fold
        return np.mod(np.round(self.dipole_angle() / step), self.m_fold).astype(int)

    def defect_positions(self):
        """Positions (K, 2) of the −1 defects and the index of their pillar (K,).
        A doubly occupied pillar has its second defect on the opposite side."""
        pos, owner = [], []
        for i in range(self.n_pillars):
            for k in range(int(self.occupancy[i])):
                pos.append(self._pos[i] + self.defect_distance * clock_unit(self.theta[i] + k * np.pi))
                owner.append(i)
        pos = np.array(pos).reshape(-1, 2)
        if self.periodic and len(pos):
            pos = np.mod(pos, self._L)
        return pos, np.array(owner, dtype=int)

    # ------------------------------------------------- anchoring in the 2D model
    @property
    def _wall_offset(self) -> float:
        """In-plane director on the pillar walls relative to the wall normal:
        0 radial (homeotropic walls), π/2 tangential (planar walls)."""
        return 0.0 if self.pillar_anchoring.kind == "homeotropic" else np.pi / 2

    def aligning_field(self):
        """(Hu, Hv): the aligning field on Q from uniformly planar top / bottom surfaces."""
        H = np.zeros(2)
        for a in (self.top_anchoring, self.bottom_anchoring):
            if a.kind == "planar":
                al = np.deg2rad(a.azimuth)
                H += a.strength * self.s0 * np.array([np.cos(2 * al), np.sin(2 * al)])
        return H

    # ------------------------------------------------- the Ansatz
    def _shifts(self):
        """Periodic images of the box needed to cover the taper (just 0 if not periodic)."""
        if not self.periodic:
            return np.zeros(1, complex)
        Lx, Ly = self._L
        mx = int(np.ceil(self.taper[1] * self.pitch / Lx))
        my = int(np.ceil(self.taper[1] * self.pitch / Ly))
        return np.array([a * Lx + 1j * b * Ly for a in range(-mx, mx + 1) for b in range(-my, my + 1)])

    def _sources(self, images=True):
        """Winding sources grouped into clusters, one per pillar (and per periodic image).

        Every pillar is a +1 source, every defect a −1 source owned by its pillar. With
        `images`, a defect within image_range pitches of a pillar gets a −1 image charge
        inside that pillar (at the inversion point R²/conj(dz)) and a +1 at its centre, so
        the field stays radial on the wall. Returns z, k, owner (cluster index), centres."""
        zp = self._pos @ np.array([1, 1j])
        zd, own = self.defect_positions()
        zd = zd @ np.array([1, 1j])
        if len(zd):                     # the defect next to its own pillar, not across the box
            zd = zp[own] + self._mi(zd - zp[own])
        z, k, owner = [zp, zd], [np.ones(len(zp)), -np.ones(len(zd))], [np.arange(len(zp)), own]
        if images and len(zd):
            R = self.radius
            dz = self._mi(zd[None, :] - zp[:, None])
            j, d = np.nonzero(np.abs(dz) < self.image_range * self.pitch)
            z += [zp[j] + R ** 2 / np.conj(dz[j, d]), zp[j]]
            k += [-np.ones(len(j)), np.ones(len(j))]
            owner += [own[d], own[d]]
        z, k, owner = np.concatenate(z), np.concatenate(k), np.concatenate(owner)
        S = self._shifts()
        if len(S) > 1:                  # periodic: explicit copies of every cluster
            n = self.n_pillars
            z = np.concatenate([z + s for s in S])
            k = np.tile(k, len(S))
            owner = np.concatenate([owner + t * n for t in range(len(S))])
            zp = np.concatenate([zp + s for s in S])
        return z, k, owner, zp

    def _phase(self, Z, phi0, images=True, mu=None):
        """The Ansatz phase at the complex points Z (any shape); mu: spiral charges per pillar."""
        zs, ks, owner, zc = self._sources(images)
        r1, r2 = self.taper[0] * self.pitch, self.taper[1] * self.pitch
        Z = np.asarray(Z, complex)
        mu_c = None if mu is None else np.tile(np.asarray(mu, float), len(zc) // len(mu))
        phi = _core.ansatz_phase(Z.ravel(), zs.astype(complex), ks.astype(float), owner.astype(np.int64),
                                 zc.astype(complex), float(phi0), r1, r2, mu_c, self.radius)
        return phi.reshape(Z.shape)

    def spiral_charges(self, phi0, images=True, n_circle=48):
        """Spiral charges μ of the pillars, so that on average around each pillar the director
        meets the wall anchoring with the pillar's signature. Least squares with Σμ = 0 and a
        small regularisation (spiral_regularization)."""
        zp = self._pos @ np.array([1, 1j])
        R, n = self.radius, len(zp)
        a = np.exp(1j * np.linspace(0, TWO_PI, n_circle, endpoint=False))
        Z = zp[:, None] + R * a[None, :]                      # n_circle points on every wall
        ph = self._phase(Z, phi0, images) - np.angle(Z - zp[:, None])
        psi = self._wall_offset + np.where(self.signature > 0, 0.0, np.pi)
        rhs = wrap(psi - np.angle(np.mean(np.exp(1j * ph), axis=1)))
        A = np.zeros((n, n))                                  # A[i, j]: mean of ln(|z - c_j|/R) on wall i
        for s in self._shifts():
            L = np.log(np.abs(Z[:, :, None] - (zp[None, None, :] + s)) / R).mean(1)
            if s == 0:
                np.fill_diagonal(L, 0.0)                      # ln(R/R) = 0 on its own wall
            A += L
        M = np.vstack([A, 10.0 * np.ones((1, n)), np.sqrt(self.spiral_regularization) * np.eye(n)])
        mu, *_ = np.linalg.lstsq(M, np.concatenate([rhs, [0.0], np.zeros(n)]), rcond=None)
        return mu

    def default_phi0(self):
        """Far-field director angle: the aligning field's easy axis if there are no defects,
        else the mean dipole direction."""
        H = self.aligning_field()
        if np.hypot(*H) > 0 and not np.any(self.occupancy):
            return 0.5 * np.arctan2(H[1], H[0])
        sel = self.occupancy > 0
        if np.any(sel):
            d = clock_unit(self.dipole_angle()[sel]).mean(0)
            if np.hypot(*d) > 1e-6:
                return np.arctan2(d[1], d[0])
        return 0.0

    def ansatz_director(self, phi0=None, images=True):
        """In-plane director angle (from +x) of the Ansatz on the grid, and the spiral charges."""
        phi0 = self.default_phi0() if phi0 is None else phi0
        Z = self._x[None, :] + 1j * self._y[:, None]
        mu = self.spiral_charges(phi0, images)
        return self._phase(Z, phi0, images, mu), mu

    # ------------------------------------------------- relaxation of the 2D director
    def relax_q(self, phi_init=None, mode="fixed", verbose=False):
        """Relax the in-plane director; the result is stored as the 2D Q tensor (u, v) = s·(cos 2φ, sin 2φ).

        mode "fixed": relaxation at fixed defect positions. The director is the Ansatz plus a
            smooth single-valued correction, so no defect is created, moved or split and the
            prescribed dipole state (positions, signatures, vacancies) is kept exactly. One-constant
            Frank energy, strong anchoring on the pillar walls, aligning field of uniformly planar
            surfaces. (The "relaxation from the idealised positions" of Kara et al. 2025.)
        mode "ldg": free 2D Landau–de Gennes relaxation (Lesson 44).
        """
        if not self.has_inplane:
            raise RuntimeError("no planar surface: the director is vertical, nothing to relax")
        if phi_init is None:
            phi_init, _ = self.ansatz_director()
        if mode == "fixed":
            return self._relax_fixed(phi_init, verbose)
        if mode == "ldg":
            raise NotImplementedError("the free Landau-de Gennes mode comes in Lesson 44")
        raise ValueError("mode must be 'fixed' or 'ldg'")

    def _relax_fixed(self, phi_a, verbose=False):
        mask = self._mask
        wall = self._wall_angle + self._wall_offset
        # on the pillars ψ makes φa + ψ equal the wall anchoring, mod π (a nematic)
        psi0 = np.where(mask, (wall - phi_a + np.pi / 2) % np.pi - np.pi / 2, 0.0)                          
        H = self.aligning_field()
        hmag = float(np.hypot(*H))
        alpha = 0.5 * np.arctan2(H[1], H[0]) if hmag > 0 else 0.0
        c2 = 4 * self.s0 ** 2
        r = _core.relax_fixed_phase(phi_a, mask, psi0, (self.xi / self._hx) ** 2, (self.xi / self._hy) ** 2,
                                    bool(self.periodic), c2, hmag * self.s0, alpha)
        psi = r["psi"]
        phi = np.where(mask, wall, phi_a + psi)
        # order parameter s0, reduced inside the defect cores (radius xi)
        s = np.full(self.shape, self.s0)
        if np.any(self.occupancy):
            Z = self._x[None, :] + 1j * self._y[:, None]
            for xd, yd in self.defect_positions()[0]:
                rr = np.abs(self._mi(Z - (xd + 1j * yd)))
                s = np.minimum(s, self.s0 * np.clip(rr / self.xi, 0, 1))
        s = np.where(mask, self.s0, s)
        # energy in the units of the Landau-de Gennes model: bulk at s0 + gradient + field
        free = ~mask
        E = (r["gradient_energy"] - self.s0 ** 4 * np.count_nonzero(free)
             - hmag * self.s0 * np.sum(np.cos(2 * (phi_a + psi - alpha))[free]))
        if verbose:
            print(f"fixed-topology relaxation: {r['newton_steps']} Newton step(s), "
                  f"{r['cg_iterations']} CG iterations, E = {E:.3f}")
        self.Q = (s * np.cos(2 * phi), s * np.sin(2 * phi))
        self.free_energy = E * self._hx * self._hy
        return self.Q

    def director_angle(self):
        """In-plane director angle (mod π) and scalar order s from Q."""
        if self.Q is None:
            raise RuntimeError("call relax_q() first")
        U, V = self.Q
        return 0.5 * np.arctan2(V, U), np.hypot(U, V)

    # ------------------------------------------------- the elastic-dipole (XY) model
    def _xy(self, name, value=None):
        return self.xy[name] if value is None else value

    def _flow_angles(self, flow):
        """Flow given as a clock hour, per-pillar clock angles or a function of the positions
        -> the angle every dipole is pulled towards (the defect sits upstream: + π)."""
        if callable(flow):
            fa = flow(self._pos)
        elif np.ndim(flow) == 0:
            fa = np.full(self.n_pillars, float(clock_to_angle(flow)))
        else:
            fa = np.asarray(flow, float)
        return fa + np.pi

    def xy_energy_and_torque(self, theta, A=None, J=None, h=0.0, theta_flow=None, pairs=None):
        """Energy U and torque −∂U/∂θ of the XY model (see XY_DEFAULTS)."""
        if pairs is None:
            pairs = self.neighbor_pairs()
        h = np.broadcast_to(np.asarray(h, float), (self.n_pillars,)).copy()
        flow = None if theta_flow is None or not np.any(h) else np.asarray(theta_flow, float)
        return _core.xy_energy_torque(np.asarray(theta, float), pairs.astype(np.int64), float(self.m_fold),
                                      float(self._xy("A", A)), float(self._xy("J", J)), h, flow)

    def xy_relax(self, A=None, J=None, h=0.0, flow=None, dt=None, max_steps=None, tol=None,
                 noise=0.0, periodic=None, rng=None):
        """Overdamped XY dynamics of the dipoles. flow: clock hour, per-pillar angles or a
        function of the positions; h: its strength (number or per pillar); dipoles prefer to
        point along the flow. noise > 0 adds thermal noise (seeded by rng)."""
        if periodic is None:
            periodic = self.lattice != "custom"
        pairs = self.neighbor_pairs(periodic).astype(np.int64)
        h = np.broadcast_to(np.asarray(h, float), (self.n_pillars,)).copy()
        th_flow = self._flow_angles(flow) if flow is not None and np.any(h) else None
        seed = int(np.random.default_rng(rng).integers(2 ** 63)) if noise else 0
        theta, steps = _core.xy_relax(self.theta.astype(float), pairs, float(self.m_fold),
                                      float(self._xy("A", A)), float(self._xy("J", J)), h, th_flow,
                                      float(self._xy("dt", dt)), int(self._xy("max_steps", max_steps)),
                                      float(self._xy("tol", tol)), float(noise), seed)
        self.theta = theta
        self.xy_steps = steps
        return self

    def _kick(self, jitter, rng):
        if jitter:
            self.theta = self.theta + np.random.default_rng(rng).normal(0, jitter, self.n_pillars)

    def erase(self, A=None, rng=None, **kw):
        """Heat to isotropic and cool back (N–I–N): random dipoles, then a quench."""
        self.set_random(rng)
        self.signature[:] = 1
        self.occupancy[:] = 1
        return self.xy_relax(A=A, **kw)

    def slide_droplet(self, towards_clock, h=None, A=None, jitter=None, front=True,
                      droplet_radius=None, front_step=None, steps_per_front=None, **kw):
        """A droplet (radius droplet_radius, default the lattice size) slides towards
        `towards_clock`; under it the flow aligns the dipoles. Turning a dipole sideways needs
        h > ~m·A, reversing it h > m²·A (default h = flow_factor·m²·A). Afterwards the flow
        stops and the lattice relaxes. front=False applies the flow everywhere at once."""
        A = self._xy("A", A)
        if h is None:
            h = self._xy("flow_factor") * self.m_fold ** 2 * A
        kw.setdefault("periodic", False)
        self._kick(self._xy("jitter", jitter), kw.get("rng"))
        if front:
            p = self._pos
            c0 = p.mean(0)
            L = np.ptp(p, axis=0).max() + self.pitch
            R = L if droplet_radius is None else droplet_radius
            step = self._xy("front_step_fraction") * self.pitch if front_step is None else front_step
            u = clock_unit(clock_to_angle(towards_clock))
            kw_f = {**kw, "max_steps": self._xy("steps_per_front", steps_per_front)}
            for t in np.arange(0.0, 2 * R + L + step, step):
                under = np.hypot(*(p - (c0 - u * (R + L / 2) + u * t)).T) < R
                if under.any():
                    self.xy_relax(A=A, h=h * under, flow=towards_clock, **kw_f)
        else:
            self.xy_relax(A=A, h=h, flow=towards_clock, **kw)
        return self.xy_relax(A=A, h=0.0, **kw)

    def radial_flow(self, center=None, outward=True, h=None, A=None, jitter=None, **kw):
        """Droplet impact (outward) or suction (inward) around `center` (µm, default the middle)."""
        A = self._xy("A", A)
        if h is None:
            h = self._xy("flow_factor") * self.m_fold ** 2 * A
        kw.setdefault("periodic", False)
        self._kick(self._xy("jitter", jitter), kw.get("rng"))
        c = self._pos.mean(0) if center is None else np.asarray(center)

        def f(p):
            d = p - c
            return np.arctan2(d[:, 0], d[:, 1]) + (0 if outward else np.pi)

        self.xy_relax(A=A, h=h, flow=f, **kw)
        return self.xy_relax(A=A, h=0.0, **kw)

    def orientation_histogram(self):
        """Clock hours of the m lattice directions and the fraction of dipoles along each."""
        idx = self.orientation_index()[self.occupancy > 0]
        counts = np.bincount(idx, minlength=self.m_fold)
        hours = angle_to_clock(np.arange(self.m_fold) * TWO_PI / self.m_fold)
        return hours, counts / max(counts.sum(), 1)

    def occupancy_fractions(self):
        c = np.bincount(self.occupancy, minlength=3)[:3]
        return dict(vacancy=c[0] / c.sum(), single=c[1] / c.sum(), double=c[2] / c.sum())

    def cluster_sizes(self, periodic=None):
        """Sizes of the domains of equally oriented neighbouring dipoles, largest first."""
        idx = self.orientation_index()
        parent = np.arange(self.n_pillars)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        if periodic is None:
            periodic = self.lattice != "custom"
        for i, j in self.neighbor_pairs(periodic):
            if idx[i] == idx[j]:
                parent[find(i)] = find(j)
        roots = np.array([find(i) for i in range(self.n_pillars)])
        c = np.bincount(roots)
        return np.sort(c[c > 0])[::-1]

    def summary(self) -> str:
        return "\n".join([
            f"PillarArray: {self.lattice} {self.n_pillars} pillars, d = {self.pillar_diameter:g} µm, "
            f"h = {self.pillar_height:g} µm, pitch = {self.pitch:g} µm, LC thickness "
            f"{self.cell_thickness:g} µm" + (", periodic" if self.periodic else ""),
            f"  LC: {self.lc.name}   pillars: {self.pillar_material.name}   wafer: "
            f"{self.substrate_material.name}   top: {self.top_material.name}",
            f"  anchoring - pillars: {self.pillar_anchoring.describe()}, wafer: "
            f"{self.bottom_anchoring.describe()}, top: {self.top_anchoring.describe()}",
            f"  grid {self.shape[1]} x {self.shape[0]}, step {self._hx:.3g} x {self._hy:.3g} µm, "
            f"xi = {self.xi:g} µm, in-plane field: {self.has_inplane}",
        ])

    def plot_lattice(self, ax=None, arrows=True):
        """Pillars (grey), defects (cyan) and dipole arrows (defect -> pillar)."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        for x, y in self._pos:
            ax.add_patch(Circle((x, y), self.radius, color="0.6"))
        d, owner = self.defect_positions()
        if len(d):
            ax.plot(d[:, 0], d[:, 1], "o", color="c", ms=4)
            if arrows:
                v = clock_unit(self.dipole_angle()[owner]) * 0.5 * self.radius
                ax.quiver(d[:, 0], d[:, 1], v[:, 0], v[:, 1], angles="xy", scale_units="xy",
                          scale=1, color="k", width=0.004)
        ax.set_xlim(self._x[0], self._x[-1])
        ax.set_ylim(self._y[0], self._y[-1])
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        return ax