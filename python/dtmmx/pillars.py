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
from .materials import get_lc, get_material, uniaxial_eigenvalues

TWO_PI = 2 * np.pi

#: constants of the elastic-dipole (XY) model; every PillarArray gets its own copy in `.xy`
#: U = J Σ_pairs (θi − θj)² − A Σ cos(m θ) − h Σ cos(θ − θflow)
XY_DEFAULTS = dict(
    A=0.5, J=1.0,                       # pinning to the m lattice directions, neighbour coupling
    dt=0.02, max_steps=20000, tol=1e-6,  # Euler step, step limit, torque at which to stop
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
    ALIASES = {"vertical": "homeotropic", "uniform": "planar", "rubbed": "planar",
               "planar_degenerate": "degenerate", "degenerate_planar": "degenerate"}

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
    defect_distance (pillar centre to defect, default radius + 0.3 gap).
    Ansatz: image_range (pitches within which a defect gets an image charge in a pillar),
    taper (r1, r2 in pitches: neutral clusters exact within r1, off beyond r2),
    spiral_regularization (weight keeping the spiral charges small).
    3D and optics: nz (layers through the LC), use_order (reduce the birefringence in the
    defect cores with the 2D order parameter).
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
    nz: int = 20
    use_order: bool = True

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
    def relax_q(self, phi_init=None, mode="fixed", pin_defects=0.0, max_iter=4000, verbose=False):
        """Relax the in-plane director; the result is stored as the 2D Q tensor (u, v) = s·(cos 2φ, sin 2φ).

        mode "fixed": relaxation at fixed defect positions. The director is the Ansatz plus a
            smooth single-valued correction, so no defect is created, moved or split and the
            prescribed dipole state (positions, signatures, vacancies) is kept exactly. One-constant
            Frank energy, strong anchoring on the pillar walls, aligning field of uniformly planar
            surfaces. (The "relaxation from the idealised positions" of Kara et al. 2025.)
        mode "ldg": free 2D Landau–de Gennes relaxation of Q (L-BFGS),
            F = s⁴ − 2 s0² s² − H·Q + ½ ξ² |∇Q|². Defects can move, split and nucleate; in 2D a
            −1 next to a pillar splits into two −1/2. pin_defects > 0 holds a disk (radius in ξ)
            fixed at each prescribed core.
        """
        if not self.has_inplane:
            raise RuntimeError("no planar surface: the director is vertical, nothing to relax")
        if phi_init is None:
            phi_init, _ = self.ansatz_director()
        if mode == "fixed":
            return self._relax_fixed(phi_init, verbose)
        if mode == "ldg":
            return self._relax_ldg(phi_init, pin_defects, max_iter, verbose)
        raise ValueError("mode must be 'fixed' or 'ldg'")

    def _relax_ldg(self, phi_init, pin_defects, max_iter, verbose):
        mask = self._mask
        U = self.s0 * np.cos(2 * phi_init)
        V = self.s0 * np.sin(2 * phi_init)
        fixed = mask.copy()
        if pin_defects and np.any(self.occupancy):
            Z = self._x[None, :] + 1j * self._y[:, None]
            rp = pin_defects * self.xi
            for xd, yd in self.defect_positions()[0]:
                r = np.abs(self._mi(Z - (xd + 1j * yd)))
                core = r <= rp
                U[core] *= r[core] / rp
                V[core] *= r[core] / rp
                fixed |= core
        wa = self._wall_angle + self._wall_offset
        U[mask] = self.s0 * np.cos(2 * wa[mask])
        V[mask] = self.s0 * np.sin(2 * wa[mask])
        Hu, Hv = self.aligning_field()
        r = _core.relax_ldg_q(U, V, ~fixed, ~mask, (self.xi / self._hx) ** 2, (self.xi / self._hy) ** 2,
                              bool(self.periodic), self.s0 ** 2, float(Hu), float(Hv), max_iter)
        if verbose:
            state = "converged" if r["converged"] else "not converged"
            print(f"Landau-de Gennes relaxation: {r['iterations']} L-BFGS iterations ({state}), "
                  f"E = {r['energy']:.3f}")
        self.Q = (r["u"], r["v"])
        self.free_energy = r["energy"] * self._hx * self._hy
        return self.Q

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

    # ------------------------------------------------- defects and dipoles
    def _dilate(self, m):
        """m grown by one grid step in x and y (4 neighbours), not wrapping around the box."""
        out = m.copy()
        out[1:, :] |= m[:-1, :]
        out[:-1, :] |= m[1:, :]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
        return out

    @staticmethod
    def _clusters(w):
        """Connected groups (8 neighbours, not wrapping) of the nonzero entries of w:
        a list of (rows, cols) index arrays, ordered by their first entry in row-major order."""
        iy, ix = np.nonzero(w)
        label = -np.ones(w.shape, int)
        groups = []
        for start in zip(iy, ix):
            if label[start] >= 0:
                continue
            g = len(groups)
            label[start] = g
            stack, members = [start], []
            while stack:
                i, j = stack.pop()
                members.append((i, j))
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        a, b = i + di, j + dj
                        if 0 <= a < w.shape[0] and 0 <= b < w.shape[1] and w[a, b] and label[a, b] < 0:
                            label[a, b] = g
                            stack.append((a, b))
            rows, cols = np.array(members).T
            groups.append((rows, cols))
        return groups

    def find_defects(self, merge=1.0):
        """Topological defects of Q: an array (K, 3) of x, y and charge.

        The winding of the director around every grid plaquette is summed (±1/2 per
        plaquette); plaquettes touching a pillar are ignored; connected plaquettes form one
        defect. Cores closer than merge·ξ are merged (a −1 core can show up as two adjacent
        −1/2 plaquettes); merge = 0 or None returns the raw clusters."""
        U, V = self.Q
        chi = np.arctan2(V, U)                    # = 2φ: the plaquette sum is twice the charge
        if self.periodic:
            c00, c01 = chi, np.roll(chi, -1, 1)
            c11, c10 = np.roll(c01, -1, 0), np.roll(chi, -1, 0)
            m = self._dilate(self._mask)
            bad = m | np.roll(m, -1, 1) | np.roll(m, -1, 0) | np.roll(np.roll(m, -1, 0), -1, 1)
            xc, yc = self._x + 0.5 * self._hx, self._y + 0.5 * self._hy
        else:
            c00, c01, c11, c10 = chi[:-1, :-1], chi[:-1, 1:], chi[1:, 1:], chi[1:, :-1]
            m = self._dilate(self._mask)
            bad = m[:-1, :-1] | m[1:, 1:] | m[1:, :-1] | m[:-1, 1:]
            xc, yc = 0.5 * (self._x[1:] + self._x[:-1]), 0.5 * (self._y[1:] + self._y[:-1])
        w = np.round((wrap(c01 - c00) + wrap(c11 - c01) + wrap(c10 - c11) + wrap(c00 - c10)) / TWO_PI).astype(int)
        w[bad] = 0
        out = []
        for iy, ix in self._clusters(w != 0):
            q = w[iy, ix].sum() / 2
            if q != 0:
                out.append([xc[ix].mean(), yc[iy].mean(), q])
        out = np.array(out).reshape(-1, 3)
        if merge and len(out) > 1:
            z = out[:, 0] + 1j * out[:, 1]
            dist = np.abs(self._mi(z[:, None] - z[None, :]))
            lab = np.arange(len(out))
            for i in range(len(out)):              # union of cores closer than merge·ξ
                for j in np.nonzero(dist[i] < merge * self.xi)[0]:
                    a, b = lab[i], lab[j]
                    if a != b:
                        lab[lab == b] = a
            merged = []
            for g in np.unique(lab):
                sel = lab == g
                wq = np.abs(out[sel, 2])
                zz = z[sel][0] + np.sum(wq * self._mi(z[sel] - z[sel][0])) / wq.sum()
                merged.append([zz.real, zz.imag, out[sel, 2].sum()])
            out = np.array([d for d in merged if d[2] != 0]).reshape(-1, 3)
        return out

    def measure_dipoles(self, max_distance=None, update=True):
        """Read the dipole state back from the relaxed field: (theta, occupancy).

        Every defect is given to its nearest pillar (if closer than max_distance); a pillar's
        occupancy is minus the net charge around it; theta is the clock angle of the most
        negative defect next to it (the nearest one on ties), so a −1 that split into two −1/2
        shows up at one −1/2, not at a misleading average. update=True stores the result."""
        if max_distance is None:
            max_distance = 0.5 * self.pitch + 0.25 * self.spacing
        zp = self._pos @ np.array([1, 1j])
        net = np.zeros(self.n_pillars)
        best = [None] * self.n_pillars
        for xd, yd, q in self.find_defects():
            dz = self._mi((xd + 1j * yd) - zp)
            i = int(np.argmin(np.abs(dz)))
            if abs(dz[i]) > max_distance:
                continue
            net[i] += q
            if q < 0:
                key = (q, abs(dz[i]))               # most negative first, then nearest
                if best[i] is None or key < best[i][0]:
                    best[i] = (key, dz[i])
        occ = np.clip(np.rint(-net), 0, None).astype(int)
        theta = np.full(self.n_pillars, np.nan)
        for i, b in enumerate(best):
            if b is not None and occ[i] > 0:
                theta[i] = np.arctan2(b[1].real, b[1].imag)   # clock angle: from +y, clockwise
        if update:
            ok = ~np.isnan(theta)
            self.theta[ok] = theta[ok]
            self.occupancy = np.minimum(occ, 2)
        return theta, occ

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

    # ------------------------------------------------- 3D director
    def _azimuth_2d(self):
        """In-plane azimuth (rad) and order S (0..1) on the grid."""
        if not self.has_inplane:
            return np.zeros(self.shape), np.ones(self.shape)
        if self.Q is None:
            self.relax_q()
        phi, s = self.director_angle()
        return phi, np.clip(s / self.s0, 0.0, 1.0)

    def _twist(self):
        """Twist between two uniformly planar surfaces (rad, reduced into [−π/2, π/2))."""
        t, b = self.top_anchoring, self.bottom_anchoring
        if t.kind == "planar" and b.kind == "planar":
            tw = np.deg2rad(t.azimuth - b.azimuth)
            return (tw + np.pi / 2) % np.pi - np.pi / 2
        return 0.0

    def _bilinear(self, F, X, Y):
        """F (ny, nx) on the relaxation grid, interpolated bilinearly at the points (X, Y);
        periodic: wrapping around the box, else clamped to the edge values."""
        ny, nx = F.shape
        ci = (Y - self._y[0]) / self._hy
        cj = (X - self._x[0]) / self._hx
        if not self.periodic:
            ci, cj = np.clip(ci, 0, ny - 1), np.clip(cj, 0, nx - 1)
        i0, j0 = np.floor(ci).astype(int), np.floor(cj).astype(int)
        fi, fj = ci - i0, cj - j0
        if self.periodic:
            i0, j0 = i0 % ny, j0 % nx
            i1, j1 = (i0 + 1) % ny, (j0 + 1) % nx
        else:
            i1, j1 = np.minimum(i0 + 1, ny - 1), np.minimum(j0 + 1, nx - 1)
        return ((1 - fi) * (1 - fj) * F[i0, j0] + (1 - fi) * fj * F[i0, j1]
                + fi * (1 - fj) * F[i1, j0] + fi * fj * F[i1, j1])

    def sample(self, pixelsize=None, region=None):
        """In-plane fields on an output grid: x (NX,), y (NY,), pillar mask, azimuth, order S.

        pixelsize: nm (default: the relaxation grid step); the Q tensor is interpolated
        bilinearly, the pillar mask is recomputed exactly. region: (x0, x1, y0, y1) in µm."""
        if pixelsize is None and region is None:
            phi, S = self._azimuth_2d()
            return self._x, self._y, self._mask, phi, S
        h = self._hx if pixelsize is None else pixelsize * 1e-3
        if region is None:
            if self.periodic:
                region = (0.0, self._L[0], 0.0, self._L[1])
            else:
                region = (self._x[0], self._x[-1], self._y[0], self._y[-1])
        x0, x1, y0, y1 = region
        x = x0 + (np.arange(max(int(round((x1 - x0) / h)), 1)) + 0.5) * h
        y = y0 + (np.arange(max(int(round((y1 - y0) / h)), 1)) + 0.5) * h
        period = tuple(self._L) if self.periodic else None
        _, dx, dy = _core.nearest_center(x, y, self._pos, period)
        mask = np.hypot(dx, dy) <= self.radius
        X, Y = np.meshgrid(x, y)
        if not self.has_inplane:
            return x, y, mask, np.zeros(X.shape), np.ones(X.shape)
        if self.Q is None:
            self.relax_q()
        U, V = self._bilinear(self.Q[0], X, Y), self._bilinear(self.Q[1], X, Y)
        return x, y, mask, 0.5 * np.arctan2(V, U), np.clip(np.hypot(U, V) / self.s0, 0, 1)

    def director_3d(self, nz=None, pixelsize=None, region=None):
        """Director on a (NZ, NY, NX) grid, layer 0 at the wafer: (n (NZ, NY, NX, 3) unit
        vectors (0 in the pillars), S (NY, NX), LC mask, pillar mask).

        The in-plane azimuth is the relaxed 2D field (plus a linear twist between two
        uniformly planar surfaces); the tilt goes linearly from the bottom to the top
        anchoring, and above the pillars from the pillar-top anchoring to the top."""
        nz = self.nz if nz is None else nz
        d, hp = self.cell_thickness, min(self.pillar_height, self.cell_thickness)
        zc = (np.arange(nz) + 0.5) / nz * d
        _, _, mask, phi, S = self.sample(pixelsize, region)
        pillar3 = mask[None] & (zc[:, None, None] < hp)
        lc3 = ~pillar3
        tb, tt, tp = self.bottom_anchoring.tilt, self.top_anchoring.tilt, self.pillar_anchoring.tilt
        tilt_free = tb + (tt - tb) * zc / d
        if d > hp:
            tilt_top = tp + (tt - tp) * np.clip((zc - hp) / (d - hp), 0, 1)
        else:
            tilt_top = np.full(nz, tt)
        tilt = np.where(mask[None], tilt_top[:, None, None], tilt_free[:, None, None])
        az = phi[None] + self._twist() * (zc / d - 0.5)[:, None, None]
        if not self.has_inplane:
            az = np.zeros_like(az) + np.deg2rad(self.top_anchoring.azimuth)
        n = np.stack([np.cos(tilt) * np.cos(az), np.cos(tilt) * np.sin(az),
                      np.sin(tilt) * np.ones_like(az)], -1)
        n[pillar3] = 0.0
        return n, S, lc3, pillar3

    @staticmethod
    def to_frame(n, *masks, light_from="top"):
        """Into the frame the optics works in, layer 0 = the first layer the light meets.
        Light from the top: the sample is turned by 180° about x (y → −y, z → −z), which
        keeps the frame right-handed (a plain z-flip would mirror twisted structures)."""
        if light_from == "bottom":
            return (n, *masks)
        if light_from != "top":
            raise ValueError("light_from must be 'top' or 'bottom'")
        n = n[::-1, ::-1].copy()
        n[..., 1] *= -1
        n[..., 2] *= -1
        return (n, *(m[::-1, ::-1].copy() for m in masks))

    def epsilon_3d(self, wavelength, nz=None, pixelsize=None, region=None, light_from="top",
                   pillar_eps=None):
        """Dielectric tensor (NZ, NY, NX, 3, 3) of the LC layer with the pillars, in the
        propagation frame (see to_frame), and the pillar mask in that frame.

        LC: ε = e1·I + (e3 − e1)·n⊗n with the eigenvalues of uniaxial_eigenvalues at the 2D
        order S (if use_order). Pillars: the pillar material, or `pillar_eps` instead."""
        n3, S, lc3, pillar3 = self.director_3d(nz, pixelsize, region)
        n3, lc3, pillar3 = self.to_frame(n3, lc3, pillar3, light_from=light_from)
        if light_from == "top":
            S = S[::-1]
        S3 = np.broadcast_to(S if self.use_order else np.ones_like(S), lc3.shape)
        ev = uniaxial_eigenvalues(S3, self.lc.n_o(wavelength) ** 2, self.lc.n_e(wavelength) ** 2)
        e1, e3 = ev[..., 0], ev[..., 2]
        eps = np.einsum("...i,...j->...ij", n3, n3) * (e3 - e1)[..., None, None] + \
            e1[..., None, None] * np.eye(3)
        ep = self.pillar_material.eps(wavelength) if pillar_eps is None else pillar_eps
        eps = eps.astype(complex)
        eps[pillar3] = ep * np.eye(3)
        return eps, pillar3

    # ------------------------------------------------- optics
    def pom_image(self, wavelengths=(610, 550, 465), mode="auto", polarizer=0.0, analyzer=90.0, nz=30):
        """Fast polarizing-microscope image (NY, NX, n_wavelengths), top view, angles in degrees.

        Extended Jones calculus per pixel column (no diffraction, no multiple reflections):
        reflection = Jᵀ·r·J with r the Fresnel coefficient at the wafer (LC column) or at
        the pillar top; transmission = Jᵀ. mode: "reflection", "transmission" or "auto"
        (reflection if the wafer absorbs). For quantitative images use optics()."""
        if mode == "auto":
            mode = "reflection" if self.substrate_material.is_absorbing(np.atleast_1d(wavelengths)[0]) \
                else "transmission"
        n3, S, lc3, pillar3 = self.director_3d(nz)
        dz = self.cell_thickness / nz
        Pv = np.array([np.cos(np.deg2rad(polarizer)), np.sin(np.deg2rad(polarizer))])
        Av = np.array([np.cos(np.deg2rad(analyzer)), np.sin(np.deg2rad(analyzer))])
        tilt = np.arcsin(np.clip(n3[..., 2], -1, 1))
        az = np.arctan2(n3[..., 1], n3[..., 0])
        out = []
        for lam in np.atleast_1d(wavelengths):
            ev = uniaxial_eigenvalues(S, np.real(self.lc.n_o(lam)) ** 2, np.real(self.lc.n_e(lam)) ** 2)
            no, ne = np.sqrt(ev[..., 0]), np.sqrt(ev[..., 2])
            k0 = 2 * np.pi / (lam * 1e-3)
            J = np.broadcast_to(np.eye(2, dtype=complex), self.shape + (2, 2)).copy()
            for k in range(nz):
                c, s = np.cos(az[k]), np.sin(az[k])
                neff = no * ne / np.sqrt(ne ** 2 * np.sin(tilt[k]) ** 2 + no ** 2 * np.cos(tilt[k]) ** 2)
                pe = np.where(lc3[k], np.exp(1j * k0 * dz * (neff - no)), 1.0)
                a = c * c * pe + s * s
                b = c * s * (pe - 1)
                d = s * s * pe + c * c
                Jk = np.stack([np.stack([a, b], -1), np.stack([b, d], -1)], -2)
                J = Jk @ J
            if mode == "reflection":
                n_lc = np.real(self.lc.n_o(lam))
                ns = self.substrate_material.n(lam)
                r_lc = (n_lc - ns) / (n_lc + ns)
                nt = np.real(self.top_material.n(lam))
                npil = self.pillar_material.n(lam)
                top_pillar = self._mask & (self.pillar_height >= self.cell_thickness)
                r = np.where(top_pillar, (nt - npil) / (nt + npil), r_lc)
                if self.pillar_height < self.cell_thickness:
                    r = np.where(self._mask, (n_lc - npil) / (n_lc + npil), r)
                M = J @ np.swapaxes(J, -1, -2) * r[..., None, None]
            elif mode == "transmission":
                M = np.swapaxes(J, -1, -2)
            else:
                raise ValueError("mode must be 'reflection' or 'transmission'")
            out.append(np.abs(np.einsum("i,...ij,j->...", Av, M, Pv)) ** 2)
        return np.stack(out, -1)

    def column_layers(self, ix, iy, wavelength=550.0, nz=40, pixelsize=None, region=None):
        """The pixel column (ix, iy) (sample grid, top view) as layers for dtmmx.stack_rt,
        in the order the light meets them, plus the indices of the top medium and the wafer.
        Each layer: ([e1, e2, e3], (psi, theta, phi), thickness in nm)."""
        n3, S, lc3, _ = self.director_3d(nz, pixelsize, region)
        n3, lc3 = self.to_frame(n3, lc3)
        row = n3.shape[1] - 1 - iy                         # the propagation frame has y' = −y
        s = S[iy, ix] if self.use_order else 1.0
        ev = uniaxial_eigenvalues(s, self.lc.n_o(wavelength) ** 2, self.lc.n_e(wavelength) ** 2)
        ep = complex(self.pillar_material.eps(wavelength))
        dz = self.cell_thickness * 1e3 / n3.shape[0]
        layers = []
        for nvec, is_lc in zip(n3[:, row, ix], lc3[:, row, ix]):
            if is_lc:
                angles = (0.0, float(np.arccos(np.clip(nvec[2], -1, 1))), float(np.arctan2(nvec[1], nvec[0])))
                layers.append(([complex(e) for e in ev], angles, dz))
            else:
                layers.append(([ep, ep, ep], (0.0, 0.0, 0.0), dz))
        return layers, complex(self.top_material.n(wavelength)), complex(self.substrate_material.n(wavelength))

    def column_response(self, ix, iy, wavelength=550.0, polarizer=0.0, analyzer=90.0, nz=40, **kw):
        """Exact Berreman 4×4 response of one pixel column (no diffraction), light from the
        top: dict(R, T, r, t). Angles in degrees in the top view; analyzer=None gives the
        total R and T. r, t: Jones matrices in the propagation frame (x, y' = −y)."""
        layers, n_top, n_wafer = self.column_layers(ix, iy, wavelength, nz, **kw)
        R, T = _core.stack_rt(n_top, layers, n_wafer, np.array([float(wavelength)]), 0.0, 0.0)
        r, t = R[0], T[0]
        to_frame = np.array([1.0, -1.0])
        P = to_frame * [np.cos(np.radians(polarizer)), np.sin(np.radians(polarizer))]
        Er, Et = r @ P, t @ P
        if analyzer is None:
            return dict(R=float(np.sum(abs(Er) ** 2)), T=float(np.sum(abs(Et) ** 2)), r=r, t=t)
        A = to_frame * [np.cos(np.radians(analyzer)), np.sin(np.radians(analyzer))]
        return dict(R=float(abs(A @ Er) ** 2), T=float(abs(A @ Et) ** 2), r=r, t=t)

    def periodic_unit(self):
        """The smallest rectangle (x0, x1, y0, y1) in µm that repeats in a periodic array:
        two pillars of the hexagonal lattice, one of the square one. Valid when every pillar
        has the same dipole state (e.g. after set_uniform)."""
        if not self.periodic:
            raise ValueError("only a periodic array repeats")
        if self.lattice == "square":
            return (0.0, self.pitch, 0.0, self.pitch)
        return (0.0, np.sqrt(3) * self.pitch, 0.0, self.pitch)

    def optics(self, pixelsize=500.0, region=None, nz=None, **kw):
        """The array as a dtmmx sample for the diffractive microscope (reflection off the
        wafer, light from the top): a PillarOptics, with intensity, image, FieldViewer, ...
        region defaults to periodic_unit() for a periodic array."""
        if region is None and self.periodic:
            region = self.periodic_unit()
        return PillarOptics(self, nz=self.nz if nz is None else nz, pixelsize=pixelsize, region=region, **kw)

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

    # ------------------------------------------------- plotting
    COLORS6 = ["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#1f77b4", "#9467bd"]

    def plot_lattice(self, ax=None, arrows=True):
        """Pillars coloured by their dipole orientation (white: vacancy), with dipole arrows."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        idx = self.orientation_index()
        cols = self.COLORS6 if self.m_fold == 6 else [self.COLORS6[k] for k in (0, 2, 3, 5)]
        for i, (x, y) in enumerate(self._pos):
            fc = "white" if self.occupancy[i] == 0 else cols[idx[i]]
            ax.add_patch(Circle((x, y), self.radius, fc=fc, ec="k", lw=0.5))
        if arrows and np.any(self.occupancy):
            ok = self.occupancy > 0
            d = clock_unit(self.dipole_angle()) * 0.8 * self.radius
            p = self._pos
            ax.quiver(p[ok, 0] - d[ok, 0] / 2, p[ok, 1] - d[ok, 1] / 2, d[ok, 0], d[ok, 1],
                      angles="xy", scale_units="xy", scale=1, width=0.004)
        ax.set_aspect("equal")
        ax.autoscale_view()
        return ax

    def plot_director(self, ax=None, every=4, image=None, show_defects=True):
        """Director lines over a quick polarizing-microscope image (default: pom_image())."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        x, y = self._x, self._y
        img = self.pom_image() if image is None else image
        ax.imshow(img / max(img.max(), 1e-12), origin="lower", interpolation="nearest",
                  extent=(x[0] - self._hx / 2, x[-1] + self._hx / 2,
                          y[0] - self._hy / 2, y[-1] + self._hy / 2))
        if self.has_inplane and self.Q is not None:
            phi, _ = self.director_angle()
            X, Y = np.meshgrid(x, y)
            sl = (slice(None, None, every), slice(None, None, every))
            m = ~self._mask[sl]
            ax.quiver(X[sl][m], Y[sl][m], np.cos(phi[sl][m]), np.sin(phi[sl][m]),
                      headwidth=0, headlength=0, headaxislength=0, pivot="middle", color="w",
                      width=0.002, scale=1.2 / (every * self._hx), scale_units="xy")
            if show_defects:
                dfs = self.find_defects()
                for q, c in ((-1, "c"), (-0.5, "y"), (0.5, "m"), (1, "m")):
                    sel = dfs[dfs[:, 2] == q]
                    ax.plot(sel[:, 0], sel[:, 1], "o", ms=4, mfc=c, mec="k", ls="")
        ax.set_aspect("equal")
        ax.set(xlabel="x (µm)", ylabel="y (µm)")
        return ax

# ---------------------------------------------------------------------------
# the array as a dtmmx sample
# ---------------------------------------------------------------------------

from dataclasses import field as _field  # noqa: E402

from .sample import Imaging  # noqa: E402


@dataclass
class PillarOptics(Imaging):
    """A PillarArray as a dtmmx sample: light from the top through the top medium (the cover
    `n_in`, with `npass` passes), the LC and the pillars as the inhomogeneous layer, the
    wafer as a semi-infinite mirror. Images come out in the propagation frame (y' = −y):
    use `view` (top view, angles in degrees) or `to_sample_frame`.

    pillars:   "material": the pillars' own index; "black": an absorbing medium with the
               LC's average index (n_avg + i·black_k), the stand-in for strongly absorbing
               pillars when the reference medium is the layer average
    reference: medium of the split-step diffraction in every layer and of the interfaces:
               "lc" (average over the LC voxels only, the right choice next to high-index
               pillars) or "mean" (the plain layer average, as dtmm)
    cover:     False: no interface to the top medium and a single pass
    """
    array: Any = None
    nz: int = 20
    pixelsize: float = 500.0
    region: Optional[tuple] = None
    pillars: str = "material"
    black_k: float = 0.2
    reference: str = "lc"
    cover: bool = True
    npass: int = 3
    betamax: float = 0.9
    betamax_inside: float = 0.9
    n_out: Optional[complex] = None
    _cache: dict = _field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.pillars not in ("material", "black"):
            raise ValueError("pillars must be 'material' or 'black'")
        if self.reference not in ("lc", "mean"):
            raise ValueError("reference must be 'lc' or 'mean'")
        _, _, mask, _, _ = self.array.sample(self.pixelsize, self.region)
        self._shape = mask.shape
        if not self.cover:
            self.npass = 1

    @property
    def shape(self):
        return self._shape

    @property
    def dz(self):
        return self.array.cell_thickness * 1e3 / self.nz      # nm

    @property
    def mirror(self):
        return lambda wl: complex(self.array.substrate_material.n(wl))

    @property
    def n_in(self):
        if not self.cover:
            return None
        return lambda wl: float(np.real(self.array.top_material.n(wl)))

    def _tensors(self, wavelength):
        key = float(wavelength)
        if key not in self._cache:
            pe = None
            if self.pillars == "black":
                lc = self.array.lc
                n_avg = np.real(np.sqrt((2 * lc.n_o(wavelength) ** 2 + lc.n_e(wavelength) ** 2) / 3))
                pe = (n_avg + 1j * self.black_k) ** 2
            eps, pillar3 = self.array.epsilon_3d(wavelength, self.nz, self.pixelsize, self.region,
                                                 pillar_eps=pe)
            self._cache[key] = (np.ascontiguousarray(eps), pillar3)
        return self._cache[key]

    def epsilon(self, wavelength):
        """(nz, ny, nx, 3, 3), layer 0 at the top, propagation frame."""
        return self._tensors(wavelength)[0]

    def reference_epsilon(self, wavelength):
        """Reference medium of every layer (nz, 3, 3): the average over the LC voxels
        (reference="lc"), or None for the plain layer average."""
        if self.reference == "mean":
            return None
        eps, pillar3 = self._tensors(wavelength)
        lc = ~pillar3
        count = lc.sum(axis=(1, 2))
        if np.any(count == 0):        # a layer without LC: fall back to its average
            lc = np.where(count[:, None, None] > 0, lc, True)
            count = lc.sum(axis=(1, 2))
        return np.einsum("zyxij,zyx->zij", eps, lc) / count[:, None, None]

    @staticmethod
    def to_sample_frame(image):
        """Propagation frame (y' = −y) -> top view."""
        return np.flipud(image)

    def view(self, wavelengths, polarizer=0.0, analyzer=90.0, **microscope):
        """Colour image (ny, nx, 3) in the top view; angles in degrees in the top view."""
        img = self.image(wavelengths, -np.radians(polarizer), -np.radians(analyzer), **microscope)
        return self.to_sample_frame(img)

    def view_intensity(self, wavelength, polarizer=0.0, analyzer=90.0, **microscope):
        """Intensity (ny, nx) at one wavelength in the top view; angles in degrees."""
        img = self.intensity(wavelength, -np.radians(polarizer), -np.radians(analyzer), **microscope)
        return self.to_sample_frame(img)
