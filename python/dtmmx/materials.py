"""Materials: refractive-index models, isotropic materials and liquid crystals.

Every refractive index in dtmmx is just a function n(wavelength in nm), so the objects
here can be passed anywhere an index is expected (Sample(no=lc.n_o, mirror=si.n, ...)).

    RefractiveIndex     n(λ): constant, Cauchy, Sellmeier, table or any callable
    IsotropicMaterial   glass, water, a Si wafer, a metal, polymer pillars, ...
    LCMaterial          uniaxial liquid crystal: n_o, n_e, K11/K22/K33, ε∥/ε⊥, γ1, pitch
    get_material(x)     preset name, file, number, dict, ... -> IsotropicMaterial
    get_lc(x)           preset name, file, dict, ... -> LCMaterial

Wavelengths are in nm in the public API; inside the Cauchy and Sellmeier formulas they
are in µm (the usual convention for published coefficients). A complex index n + ik
with k > 0 absorbs. Preset values are approximate; load measured data for quantitative work.

Ported from the `material` package (lcmaterials.py) of the IJS pillar-cell project.
"""

import json
import os
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Optional

import numpy as np

# 4-cyano-4'-pentylbiphenyl as keyword arguments for PillarCell (constant indices near
# 589 nm, K in pN). For dispersion use get_lc("5CB").
FIVE_CB = dict(no=1.53, ne=1.71, frank=(6.4, 3.0, 10.0), delta_eps=13.0)


# ---------------------------------------------------------------------------
# refractive index models
# ---------------------------------------------------------------------------

class RefractiveIndex:
    """Refractive index n(λ), λ in nm.

    RefractiveIndex("constant", value=1.5)
    RefractiveIndex("cauchy", coefficients=[c0, c1, c2])       n = c0 + c1/λ² + c2/λ⁴ (λ in µm)
    RefractiveIndex("sellmeier", B=[...], C=[...])            n² = 1 + Σ Bᵢλ²/(λ² − Cᵢ) (λ in µm)
    RefractiveIndex("table", wavelength_nm=[...], n=[...], k=[...])   linear interpolation
    RefractiveIndex("callable", func=f)                       any f(λ_nm)
    """

    MODELS = ("constant", "cauchy", "sellmeier", "table", "callable")

    def __init__(self, model="constant", value=1.0, coefficients=None, B=None, C=None,
                 wavelength_nm=None, n=None, k=None, func: Optional[Callable] = None):
        if model not in self.MODELS:
            raise ValueError(f"unknown index model {model!r}, use one of {self.MODELS}")
        self.model = model
        self.value = complex(value)
        self.coefficients = None if coefficients is None else np.asarray(coefficients, float)
        self.B = None if B is None else np.asarray(B, float)
        self.C = None if C is None else np.asarray(C, float)
        if model == "table":
            order = np.argsort(wavelength_nm)
            self.wavelength_nm = np.asarray(wavelength_nm, float)[order]
            self.n_table = np.asarray(n, float)[order]
            self.k_table = np.zeros_like(self.n_table) if k is None else np.asarray(k, float)[order]
        self.func = func

    def __call__(self, wavelength_nm):
        lam = np.asarray(wavelength_nm, dtype=float)
        if self.model == "constant":
            out = np.full(lam.shape, self.value)
        elif self.model == "cauchy":
            l2 = (lam * 1e-3) ** 2
            out = sum(c / l2 ** i for i, c in enumerate(self.coefficients)) + 0j
        elif self.model == "sellmeier":
            l2 = (lam * 1e-3) ** 2
            n2 = 1 + sum(b * l2 / (l2 - c) for b, c in zip(self.B, self.C))
            out = np.sqrt(n2 + 0j)
        elif self.model == "table":
            lo, hi = self.wavelength_nm[0], self.wavelength_nm[-1]
            if np.any(lam < lo) or np.any(lam > hi):
                raise ValueError(f"wavelength {wavelength_nm} nm outside the table ({lo:g}-{hi:g} nm)")
            out = np.interp(lam, self.wavelength_nm, self.n_table) \
                + 1j * np.interp(lam, self.wavelength_nm, self.k_table)
        else:
            out = np.asarray(self.func(lam), dtype=complex)
        out = np.asarray(out)
        if np.all(out.imag == 0):
            out = out.real
        return out if out.ndim else out[()]

    def is_absorbing(self, wavelength_nm=550.0) -> bool:
        return bool(np.any(np.imag(self(wavelength_nm)) > 0))

    def tabulate(self, wavelength_nm) -> "RefractiveIndex":
        """The same index as a table (e.g. to save a callable)."""
        n = np.asarray(self(wavelength_nm), dtype=complex)
        return RefractiveIndex("table", wavelength_nm=wavelength_nm, n=n.real, k=n.imag)

    def to_dict(self) -> dict:
        if self.model == "constant":
            v = self.value
            return {"model": "constant", "value": v.real if v.imag == 0 else [v.real, v.imag]}
        if self.model == "cauchy":
            return {"model": "cauchy", "coefficients": self.coefficients.tolist()}
        if self.model == "sellmeier":
            return {"model": "sellmeier", "B": self.B.tolist(), "C": self.C.tolist()}
        if self.model == "table":
            return {"model": "table", "wavelength_nm": self.wavelength_nm.tolist(),
                    "n": self.n_table.tolist(), "k": self.k_table.tolist()}
        raise ValueError("a callable index cannot be saved; tabulate it first")

    @classmethod
    def from_dict(cls, d: dict) -> "RefractiveIndex":
        d = dict(d)
        model = d.pop("model", "constant")
        if model == "constant":
            v = d.get("value", 1.0)
            return cls("constant", value=complex(*v) if isinstance(v, (list, tuple)) else complex(v))
        if model == "table" and "wavelength_um" in d:
            d["wavelength_nm"] = np.asarray(d.pop("wavelength_um")) * 1e3
        return cls(model, **d)

    def __repr__(self):
        if self.model == "constant":
            return f"RefractiveIndex(constant {self.value:g})"
        return f"RefractiveIndex({self.model})"


def as_index(x) -> RefractiveIndex:
    """number -> constant, (c0, c1, ...) -> Cauchy, dict -> from_dict, str -> table file,
    callable -> callable."""
    if isinstance(x, RefractiveIndex):
        return x
    if isinstance(x, (int, float, complex, np.number)):
        return RefractiveIndex("constant", value=x)
    if isinstance(x, dict):
        return RefractiveIndex.from_dict(x)
    if isinstance(x, (list, tuple, np.ndarray)):
        return RefractiveIndex("cauchy", coefficients=x)
    if isinstance(x, (str, os.PathLike)):
        wl, cols = read_table(x)
        return RefractiveIndex("table", wavelength_nm=wl, n=cols[0], k=cols[1] if len(cols) > 1 else None)
    if callable(x):
        return RefractiveIndex("callable", func=x)
    raise TypeError(f"cannot interpret {x!r} as a refractive index")


def read_table(path):
    """A numeric table, wavelength first (µm if all values < 50, else nm).
    Returns (wavelength_nm, [other columns]). Header and comment lines are skipped."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip().replace(",", " ").replace(";", " ")
            if not line or line[0] in "#%":
                continue
            try:
                rows.append([float(v) for v in line.split()])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"no numeric data in {path}")
    width = min(len(r) for r in rows)
    a = np.array([r[:width] for r in rows])
    wl = a[:, 0] * 1e3 if a[:, 0].max() < 50 else a[:, 0]
    return wl, [a[:, i] for i in range(1, width)]


def uniaxial_eigenvalues(order, eps_o, eps_e):
    """Eigenvalues (..., 3) of ε for scalar order S: S = 1 gives (εo, εo, εe), S = 0 the
    isotropic average (2εo + εe)/3 (the rule of dtmm.data.uniaxial_order)."""
    order = np.asarray(order)
    mean = (2 * eps_o + eps_e) / 3.0
    delta = eps_e - eps_o
    e1 = mean - order * delta / 3.0
    e3 = mean + 2.0 * order * delta / 3.0
    return np.stack(np.broadcast_arrays(e1, e1, e3), axis=-1)


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------

@dataclass
class IsotropicMaterial:
    """Isotropic optical material (substrate, pillars, cover, surrounding medium)."""
    name: str = "material"
    index: Any = 1.5
    note: str = ""

    def __post_init__(self):
        self.index = as_index(self.index)

    def n(self, wavelength_nm=550.0):
        return self.index(wavelength_nm)

    def eps(self, wavelength_nm=550.0):
        return self.n(wavelength_nm) ** 2

    def epsv(self, wavelength_nm=550.0):
        """The three (equal) eigenvalues of the dielectric tensor."""
        e = self.eps(wavelength_nm)
        return np.array([e, e, e])

    def is_absorbing(self, wavelength_nm=550.0) -> bool:
        return self.index.is_absorbing(wavelength_nm)

    def to_dict(self) -> dict:
        return {"type": "isotropic", "name": self.name, "n": self.index.to_dict(), "note": self.note}

    @classmethod
    def from_dict(cls, d: dict) -> "IsotropicMaterial":
        return cls(name=d.get("name", "material"), index=as_index(d.get("n", 1.0)), note=d.get("note", ""))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_file(cls, path, name: Optional[str] = None) -> "IsotropicMaterial":
        path = os.fspath(path)
        if path.lower().endswith(".json"):
            with open(path) as f:
                return cls.from_dict(json.load(f))
        return cls(name=name or os.path.splitext(os.path.basename(path))[0], index=as_index(path),
                   note=f"loaded from {path}")


@dataclass
class LCMaterial:
    """Uniaxial nematic liquid crystal.

    no, ne:            anything as_index accepts (number, Cauchy tuple, dict, file, callable)
    K11, K22, K33:     splay, twist, bend elastic constants in pN
    eps_par, eps_perp: static dielectric constants;  gamma1: rotational viscosity in Pa·s
    pitch:             cholesteric pitch in µm (None: achiral)
    """
    name: str = "LC"
    no: Any = 1.52
    ne: Any = 1.70
    K11: float = 6.4
    K22: float = 3.0
    K33: float = 10.0
    eps_par: float = 19.0
    eps_perp: float = 6.7
    gamma1: float = 0.08
    pitch: Optional[float] = None
    note: str = ""

    def __post_init__(self):
        self.no = as_index(self.no)
        self.ne = as_index(self.ne)

    def n_o(self, wavelength_nm=550.0):
        return self.no(wavelength_nm)

    def n_e(self, wavelength_nm=550.0):
        return self.ne(wavelength_nm)

    def delta_n(self, wavelength_nm=550.0):
        return np.real(self.n_e(wavelength_nm) - self.n_o(wavelength_nm))

    @property
    def delta_eps(self) -> float:
        return self.eps_par - self.eps_perp

    @property
    def frank(self):
        return (self.K11, self.K22, self.K33)

    def epsv(self, wavelength_nm=550.0, order=1.0):
        """Eigenvalues (εo, εo, εe) of ε for scalar order S (see uniaxial_eigenvalues)."""
        return uniaxial_eigenvalues(order, self.n_o(wavelength_nm) ** 2, self.n_e(wavelength_nm) ** 2)

    def cell_parameters(self) -> dict:
        """Keyword arguments for dtmmx.PillarCell: no, ne (as functions of λ), frank,
        delta_eps and, if chiral, helix_pitch in nm."""
        kw = dict(no=self.n_o, ne=self.n_e, frank=self.frank, delta_eps=self.delta_eps)
        if self.pitch is not None:
            kw["helix_pitch"] = self.pitch * 1e3
        return kw

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("no", "ne")}
        d.update(type="uniaxial", no=self.no.to_dict(), ne=self.ne.to_dict())
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LCMaterial":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_file(cls, path, **params) -> "LCMaterial":
        """JSON (full description) or a table with columns wavelength, no, ne [, ko, ke].
        Keyword arguments (K11=..., name=...) complete or override the file."""
        path = os.fspath(path)
        if path.lower().endswith(".json"):
            with open(path) as f:
                d = json.load(f)
            d.update(params)
            return cls.from_dict(d)
        wl, cols = read_table(path)
        if len(cols) < 2:
            raise ValueError("an LC table needs the columns wavelength, no, ne [, ko, ke]")
        ko, ke = (cols[2], cols[3]) if len(cols) > 3 else (None, None)
        params.setdefault("name", os.path.splitext(os.path.basename(path))[0])
        params.setdefault("note", f"indices loaded from {path}")
        return cls(no=RefractiveIndex("table", wavelength_nm=wl, n=cols[0], k=ko),
                   ne=RefractiveIndex("table", wavelength_nm=wl, n=cols[1], k=ke), **params)

    @classmethod
    def from_object(cls, obj, **params) -> "LCMaterial":
        """Any object with no(λ) and ne(λ) and optionally K11, ... attributes."""
        keys = ("K11", "K22", "K33", "eps_par", "eps_perp", "gamma1", "pitch")
        kw = {k: getattr(obj, k) for k in keys if hasattr(obj, k)}
        kw.update(params)
        kw.setdefault("name", getattr(obj, "name", "LC"))
        return cls(no=obj.no, ne=obj.ne, **kw)


# ---------------------------------------------------------------------------
# presets and lookup
# ---------------------------------------------------------------------------

ISOTROPIC_PRESETS = {
    "air": dict(index=1.0),
    "vacuum": dict(index=1.0),
    "water": dict(index=(1.324, 0.00309), note="Cauchy fit, about 1.333 at 589 nm"),
    "glass": dict(index=1.52, note="generic glass"),
    "bk7": dict(index={"model": "sellmeier", "B": [1.03961212, 0.231792344, 1.01046945],
                       "C": [0.00600069867, 0.0200179144, 103.560653]}, note="Schott N-BK7"),
    "fused_silica": dict(index={"model": "sellmeier", "B": [0.6961663, 0.4079426, 0.8974794],
                                "C": [0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2]},
                         note="Malitson 1965"),
    "silicon": dict(index=4.08 + 0.04j, note="crystalline Si near 550 nm; load a table for spectra"),
    "silver": dict(index=0.12 + 3.4j, note="Ag near 550 nm"),
    "gold": dict(index=0.43 + 2.45j, note="Au near 550 nm"),
    "su8": dict(index=1.59, note="SU-8 photoresist"),
    "pdms": dict(index=1.41, note="PDMS"),
}
ALIASES = {"si": "silicon", "ag": "silver", "au": "gold", "h2o": "water", "su-8": "su8",
           "sio2": "fused_silica", "n-bk7": "bk7"}

LC_PRESETS = {
    "5cb": dict(name="5CB", no=(1.5187, 0.0016, 0.0011), ne=(1.6795, 0.0048, 0.0027),
                K11=6.4, K22=3.0, K33=10.0, eps_par=19.5, eps_perp=6.7, gamma1=0.08,
                note="25 °C, Cauchy after Li & Wu; K and ε typical values"),
    "e7": dict(name="E7", no=(1.4994, 0.0070, 0.0004), ne=(1.6933, 0.0078, 0.0028),
               K11=11.1, K22=6.5, K33=17.1, eps_par=19.0, eps_perp=5.2, gamma1=0.23,
               note="25 °C, Cauchy after Li & Wu; K and ε typical values"),
}

EXTENSIONS = (".json", ".csv", ".txt", ".dat")

#: folders searched for material files given by bare name (add with add_material_dir)
MATERIAL_DIRS = [os.path.join(os.path.expanduser("~"), ".dtmmx", "materials")]


def add_material_dir(path):
    """Also look for material files in `path` (searched first)."""
    path = os.path.abspath(os.fspath(path))
    if path not in MATERIAL_DIRS:
        MATERIAL_DIRS.insert(0, path)


def find_material_file(name: str) -> Optional[str]:
    for folder in MATERIAL_DIRS:
        for ext in ("",) + EXTENSIONS:
            p = os.path.join(folder, name + ext)
            if os.path.isfile(p):
                return p
    return None


def list_presets() -> dict:
    """Built-in presets and the files found in MATERIAL_DIRS."""
    files = []
    for folder in MATERIAL_DIRS:
        if os.path.isdir(folder):
            files += sorted(f for f in os.listdir(folder) if f.endswith(EXTENSIONS))
    return {"isotropic": sorted(ISOTROPIC_PRESETS), "liquid_crystal": sorted(LC_PRESETS), "files": files}


def get_material(x) -> IsotropicMaterial:
    """Preset name or alias, file path, file name in MATERIAL_DIRS, number, dict,
    IsotropicMaterial, or any object with an n(λ) method -> IsotropicMaterial."""
    if isinstance(x, IsotropicMaterial):
        return x
    if isinstance(x, dict):
        return IsotropicMaterial.from_dict(x)
    if isinstance(x, (str, os.PathLike)):
        key = ALIASES.get(str(x).lower(), str(x).lower())
        if key in ISOTROPIC_PRESETS:
            return IsotropicMaterial(name=key, **ISOTROPIC_PRESETS[key])
        path = x if os.path.exists(x) else find_material_file(str(x))
        if path:
            return IsotropicMaterial.from_file(path)
        raise ValueError(f"unknown material {x!r}; presets: {sorted(ISOTROPIC_PRESETS)}, "
                         f"folders searched: {MATERIAL_DIRS}")
    if callable(getattr(x, "n", None)):
        return IsotropicMaterial(name=getattr(x, "name", "material"), index=x.n)
    return IsotropicMaterial(name=f"n={x}", index=as_index(x))


def get_lc(x) -> LCMaterial:
    """Preset name, file path, file name in MATERIAL_DIRS, dict, LCMaterial, or any
    object with no(λ) and ne(λ) -> LCMaterial."""
    if isinstance(x, LCMaterial):
        return x
    if isinstance(x, dict):
        return LCMaterial.from_dict(x)
    if isinstance(x, (str, os.PathLike)):
        if str(x).lower() in LC_PRESETS:
            return LCMaterial(**LC_PRESETS[str(x).lower()])
        path = x if os.path.exists(x) else find_material_file(str(x))
        if path:
            return LCMaterial.from_file(path)
        raise ValueError(f"unknown liquid crystal {x!r}; presets: {sorted(LC_PRESETS)}, "
                         f"folders searched: {MATERIAL_DIRS}")
    if hasattr(x, "no") and hasattr(x, "ne"):
        return LCMaterial.from_object(x)
    raise TypeError(f"cannot interpret {x!r} as a liquid crystal")
