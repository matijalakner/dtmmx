"""dtmmx: optics of liquid-crystal samples, with a Rust core.

The numerical functions live in the compiled module ``dtmmx._core``; this package
re-exports them and adds a Python layer for describing samples.
"""

from . import beams, generators, io, nonlinear

from ._core import (
    Dispersion,
    Material,
    jones_director,
    propagate_director,
    propagate_scalar,
    propagate_vector,
    reflect_director,
    spectrum_to_rgb,
    stack_rt,
    stack_rt_d,
    stack_rt_director,
    reflect_epsilon, 
    propagate_epsilon,
    relax_q,
)
from .sample import (
    Sample,
    homeotropic, 
    planar, 
    twisted,
    director_to_epsilon,
    director_to_q,
    q_to_director,
)
from .materials import (
    FIVE_CB, 
    IsotropicMaterial, 
    LCMaterial, 
    RefractiveIndex, 
    add_material_dir,
    as_index, 
    get_lc, 
    get_material, 
    list_presets, 
    uniaxial_eigenvalues
)
from .pillar import PillarCell
from .pillars import XY_DEFAULTS, Anchoring, PillarArray, angle_to_clock, clock_to_angle, wrap
from .beams import aperture, focused_beam, gaussian_beam
from .generators import cholesteric, cholesteric_droplet, nematic_droplet, sphere_mask
from .io import load_sample, read_director, read_raw, save_sample
from .media import chiral_medium, magnetic_medium, stack_rt_general
from .nonlinear import chi2_uniaxial, shg_image
from .viewer import FieldViewer

__all__ = [
    "Dispersion", "Material", "Sample", "homeotropic", "jones_director", "planar",
    "propagate_director", "propagate_scalar", "propagate_vector", "reflect_director",
    "relax_q",
    "spectrum_to_rgb", "stack_rt", "stack_rt_d", "stack_rt_director", "twisted", 
    "reflect_epsilon", "propagate_epsilon", "director_to_epsilon", "q_to_director", 
    "director_to_q",
    "PillarCell",
    "FIVE_CB",
    "aperture", "focused_beam", "gaussian_beam",
    "chi2_uniaxial", "shg_image",
    "FieldViewer",
]