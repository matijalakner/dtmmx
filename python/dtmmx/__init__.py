"""dtmmx: optics of liquid-crystal samples, with a Rust core.

The numerical functions live in the compiled module ``dtmmx._core``; this package
re-exports them and adds a Python layer for describing samples.
"""

from ._core import (
    Dispersion,
    Material,
    jones_director,
    propagate_director,
    propagate_epsilon,
    propagate_scalar,
    propagate_vector,
    reflect_director,
    reflect_epsilon,
    relax_q,
    spectrum_to_rgb,
    stack_rt,
    stack_rt_d,
    stack_rt_director,
)
from .pillar import PillarCell
from .sample import Sample, director_to_epsilon, director_to_q, homeotropic, planar, q_to_director, twisted

__all__ = [
    "FieldViewer",
    "Dispersion",
    "Material",
    "Sample",
    "homeotropic",
    "jones_director",
    "planar",
    "propagate_director",
    "propagate_scalar",
    "propagate_vector",
    "reflect_director", "reflect_epsilon", "relax_q", "director_to_q", "q_to_director",
    "spectrum_to_rgb",
    "stack_rt",
    "stack_rt_d",
    "stack_rt_director",
    "twisted",
    "gpu_available",
]
from .pillars import XY_DEFAULTS, Anchoring, PillarArray, PillarOptics, angle_to_clock, clock_to_angle, wrap
from .materials import (FIVE_CB, IsotropicMaterial, LCMaterial, RefractiveIndex, add_material_dir,
                        as_index, get_lc, get_material, list_presets, uniaxial_eigenvalues)
from . import beams
from .beams import aperture, focused_beam, gaussian_beam
from . import generators, io
from .generators import cholesteric, cholesteric_droplet, nematic_droplet, sphere_mask
from .io import load_sample, read_director, read_raw, save_sample
from .media import chiral_medium, magnetic_medium, stack_rt_general
from . import nonlinear
from .viewer import FieldViewer
from .nonlinear import chi2_uniaxial, shg_image

def gpu_available():
    """True if dtmmx was built with GPU support and a GPU (or software driver) was found."""
    from . import _core
    if not hasattr(_core, "gpu_info"):      # wheel built without the `gpu` feature
        return False
    try:
        _core.gpu_info()
    except RuntimeError:                    # no adapter or device
        return False
    return True
