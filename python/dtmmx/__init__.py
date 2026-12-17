"""dtmmx: optics of liquid-crystal samples, with a Rust core.

The numerical functions live in the compiled module ``dtmmx._core``; this package
re-exports them and adds a Python layer for describing samples.
"""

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
)
from .sample import Sample, homeotropic, planar, twisted

__all__ = [
    "Dispersion", "Material", "Sample", "homeotropic", "jones_director", "planar",
    "propagate_director", "propagate_scalar", "propagate_vector", "reflect_director",
    "spectrum_to_rgb", "stack_rt", "stack_rt_d", "stack_rt_director", "twisted",
]