"""Reading director data written by other programs, and saving samples.

Raw files: a flat list of numbers (binary, or text with a separator), as written by most
simulation codes. `order` says how the four axes are laid out in the file and `nvec` the
order of the vector components, e.g. order="xyzn", nvec="zyx". The result is always the
dtmmx convention: (nz, ny, nx, 3) with components (x, y, z).
"""
import dataclasses
import sys

import numpy as np


def read_raw(file, shape, dtype=float, sep="", endian=sys.byteorder):
    """Numbers from a raw binary file (sep="") or a text file (e.g. sep=" " or ","),
    reshaped to `shape`."""
    a = np.fromfile(file, dtype=dtype, sep=sep)
    if sep == "" and endian != sys.byteorder:
        a = a.byteswap()
    if a.size != int(np.prod(shape)):
        raise ValueError(f"file has {a.size} numbers, shape {shape} needs {int(np.prod(shape))}")
    return a.reshape(shape)


def to_dtmmx_order(data, order="zyxn", nvec="xyz"):
    """Reorders an array with axes named by `order` (a permutation of "zyxn") and vector
    components named by `nvec` (a permutation of "xyz") to (z, y, x, n) and (x, y, z)."""
    order, nvec = order.lower(), nvec.lower()
    if sorted(order) != sorted("zyxn") or sorted(nvec) != sorted("xyz"):
        raise ValueError("order must be a permutation of 'zyxn' and nvec of 'xyz'")
    data = np.transpose(data, [order.index(c) for c in "zyxn"])
    return np.ascontiguousarray(data[..., [nvec.index(c) for c in "xyz"]])


def read_director(file, shape, dtype=float, sep="", endian=sys.byteorder, order="zyxn", nvec="xyz"):
    """Director field from a raw file. `shape` is (nz, ny, nx) of the sample; the file's
    axis layout is given by `order`, its component order by `nvec`."""
    nz, ny, nx = shape
    sizes = {"z": nz, "y": ny, "x": nx, "n": 3}
    raw = read_raw(file, tuple(sizes[c] for c in order.lower()), dtype, sep, endian)
    return to_dtmmx_order(raw, order, nvec)


def save_sample(file, sample):
    """Saves a Sample or PillarCell (all numeric fields and arrays) to an .npz file.
    Dispersion models cannot be saved; give plain indices or save them separately."""
    data = {"__class__": np.array(type(sample).__name__)}
    for f in dataclasses.fields(sample):
        if not f.init:
            continue
        value = getattr(sample, f.name)
        if callable(value):
            raise ValueError(f"cannot save {f.name}: it is a function (dispersion model)")
        data[f.name] = np.array(np.nan if value is None else value) if not isinstance(value, str) else np.array(value)
        data[f.name + "__none"] = np.array(value is None)
    np.savez_compressed(file, **data)


def load_sample(file):
    """Loads a Sample or PillarCell saved with `save_sample`."""
    from .pillar import PillarCell
    from .sample import Sample
    classes = {"Sample": Sample, "PillarCell": PillarCell}
    with np.load(file, allow_pickle=False) as z:
        cls = classes[str(z["__class__"])]
        kwargs = {}
        for f in dataclasses.fields(cls):
            if not f.init or f.name not in z:
                continue
            if bool(z[f.name + "__none"]):
                kwargs[f.name] = None
                continue
            v = z[f.name]
            kwargs[f.name] = v.item() if v.ndim == 0 else v
        return cls(**kwargs)
