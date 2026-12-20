"""Standard director fields: droplets and cholesterics (the example dtmm ships with).

Shapes are (nz, ny, nx); lengths in pixels unless stated otherwise. Each function returns a
director array (nz, ny, nx, 3); the droplet functions also return the mask of LC voxels,
to pass to `Sample(mask=..., n_host=...)`."""

import numpy as np


def _coordinates(shape, offset=(0, 0, 0)):
    nz, ny, nx = shape
    z = np.arange(nz) - (nz - 1) / 2 - offset[0]
    y = np.arange(ny) - (ny - 1) / 2 - offset[1]
    x = np.arange(nx) - (nx - 1) / 2 - offset[2]
    return np.meshgrid(z, y, x, indexing="ij")

def sphere_mask(shape, radius, offset=(0, 0, 0)):
    """True inside a sphere of `radius` (pixels) centred in the box (plus `offset`)."""
    z, y, x = _coordinates(shape, offset)
    return x**2 + y**2 + z**2 <= radius**2

def nematic_droplet(shape, radius, profile="radial", offset=(0, 0, 0)):
    """Nematic droplet: director (nz, ny, nx, 3) and mask (nz, ny, nx).
    
    profile: 
        "radial" (hedgehog, n = r/|r|),
        "bipolar" (two boojums on the z axis),
        "x", "y", "z" (uniform) or a 3-vector (uniform)."""

    z, y, x = _coordinates(shape, offset)
    mask = x ** 2 + y ** 2 + z ** 2 <= radius ** 2
    d = np.zeros(tuple(shape) + (3,))
    if isinstance(profile, str):
        match profile:
            case "radial":
                r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
                r[r == 0] = 1.0
                d[..., 0], d[..., 1], d[..., 2] = x / r, y / r, z / r
            case "bipolar":
                # field lines of two point charges at the poles (0, 0, ±R): tangential to the
                # sphere, along z in the middle, splaying out to the boojums
                R = float(radius)
                a = np.stack([x, y, z - R], -1)
                b = np.stack([x, y, z + R], -1)
                na = np.linalg.norm(a, axis=-1, keepdims=True) ** 3 + 1e-12
                nb = np.linalg.norm(b, axis=-1, keepdims=True) ** 3 + 1e-12
                v = b / nb - a / na
                d[...] = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-300)
            case _:
                axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
                v = np.asarray(axes[profile], dtype=float)
                d[...] = v / np.linalg.norm(v)
    else:
        v = np.asarray(profile, dtype=float)
    d[~mask] = 0.0
    return d, mask

def cholesteric(shape, pitch, hand="left", angle=0.0):
    """Cholesteric with its helix along z: the director turns in the xy plane by 2π per
    `pitch` (pixels along z). hand: "left" or "right"."""
    sign = {"left": 1, "right": -1}[hand]
    nz = shape[0]
    phi = angle + sign * 2 * np.pi * np.arange(nz) / pitch
    d = np.zeros(tuple(shape) + (3,))
    d[..., 0] = np.cos(phi)[:, None, None]
    d[..., 1] = np.sin(phi)[:, None, None]
    return d

def cholesteric_droplet(shape, radius, pitch, hand="left", offset=(0, 0, 0)):
    """Cholesteric droplet with the helix along z (the simplest mode, as in dtmm):
    director (nz, ny, nx, 3) and mask (nz, ny, nx)."""
    mask = sphere_mask(shape, radius, offset)
    d = cholesteric(shape, pitch, hand)
    d[~mask] = 0.0
    return d, mask