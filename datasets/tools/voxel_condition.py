"""CPU reference for observation-qualified STATIC voxel camera-z projection.

Not a VAD rasterizer transplant. Caller supplies filtered static observations,
training-only view membership and a current-view foreground/boundary veto.
Colours remain unknown: this module never invents measured RGB support.
"""
from itertools import product
import numpy as np


def augment_condition(rgba, depth_m, grid, view, c2w, K, veto, near=.5):
    """Add UNKNOWN-COLOUR support only; preserve every existing point pixel.

    Float RGBA follows Condition.render: 0 empty, .5 uncoloured, 1 coloured.
    Caller must provide exact target-view eligibility and foreground veto.
    Returns RGB/alpha, metric depth and global-cell provenance sidecar.
    """
    rgba, depth_m = np.asarray(rgba), np.asarray(depth_m)
    if (rgba.ndim != 3 or rgba.shape[2] != 4
            or depth_m.shape != rgba.shape[:2]
            or not np.isfinite(rgba).all() or not np.isfinite(depth_m).all()
            or (depth_m < 0).any() or (rgba < 0).any() or (rgba > 1).any()):
        raise ValueError('Expected finite normalized RGBA and metric depth')
    z, ids = rasterize(grid, view, c2w, K, *depth_m.shape, veto, near)
    added = (rgba[..., 3] == 0) & (depth_m == 0) & (ids >= 0)
    out, depth = rgba.copy(), depth_m.copy()
    out[added, :3] = 0  # no extrapolated RGB presented as measurement
    out[added, 3] = .5
    depth[added] = z[added]
    return out, depth, np.where(added, ids, -1)


def build_grid(xyz, view_membership, edge, origin=(0., 0., 0.)):
    xyz = np.asarray(xyz, dtype=np.float64)
    membership = np.asarray(view_membership)
    origin = np.asarray(origin, dtype=np.float64)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or not np.isfinite(xyz).all() or origin.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(edge) or edge <= 0
            or membership.ndim != 2 or len(membership) != len(xyz)
            or membership.dtype != np.bool_):
        raise ValueError('Invalid metric static observations or membership')
    keys, inverse = np.unique(np.floor((xyz-origin)/edge).astype(np.int64),
                              axis=0, return_inverse=True)
    observed = np.zeros((len(keys), membership.shape[1]), dtype=bool)
    np.logical_or.at(observed, inverse, membership)
    return dict(lo=origin+keys*edge, hi=origin+(keys+1)*edge,
                observed=observed, point_to_cell=inverse, keys=keys)


def rasterize(grid, view, c2w, K, height, width, veto, near):
    """Small-ROI serial reference. Integer-K rays; deterministic global cell IDs.

    Camera z in METERS, not Euclidean range. Near-crossing cells abstain.
    veto=True excludes a pixel. Unobserved cells never enter the z-buffer.
    """
    c2w, K = np.asarray(c2w, float), np.asarray(K, float)
    veto = np.asarray(veto)
    if (c2w.shape != (4, 4) or K.shape != (3, 3)
            or not np.isfinite(c2w).all() or not np.isfinite(K).all()
            or not np.allclose(c2w[3], [0, 0, 0, 1])
            or not np.allclose(K[2], [0, 0, 1])
            or not np.isfinite(near) or near <= 0
            or height < 1 or width < 1 or veto.shape != (height, width)
            or veto.dtype != np.bool_ or not 0 <= view < grid['observed'].shape[1]):
        raise ValueError('Invalid camera, dimensions, near plane or veto')
    R, C = c2w[:3, :3], c2w[:3, 3]
    if not np.allclose(R.T@R, np.eye(3)) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError('Camera must be rigid, metric c2w')
    invK = np.linalg.inv(K)
    zbuf = np.full((height, width), np.inf)
    ids = np.full((height, width), -1, np.int64)
    bits = np.array(list(product([0., 1.], repeat=3)))
    for cell in np.flatnonzero(grid['observed'][:, view]):
        lo, hi = grid['lo'][cell], grid['hi'][cell]
        corners = (lo+bits*(hi-lo)-C)@R
        if not (corners[:, 2] > near).all():
            continue
        q = corners@K.T
        uv = q[:, :2]/q[:, 2:3]
        x0, y0 = np.maximum(np.floor(uv.min(0)), [0, 0]).astype(int)
        x1, y1 = np.minimum(np.ceil(uv.max(0)), [width-1, height-1]).astype(int)
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                if veto[y, x]:
                    continue
                direction = R@(invK@np.array([x, y, 1.]))
                entry, leave = -np.inf, np.inf
                for axis in range(3):
                    if direction[axis] == 0:
                        if not lo[axis] <= C[axis] <= hi[axis]:
                            entry, leave = np.inf, -np.inf
                            break
                    else:
                        a, b = (lo[axis]-C[axis])/direction[axis], (hi[axis]-C[axis])/direction[axis]
                        entry, leave = max(entry, min(a, b)), min(leave, max(a, b))
                if near < entry <= leave and entry < zbuf[y, x]:
                    zbuf[y, x], ids[y, x] = entry, cell
    return np.where(ids >= 0, zbuf, 0).astype(np.float32), ids
