"""Small RUL regression head fitted on vibration features from the current public train split."""
import numpy as np


def _basis(z, centers):
    width = z.shape[1]
    d = np.maximum((z*z).mean(1)[:, None] + (centers*centers).mean(1) - 2 * z @ centers.T/width, 0)
    return np.column_stack((np.ones(len(z)), z, np.exp(-d), np.exp(-d/4)))


def _coordinates(x, unit, center, scale):
    return np.clip((np.arcsinh(x / unit) - center) / scale, -5, 5)


def fit_head(x, y, groups):
    if groups is None:
        groups = np.zeros(len(x), dtype=int)
    unique, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(unique) > 144:
        return fit_head(x, y, None)
    unit = np.maximum(np.median(np.abs(x), axis=0), 1e-8)
    transformed = np.arcsinh(x / unit)
    center = np.median(transformed, axis=0)
    q25, q75 = np.quantile(transformed, [.25, .75], axis=0)
    scale = np.maximum(q75 - q25, .1)
    z = _coordinates(x, unit, center, scale)
    # Store learned cluster centers. Neither device identity nor lifecycle position enters prediction.
    rng = np.random.default_rng(42)
    blocks = []
    for i in range(len(unique)):
        rows = z[inv == i]
        k = min(len(rows), max(1, min(16, 144 // len(unique))))
        centers = rows[rng.choice(len(rows), k, replace=False)].copy()
        for _ in range(3):
            distance = (centers*centers).sum(1) - 2 * rows @ centers.T
            assign = distance.argmin(axis=1)
            for j in np.unique(assign):
                centers[j] = rows[assign == j].mean(axis=0)
        blocks.append(centers)
    centers = np.vstack(blocks)
    design = _basis(z, centers)
    weights = counts[inv].astype(float)**(-.5)
    weights /= weights.sum()
    penalty = np.eye(design.shape[1]) * .01
    penalty[0, 0] = 0
    coef = np.linalg.solve(design.T @ (weights[:, None]*design) + penalty,
                           design.T @ (weights*np.sqrt(np.maximum(y, 0))))
    return {name: a.tolist() for name, a in (
        ('unit',unit), ('center',center), ('scale',scale), ('centers',centers), ('coef',coef))}


def arrays(head, width):
    unit, center, scale, centers, coef = (np.asarray(head[k], dtype=float)
                                         for k in ('unit','center','scale','centers','coef'))
    if (any(v.shape != (width,) for v in (unit, center, scale))
            or centers.ndim != 2 or centers.shape[1] != width or not 1 <= len(centers) <= 144
            or coef.shape != (1 + width + 2*len(centers),)
            or not all(np.isfinite(v).all() for v in (unit,center,scale,centers,coef))
            or np.any(unit <= 0) or np.any(scale <= 0)):
        raise ValueError("invalid vibration regression head")
    return unit, center, scale, centers, coef


def predict_head(x, state):
    unit, center, scale, centers, coef = state
    return np.maximum(_basis(_coordinates(x,unit,center,scale),centers) @ coef, 0)**2
