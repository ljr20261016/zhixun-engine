"""Ridge classifier with synthetic sensor gain drift and relative response features."""
import numpy as np
from ac_heads import design, solve

BASIS_WIDTH = 192


def response(x, unit):
    values = np.arcsinh(x / unit).reshape(-1, 16, 8)
    across_sensors = values - values.mean(axis=1, keepdims=True)
    within_sensor = values - values.mean(axis=2, keepdims=True)
    return np.column_stack((across_sensors.reshape(-1, 128), within_sensor.reshape(-1, 128)))


def frequencies():
    return np.random.default_rng(52).normal(size=(256, BASIS_WIDTH))


def fit(x, y):
    rng = np.random.default_rng(914)
    if len(x) > 2400:
        chosen = np.concatenate([rng.choice(np.flatnonzero(y==c), min(400, np.sum(y==c)), replace=False)
                                 for c in range(6)])
        x, y = x[chosen], y[chosen]
    unit = np.maximum(np.median(abs(x), axis=0), 1e-6)
    blocks = [x]
    for _ in range(4):
        drift = np.repeat(rng.normal(0, .2, (len(x), 16)), 8, axis=1)
        blocks.append(x * np.exp(drift))
    u = response(np.vstack(blocks), unit)
    target = np.tile(y, len(blocks))
    center = u.mean(axis=0)
    scale = np.maximum(u.std(axis=0), .12) * np.sqrt(u.shape[1])
    omega = frequencies()
    design_matrix = design((u-center)/scale, omega)
    weights = np.bincount(target)[target].astype(float)**(-.5)
    coef = solve(design_matrix, np.eye(6)[target], weights, .004)
    return dict(unit=unit.tolist(), center=center.tolist(), scale=scale.tolist(),
                coef=coef.tolist())


def predict(x, head, omega):
    normalized = (response(x,head['unit'])-head['center'])/head['scale']
    scores = design(normalized, omega) @ head['coef']
    prob = np.exp(10*(scores - scores.max(axis=1, keepdims=True)))
    return prob/prob.sum(axis=1, keepdims=True)
