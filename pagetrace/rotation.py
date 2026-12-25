"""Estimate the clockwise rotation to undo from a scan. No pickled model objects."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

WEIGHTS = Path(__file__).with_name("rotation.json")


def _profile_features(signal):
    """Summarize spacing and ink asymmetry across a whole row or column."""
    peak = max(float(signal.max()), 1e-6)
    p = signal / peak
    stats = [p.mean(), p.std(), (p < 0.035).mean()]
    # Differences of stroke density reveal the baseline even on upside-down pages.
    for stride in (1, 2, 3, 5, 8, 13):
        delta = p[stride:] - p[:-stride]
        if not len(delta):
            stats.extend([0., 0., 0.])
            continue
        stats.extend([np.mean(abs(delta)), np.mean(delta**3),
                      np.mean(delta.clip(min=0)**2 - delta.clip(max=0)**2)])
    # Average normalized line shape. Ignore isolated specks and broad blocks.
    mask = np.r_[False, p > .05, False].astype(int)
    starts, ends = np.flatnonzero(np.diff(mask) == 1), np.flatnonzero(np.diff(mask) == -1)
    shapes = []
    for start, end in zip(starts, ends):
        if 4 <= end - start <= 32:
            line = p[start:end]
            shapes.append(np.interp(np.linspace(0, 1, 10),
                                    np.linspace(0, 1, len(line)), line / line.max()))
    stats.extend(np.mean(shapes, axis=0) if shapes else np.zeros(10))
    return np.array(stats, dtype=float)


def features(image):
    gray = ImageOps.grayscale(image)
    gray.thumbnail((620, 620), Image.Resampling.LANCZOS)
    ink = 1 - np.asarray(ImageOps.autocontrast(gray, cutoff=1), dtype=float) / 255
    rows, cols = ink.mean(axis=1), ink.mean(axis=0)
    return np.concatenate([_profile_features(q) for q in (rows, cols, rows[::-1], cols[::-1])])


@lru_cache(maxsize=1)
def weights():
    return json.loads(WEIGHTS.read_text(encoding="utf-8"))


def predict(vector, model):
    # Rotating a page cycles the four directional profiles. Average aligned
    # logits across all four views so predictions respect this symmetry.
    stride = len(vector) // 4
    views = np.stack([np.roll(vector, -k * stride) for k in range(4)])
    x = np.clip((views - model["mean"]) / model["scale"], -6, 6)
    for i, layer in enumerate(model["layers"]):
        if i:
            x = np.maximum(0., x)
        x = x @ layer["w"] + layer["b"]
    x = np.mean([np.roll(row, -k) for k, row in enumerate(x)], axis=0)
    probs = np.exp(x - x.max())
    probs /= probs.sum()
    return int(probs.argmax()) * 90, float(probs.max())


def correct(image, minimum=.50):
    """PIL's positive angle is counterclockwise, undoing the predicted rotation."""
    deg, score = predict(features(image), weights())
    applied = deg if score >= minimum else 0
    return (image.rotate(applied, expand=True) if applied else image), applied, score

