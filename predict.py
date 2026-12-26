"""Estimate the number of characters in one handwriting crop."""

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def features(image, cfg):
    im = ImageOps.exif_transpose(image).convert("L")
    ratio = im.width / im.height
    height = cfg["height"]
    width = max(1, round(height * ratio))
    if width > 20000:
        raise ValueError("Expected a handwriting crop")
    a = np.asarray(im.resize((width, height), Image.Resampling.BILINEAR))
    ink = a < cfg["threshold"]
    strokes = np.count_nonzero(ink[:, 1:] & ~ink[:, :-1], axis=1)
    return [
        ratio,
        ink.sum() / height,
        ink.any(axis=0).sum() / height,
        float(strokes.mean()),
        float(strokes.max()),
        float(a.std()),
    ]


def estimate(x, model):
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    return np.maximum(1, np.rint(z @ model["coef"] + model["offset"])).astype(int)


if __name__ == "__main__":
    import sys

    model = json.loads((ROOT / "weights.json").read_text())
    with Image.open(sys.argv[1]) as image:
        print(int(estimate(features(image, model), model)))
