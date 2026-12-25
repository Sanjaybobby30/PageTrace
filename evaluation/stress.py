"""A separate scan stress test. Does not change the fitted weights or threshold."""
import json
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageFilter

from evaluation.train_rotation import evaluate, make_page
from pagetrace.rotation import features, weights


def stress_test():
    rng, noise = Random(234), np.random.default_rng(234)
    x, y = [], []
    for _ in range(75):
        image = make_page(rng, "test")
        image = image.rotate(rng.uniform(-3, 3), resample=2, fillcolor=255)
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.2, 1.5)))
        pixels = np.asarray(image) + noise.normal(0, rng.uniform(1, 12), image.size[::-1])
        image = Image.fromarray(pixels.clip(0, 255).astype("uint8"))
        for k in range(4):
            x.append(features(image.rotate(-90*k, expand=True)))
            y.append(k)
    metrics = evaluate(weights(), np.array(x), np.array(y))
    metrics["source"] = "75 new synthetic pages, four orientations, extra blur, noise and skew"
    return metrics


if __name__ == "__main__":
    results = json.dumps(stress_test(), indent=2)
    print(results)
    Path(__file__).with_name("stress_metrics.json").write_text(results + "\n", encoding="utf-8")
