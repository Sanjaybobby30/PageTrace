"""Train on generated documents. Split pages BEFORE augmentation."""
from io import BytesIO
import json
from pathlib import Path
from random import Random
from textwrap import wrap

import numpy as np
from PIL import Image, ImageFilter
import pypdfium2 as pdfium
from reportlab.pdfgen.canvas import Canvas
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pagetrace.rotation import features, predict, WEIGHTS

OUT = Path(__file__).with_name("rotation_metrics.json")
FONTS = {"train": ["Helvetica", "Times-Roman", "Courier", "Helvetica-Bold"],
         "validation": ["Times-Bold", "Helvetica-Oblique"],
         "test": ["Courier-Bold", "Times-Italic"]}
VOCAB = {
    "train": "visitors must receive a printed receipt at the front desk when equipment is returned for inspection all items in each box require an individual number location and description for tracking before release",
    "validation": "check the workshop calendar before choosing your session only enrolled participants may borrow supplies from storage hosts should record the quantity issued and include contact information on loan forms",
    "test": "every parcel needs an address label along with delivery instructions couriers can request alternate collection times through dispatch while customers can change payment settings online after receiving confirmation"
}


def make_page(rng, split):
    """Generate a text-only test fixture with random typography and light distortion."""
    buff = BytesIO()
    c = Canvas(buff, pagesize=(480, 620), invariant=1)
    font, size = rng.choice(FONTS[split]), rng.randint(9, 16)
    words = VOCAB[split].split()
    width = rng.randint(290, 398)
    left, y = rng.randint(30, 65), rng.randint(510, 578)
    c.setFont(font, size)
    c.setFillGray(rng.uniform(0, .33))
    for _ in range(rng.randint(2, 7)):
        sentence = " ".join(rng.choices(words, k=rng.randint(18, 68))).capitalize() + "."
        for line in wrap(sentence, width=int(width / (.62 * size))):
            if y < 32:
                break
            c.drawString(left, y, line)
            y -= size * 1.45
        y -= rng.randint(8, 22)
    c.showPage()
    c.save()
    with pdfium.PdfDocument(buff.getvalue()) as pdf:
        image = pdf[0].render().to_pil().convert("L")
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(0, .75))).rotate(
        rng.uniform(-.75, .75), resample=2, fillcolor=255)


def build(split, n, seed):
    rng = Random(seed)
    x, y = [], []
    jitter = np.random.default_rng(seed)
    for j in range(n):
        page = make_page(rng, split)
        if split != "test" and j % 3:
            page = page.rotate(rng.uniform(-3, 3), resample=2, fillcolor=255)
            page = page.filter(ImageFilter.GaussianBlur(rng.uniform(.2, 1.5)))
            z = np.asarray(page) + jitter.normal(0, rng.uniform(1, 12), page.size[::-1])
            page = Image.fromarray(z.clip(0, 255).astype("uint8"))
        for k in range(4):
            x.append(features(page.rotate(-90 * k, expand=True)))
            y.append(k)
    return np.array(x), np.array(y)


def export(net, scaler):
    layers = [{"w": w.round(8).tolist(), "b": b.round(8).tolist()}
              for w, b in zip(net.coefs_, net.intercepts_)]
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "layers": layers}


def evaluate(model, x, y):
    result = [predict(row, model) for row in x]
    pred = np.array([d // 90 for d, _ in result])
    applied = np.array([d // 90 if prob >= .8 else 0 for d, prob in result])
    return {"images": len(x), "accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "auto_correct_accuracy": round(float(accuracy_score(y, applied)), 4),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def main():
    tx, ty = build("train", 300, 41)
    vx, vy = build("validation", 60, 42)
    scaler = StandardScaler().fit(tx)
    candidates = []
    for widths in [(24,), (48, 16)]:
        net = MLPClassifier(hidden_layer_sizes=widths, random_state=322,
                            max_iter=450, alpha=.01, learning_rate_init=.004)
        net.fit(scaler.transform(tx).clip(-6, 6), ty)
        model = export(net, scaler)
        val = evaluate(model, vx, vy)
        candidates.append((val["auto_correct_accuracy"], model, list(widths), val))
    _, selected, sizes, _ = max(candidates, key=lambda item: item[0])
    sx, sy = build("test", 60, 154)
    metrics = {"source": "Synthetic English pages, four right-angle rotations per page",
               "train_images": len(tx), "validation": [{"hidden_layers": h, **r}
               for _, _, h, r in candidates], "selected_hidden_layers": sizes,
               "test": evaluate(selected, sx, sy), "never_rotate_accuracy": .25,
               "fonts": FONTS, "class_order_clockwise": [0, 90, 180, 270]}
    WEIGHTS.write_text(json.dumps(selected, separators=(",", ":")) + "\n", encoding="utf-8")
    OUT.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(OUT.read_text())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

