"""
Handwritten Math Expression Recognizer  — v16 (Balanced Dataset)
=================================================================
Changes from v15:
  • Dataset reduced and rebalanced to ~60 % digits / 40 % symbols
    (was 97.7 % / 2.3 %)
  • MNIST capped at 1 500 images/class (was all 70 000)
  • Generated digits: 2 000/class base (was 8 000); symbols: 4 500/class
  • Strong augmentation for symbols: elastic distortion + brightness jitter
  • Class weights recalibrated — removed blanket 2× symbol boost
  • Improved online ImageDataGenerator (rotation ±15°, zoom ±15%, shear 8°)

Handles: digits, +  -  x  /  ^  (  )  =
         superscript exponents  (e.g. written as raised small digit)
         variables  (e.g. 3x-4)
         complex expressions  (e.g. (3x-4)^2 , ((a+b)(a-b))^2)

Usage:
    python math_recognizer.py --train
    python math_recognizer.py --test
    python math_recognizer.py --solve
    python math_recognizer.py --solve image.png
    python math_recognizer.py --eda
"""

import os, sys, json, re, warnings, argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")          # headless-safe; switch to TkAgg if you need GUI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

warnings.filterwarnings("ignore")
os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Global config ─────────────────────────────────────────────────
SEED       = 42
MODEL_PATH = "models/math_recognizer.keras"
LABEL_PATH = "models/label_map.json"
OPERATORS  = {"+", "-", "*", "/", "**"}

np.random.seed(SEED)
tf.random.set_seed(SEED)

LABEL_MAP = {
    0:"0", 1:"1", 2:"2", 3:"3", 4:"4",
    5:"5", 6:"6", 7:"7", 8:"8", 9:"9",
    10:"+", 11:"-", 12:"x", 13:"/",
    14:"^", 15:"(", 16:")", 17:"=",
}
NUM_CLASSES = len(LABEL_MAP)
OP_MAP = {"x": "*", "^": "**"}


# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — SYMBOL DRAWING (pure geometry, every symbol unique)
# ══════════════════════════════════════════════════════════════════

def _ri(rng, lo, hi): return int(rng.integers(lo, hi + 1))
def _rf(rng, lo, hi): return float(rng.uniform(lo, hi))


def _draw_digit_font(d, size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX
    fs = _rf(rng, 0.9, 1.7); th = _ri(rng, 1, 4); s = str(d)
    ts = cv2.getTextSize(s, F, fs, th)[0]
    xo = max(1, min((size - ts[0]) // 2 + _ri(rng, -5, 5), size - ts[0] - 1))
    yo = max(1, min((size + ts[1]) // 2 + _ri(rng, -5, 5), size - 1))
    cv2.putText(img, s, (xo, yo), F, fs, 255, th, cv2.LINE_AA)
    return img


def _draw_1(size, rng):
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 5)
    cx = size // 2 + _ri(rng, -3, 3)
    top = _ri(rng, int(size * .10), int(size * .20))
    bot = _ri(rng, int(size * .80), int(size * .90))
    cv2.line(img, (cx, top), (cx, bot), 255, th)
    if _ri(rng, 0, 1):
        cv2.line(img, (cx - _ri(rng, 4, 8), top + _ri(rng, 4, 8)), (cx, top), 255, th)
    return img


def _draw_7(size, rng):
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 5)
    xl = _ri(rng, int(size*.10), int(size*.18)); xr = _ri(rng, int(size*.78), int(size*.88))
    ty = _ri(rng, int(size*.16), int(size*.26))
    bx = _ri(rng, int(size*.18), int(size*.35)); by = _ri(rng, int(size*.72), int(size*.86))
    cv2.line(img, (xl, ty), (xr, ty), 255, th)
    cv2.line(img, (xr, ty), (bx, by), 255, th)
    if _ri(rng, 0, 1):
        mx = (xr + bx) // 2 + _ri(rng, -3, 3); my = (ty + by) // 2 + _ri(rng, -3, 3)
        cv2.line(img, (mx - _ri(rng, 4, 8), my), (mx + _ri(rng, 4, 8), my), 255, th)
    return img


def _draw_6(size, rng):
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 4)
    cx = size // 2 + _ri(rng, -3, 3); cy = size // 2 + _ri(rng, 4, 10)
    r = _ri(rng, int(size * .22), int(size * .30))
    cv2.circle(img, (cx, cy), r, 255, th)
    tx = cx + r - _ri(rng, 2, 6); ty = _ri(rng, int(size * .08), int(size * .18))
    cv2.line(img, (tx, ty), (cx + r, cy), 255, th)
    return img


def _draw_9(size, rng):
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 4)
    cx = size // 2 + _ri(rng, -3, 3); cy = size // 2 - _ri(rng, 4, 10)
    r = _ri(rng, int(size * .22), int(size * .30))
    cv2.circle(img, (cx, cy), r, 255, th)
    bx = cx + r - _ri(rng, 2, 6); by = size - _ri(rng, int(size * .08), int(size * .18))
    cv2.line(img, (cx + r, cy), (bx, by), 255, th)
    return img


def _draw_plus(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2 + _ri(rng, -2, 2); cy = size // 2 + _ri(rng, -2, 2)
    L = _ri(rng, int(size * .36), int(size * .44)); th = _ri(rng, 2, 5)
    cv2.line(img, (cx - L, cy), (cx + L, cy), 255, th)
    cv2.line(img, (cx, cy - L), (cx, cy + L), 255, th)
    return img


def _draw_minus(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2; cy = size // 2 + _ri(rng, -4, 4)
    L = _ri(rng, int(size * .35), int(size * .46)); th = _ri(rng, 2, 5)
    cv2.line(img, (cx - L, cy), (cx + L, cy), 255, th)
    return img


def _draw_mult(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2 + _ri(rng, -3, 3); cy = size // 2 + _ri(rng, -3, 3)
    L = _ri(rng, int(size * .30), int(size * .42)); th = _ri(rng, 2, 5)
    # Always draw as an X (diagonals). Angle jitter kept small (±12°) so it
    # never looks like a '+'. The old ±30° variant produced near-axis strokes
    # that confused the classifier.
    a = _rf(rng, -12, 12)
    for ang in [45 + a, 135 + a]:
        p1 = (cx + int(L * np.cos(np.radians(ang))), cy - int(L * np.sin(np.radians(ang))))
        p2 = (cx - int(L * np.cos(np.radians(ang))), cy + int(L * np.sin(np.radians(ang))))
        cv2.line(img, p1, p2, 255, th)
    return img


def _draw_div(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    m = _ri(rng, int(size * .10), int(size * .18)); th = _ri(rng, 2, 5)
    cv2.line(img,
             (m + _ri(rng, -3, 3), size - m + _ri(rng, -3, 3)),
             (size - m + _ri(rng, -3, 3), m + _ri(rng, -3, 3)), 255, th)
    if _ri(rng, 0, 1):
        dr = _ri(rng, 2, 4)
        cv2.circle(img, (size // 2 + _ri(rng, -2, 2), _ri(rng, 5, 9)), dr, 255, -1)
        cv2.circle(img, (size // 2 + _ri(rng, -2, 2), size - _ri(rng, 5, 9)), dr, 255, -1)
    return img


def _draw_pow(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2 + _ri(rng, -4, 4); th = _ri(rng, 2, 5)
    ty = _ri(rng, int(size * .18), int(size * .30))
    by = _ri(rng, int(size * .55), int(size * .70))
    L  = _ri(rng, int(size * .22), int(size * .36))
    cv2.line(img, (cx - L, by), (cx, ty), 255, th)
    cv2.line(img, (cx, ty), (cx + L, by), 255, th)
    return img


def _draw_eq(size, rng):
    img = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2; gap = _ri(rng, int(size * .07), int(size * .13))
    L = _ri(rng, int(size * .32), int(size * .46)); th = _ri(rng, 2, 4)
    cv2.line(img, (cx - L + _ri(rng, -2, 2), cx - gap), (cx + L + _ri(rng, -2, 2), cx - gap), 255, th)
    cv2.line(img, (cx - L + _ri(rng, -2, 2), cx + gap), (cx + L + _ri(rng, -2, 2), cx + gap), 255, th)
    return img


def _draw_lp(size, rng):
    """( — quadratic Bezier bulging LEFT."""
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 5); n = 30
    tx = size // 2 + _ri(rng, 4, 10); ty = _ri(rng, int(size * .06), int(size * .14))
    bx = tx + _ri(rng, -4, 4);       by = size - ty + _ri(rng, -4, 4)
    mx = _ri(rng, int(size * .05), int(size * .18)); my = size // 2 + _ri(rng, -4, 4)
    pts = [[int((1-t)**2*tx + 2*(1-t)*t*mx + t**2*bx),
            int((1-t)**2*ty + 2*(1-t)*t*my + t**2*by)] for t in [i/n for i in range(n+1)]]
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, 255, th)
    return img


def _draw_rp(size, rng):
    """( — quadratic Bezier bulging RIGHT."""
    img = np.zeros((size, size), dtype=np.uint8); th = _ri(rng, 2, 5); n = 30
    tx = size // 2 - _ri(rng, 4, 10); ty = _ri(rng, int(size * .06), int(size * .14))
    bx = tx + _ri(rng, -4, 4);        by = size - ty + _ri(rng, -4, 4)
    mx = size - _ri(rng, int(size * .05), int(size * .18)); my = size // 2 + _ri(rng, -4, 4)
    pts = [[int((1-t)**2*tx + 2*(1-t)*t*mx + t**2*bx),
            int((1-t)**2*ty + 2*(1-t)*t*my + t**2*by)] for t in [i/n for i in range(n+1)]]
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, 255, th)
    return img


_DIGIT_DRAW = {1: _draw_1, 6: _draw_6, 7: _draw_7, 9: _draw_9}
_SYM_DRAW   = {10: _draw_plus, 11: _draw_minus, 12: _draw_mult,
               13: _draw_div,  14: _draw_pow,   15: _draw_lp,
               16: _draw_rp,   17: _draw_eq}


def make_image(lbl, size, rng):
    if lbl <= 9:
        fn = _DIGIT_DRAW.get(lbl)
        return fn(size, rng) if fn else _draw_digit_font(lbl, size, rng)
    return _SYM_DRAW[lbl](size, rng)


def augment(img, rng):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w/2, h/2), _rf(rng, -18, 18), 1.0)
    img = cv2.warpAffine(img, M, (w, h))
    mg  = int(w * 0.07)
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[_ri(rng,0,mg),   _ri(rng,0,mg)],
                      [w-_ri(rng,0,mg), _ri(rng,0,mg)],
                      [w-_ri(rng,0,mg), h-_ri(rng,0,mg)],
                      [_ri(rng,0,mg),   h-_ri(rng,0,mg)]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    noise = rng.normal(0, _rf(rng, 3, 10), img.shape).astype(np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ks = _ri(rng, 1, 2) * 2 + 1
    k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    op = _ri(rng, 0, 2)
    if   op == 0: img = cv2.dilate(img, k)
    elif op == 1: img = cv2.erode(img, k)
    return img


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — DATASET
# ══════════════════════════════════════════════════════════════════

def load_mnist(cap_per_class=1500):
    """Load MNIST capped to `cap_per_class` per digit to reduce digit dominance."""
    print(f"[DATA] Loading MNIST (cap {cap_per_class:,}/class) ...")
    (a, b), (c, d) = mnist.load_data()
    x_all = np.concatenate([a, c]); y_all = np.concatenate([b, d])
    rng = np.random.default_rng(SEED)
    keep_x, keep_y = [], []
    for cls in range(10):
        idx = np.where(y_all == cls)[0]
        chosen = rng.choice(idx, min(cap_per_class, len(idx)), replace=False)
        keep_x.append(x_all[chosen]); keep_y.append(y_all[chosen])
    x = np.concatenate(keep_x); y = np.concatenate(keep_y)
    print(f"       {len(x):,} digit images (capped)")
    return x, y


def elastic_distort(img, rng, alpha=8, sigma=3):
    """Elastic deformation — makes digits look more naturally handwritten."""
    shape = img.shape
    dx = cv2.GaussianBlur(
        (rng.random(shape) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(
        (rng.random(shape) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    x_grid, y_grid = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = np.clip(x_grid + dx, 0, shape[1] - 1).astype(np.float32)
    map_y = np.clip(y_grid + dy, 0, shape[0] - 1).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


def augment(img, rng, strong=False):
    """
    Augmentation pipeline.
    strong=True applies extra transforms (elastic distortion, brightness jitter)
    used for symbols which have fewer real examples.
    """
    h, w = img.shape
    # Rotation
    angle = _rf(rng, -22, 22) if strong else _rf(rng, -18, 18)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h))
    # Perspective warp
    mg  = int(w * 0.09) if strong else int(w * 0.07)
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[_ri(rng,0,mg),   _ri(rng,0,mg)],
                      [w-_ri(rng,0,mg), _ri(rng,0,mg)],
                      [w-_ri(rng,0,mg), h-_ri(rng,0,mg)],
                      [_ri(rng,0,mg),   h-_ri(rng,0,mg)]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    # Elastic distortion (symbols only — adds natural stroke variation)
    if strong and _ri(rng, 0, 1):
        img = elastic_distort(img, rng, alpha=_rf(rng, 4, 10), sigma=_rf(rng, 2, 4))
    # Brightness jitter
    if strong:
        beta = _rf(rng, 0.75, 1.25)
        img = np.clip(img.astype(np.float32) * beta, 0, 255).astype(np.uint8)
    # Gaussian noise
    noise = rng.normal(0, _rf(rng, 3, 12 if strong else 10), img.shape).astype(np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Morphological jitter
    ks = _ri(rng, 1, 2) * 2 + 1
    k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    op = _ri(rng, 0, 2)
    if   op == 0: img = cv2.dilate(img, k)
    elif op == 1: img = cv2.erode(img, k)
    return img


def generate_all(n_digit=2000, n_symbol=4500):
    """
    Build a balanced dataset at 60 % digits / 40 % symbols.

    Budget (approximate, before MNIST cap):
      Digits  : MNIST cap (1 500/cls × 10 = 15 000)
              + 1 aug copy per MNIST image    (~15 000)
              + n_digit generated/cls × 10    (~20 000)
              ≈ 50 000 digit samples

      Symbols : n_symbol/cls × 8 classes ≈ 36 000
              (with per-class boosts for hard symbols)

      Total   ≈ 86 000  →  ~59 % digits / 41 % symbols  ✓

    Strong augmentation is applied to all symbol images to compensate
    for the lack of real-world variety.
    """
    SIZE = 56; rng = np.random.default_rng(SEED)
    imgs, labels = [], []

    # Per-class multipliers — keep hard-to-distinguish symbols better represented
    DBOOST = {1: 1.5, 6: 2.0, 7: 2.0, 9: 1.5}
    SBOOST = {10: 2.0, 11: 1.2, 13: 1.2, 15: 3.0, 16: 2.5, 17: 1.2}

    # ── Generated digits (standard augmentation) ─────────────────────
    print(f"[DATA] Generating digits  ({n_digit:,}/class base) ...")
    for d in range(10):
        n = int(n_digit * DBOOST.get(d, 1.0))
        for _ in range(n):
            raw = make_image(d, SIZE, rng)
            aug = augment(raw, rng, strong=False)
            imgs.append(cv2.resize(aug, (28, 28), interpolation=cv2.INTER_AREA))
            labels.append(d)

    # ── MNIST (capped + 1 augmented copy each) ───────────────────────
    print(f"[DATA] Augmenting MNIST digits (1 aug copy each) ...")
    (mx_tr, my_tr), (mx_te, my_te) = mnist.load_data()
    mx_all = np.concatenate([mx_tr, mx_te]); my_all = np.concatenate([my_tr, my_te])
    mnist_rng = np.random.default_rng(SEED + 1)
    for cls in range(10):
        idx = np.where(my_all == cls)[0]
        chosen = mnist_rng.choice(idx, min(1500, len(idx)), replace=False)
        for ii in chosen:
            aug = augment(mx_all[ii].copy(), rng, strong=False)
            imgs.append(cv2.resize(aug, (28, 28), interpolation=cv2.INTER_AREA))
            labels.append(cls)

    # ── Generated symbols (strong augmentation) ──────────────────────
    print(f"[DATA] Generating symbols ({n_symbol:,}/class base, strong aug) ...")
    for lbl in range(10, NUM_CLASSES):
        n = int(n_symbol * SBOOST.get(lbl, 1.0))
        for _ in range(n):
            raw = make_image(lbl, SIZE, rng)
            aug = augment(raw, rng, strong=True)
            imgs.append(cv2.resize(aug, (28, 28), interpolation=cv2.INTER_AREA))
            labels.append(lbl)

    imgs = np.array(imgs, dtype=np.uint8); labels = np.array(labels, dtype=np.int64)

    # ── Report ratio ─────────────────────────────────────────────────
    n_dig = int(np.sum(labels < 10)); n_sym = int(np.sum(labels >= 10))
    total = len(imgs)
    print(f"       {total:,} total  |  digits {n_dig:,} ({100*n_dig/total:.1f}%)  "
          f"symbols {n_sym:,} ({100*n_sym/total:.1f}%)")
    return imgs, labels


def clean_and_split(x, y):
    print("[DATA] Cleaning ...")
    mask = x.mean(axis=(1, 2)) >= 3; x, y = x[mask], y[mask]
    x = np.clip(x, 0, 255).astype(np.float32) / 255.0
    x = x.reshape(-1, 28, 28, 1)
    print(f"       {len(x):,} samples")
    print("[DATA] Splitting 70/15/15 ...")
    x1, xt, y1, yt = train_test_split(x, y, test_size=0.30, stratify=y, random_state=SEED)
    xv, x2, yv, y2 = train_test_split(xt, yt, test_size=0.50, stratify=yt, random_state=SEED)
    print(f"       train={len(x1):,}  val={len(xv):,}  test={len(x2):,}")
    return (x1, to_categorical(y1, NUM_CLASSES), y1,
            xv, to_categorical(yv, NUM_CLASSES), yv,
            x2, to_categorical(y2, NUM_CLASSES), y2)


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — MODEL
# ══════════════════════════════════════════════════════════════════

def build_model():
    """
    Improved CNN with:
    - Residual skip connections per block to ease gradient flow
    - Slightly wider filters (32→64→128→256)
    - Label smoothing baked into the loss
    - Spatial dropout (targets feature maps, not just neurons)
    """
    def res_block(x, filters):
        skip = layers.Conv2D(filters, 1, padding="same")(x)   # projection shortcut
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Add()([x, skip])
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.SpatialDropout2D(0.25)(x)
        return x

    inp = layers.Input(shape=(28, 28, 1))
    x   = res_block(inp, 64)
    x   = res_block(x,  128)
    x   = res_block(x,  256)
    x   = layers.Flatten()(x)
    x   = layers.Dense(512, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    m   = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(3e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=["accuracy"],
    )
    return m


def get_weights(y_raw):
    """
    Class weights tuned for the new 60:40 digit:symbol ratio.
    Symbols no longer need the blanket 2x boost; only inherently
    confusable classes get a moderate extra nudge.
    """
    from collections import Counter
    counts = Counter(y_raw.tolist()); total = len(y_raw)
    BOOST  = {1:1.5, 6:1.8, 7:1.8, 9:1.5,     # ambiguous digits
              10:1.5, 13:1.5, 15:2.5, 16:2.0}   # +, /, (, )
    return {cls: total / (NUM_CLASSES * counts.get(cls, 1)) * BOOST.get(cls, 1.0)
            for cls in range(NUM_CLASSES)}


def train_model(model, x_tr, y_tr, y_tr_raw, xv, yv):
    print("[TRAIN] Starting ...")
    model.summary()
    cw  = get_weights(y_tr_raw)

    # Stronger online augmentation — especially helps symbols which have
    # less natural variety than MNIST digits.
    gen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.14,
        height_shift_range=0.14,
        zoom_range=0.15,
        shear_range=8,
        fill_mode="nearest",
    )

    # Cosine-decay LR restarts
    steps_per_epoch = len(x_tr) // 128
    total_steps     = 40 * steps_per_epoch
    lr_schedule     = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=3e-4, first_decay_steps=steps_per_epoch * 10,
        t_mul=1.5, m_mul=0.9, alpha=1e-6)
    model.optimizer.learning_rate = lr_schedule
    cbs = [
        callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                monitor="val_accuracy", verbose=1),
        callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True,
                                  monitor="val_accuracy", verbose=1),
    ]
    return model.fit(gen.flow(x_tr, y_tr, batch_size=128),
                     steps_per_epoch=steps_per_epoch,
                     validation_data=(xv, yv),
                     epochs=40, callbacks=cbs, class_weight=cw, verbose=1)


def evaluate_model(model, history, x_te, y_te_oh, y_te_raw):
    loss, acc = model.evaluate(x_te, y_te_oh, verbose=0)
    print(f"\n  Test Accuracy: {acc*100:.2f}%  Loss: {loss:.4f}\n")
    y_pred = np.argmax(model.predict(x_te, verbose=0), axis=1)
    labels = [LABEL_MAP[i] for i in range(NUM_CLASSES)]
    print(classification_report(y_te_raw, y_pred, target_names=labels))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(history.history["accuracy"],     label="Train")
    ax[0].plot(history.history["val_accuracy"], label="Val")
    ax[0].set_title("Accuracy"); ax[0].legend(); ax[0].grid(True)
    ax[1].plot(history.history["loss"],     label="Train")
    ax[1].plot(history.history["val_loss"], label="Val")
    ax[1].set_title("Loss"); ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.savefig("outputs/training_curves.png", dpi=150); plt.close()
    cm = confusion_matrix(y_te_raw, y_pred)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Confusion Matrix")
    plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150); plt.close()
    print("  Plots -> outputs/")


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — PREPROCESSING & SEGMENTATION
#  Returns list of Box namedtuple-like dicts:
#  {x, y, w, h, superscript}
# ══════════════════════════════════════════════════════════════════

def to_binary(src):
    if isinstance(src, str):
        img = cv2.imread(src)
        if img is None: raise FileNotFoundError(src)
    else:
        img = src.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    disp = gray.copy()

    h, w = gray.shape

    # For large images (real photos/scans), work at a sensible scale
    # Target: ~300px tall — enough detail for contours, not so large strokes merge
    target_h = 300
    if h > target_h:
        s    = target_h / h
        gray = cv2.resize(gray, (int(w * s), target_h), interpolation=cv2.INTER_AREA)
    elif h < 120:
        s    = 120 / h
        gray = cv2.resize(gray, (int(w * s), 120), interpolation=cv2.INTER_CUBIC)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if gray.mean() > 127:
        binary = cv2.adaptiveThreshold(gray, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 6)
    else:
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    # Remove speckle noise
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    # Close tiny gaps inside strokes (e.g. broken digit loops) without thinning
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)

    return binary, disp


def _box(x, y, w, h, sup=False):
    return {"x": x, "y": y, "w": w, "h": h, "superscript": sup}


def segment(binary):
    H, W = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return []

    raw = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 4 or h < 4: continue          # absolute minimum
        if w * h < 60: continue              # too small — noise
        if w > W * 0.92: continue            # full-width artefact
        raw.append([x, y, w, h])
    if not raw: return []

    raw = sorted(raw, key=lambda b: b[0])

    # merge overlapping + '=' two-stroke detection
    merged = [list(raw[0])]
    for b in raw[1:]:
        p   = merged[-1]
        gap = b[0] - (p[0] + p[2])
        bw  = p[2] > W * .04 and b[2] > W * .04
        bs  = p[3] < H * .45 and b[3] < H * .45
        vg  = b[1] - (p[1] + p[3])
        eq  = bw and bs and abs(gap) < p[2] * .8 and 0 < vg < H * .30
        if (gap <= 2 and h > H * 0.3) or eq:
            merged[-1] = [min(p[0], b[0]), min(p[1], b[1]),
                          max(p[0]+p[2], b[0]+b[2]) - min(p[0], b[0]),
                          max(p[1]+p[3], b[1]+b[3]) - min(p[1], b[1])]
        else:
            merged.append(list(b))

    # remove narrow artefact slivers before '(' arcs
    cleaned = []; i = 0
    while i < len(merged):
        x, y, w, h = merged[i]
        if i + 1 < len(merged):
            nxt = merged[i + 1]
            if w < h * 0.18 and (nxt[0] - (x + w)) < 5 and nxt[2] >= w * 3.0:
                i += 1; continue
        cleaned.append(merged[i]); i += 1

    if not cleaned: return []

    # ── superscript detection ─────────────────────────────────────
    # A box is a superscript when it is noticeably SMALLER and RAISED
    # compared to the majority of symbols (the "baseline" symbols).
    heights  = [b[3] for b in cleaned]
    bot_edges = [b[1] + b[3] for b in cleaned]
    med_h    = float(np.median(heights))
    med_bot  = float(np.median(bot_edges))

    result = []
    for b in cleaned:
        x, y, w, h = b
        is_small  = h <= med_h  * 0.55
        is_raised = (y + h) <= med_bot * 0.70
        result.append(_box(x, y, w, h, sup=bool(is_small and is_raised)))
    # ✅ Split overly wide boxes (likely merged symbols)
    final = []
    for b in cleaned:
        x, y, w, h = b
        if w > h * 1.3:  # suspiciously wide
            mid = x + w // 2
            final.append([x, y, w // 2, h])
            final.append([mid, y, w // 2, h])
        else:
            final.append(b)

    cleaned = final

    return result


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — CLASSIFICATION
# ══════════════════════════════════════════════════════════════════

def classify(model, binary, boxes, pad=6):
    """Returns list of (label, confidence, is_superscript)."""
    H, W  = binary.shape
    preds = []

    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(W, x + w + pad); y2 = min(H, y + h + pad)
        crop = binary[y1:y2, x1:x2]
        if crop.size == 0: continue

        ch, cw = crop.shape; side = max(ch, cw)
        sq = np.zeros((side, side), dtype=np.uint8)
        sq[(side-ch)//2:(side-ch)//2+ch, (side-cw)//2:(side-cw)//2+cw] = crop
        img28 = cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA)
        probs = model.predict(img28.reshape(1, 28, 28, 1).astype("float32") / 255,
                              verbose=0)[0]

        idx  = int(np.argmax(probs))
        conf = float(probs[idx])
        lbl  = LABEL_MAP[idx]

        # ✅ ALWAYS define these
        aspect = w / max(h, 1)
        top3   = np.argsort(probs)[::-1][:3]

        # fallback only if needed
        # Removed fallbacks; let model predictions stand
        # ✅ Force fix: distinguish 'x' vs '+'
        # Removed edge-based distinction; let model decide
        if conf < 0.0:
            continue
        # ✅ Rule-based correction layer

        # Fix '=' appearing in middle (almost always wrong)
        if lbl == "=":
            # '=' should only appear at the end
            if len(preds) < len(boxes) - 1:
                lbl = "+"

        # Fix '/' vs '*' confusion
        if lbl in ("*", "/"):
            # ❗ if surrounded by numbers → likely '+'
            if len(preds) > 0:
                prev_lbl = preds[-1][0]
                if prev_lbl.isdigit():
                    lbl = "+"
                else:
                    if aspect > 1.8:
                        lbl = "-"
                    elif aspect < 0.6:
                        lbl = "/"
                    else:
                        lbl = "*"

        # ✅ Fix 7 vs x confusion
        if lbl == "7":
            if len(preds) > 0:
                prev_lbl = preds[-1][0]
                # if number before and next likely number → it's x
                if prev_lbl.isdigit():
                    lbl = "x"

        # Fix 'x' vs '-' vs '+'
        if lbl in ("x", "-", "+"):
            edges = cv2.Canny(img28, 50, 150)

            diag = np.sum(np.diag(edges)) + np.sum(np.diag(np.fliplr(edges)))
            vert = np.sum(edges[:, edges.shape[1] // 2])
            hori = np.sum(edges[edges.shape[0] // 2, :])

            if diag > vert + hori * 1.2:
                lbl = "x"
            elif vert > diag and hori > diag:
                lbl = "+"
            else:
                lbl = "-"
        preds.append((lbl, conf, b["superscript"]))

    return preds


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 — EXPRESSION BUILDER & SOLVER
# ══════════════════════════════════════════════════════════════════

def build_expr(preds):
    """
    preds: list of (label, conf, is_superscript)
    - Superscript symbols get ** inserted before them automatically
    - Consecutive digits merge into numbers
    - Implicit * inserted: 2( -> 2*(  )( -> )*(  )2 -> )*2
    """
    
    tokens = []
    for label, conf, is_sup in preds:
        if label == "=":
            continue
        mapped = OP_MAP.get(label, label)
        if is_sup and label.isdigit():
            tokens.append("**")
        tokens.append(mapped)

    parts = []; i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.isdigit():
            num = t
            while i + 1 < len(tokens) and tokens[i+1].isdigit():
                i += 1; num += tokens[i]
            parts.append(num)
        elif t in ("=", "^"):   # "=" is stripped; "^" should never appear (OP_MAP converts it)
            pass
        else:
            parts.append(t)
        i += 1

    while parts and parts[0]  in OPERATORS: parts.pop(0)
    while parts and parts[-1] in OPERATORS: parts.pop()
    # ❗ remove duplicate operators
    cleaned = []
    for tok in parts:
        if cleaned and tok in OPERATORS and cleaned[-1] in OPERATORS:
            continue
        cleaned.append(tok)

    parts = cleaned

    # insert implicit *
    result = []
    for i, tok in enumerate(parts):
        if i > 0:
            prev = result[-1]
            need = (
                    (prev.isdigit() and tok == "(") or
                    (prev == ")" and tok.isdigit()) or
                    (prev == ")" and tok == "(") or
                    (prev.isdigit() and tok in ("x", "*")) or
                    (prev in ("x", "*") and tok.isdigit())
                   )
            if need:
                result.append("*")
        result.append(tok)

    return " ".join(result)


def safe_eval(expr):
    import sympy as sp

    e = expr.strip()
    if not e:
        return None, "Empty — nothing recognised"

    # Replace python-style operators for sympy
    e = e.replace("^", "**")

    try:
        # detect variables automatically
        symbols = sorted(set(re.findall(r'[a-zA-Z]', e)))
        vars_map = {s: sp.symbols(s) for s in symbols}

        parsed = sp.sympify(e, locals=vars_map)

        # CASE 1: equation (contains =)
        if "=" in e:
            left, right = e.split("=")
            left_expr  = sp.sympify(left, locals=vars_map)
            right_expr = sp.sympify(right, locals=vars_map)

            eq = sp.Eq(left_expr, right_expr)

            if vars_map:
                sol = sp.solve(eq, list(vars_map.values()))
                return sol, None
            else:
                return None, "No variables to solve"

        # CASE 2: expression with variables → simplify
        if vars_map:
            simplified = sp.simplify(parsed)
            return str(simplified), None

        # CASE 3: pure numeric
        result = parsed.evalf()
        if result == int(result):
            result = int(result)

        return result, None

    except Exception as ex:
        return None, str(ex)


# ══════════════════════════════════════════════════════════════════
#  SECTION 7 — EXPLANATION
# ══════════════════════════════════════════════════════════════════

def explain(expression, result, error=None):
    if error:
        print(f"\n  Could not solve: {error}"); return
    print(f"\n  Result: {expression} = {result}")
    if isinstance(result, str):
        print("  (Expression contains variables — displayed as written)"); return
    step = 1
    if "(" in expression:
        m = re.search(r'\(([^()]+)\)', expression)
        if m:
            v = safe_eval(m.group(1))[0]
            if v is not None and not isinstance(v, str):
                print(f"  Step {step}: Brackets first  ->  {m.group(1)} = {v}"); step += 1
    if "**" in expression:
        print(f"  Step {step}: Evaluate powers"); step += 1
    if re.search(r'[\*/]', expression.replace("**", "  ")):
        print(f"  Step {step}: Multiply / divide left to right"); step += 1
    if re.search(r'[\+\-]', expression):
        print(f"  Step {step}: Add / subtract left to right"); step += 1
    print(f"  Answer: {expression} = {result}")


# ══════════════════════════════════════════════════════════════════
#  SECTION 8 — VISUALISER
# ══════════════════════════════════════════════════════════════════

def show_result(display, binary, boxes, preds, expr, result, error):
    fig = plt.figure(figsize=(16, 8), facecolor="#0d1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    def dax(ax, title):
        ax.set_facecolor("#161b22")
        ax.set_title(title, color="#c9d1d9", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off"); return ax

    dax(fig.add_subplot(gs[0, 0]), "Input").imshow(display, cmap="gray")

    ax2 = dax(fig.add_subplot(gs[0, 1]), "Segmented")
    vis  = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    COLS = [(0,255,128),(0,180,255),(255,180,0),(255,80,80),(180,80,255)]
    for i, b in enumerate(boxes):
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        cv2.rectangle(vis, (x, y), (x+w, y+h), COLS[i % 5], 2)
    ax2.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    ax3 = dax(fig.add_subplot(gs[0, 2]), "Predictions")
    if preds:
        rows = [[str(i+1), lbl, f"{c*100:.0f}%", "^" if sup else ""]
                for i, (lbl, c, sup) in enumerate(preds)]
        tbl  = ax3.table(cellText=rows, colLabels=["#","Sym","Conf","Sup"],
                         loc="center", cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.2, 1.7)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_facecolor("#21262d" if r == 0 else "#161b22")
            cell.set_text_props(color="#c9d1d9"); cell.set_edgecolor("#30363d")

    ax4 = fig.add_subplot(gs[1, :])
    ax4.set_facecolor("#161b22"); ax4.axis("off")
    txt = f"Error: {error}" if error else f"{expr}  =  {result}"
    col = "#f85149"             if error else "#3fb950"
    ax4.text(0.5, 0.62, "RESULT", ha="center", va="center",
             fontsize=13, color="#8b949e", transform=ax4.transAxes)
    ax4.text(0.5, 0.28, txt, ha="center", va="center",
             fontsize=34, color=col, fontweight="bold",
             transform=ax4.transAxes,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#0d1117",
                       edgecolor=col, linewidth=2))
    fig.suptitle("Handwritten Math Recognizer", color="#c9d1d9",
                 fontsize=14, fontweight="bold", y=0.98)
    out = "outputs/result.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved -> {out}")
    # try to show — silently skip in headless env
    try:
        matplotlib.use("TkAgg")
        plt.show()
    except Exception:
        pass
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  SECTION 9 — PIPELINE
# ══════════════════════════════════════════════════════════════════

def load_model_safe():
    if not os.path.exists(MODEL_PATH):
        print(f"\nNo model at '{MODEL_PATH}'. Run --train first.\n"); sys.exit(1)
    print("Loading model ...")
    m = tf.keras.models.load_model(MODEL_PATH)
    print("Model ready"); return m


def pipeline(model, src, show=True):
    print("\n" + "=" * 55)
    binary, display = to_binary(src)
    boxes           = segment(binary)

    print(f"  Segmented: {len(boxes)} symbol(s)")
    if not boxes:
        print("  No symbols found — check image quality"); return None

    preds = classify(model, binary, boxes)
    for i, (lbl, conf, sup) in enumerate(preds):
        flag = " [low]" if conf < 0.65 else ""
        stag = " [^sup]" if sup else ""
        print(f"  [{i+1}] '{lbl}'  {conf*100:.0f}%{flag}{stag}")

    expr          = build_expr(preds)
    result, error = safe_eval(expr)

    print(f"\n  Expression: '{expr}'")
    if error: print(f"  Error: {error}")
    else:     print(f"  Result: {expr} = {result}")

    explain(expr, result, error)

    if show:
        show_result(display, binary, boxes, preds, expr, result, error)

    # ❗ final cleanup
    expr = expr.replace("+ -", "-")
    expr = expr.replace("- -", "+")
    expr = expr.replace("* *", "*")

    return expr, result


# ══════════════════════════════════════════════════════════════════
#  SECTION 10 — DRAW MODE
# ══════════════════════════════════════════════════════════════════

def draw_mode(model):
    print("\n  DRAW MODE  |  SPACE=solve  R=reset  Q=quit\n")
    CW, CH  = 700, 180
    canvas  = np.ones((CH, CW), dtype=np.uint8) * 255
    drawing = [False]; last = [None]; answer = ["Draw expression, then press SPACE"]

    cv2.namedWindow("Math Recognizer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Math Recognizer", CW * 2, (CH + 60) * 2)

    def mouse(ev, x, y, *_):
        if   ev == cv2.EVENT_LBUTTONDOWN: drawing[0] = True;  last[0] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and drawing[0]:
            if last[0]: cv2.line(canvas, last[0], (x, y), 0, 8, cv2.LINE_AA)
            last[0] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:  drawing[0] = False; last[0] = None

    cv2.setMouseCallback("Math Recognizer", mouse)

    while True:
        disp = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        bar  = np.zeros((60, CW, 3), dtype=np.uint8)
        cv2.putText(bar, answer[0], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 128), 2)
        cv2.imshow("Math Recognizer", np.vstack([disp, bar]))
        key = cv2.waitKey(20) & 0xFF

        if key == ord(" "):
            binary, _ = to_binary(cv2.bitwise_not(canvas))
            boxes = segment(binary)
            if boxes:
                preds = classify(model, binary, boxes)
                expr  = build_expr(preds)
                res, err = safe_eval(expr)
                answer[0] = f"Error: {err}" if err else f"{expr} = {res}"
                if not err: explain(expr, res)
            else:
                answer[0] = "No symbols detected — try again"
        elif key in (ord("r"), ord("R")):
            canvas[:] = 255
            answer[0] = "Draw expression, then press SPACE"
        elif key in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════
#  SECTION 11 — AUTO TEST
# ══════════════════════════════════════════════════════════════════

_CHAR_MAP = {str(i): i for i in range(10)}
_CHAR_MAP.update({"+":10, "-":11, "x":12, "/":13, "^":14, "(":15, ")":16, "=":17})


def _render_test(expr_str):
    rng  = np.random.default_rng()
    cell = 52; pad = 12
    chars = [c for c in expr_str if c in _CHAR_MAP]
    if not chars: return None
    W = len(chars) * (cell + pad) + pad
    canvas = np.ones((cell + pad * 2, W), dtype=np.uint8) * 255
    for i, ch in enumerate(chars):
        img = make_image(_CHAR_MAP[ch], cell, rng)
        x = pad + i * (cell + pad); y = pad
        canvas[y:y+cell, x:x+cell] = 255 - img
    return canvas


def auto_test(model):
    tests = [
        ("8+2", 10), ("12-4", 8), ("6x3", 18), ("8/2", 4),
        ("2^3",  8), ("9-3",  6), ("7+5", 12), ("4x4", 16),
    ]
    print("\n" + "=" * 55 + "\n  AUTO TEST\n" + "=" * 55)
    correct = 0
    for expr_str, expected in tests:
        canvas = _render_test(expr_str)
        if canvas is None:
            print(f"  XX  '{expr_str}'  -- render failed"); continue
        res = pipeline(model, canvas, show=False)
        if res:
            got_expr, got_result = res
            ok = (got_result == expected); correct += int(ok)
            print(f"  {'OK' if ok else 'XX'}  '{expr_str}'  "
                  f"expected={expected}  got={got_result}  ('{got_expr}')")
        else:
            print(f"  XX  '{expr_str}'  -- no output")
    print(f"\n  Score: {correct}/{len(tests)}\n")


# ══════════════════════════════════════════════════════════════════
#  SECTION 12 — EDA
# ══════════════════════════════════════════════════════════════════

def run_eda():
    os.makedirs("outputs/eda", exist_ok=True)
    rng     = np.random.default_rng(SEED)
    PALETTE = sns.color_palette("tab20", NUM_CLASSES)
    CLASSES = [LABEL_MAP[i] for i in range(NUM_CLASSES)]

    def save(name):
        plt.savefig(f"outputs/eda/{name}.png", dpi=150, bbox_inches="tight"); plt.close()
        print(f"  saved -> outputs/eda/{name}.png")

    print("\n[EDA] Loading data ...")
    xd, yd = load_mnist(cap_per_class=1500)
    xg, yg = generate_all(n_digit=2000, n_symbol=4500)
    X = np.concatenate([xd, xg]); Y = np.concatenate([yd, yg])
    print(f"      {len(X):,} total\n")

    counts = [int(np.sum(Y == i)) for i in range(NUM_CLASSES)]
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Class Distribution", fontsize=14, fontweight="bold")
    bars = ax[0].bar(CLASSES, counts, color=PALETTE, edgecolor="black", lw=0.5)
    for b, c in zip(bars, counts):
        ax[0].text(b.get_x() + b.get_width()/2, b.get_height() + 50,
                   f"{c:,}", ha="center", va="bottom", fontsize=7)
    ax[0].grid(axis="y", alpha=0.4)
    ax[1].pie([int(np.sum(Y < 10)), int(np.sum(Y >= 10))],
              labels=[f"Digits\n{int(np.sum(Y<10)):,}", f"Symbols\n{int(np.sum(Y>=10)):,}"],
              colors=["#4C9BE8", "#F28C38"], autopct="%1.1f%%",
              wedgeprops={"edgecolor": "white", "linewidth": 2})
    plt.tight_layout(); save("01_class_distribution")

    N = 5; fig, axes = plt.subplots(NUM_CLASSES, N, figsize=(N*1.8, NUM_CLASSES*1.8))
    fig.suptitle("Samples per Class", fontsize=14, fontweight="bold", y=1.01)
    for cls in range(NUM_CLASSES):
        idx = np.where(Y == cls)[0]
        chosen = rng.choice(idx, min(N, len(idx)), replace=False)
        for col, ii in enumerate(chosen):
            a = axes[cls, col]; a.imshow(X[ii], cmap="gray"); a.axis("off")
            if col == 0:
                a.set_ylabel(LABEL_MAP[cls], fontsize=12, rotation=0,
                             labelpad=20, va="center", fontweight="bold",
                             color=PALETTE[cls])
    plt.tight_layout(); save("02_sample_grid")
    print("\n  EDA done -> outputs/eda/\n")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Handwritten Math Recognizer")
    p.add_argument("--train", action="store_true", help="Train the model")
    p.add_argument("--test",  action="store_true", help="Run auto-test")
    p.add_argument("--eda",   action="store_true", help="Exploratory data analysis")
    p.add_argument("--solve", nargs="?", const="__draw__", metavar="IMAGE",
                   help="Solve: --solve to draw, --solve img.png for file")
    args = p.parse_args()

    if args.train:
        print("=" * 55 + "\n  TRAINING  — Balanced 60:40 Dataset\n" + "=" * 55)
        xd, yd = load_mnist(cap_per_class=1500)
        xg, yg = generate_all(n_digit=2000, n_symbol=4500)
        X = np.concatenate([xd, xg]); Y = np.concatenate([yd, yg])
        print(f"  Total: {len(X):,} samples | {NUM_CLASSES} classes\n")
        x_tr, y_tr, y_tr_r, xv, yv, _, x_te, y_te, y_te_r = clean_and_split(X, Y)
        m = build_model()
        h = train_model(m, x_tr, y_tr, y_tr_r, xv, yv)
        evaluate_model(m, h, x_te, y_te, y_te_r)
        with open(LABEL_PATH, "w") as f: json.dump(LABEL_MAP, f, indent=2)
        print(f"\n  Model saved -> {MODEL_PATH}")
        print("  Run: python math_recognizer.py --test\n")

    elif args.test:
        auto_test(load_model_safe())

    elif args.eda:
        run_eda()

    elif args.solve is not None:
        m = load_model_safe()
        if args.solve == "__draw__":
            draw_mode(m)
        else:
            pipeline(m, args.solve, show=True)

    else:
        p.print_help()
        print("\nQuick start:")
        print("  python math_recognizer.py --train")
        print("  python math_recognizer.py --test")
        print("  python math_recognizer.py --solve")
        print("  python math_recognizer.py --solve image.png\n")


if __name__ == "__main__":
    main()
