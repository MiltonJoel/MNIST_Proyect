"""Lleva un dibujo o una foto al formato que espera la red (como en MNIST)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .data import scale_pixels

# MNIST centra cada dígito en una caja de 20x20 dentro de 28x28, por centro de masa.
DIGIT_BOX = 20
SIZE = 28


def _ink_image(image: Image.Image, dark_on_light: bool) -> Image.Image:
    """Escala de grises con el trazo claro (255) sobre fondo negro (0), como MNIST."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        background = Image.new("RGBA", image.size, (255, 255, 255, 255) if dark_on_light else (0, 0, 0, 255))
        image = Image.alpha_composite(background, image.convert("RGBA"))
    gray = image.convert("L")
    return ImageOps.invert(gray) if dark_on_light else gray


def to_mnist_array(image: Image.Image, dark_on_light: bool = True, threshold: int = 30) -> np.ndarray | None:
    """Devuelve una matriz 28x28 (0-255, trazo claro) o None si la imagen está vacía."""
    ink = np.asarray(_ink_image(image, dark_on_light), dtype=np.float64)
    mask = ink > threshold
    if not mask.any():
        return None
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    crop = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    # Escala manteniendo la proporción para que el lado mayor mida DIGIT_BOX.
    h, w = crop.shape
    scale = DIGIT_BOX / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)
    small_arr = np.asarray(small, dtype=np.float64)

    # Pega en el centro y después corrige por centro de masa.
    canvas = np.zeros((SIZE, SIZE))
    top, left = (SIZE - new_h) // 2, (SIZE - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = small_arr
    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy, cx = (ys * canvas).sum() / total, (xs * canvas).sum() / total
        dy, dx = int(round(SIZE / 2 - 0.5 - cy)), int(round(SIZE / 2 - 0.5 - cx))
        canvas = _shift(canvas, dy, dx)
    return np.clip(canvas, 0, 255)


def _shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(arr)
    h, w = arr.shape
    ys = slice(max(dy, 0), min(h + dy, h)), slice(max(-dy, 0), min(h - dy, h))
    xs = slice(max(dx, 0), min(w + dx, w)), slice(max(-dx, 0), min(w - dx, w))
    out[ys[0], xs[0]] = arr[ys[1], xs[1]]
    return out


def preprocess(image: Image.Image, dark_on_light: bool = True) -> np.ndarray | None:
    """Vector de 784 valores en [0.01, 1.0] listo para `NeuralNetwork.query`, o None si está vacía."""
    arr = to_mnist_array(image, dark_on_light=dark_on_light)
    if arr is None:
        return None
    return scale_pixels(arr.flatten())
