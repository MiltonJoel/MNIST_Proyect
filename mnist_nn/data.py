"""Lectura de los CSV de MNIST (formato: etiqueta, 784 píxeles 0-255)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

N_PIXELS = 784
N_CLASSES = 10


def scale_pixels(pixels) -> np.ndarray:
    """Lleva píxeles 0-255 (trazo claro sobre fondo negro, como MNIST) al rango [0.01, 1.0]."""
    return np.asarray(pixels, dtype=np.float64) / 255.0 * 0.99 + 0.01


def one_hot(labels, n_classes: int = N_CLASSES) -> np.ndarray:
    """Objetivos 0.01 / 0.99 (la sigmoide nunca llega a 0 ni a 1)."""
    labels = np.asarray(labels).astype(int)
    targets = np.full((labels.size, n_classes), 0.01)
    targets[np.arange(labels.size), labels] = 0.99
    return targets


def load_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (X, y): X de forma (n, 784) ya escalada y y con las etiquetas enteras.

    Ignora una fila de encabezado si existe (mnist_test.csv la trae).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no existe el archivo de datos: {path}")
    with path.open("r", encoding="utf-8") as f:
        first = f.readline()
    skip = 0 if first.split(",", 1)[0].strip().isdigit() else 1
    data = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)
    if data.shape[1] != N_PIXELS + 1:
        raise ValueError(f"{path}: se esperaban {N_PIXELS + 1} columnas y hay {data.shape[1]}")
    labels = data[:, 0].astype(int)
    if labels.min() < 0 or labels.max() >= N_CLASSES:
        raise ValueError(f"{path}: hay etiquetas fuera de 0-9")
    return scale_pixels(data[:, 1:]), labels
