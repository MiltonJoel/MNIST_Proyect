"""Rutas a los archivos del modelo, que funcionan desde cualquier carpeta y en el .exe."""

from __future__ import annotations

import sys
from pathlib import Path


def base_dir() -> Path:
    # PyInstaller descomprime los datos en sys._MEIPASS; si no, la raíz del repo.
    frozen = getattr(sys, "_MEIPASS", None)
    return Path(frozen) if frozen else Path(__file__).resolve().parent.parent


DEFAULT_CONFIG = base_dir() / "nn_config.json"
DEFAULT_WEIGHTS = base_dir() / "pesos.npz"
