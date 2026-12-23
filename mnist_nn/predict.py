"""Clasificar una imagen:  python -m mnist_nn.predict Tester_Files/foto.PNG"""

from __future__ import annotations

import argparse
import sys

from PIL import Image

from .network import NeuralNetwork
from .paths import DEFAULT_CONFIG, DEFAULT_WEIGHTS
from .preprocessing import preprocess


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Predice el dígito de una imagen.")
    p.add_argument("image")
    p.add_argument("--light-on-dark", action="store_true", help="la imagen es trazo claro sobre fondo oscuro")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = p.parse_args(argv)

    net = NeuralNetwork.from_config(args.config, args.weights)
    with Image.open(args.image) as img:
        data = preprocess(img, dark_on_light=not args.light_on_dark)
    if data is None:
        print("la imagen no tiene ningún trazo", file=sys.stderr)
        return 1
    out = net.query(data).flatten()
    pred = int(out.argmax())
    print(f"dígito: {pred} (confianza ≈ {out[pred]:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
