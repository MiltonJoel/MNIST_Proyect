"""Medir precisión:  python -m mnist_nn.evaluate --test Tester_Files/mnist_test.csv"""

from __future__ import annotations

import argparse

import numpy as np

from .data import load_csv
from .network import NeuralNetwork
from .paths import DEFAULT_CONFIG, DEFAULT_WEIGHTS


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evalúa la red guardada sobre un CSV de MNIST.")
    p.add_argument("--test", required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = p.parse_args(argv)

    net = NeuralNetwork.from_config(args.config, args.weights)
    X, y = load_csv(args.test)
    pred = net.predict(X)
    print(f"precisión: {np.mean(pred == y):.4f} sobre {len(y)} muestras")
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    print("matriz de confusión (filas = real, columnas = predicho):")
    print("     " + " ".join(f"{d:5d}" for d in range(10)))
    for d in range(10):
        print(f"{d:3d}  " + " ".join(f"{v:5d}" for v in matrix[d]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
