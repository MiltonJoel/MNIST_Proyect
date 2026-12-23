"""Entrenar desde la consola:  python -m mnist_nn.train --train Tester_Files/mnist_train.csv"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .data import load_csv, one_hot
from .network import NeuralNetwork


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Entrena la red MNIST y guarda config + pesos.")
    p.add_argument("--train", required=True, help="CSV de entrenamiento (etiqueta + 784 píxeles)")
    p.add_argument("--test", help="CSV para medir la precisión al final de cada época")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--hidden", type=int, default=200, help="nodos de la capa oculta")
    p.add_argument("--lr", type=float, default=0.5, help="tasa de aprendizaje")
    p.add_argument("--seed", type=int, default=0)
    # Por defecto en una carpeta aparte, para no pisar el modelo que trae el repo.
    p.add_argument("--config-out", default="modelo_entrenado/nn_config.json")
    p.add_argument("--weights-out", default="modelo_entrenado/pesos.npz")
    return p


def train(net: NeuralNetwork, X, y, epochs: int, seed: int = 0, X_test=None, y_test=None, log=print):
    """Descenso por gradiente estocástico, una muestra por paso, mezclando cada época."""
    rng = np.random.default_rng(seed)
    targets = one_hot(y, net.onodes)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        for i in rng.permutation(len(X)):
            net.train(X[i], targets[i])
        msg = f"época {epoch}/{epochs} ({time.perf_counter() - start:.1f}s)"
        if X_test is not None:
            msg += f" precisión test = {net.accuracy(X_test, y_test):.4f}"
        log(msg)
    return net


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs < 1:
        print("--epochs tiene que ser al menos 1", file=sys.stderr)
        return 2
    X, y = load_csv(args.train)
    X_test = y_test = None
    if args.test:
        X_test, y_test = load_csv(args.test)
    net = NeuralNetwork(X.shape[1], args.hidden, 10, args.lr, seed=args.seed)
    train(net, X, y, args.epochs, seed=args.seed, X_test=X_test, y_test=y_test)
    for out in (args.config_out, args.weights_out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    net.save(args.config_out, args.weights_out)
    print(f"guardado: {args.config_out} y {args.weights_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
