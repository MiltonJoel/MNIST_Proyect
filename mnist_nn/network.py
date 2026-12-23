"""Red neuronal feedforward de una capa oculta, implementada solo con NumPy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoide numéricamente estable (no da overflow con valores muy negativos)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


class NeuralNetwork:
    """Perceptrón 784-H-10 con activación sigmoide y retropropagación (error cuadrático)."""

    def __init__(
        self,
        input_nodes: int,
        hidden_nodes: int,
        output_nodes: int,
        learning_rate: float,
        seed: int | None = None,
    ) -> None:
        if min(input_nodes, hidden_nodes, output_nodes) <= 0:
            raise ValueError("la cantidad de nodos tiene que ser positiva")
        if learning_rate <= 0:
            raise ValueError("learning_rate tiene que ser positivo")
        self.inodes = int(input_nodes)
        self.hnodes = int(hidden_nodes)
        self.onodes = int(output_nodes)
        self.lr = float(learning_rate)
        rng = np.random.default_rng(seed)
        # Inicialización con desvío 1/sqrt(nodos de entrada a la capa) para no saturar la sigmoide.
        self.wih = rng.normal(0.0, self.inodes**-0.5, (self.hnodes, self.inodes))
        self.who = rng.normal(0.0, self.hnodes**-0.5, (self.onodes, self.hnodes))

    # ------------------------------------------------------------------ cálculo
    def _forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = sigmoid(self.wih @ inputs)
        output = sigmoid(self.who @ hidden)
        return hidden, output

    def _as_columns(self, values, size: int, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        else:
            arr = arr.T  # (muestras, features) -> (features, muestras)
        if arr.shape[0] != size:
            raise ValueError(f"{name} tiene {arr.shape[0]} valores, se esperaban {size}")
        return arr

    def query(self, inputs) -> np.ndarray:
        """Propagación hacia adelante.

        Con un vector de 784 valores devuelve una columna (10, 1), como el código original.
        Con una matriz (n, 784) devuelve (10, n).
        """
        x = self._as_columns(inputs, self.inodes, "la entrada")
        return self._forward(x)[1]

    def predict(self, inputs) -> np.ndarray:
        """Devuelve el dígito más probable de cada muestra."""
        return np.argmax(self.query(inputs), axis=0)

    def train(self, inputs, targets) -> float:
        """Un paso de descenso por gradiente sobre E = 0.5 * sum((t - o)^2).

        Acepta una muestra (vectores) o un mini-lote (matrices (n, 784) y (n, 10)).
        Devuelve el error cuadrático medio antes de actualizar.
        """
        x = self._as_columns(inputs, self.inodes, "la entrada")
        t = self._as_columns(targets, self.onodes, "el objetivo")
        if x.shape[1] != t.shape[1]:
            raise ValueError("entradas y objetivos tienen distinta cantidad de muestras")
        hidden, output = self._forward(x)
        output_errors = t - output
        output_delta = output_errors * output * (1.0 - output)
        # El error de la capa oculta se propaga desde el delta de salida (ya multiplicado por la
        # derivada de la sigmoide) y con los pesos de antes de actualizarlos: es el gradiente exacto.
        hidden_delta = (self.who.T @ output_delta) * hidden * (1.0 - hidden)
        self.who += self.lr * output_delta @ hidden.T
        self.wih += self.lr * hidden_delta @ x.T
        return float(np.mean(output_errors**2))

    def accuracy(self, inputs, labels) -> float:
        labels = np.asarray(labels).astype(int)
        return float(np.mean(self.predict(inputs) == labels))

    # ------------------------------------------------------------ persistencia
    def config(self) -> dict:
        return {
            "input_nodes": self.inodes,
            "hidden_nodes": self.hnodes,
            "output_nodes": self.onodes,
            "learning_rate": self.lr,
        }

    def save(self, config_path: str | Path, weights_path: str | Path) -> None:
        """Guarda la configuración (JSON) y los pesos (npz con claves wih/who)."""
        Path(config_path).write_text(json.dumps(self.config(), indent=2) + "\n", encoding="utf-8")
        np.savez(weights_path, wih=self.wih, who=self.who)

    @classmethod
    def from_config(
        cls, config_path: str | Path = "nn_config.json", weights_path: str | Path = "pesos.npz"
    ) -> "NeuralNetwork":
        """Carga una red guardada y valida que los pesos coincidan con la configuración."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model = cls(
            config["input_nodes"],
            config["hidden_nodes"],
            config["output_nodes"],
            config["learning_rate"],
        )
        with np.load(weights_path) as weights:
            wih = np.array(weights["wih"], dtype=np.float64)
            who = np.array(weights["who"], dtype=np.float64)
        if wih.shape != model.wih.shape or who.shape != model.who.shape:
            raise ValueError(
                f"los pesos de {weights_path} ({wih.shape}, {who.shape}) no coinciden con "
                f"{config_path} ({model.wih.shape}, {model.who.shape})"
            )
        model.wih, model.who = wih, who
        return model
