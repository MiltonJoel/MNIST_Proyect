"""Pruebas con los pesos que vienen en el repo (pesos.npz + nn_config.json)."""

from pathlib import Path

import pytest
from PIL import Image

from mnist_nn import NeuralNetwork
from mnist_nn.data import load_csv
from mnist_nn.paths import DEFAULT_CONFIG, DEFAULT_WEIGHTS
from mnist_nn.preprocessing import preprocess

FILES = Path(__file__).resolve().parent.parent / "Tester_Files"


@pytest.fixture(scope="module")
def net():
    return NeuralNetwork.from_config(DEFAULT_CONFIG, DEFAULT_WEIGHTS)


def test_config_y_pesos_coinciden(net):
    assert (net.inodes, net.hnodes, net.onodes) == (784, 200, 10)


def test_precision_en_test(net):
    X, y = load_csv(FILES / "mnist_test.csv")
    assert net.accuracy(X[:2000], y[:2000]) > 0.95


def test_foto_de_ejemplo_es_un_tres(net):
    with Image.open(FILES / "foto.PNG") as img:
        data = preprocess(img)
    assert int(net.predict(data)[0]) == 3
