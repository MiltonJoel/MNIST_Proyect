import json

import numpy as np
import pytest

from mnist_nn import NeuralNetwork, sigmoid
from mnist_nn.data import one_hot


def test_sigmoid_valores_y_estabilidad():
    with np.errstate(over="raise"):  # falla si hay overflow
        out = sigmoid(np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0]))
    assert out[2] == pytest.approx(0.5)
    assert out[0] == pytest.approx(0.0) and out[-1] == pytest.approx(1.0)
    assert out[1] == pytest.approx(1 / (1 + np.e))
    assert np.allclose(out[1] + out[3], 1.0)


def test_formas_de_salida():
    net = NeuralNetwork(784, 200, 10, 0.1, seed=0)
    assert net.wih.shape == (200, 784) and net.who.shape == (10, 200)
    assert net.query(np.random.rand(784)).shape == (10, 1)
    batch = np.random.rand(5, 784)
    out = net.query(batch)
    assert out.shape == (10, 5)
    assert np.all((out > 0) & (out < 1))
    assert net.predict(batch).shape == (5,)


def test_query_por_lote_igual_a_una_por_una():
    net = NeuralNetwork(20, 7, 4, 0.1, seed=1)
    batch = np.random.default_rng(2).random((6, 20))
    together = net.query(batch)
    for i in range(6):
        assert np.allclose(together[:, i], net.query(batch[i]).ravel())


def test_entrada_de_tamano_incorrecto():
    net = NeuralNetwork(784, 10, 10, 0.1)
    with pytest.raises(ValueError):
        net.query(np.zeros(783))
    with pytest.raises(ValueError):
        net.train(np.zeros(784), np.zeros(9))


@pytest.mark.parametrize("args", [(0, 5, 3, 0.1), (4, 5, 3, 0.0), (4, -1, 3, 0.1)])
def test_parametros_invalidos(args):
    with pytest.raises(ValueError):
        NeuralNetwork(*args)


def _loss(net, x, t):
    return 0.5 * np.sum((t - net.query(x).ravel()) ** 2)


def test_retropropagacion_coincide_con_gradiente_numerico():
    """El paso de train() tiene que ser -lr * dE/dW con E = 0.5 * sum((t - o)^2)."""
    rng = np.random.default_rng(3)
    net = NeuralNetwork(6, 4, 3, 0.5, seed=4)
    x, t = rng.random(6), np.array([0.01, 0.99, 0.01])
    wih0, who0 = net.wih.copy(), net.who.copy()

    def numeric_grad(name):
        w = getattr(net, name)
        grad = np.zeros_like(w)
        eps = 1e-6
        for idx in np.ndindex(w.shape):
            orig = w[idx]
            w[idx] = orig + eps
            plus = _loss(net, x, t)
            w[idx] = orig - eps
            minus = _loss(net, x, t)
            w[idx] = orig
            grad[idx] = (plus - minus) / (2 * eps)
        return grad

    g_ih, g_ho = numeric_grad("wih"), numeric_grad("who")
    net.train(x, t)
    assert np.allclose(net.wih - wih0, -net.lr * g_ih, atol=1e-8)
    assert np.allclose(net.who - who0, -net.lr * g_ho, atol=1e-8)


def test_entrenar_baja_el_error_y_aprende_un_problema_chico():
    rng = np.random.default_rng(5)
    centers = rng.random((3, 10))
    labels = rng.integers(0, 3, 300)
    X = np.clip(centers[labels] + rng.normal(0, 0.05, (300, 10)), 0, 1)
    T = one_hot(labels, 3)
    net = NeuralNetwork(10, 8, 3, 0.5, seed=6)
    first = np.mean([net.train(X[i], T[i]) for i in range(300)])
    for _ in range(20):
        last = np.mean([net.train(X[i], T[i]) for i in range(300)])
    assert last < first
    assert net.accuracy(X, labels) > 0.95


def test_entrenar_por_lote():
    net = NeuralNetwork(4, 3, 2, 0.1, seed=0)
    before = net.who.copy()
    net.train(np.random.rand(5, 4), one_hot([0, 1, 0, 1, 1], 2))
    assert not np.allclose(before, net.who)


def test_guardar_y_cargar(tmp_path):
    net = NeuralNetwork(12, 5, 3, 0.2, seed=7)
    cfg, w = tmp_path / "cfg.json", tmp_path / "w.npz"
    net.save(cfg, w)
    loaded = NeuralNetwork.from_config(cfg, w)
    assert json.loads(cfg.read_text()) == net.config()
    x = np.random.rand(12)
    assert np.allclose(loaded.query(x), net.query(x))


def test_cargar_pesos_que_no_coinciden_con_la_config(tmp_path):
    net = NeuralNetwork(12, 5, 3, 0.2)
    cfg, w = tmp_path / "cfg.json", tmp_path / "w.npz"
    net.save(cfg, w)
    cfg.write_text(json.dumps({**net.config(), "hidden_nodes": 6}))
    with pytest.raises(ValueError, match="no coinciden"):
        NeuralNetwork.from_config(cfg, w)
