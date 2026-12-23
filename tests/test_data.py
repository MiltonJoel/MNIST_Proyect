import numpy as np
import pytest

from mnist_nn.data import load_csv, one_hot, scale_pixels


def _row(label, value=0):
    return ",".join([str(label)] + [str(value)] * 784)


def test_scale_pixels_rango():
    out = scale_pixels([0, 255])
    assert out[0] == pytest.approx(0.01) and out[1] == pytest.approx(1.0)


def test_one_hot():
    t = one_hot([2, 0])
    assert t.shape == (2, 10)
    assert t[0, 2] == 0.99 and t[1, 0] == 0.99
    assert np.isclose(t.sum(axis=1), 0.99 + 9 * 0.01).all()


def test_load_csv_sin_encabezado(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(_row(3, 255) + "\n" + _row(7) + "\n")
    X, y = load_csv(p)
    assert X.shape == (2, 784)
    assert list(y) == [3, 7]
    assert X[0, 0] == pytest.approx(1.0) and X[1, 0] == pytest.approx(0.01)


def test_load_csv_con_encabezado(tmp_path):
    p = tmp_path / "b.csv"
    header = "label," + ",".join(f"p{i}" for i in range(784))
    p.write_text(header + "\n" + _row(1) + "\n")
    X, y = load_csv(p)
    assert X.shape == (1, 784) and list(y) == [1]


def test_load_csv_una_sola_fila(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text(_row(9) + "\n")
    X, y = load_csv(p)
    assert X.shape == (1, 784)


def test_load_csv_errores(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "no_existe.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n")
    with pytest.raises(ValueError):
        load_csv(bad)
    bad.write_text(_row(12) + "\n")
    with pytest.raises(ValueError):
        load_csv(bad)
