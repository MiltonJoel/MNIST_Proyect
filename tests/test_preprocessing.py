import numpy as np
from PIL import Image, ImageDraw

from mnist_nn.preprocessing import preprocess, to_mnist_array


def _canvas_with_box(box, size=280):
    img = Image.new("L", (size, size), 255)
    ImageDraw.Draw(img).rectangle(box, fill=0)
    return img


def test_lienzo_vacio_devuelve_none():
    assert preprocess(Image.new("L", (280, 280), 255)) is None


def test_salida_tamano_y_rango():
    out = preprocess(_canvas_with_box((100, 50, 130, 230)))
    assert out.shape == (784,)
    assert out.min() >= 0.01 - 1e-9 and out.max() <= 1.0 + 1e-9


def test_trazo_queda_claro_sobre_fondo_oscuro():
    arr = to_mnist_array(_canvas_with_box((100, 50, 130, 230)))
    assert arr[0, 0] == 0  # esquina = fondo
    assert arr.max() > 200  # trazo


def test_digito_centrado_aunque_se_dibuje_en_una_esquina():
    arr = to_mnist_array(_canvas_with_box((5, 5, 40, 80)))
    ys, xs = np.indices(arr.shape)
    cy, cx = (ys * arr).sum() / arr.sum(), (xs * arr).sum() / arr.sum()
    assert abs(cy - 13.5) <= 1 and abs(cx - 13.5) <= 1


def test_digito_entra_en_caja_de_20():
    arr = to_mnist_array(_canvas_with_box((10, 10, 270, 270)))
    rows = np.where((arr > 30).any(axis=1))[0]
    assert rows[-1] - rows[0] + 1 <= 21


def test_trazo_claro_sobre_oscuro():
    img = Image.new("L", (100, 100), 0)
    ImageDraw.Draw(img).rectangle((40, 20, 60, 80), fill=255)
    assert preprocess(img, dark_on_light=False) is not None
    # Si se lo trata como oscuro sobre claro, el "trazo" sería el fondo entero.
    assert not np.allclose(preprocess(img, dark_on_light=False), preprocess(img, dark_on_light=True))


def test_png_con_transparencia():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))  # fondo transparente
    ImageDraw.Draw(img).rectangle((40, 20, 60, 80), fill=(0, 0, 0, 255))
    arr = to_mnist_array(img)
    assert arr[0, 0] == 0 and arr.max() > 200
