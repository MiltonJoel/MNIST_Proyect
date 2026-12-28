# Reconocimiento de dígitos con NumPy

[![tests](https://github.com/MiltonJoel/MNIST_Proyect/actions/workflows/tests.yml/badge.svg)](https://github.com/MiltonJoel/MNIST_Proyect/actions/workflows/tests.yml)

Dibujá un número con el mouse y mirá cómo lo clasifica una red neuronal implementada desde cero. El proyecto incluye la [retropropagación en NumPy](mnist_nn/network.py), el [preprocesamiento de trazos](mnist_nn/preprocessing.py) y una [app de escritorio con Tkinter](mnist_nn/app.py).

| Entrada de ejemplo | Predicción | Arquitectura | Aciertos en MNIST |
| :---: | :---: | :---: | :---: |
| <img src="Tester_Files/foto.PNG" alt="Tres manuscrito" width="68"> | **3** | 784 → 200 → 10 | **97,42 %** |

## Probar los pesos incluidos

Después de la [instalación](#instalación), podés reproducir el ejemplo y medir el rendimiento desde la terminal, sin entrenar la red ni abrir una ventana.

```bash
python -m mnist_nn.predict Tester_Files/foto.PNG
python -m mnist_nn.evaluate --test Tester_Files/mnist_test.csv
```

<details>
<summary><strong>¿En qué se equivoca la red?</strong> Ver los 258 errores por dígito</summary>

Los pesos de [pesos.npz](pesos.npz) clasificaron correctamente 9.742 de las 10.000 imágenes del CSV de prueba. Las confusiones más frecuentes fueron leer un **4** o un **7** como **9**, con 14 casos de cada tipo. La tasa de aciertos en dibujos hechos con el mouse puede ser distinta.

![Matriz de confusión. Las filas indican el dígito real y las columnas la predicción. Cada punto representa cero casos.](docs/confusion.svg)

</details>

## Uso rápido (Windows, sin instalar nada)

Bajá `dist.rar` de la [release v1](https://github.com/MiltonJoel/MNIST_Proyect/releases/tag/v1),
descomprimilo y abrí `DibujaDigito.exe`.

## Instalación

Requiere Python 3.11 o más nuevo.

```bash
git clone https://github.com/MiltonJoel/MNIST_Proyect.git
cd MNIST_Proyect
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`tkinter` viene con Python en Windows y macOS. En Ubuntu/Debian se instala con
`sudo apt install python3-tk`.

## Usar la app

```bash
python main.py
```

Dibujá un dígito en el lienzo y tocá **Predecir** (o Enter). **Borrar** (o Esc) limpia el lienzo.
No hace falta dibujar centrado ni grande: la app recorta el trazo, lo escala a 20×20 y lo centra
por centro de masa en 28×28, igual que las imágenes de MNIST.

Para usar otro modelo: `python main.py --config ruta/nn_config.json --weights ruta/pesos.npz`.

## Comandos de consola

| Qué | Comando |
| --- | --- |
| Medir precisión y ver la matriz de confusión | `python -m mnist_nn.evaluate --test Tester_Files/mnist_test.csv` |
| Clasificar una imagen (trazo oscuro sobre fondo claro) | `python -m mnist_nn.predict Tester_Files/foto.PNG` |
| Clasificar una imagen con trazo claro sobre fondo oscuro | `python -m mnist_nn.predict imagen.png --light-on-dark` |
| Entrenar un modelo nuevo | `python -m mnist_nn.train --train Tester_Files/mnist_train.csv --test Tester_Files/mnist_test.csv` |

### Entrenar

El set completo de entrenamiento (`mnist_train.csv`, 60.000 filas) no está en el repo porque es
muy pesado. Sirve cualquier CSV de MNIST con el formato `etiqueta,p1,...,p784` (con o sin fila
de encabezado), por ejemplo el dataset "MNIST in CSV" de Kaggle. Guardalo en
`Tester_Files/mnist_train.csv`. Para una prueba rápida está `Tester_Files/mnist_train_100.csv`.

Opciones: `--epochs` (5), `--hidden` (200), `--lr` (0.5), `--seed` (0).
El modelo nuevo se guarda en `modelo_entrenado/` para no pisar el que trae el repo. Para que la
app lo use, copiá `modelo_entrenado/nn_config.json` y `modelo_entrenado/pesos.npz` a la raíz, o
pasalos con `--config` y `--weights`.

### Notebook

`neuronalnet.ipynb` hace el mismo entrenamiento paso a paso y guarda el resultado en
`modelo_notebook/`.

```bash
pip install -r requirements-notebook.txt
jupyter lab neuronalnet.ipynb
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Cubren la sigmoide (sin overflow), la propagación hacia adelante (una muestra y por lote),
que la retropropagación coincida con el gradiente numérico, el guardado y la carga del modelo,
la lectura de CSV, el preprocesado de dibujos y fotos, los comandos de consola y la precisión
de los pesos incluidos. GitHub Actions los corre en Python 3.11, 3.12 y 3.13 en cada push.

## Generar el ejecutable (Windows)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name DibujaDigito --add-data "nn_config.json;." --add-data "pesos.npz;." main.py
```

El `.exe` queda en `dist/`. En Linux/macOS cambiá `;` por `:` en `--add-data`.

## Estructura

```
main.py              punto de entrada de la app
mnist_nn/
  network.py         la red: query, train, save, from_config
  data.py            lectura de CSV, escalado de píxeles y objetivos one-hot
  preprocessing.py   dibujo o foto -> vector de 784 valores como MNIST
  app.py             interfaz Tkinter
  train.py           entrenamiento por consola
  evaluate.py        precisión y matriz de confusión
  predict.py         clasificar una imagen
nn_config.json       tamaño de la red y tasa de aprendizaje
pesos.npz            pesos entrenados (wih: 200×784, who: 10×200)
neuronalnet.ipynb    notebook de entrenamiento
Tester_Files/        CSV de prueba e imagen de ejemplo
tests/               tests con pytest
```

## Cómo funciona

- Entrada: los 784 píxeles escalados a [0.01, 1.0]. Objetivo: 0.99 en el dígito correcto y 0.01 en el resto.
- Capa oculta y de salida con sigmoide. Pesos iniciales con distribución normal de desvío 1/√(entradas a la capa).
- Entrenamiento: descenso por gradiente estocástico sobre el error cuadrático `0.5·Σ(t − o)²`,
  una muestra por paso, mezclando el orden en cada época.
