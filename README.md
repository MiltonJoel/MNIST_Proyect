Este proyecto se basa en entrenar/probar una red neuronal simple para MNIST y una interfaz gráfica para dibujar y predecir dígitos.

- Archivos principales
  - main.py — contiene la implementación de la interfaz y la carga/uso del modelo.
  - neuronalnet.ipynb — notebook para entrenar y probar la red (incluye su propia clase [`neuralNetwork`](neuronalnet.ipynb] en la celda).
  - nn_config.json — configuración (número de nodos y tasa de aprendizaje)
  - pesos.npz — pesos guardados (matrices)
  - ProyectMNIST_v1 — archivos del build/paquete (ej. ProyectMNIST_v1/DibujaDigito.spec)
  - Tester_Files — CSVs y ejemplos para entrenar/probar (p. ej. `mnist_train.csv`, `mnist_test.csv`, imágenes de ejemplo)

- Cómo ejecutar desde consola
  1. Asegúrate de tener Python 3.x y dependencias instaladas: numpy, pillow, scipy (para el notebook), imageio, tkinter.
  2. Correr la GUI:
  -python main.py
  3. Desde el notebook puedes entrenar y guardar pesos en `nn_weights.npz` y generar nn_config.json (ver celdas en neuronalnet.ipynb).

- Uso rápido, Descargar la release y ejecutar el archivo "DibujaDigito.exe"

- Notas y consejos
  - El notebook entrena la red y guarda pesos con `numpy.savez('nn_weights.npz', ...)`. Si usas esos pesos en la GUI, renómbralos o ajusta la ruta.
