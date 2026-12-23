"""Punto de entrada de la app de dibujo (también lo usa PyInstaller para el .exe)."""

from mnist_nn.app import main

if __name__ == "__main__":
    raise SystemExit(main())
