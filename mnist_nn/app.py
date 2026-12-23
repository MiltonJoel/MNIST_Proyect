"""Interfaz Tkinter: dibujás un dígito y la red lo clasifica."""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw

from .network import NeuralNetwork
from .paths import DEFAULT_CONFIG, DEFAULT_WEIGHTS
from .preprocessing import preprocess


class DrawApp:
    canvas_size = 280
    brush_width = 18

    def __init__(self, root: tk.Tk, nn: NeuralNetwork) -> None:
        self.root = root
        self.nn = nn
        self.last = None
        root.title("Dibujá un dígito entre 0 y 9")
        root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=self.canvas_size, height=self.canvas_size, bg="white", cursor="pencil")
        self.canvas.grid(row=0, column=0, padx=10, pady=10, columnspan=3)

        self.img = Image.new("L", (self.canvas_size, self.canvas_size), color=255)
        self.draw = ImageDraw.Draw(self.img)

        tk.Button(root, text="Predecir", command=self.predict).grid(row=1, column=0, pady=10, padx=10, sticky="ew")
        tk.Button(root, text="Borrar", command=self.clear).grid(row=1, column=1, pady=10, padx=10, sticky="ew")
        self.result_var = tk.StringVar(value="Resultado: ")
        tk.Label(root, textvariable=self.result_var, width=22, anchor="w").grid(row=1, column=2, pady=10, padx=10, sticky="w")

        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "last", None))
        root.bind("<Return>", lambda _e: self.predict())
        root.bind("<Escape>", lambda _e: self.clear())

    def start_stroke(self, event) -> None:
        self.last = None
        self.paint(event)

    def paint(self, event) -> None:
        x, y = event.x, event.y
        r = self.brush_width // 2
        # Une con el punto anterior para que el trazo no quede punteado al mover rápido el mouse.
        if self.last is not None:
            lx, ly = self.last
            self.canvas.create_line(lx, ly, x, y, width=self.brush_width, fill="black", capstyle=tk.ROUND)
            self.draw.line((lx, ly, x, y), fill=0, width=self.brush_width)
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
        self.last = (x, y)

    def clear(self) -> None:
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.canvas_size, self.canvas_size], fill=255)
        self.result_var.set("Resultado: ")

    def predict(self) -> None:
        data = preprocess(self.img, dark_on_light=True)
        if data is None:
            self.result_var.set("Dibujá algo primero")
            return
        y = self.nn.query(data).flatten()
        pred = int(y.argmax())
        self.result_var.set(f"Resultado: {pred} (conf ≈ {y[pred]:.2f})")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="App para dibujar un dígito y clasificarlo.")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = p.parse_args(argv)
    try:
        nn = NeuralNetwork.from_config(args.config, args.weights)
    except (OSError, ValueError, KeyError) as exc:
        tk.Tk().withdraw()
        messagebox.showerror("No se pudo cargar el modelo", str(exc))
        print(f"error al cargar el modelo: {exc}", file=sys.stderr)
        return 1
    root = tk.Tk()
    DrawApp(root, nn)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
