# Importa módulos necesarios.
import json
import numpy
import tkinter as tk
from PIL import Image, ImageDraw,ImageOps

# Clase que implementa una red neuronal feedforward simple.
class neuralNetwork:
    # Inicializa la red neuronal (nodos, pesos y función de activación).
    def __init__(self, inputnodes,hiddennodes,outputnodes,learningrate):
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        self.lr =learningrate
        self.wih = numpy.zeros((self.hnodes, self.inodes),dtype=float)
        self.who =  numpy.zeros((self.onodes, self.hnodes),dtype=float)

        self.activation_function = lambda x:  1.0 / (1.0 + numpy.exp(-x))
        
    # Crea una instancia cargando configuración JSON y pesos desde archivos.
    @classmethod
    def from_config(cls,cfg_paht = "nn_config.json",weights_path="pesos.npz"):
        with open(cfg_paht, "r") as file:
            config = json.load(file)
        model = cls(config["input_nodes"],config["hidden_nodes"],config["output_nodes"],config["learning_rate"])
        weights = numpy.load(weights_path)
        model.wih = weights["wih"]
        model.who = weights["who"]
        return model

    # Realiza la propagación hacia adelante y devuelve la salida.
    def query(self,input_list):
        inputs= numpy.array(input_list, ndmin=2).T
        hidden_inputs = numpy.dot(self.wih,inputs)
        hidden_outputs = self.activation_function(hidden_inputs)
        final_inputs = numpy.dot(self.who,hidden_outputs)
        final_outputs=self.activation_function(final_inputs)
        return final_outputs    
#Lienzo y funcion de prediccion

# Interfaz gráfica para dibujar un dígito y consultar la red.
class DrawApp:
    # Configura ventana, lienzo, imagen interna, botones y eventos.
    def __init__(self,root,nn):
        self.root =root
        self.nn =nn

        #canvas
        self.canvas_size= 280 
        self.brush_width = 18
        root.title("Dibujar un digito entre 0-9")

        self.canvas= tk.Canvas(root,width=self.canvas_size,height=self.canvas_size,bg="white")
        self.canvas.grid(row=0,column=0,padx=10,pady=10,columnspan=3)

        self.img = Image.new("L",(self.canvas_size,self.canvas_size),color=255)
        self.draw = ImageDraw.Draw(self.img)

        tk.Button(root,text="Predecir",command=self.predict).grid(row=1,column=0,pady=10,padx=10,sticky="ew")
        tk.Button(root,text="Borrar",command=self.clear).grid(row=1,column=1,pady=10,padx=10,sticky="ew")
        self.result_var = tk.StringVar(value="Resultado: ")
        tk.Label(root,textvariable=self.result_var).grid(row=1,column=2,pady=10,padx=10, sticky="w")

        self.canvas.bind("<B1-Motion>",self.paint)
        self.canvas.bind("<Button-1>",self.paint)


    # Dibuja en el lienzo y en la imagen interna (PIL) al mover el ratón.
    def paint(self,event):
        x, y = event.x, event.y
        r = self.brush_width // 2
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=0)  # negro = 0 (fondo blanco 255)

    # Limpia el lienzo y la imagen interna y restablece el texto de resultado.
    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0,0,self.canvas_size,self.canvas_size],fill=255)
        self.result_var.set("Resultado: ")

    # Ajusta la imagen a 28x28, normaliza y devuelve el array aplanado.
    def preprocess(self):
   

        # imagen actual (escala de grises L: 0=negro trazo, 255=blanco fondo)
        img = self.img.copy()


        # 3) Escalamos a 28x28 
        img = ImageOps.fit(img, (28, 28), method=Image.Resampling.LANCZOS)
      
        # 4)LLevmos a un array y normalizamos
        img_array = numpy.asarray(img, dtype=numpy.float32)
        img_data =( (255.0 - img_array.flatten()) / 255.0 * 0.99) + 0.01
        return img_data

    # Obtiene la entrada preprocesada, consulta la red y muestra la predicción.
    def predict(self):
    
        aplanado= self.preprocess()
        y = self.nn.query(aplanado).flatten()
        pred = int(numpy.argmax(y))
        conf = float(y[pred])
        self.result_var.set(f"Resultado: {pred} (conf≈{conf:.2f})")

# Carga la red, crea la ventana Tk y ejecuta el bucle principal.
def main():
  nn= neuralNetwork.from_config("nn_config.json","pesos.npz")
  root = tk.Tk()
  DrawApp(root,nn)
  root.mainloop()
if __name__ == "__main__":

    main()

