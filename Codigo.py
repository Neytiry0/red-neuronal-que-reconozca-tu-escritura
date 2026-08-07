import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tkinter as tk
from PIL import Image, ImageDraw
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==============================================================================
# 1. INTERFAZ GRÁFICA PARA DIBUJAR Y GUARDAR LOS 50 DÍGITOS PROPIOS
# ==============================================================================
class LienzoDibujoApp:
    def __init__(self, root, carpeta_base="Digitos"):
        self.root = root
        self.root.title("Creador de Conjunto de Datos Propio (MNIST)")
        self.carpeta_base = carpeta_base
        self.digito_actual = 0
        self.contador = 1

        # Título descriptivo en la ventana
        self.label = tk.Label(
            root, 
            text=f"Dibuja el número: {self.digito_actual} (Muestra {self.contador}/5)", 
            font=("Arial", 14, "bold")
        )
        self.label.pack(pady=10)

        # Lienzo interactivo (280x280 px)
        self.canvas = tk.Canvas(root, width=280, height=280, bg="white", relief="solid", bd=2)
        self.canvas.pack(padx=10, pady=5)

        # Objeto de imagen PIL en memoria para capturar el trazo
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)

        # Evento de movimiento de mouse
        self.canvas.bind("<B1-Motion>", self.dibujar)

        # Botones de control
        frame_botones = tk.Frame(root)
        frame_botones.pack(pady=10)

        tk.Button(frame_botones, text="Guardar Imagen", command=self.guardar_imagen, bg="#28a745", fg="white", font=("Arial", 11, "bold"), padx=10).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_botones, text="Borrar Lienzo", command=self.limpiar_lienzo, bg="#dc3545", fg="white", font=("Arial", 11, "bold"), padx=10).pack(side=tk.LEFT, padx=5)

    def dibujar(self, event):
        x, y = event.x, event.y
        r = 12  # Grosor del trazo
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", outline="black")
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill="black")

    def limpiar_lienzo(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)

    def guardar_imagen(self):
        ruta_dir = os.path.join(self.carpeta_base, str(self.digito_actual))
        os.makedirs(ruta_dir, exist_ok=True)

        nombre_archivo = f"dibujo_{self.contador}.png"
        ruta_completa = os.path.join(ruta_dir, nombre_archivo)
        
        # Guardar en disco
        self.image.save(ruta_completa)
        print(f"-> Imagen guardada exitosamente: {ruta_completa}")

        self.contador += 1
        if self.contador > 5:
            self.contador = 1
            self.digito_actual += 1

        if self.digito_actual > 9:
            print("\n¡Felicitaciones! Has completado la creación de las 50 imágenes propias.")
            self.root.destroy()
            return

        self.label.config(text=f"Dibuja el número: {self.digito_actual} (Muestra {self.contador}/5)")
        self.limpiar_lienzo()

def obtener_imagenes_propias_gui(carpeta_base="Digitos"):
    print("Iniciando aplicación interactiva para dibujar números...")
    root = tk.Tk()
    app = LienzoDibujoApp(root, carpeta_base)
    root.mainloop()

# ==============================================================================
# 2. ENTRENAMIENTO Y EVALUACIÓN DEL MODELO CON MNIST
# ==============================================================================
def construir_y_entrenar_modelo():
    print("\n--- 1. CARGA Y PREPROCESAMIENTO DE MNIST ---")
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalizar valores de píxeles [0, 1]
    x_train_norm = x_train / 255.0
    x_test_norm = x_test / 255.0

    print("--- 2. CONSTRUCCIÓN DE LA RED NEURONAL ---")
    model = Sequential([
        # Capa de entrada
        Flatten(input_shape=(28, 28), name="Capa_Entrada"),
        
        # Capas ocultas
        Dense(128, activation='relu', name="Capa_Oculta_1"),
        Dense(64, activation='relu', name="Capa_Oculta_2"),
        
        # Capa de salida con 10 neuronas (Softmax)
        Dense(10, activation='softmax', name="Capa_Salida")
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("--- 3. ENTRENAMIENTO DEL MODELO ---")
    model.fit(x_train_norm, y_train, epochs=5)

    print("\n--- 4. EVALUACIÓN EN EL CONJUNTO DE PRUEBA DE MNIST ---")
    test_loss, test_acc = model.evaluate(x_test_norm, y_test, verbose=2)
    print(f"Pérdida (Loss) en prueba: {test_loss:.4f}")
    print(f"Precisión (Accuracy) en prueba: {test_acc * 100:.2f}%\n")

    return model

# ==============================================================================
# 3. PREPROCESAMIENTO Y EVALUACIÓN DE IMÁGENES PROPIAS
# ==============================================================================
def preprocesar_imagen_propia(ruta_imagen):
    """
    Preprocesamiento completo de las imágenes propias:
    1. Conversión a escala de grises.
    2. Redimensionamiento a 28 x 28 píxeles.
    3. Inversión de colores para formato MNIST (trazo blanco/fondo negro).
    4. Normalización de píxeles [0.0, 1.0].
    """
    img = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Redimensionar a 28x28
    img_resized = cv2.resize(img, (28, 28))

    # Invertir colores para hacer coincidir con el estándar de MNIST
    img_inverted = cv2.bitwise_not(img_resized)

    # Normalización
    img_normalized = img_inverted / 255.0

    return img_normalized

def evaluar_conjunto_propio(modelo, carpeta_base="Digitos"):
    if not os.path.exists(carpeta_base):
        print(f"No se encontró la carpeta '{carpeta_base}'.")
        return

    print("\n==================================================")
    print("EVALUACIÓN Y PREDICCIÓN EN CONJUNTO DE DATOS PROPIO")
    print("==================================================")

    total_imagenes = 0
    aciertos = 0

    for etiqueta_real in range(10):
        ruta_carpeta = os.path.join(carpeta_base, str(etiqueta_real))
        if not os.path.exists(ruta_carpeta):
            continue

        archivos = [f for f in os.listdir(ruta_carpeta) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        for nombre_archivo in archivos:
            ruta_imagen = os.path.join(ruta_carpeta, nombre_archivo)
            img_procesada = preprocesar_imagen_propia(ruta_imagen)

            if img_procesada is not None:
                total_imagenes += 1
                
                # Adaptar dimensiones a (1, 28, 28)
                img_batch = np.expand_dims(img_procesada, axis=0)

                # Predicción con el modelo
                predicciones = modelo.predict(img_batch, verbose=0)
                etiqueta_predicha = np.argmax(predicciones)
                probabilidad = np.max(predicciones) * 100

                if etiqueta_real == etiqueta_predicha:
                    aciertos += 1

                # Salida en consola
                print(f"Archivo: {nombre_archivo} | Real: {etiqueta_real} | Predicción: {etiqueta_predicha} | Probabilidad: {probabilidad:.2f}%")

                # Visualización gráfica individual
                plt.figure(figsize=(3, 3))
                plt.imshow(img_procesada, cmap='gray')
                color = 'green' if etiqueta_real == etiqueta_predicha else 'red'
                
                plt.title(
                    f"Etiqueta Real: {etiqueta_real}\n"
                    f"Predicha: {etiqueta_predicha}\n"
                    f"Probabilidad: {probabilidad:.2f}%",
                    color=color,
                    fontsize=10
                )
                plt.axis('off')
                plt.tight_layout()
                plt.show()

    if total_imagenes > 0:
        precision_propia = (aciertos / total_imagenes) * 100
        print(f"\nResumen final conjunto propio: {aciertos}/{total_imagenes} aciertos ({precision_propia:.2f}% precisión).")

# ==============================================================================
# FLUJO PRINCIPAL DE EJECUCIÓN
# ==============================================================================
if __name__ == "__main__":
    carpeta_digitos = "Digitos"

    # Preguntar o verificar si se deben dibujar los números primero
    hacer_dibujos = input("¿Deseas abrir el lienzo para dibujar tus 50 imágenes ahora? (s/n): ").strip().lower()
    if hacer_dibujos == 's':
        obtener_imagenes_propias_gui(carpeta_base=carpeta_digitos)

    # Entrenar modelo
    modelo_entrenado = construir_y_entrenar_modelo()

    # Evaluar sobre el conjunto de imágenes propio dibujado
    evaluar_conjunto_propio(modelo_entrenado, carpeta_base=carpeta_digitos)