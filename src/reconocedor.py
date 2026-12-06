"""
Etapa 3 del sistema: reconocimiento de cada rostro recortado.

Carga el modelo ajustado con fine-tuning en Colab (archivo .pt exportado en la
sección 9 del notebook) y aplica EXACTAMENTE el mismo preprocesamiento de
evaluación usado en el entrenamiento: Resize -> CenterCrop -> ToTensor ->
Normalize (media y desviación de ImageNet). Todos esos valores se leen del
propio archivo .pt, así que no hay forma de que la app y el notebook difieran.

Un clasificador softmax SIEMPRE elige una de sus clases. Para rechazar a quien
no está registrado se usa un umbral sobre la confianza (probabilidad máxima):
si la confianza es menor al umbral, la respuesta es «Desconocido».
"""
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torchvision import models

DESCONOCIDO = "Desconocido"

# Constructores y nombre del atributo de la cabeza (igual que en el notebook de clase)
ARQUITECTURAS = {
    "resnet18": (models.resnet18, "fc"),
    "resnet50": (models.resnet50, "fc"),
    "mobilenet_v3_large": (models.mobilenet_v3_large, "classifier"),
    "efficientnet_b0": (models.efficientnet_b0, "classifier"),
    "convnext_tiny": (models.convnext_tiny, "classifier"),
}


def construir_modelo(arch, num_clases, dropout=0.0):
    """
    Reconstruye la arquitectura con la cabeza reemplazada, idéntica a la del
    notebook, para poder cargar el state_dict. No descarga pesos de ImageNet:
    los pesos ajustados vienen en el archivo .pt.
    """
    constructor, nombre_cabeza = ARQUITECTURAS[arch]
    model = constructor(weights=None)
    if nombre_cabeza == "fc":
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_clases))
    else:
        ultima = model.classifier[-1]
        model.classifier[-1] = nn.Linear(ultima.in_features, num_clases)
        if dropout > 0:
            model.classifier.insert(len(model.classifier) - 1, nn.Dropout(dropout))
    return model


def transformacion_evaluacion(img_size, resize, mean, std):
    """Pipeline de evaluación: el mismo de validación/prueba en el notebook."""
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class Reconocedor:
    """Carga el modelo y clasifica uno o varios rostros a la vez."""

    def __init__(self, ruta_modelo, umbral=None, dispositivo=None, hilos_cpu=None):
        if hilos_cpu:
            torch.set_num_threads(int(hilos_cpu))
        self.dispositivo = torch.device(
            dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(ruta_modelo, map_location="cpu", weights_only=True)
        self.arch = ckpt["arch"]
        self.clases = list(ckpt["classes"])
        self.img_size = int(ckpt["img_size"])
        self.margen = float(ckpt.get("margen", 0.25))
        self.umbral = float(umbral if umbral is not None else ckpt["umbral"])
        self.umbral_calibrado = float(ckpt["umbral"])
        self.metricas = dict(ckpt.get("metricas", {}))      # se muestran en la interfaz
        self.fecha = ckpt.get("fecha", "")

        self.modelo = construir_modelo(self.arch, len(self.clases), ckpt.get("dropout", 0.0))
        self.modelo.load_state_dict(ckpt["state_dict"])
        self.modelo.to(self.dispositivo).eval()

        self.transform = transformacion_evaluacion(
            self.img_size, int(ckpt.get("resize", round(self.img_size * 256 / 224))),
            ckpt.get("mean", [0.485, 0.456, 0.406]), ckpt.get("std", [0.229, 0.224, 0.225]))

        # Calentamiento: la primera inferencia siempre es más lenta
        with torch.inference_mode():
            self.modelo(torch.zeros(1, 3, self.img_size, self.img_size, device=self.dispositivo))

    @torch.inference_mode()
    def probabilidades(self, recortes_rgb):
        """
        Recibe una lista de recortes RGB (np.uint8) y devuelve una matriz
        (n_rostros, n_clases) con las probabilidades softmax.
        Todas las caras del cuadro se procesan en un solo lote (más rápido).
        """
        if not recortes_rgb:
            return np.zeros((0, len(self.clases)), dtype=np.float32)
        lote = torch.stack([self.transform(Image.fromarray(r)) for r in recortes_rgb])
        logits = self.modelo(lote.to(self.dispositivo))
        return logits.float().softmax(dim=1).cpu().numpy()

    def decidir(self, probs):
        """Aplica el umbral: devuelve (nombre, confianza) para un vector de probabilidades."""
        idx = int(np.argmax(probs))
        confianza = float(probs[idx])
        nombre = self.clases[idx] if confianza >= self.umbral else DESCONOCIDO
        return nombre, confianza

    def reconocer(self, recortes_rgb):
        """Atajo: probabilidades + decisión para cada recorte."""
        return [self.decidir(p) for p in self.probabilidades(recortes_rgb)]
