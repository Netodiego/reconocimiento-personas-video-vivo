"""
Etapa 2 del sistema: detección y recorte de rostros.

Se usa el mismo detector y el mismo recorte en dos lugares:
  - scripts/capturar_rostros.py  -> para armar el dataset de entrenamiento
  - src/app.py                   -> en la aplicación en tiempo real
Así el modelo recibe en producción exactamente el mismo tipo de imagen con el
que fue entrenado.

Detector por defecto: YuNet (OpenCV DNN, modelo ONNX de ~230 KB). Es rápido en
CPU (pocos ms por cuadro), detecta varias caras a la vez y tolera rostros de
perfil parcial. Como respaldo se incluye el clasificador Haar de OpenCV.
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Fuentes oficiales del modelo YuNet (repositorio opencv_zoo)
URLS_YUNET = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
]


def descargar_yunet(destino):
    """Descarga el modelo YuNet si no existe en la ruta indicada."""
    destino = Path(destino)
    if destino.exists() and destino.stat().st_size > 100_000:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    for url in URLS_YUNET:
        try:
            print(f"Descargando detector YuNet desde {url} ...")
            urllib.request.urlretrieve(url, destino)
            if destino.stat().st_size > 100_000:   # evita guardar una página de error
                return destino
        except Exception as e:                      # se prueba la siguiente URL
            print(f"  No se pudo descargar: {e}")
    raise RuntimeError(
        "No se pudo descargar YuNet. Descárgalo manualmente desde el repositorio "
        f"opencv_zoo y colócalo en {destino}")


class DetectorRostros:
    """Localiza los rostros de un fotograma BGR (formato de OpenCV)."""

    def __init__(self, backend="yunet", modelo_yunet="models/face_detection_yunet_2023mar.onnx",
                 confianza=0.75, tam_min=40, lado_max=640):
        self.backend = backend
        self.confianza = confianza
        self.tam_min = tam_min
        # YuNet pierde caras grandes en imágenes de alta resolución (p. ej. fotos de celular de
        # 1080x1920). Se detecta sobre una copia reducida a lado_max px y las cajas se escalan de
        # vuelta; el recorte se hace sobre la imagen original, sin perder calidad.
        self.lado_max = lado_max
        self._tam_actual = None

        if backend == "yunet":
            ruta = descargar_yunet(modelo_yunet)
            # (tamaño de entrada provisional, umbral de score, umbral NMS, máximo de candidatos)
            self.modelo = cv2.FaceDetectorYN.create(str(ruta), "", (320, 320), confianza, 0.3, 5000)
        elif backend == "haar":
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.modelo = cv2.CascadeClassifier(xml)
        else:
            raise ValueError(f"Backend de detector desconocido: {backend}")

    def detectar(self, frame_bgr):
        """Devuelve una lista de cajas (x1, y1, x2, y2, score) en píxeles."""
        escala = 1.0
        if self.lado_max and max(frame_bgr.shape[:2]) > self.lado_max:
            escala = self.lado_max / max(frame_bgr.shape[:2])
            frame_bgr = cv2.resize(frame_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        alto, ancho = frame_bgr.shape[:2]
        cajas = []

        if self.backend == "yunet":
            if self._tam_actual != (ancho, alto):            # YuNet necesita conocer el tamaño del cuadro
                self.modelo.setInputSize((ancho, alto))
                self._tam_actual = (ancho, alto)
            _, caras = self.modelo.detect(frame_bgr)
            if caras is not None:
                for c in caras:
                    x, y, w, h, score = c[0], c[1], c[2], c[3], c[14]
                    cajas.append((int(x), int(y), int(x + w), int(y + h), float(score)))
        else:
            gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            caras = self.modelo.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5,
                                                 minSize=(self.tam_min, self.tam_min))
            for (x, y, w, h) in caras:
                cajas.append((int(x), int(y), int(x + w), int(y + h), 1.0))

        if escala != 1.0:                                   # cajas a coordenadas de la imagen original
            cajas = [(int(x1 / escala), int(y1 / escala), int(x2 / escala), int(y2 / escala), s)
                     for x1, y1, x2, y2, s in cajas]
        # Se descartan caras demasiado pequeñas: no tienen detalle suficiente para reconocerlas
        return [c for c in cajas if min(c[2] - c[0], c[3] - c[1]) >= self.tam_min]


def recortar_rostro(frame_bgr, caja, margen=0.25, tam=256):
    """
    Recorta un rostro de forma CUADRADA, con margen alrededor, y lo devuelve en RGB
    con tamaño (tam, tam, 3).

    - Cuadrado: así el Resize + CenterCrop del modelo no deforma la cara.
    - Margen: incluye frente, mentón y orejas, que también ayudan a identificar.
    - Si la caja se sale del cuadro, se rellena con negro (igual en entrenamiento y en la app).
    """
    x1, y1, x2, y2 = caja[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    lado = max(x2 - x1, y2 - y1) * (1 + 2 * margen)
    nx1, ny1 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    nx2, ny2 = int(round(cx + lado / 2)), int(round(cy + lado / 2))

    alto, ancho = frame_bgr.shape[:2]
    pad_izq, pad_arr = max(0, -nx1), max(0, -ny1)
    pad_der, pad_aba = max(0, nx2 - ancho), max(0, ny2 - alto)
    recorte = frame_bgr[max(0, ny1):min(alto, ny2), max(0, nx1):min(ancho, nx2)]
    if pad_izq or pad_arr or pad_der or pad_aba:
        recorte = cv2.copyMakeBorder(recorte, pad_arr, pad_aba, pad_izq, pad_der,
                                     cv2.BORDER_CONSTANT, value=(0, 0, 0))

    interp = cv2.INTER_AREA if recorte.shape[0] > tam else cv2.INTER_LINEAR
    recorte = cv2.resize(recorte, (tam, tam), interpolation=interp)
    return cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)


def caja_mas_grande(cajas):
    """Devuelve la caja de mayor área (la persona más cercana a la cámara)."""
    return max(cajas, key=lambda c: (c[2] - c[0]) * (c[3] - c[1])) if cajas else None


def nitidez(imagen):
    """Varianza del Laplaciano: valores bajos indican una imagen borrosa."""
    gris = cv2.cvtColor(np.asarray(imagen), cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gris, cv2.CV_64F).var()
