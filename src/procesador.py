"""
Núcleo del sistema, compartido por la interfaz (src/app.py) y la versión simple
(src/app_simple.py). Une las etapas 2, 3 y 4 para un fotograma:

  2. Detección      -> YuNet localiza cada rostro y se recorta (src/detector.py)
  3. Reconocimiento -> el modelo ajustado clasifica los recortes (src/reconocedor.py)
  4. Visualización  -> caja + nombre + confianza sobre el fotograma

La "comprobación constante" se hace en CADA cuadro: todas las caras del cuadro se
clasifican en un solo lote y sus probabilidades se suavizan con las del cuadro
anterior, así el nombre no parpadea y una persona que entra se reconoce de inmediato.
"""
import sys
import time
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import ruta_absoluta
from src.detector import DetectorRostros, recortar_rostro
from src.reconocedor import DESCONOCIDO, Reconocedor

# Paleta BGR para las personas registradas; rojo se reserva para «Desconocido»
PALETA = [(80, 200, 60), (230, 160, 30), (40, 200, 230), (200, 90, 200),
          (60, 140, 255), (200, 200, 60), (150, 110, 255), (120, 220, 170),
          (255, 140, 90), (90, 160, 255), (180, 230, 90), (230, 120, 160)]
COLOR_DESCONOCIDO = (40, 40, 230)


# ----------------------------------------------------------------------------
# Suavizado temporal: asocia cada cara con la del cuadro anterior (por IoU) y
# promedia sus probabilidades. Evita que el nombre "parpadee" entre cuadros.
# ----------------------------------------------------------------------------
def iou(a, b):
    """Intersección sobre unión de dos cajas (x1, y1, x2, y2)."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Suavizador:
    def __init__(self, alfa=0.6, iou_min=0.3):
        self.alfa, self.iou_min = alfa, iou_min
        self.previos = []                     # lista de (caja, probabilidades)

    def reiniciar(self):
        self.previos = []

    def aplicar(self, cajas, probs):
        if self.alfa <= 0:
            return probs
        suavizadas, usados = [], set()
        for caja, p in zip(cajas, probs):
            mejor, mejor_iou = None, self.iou_min
            for j, (caja_prev, _) in enumerate(self.previos):
                v = iou(caja, caja_prev)
                if j not in usados and v >= mejor_iou:
                    mejor, mejor_iou = j, v
            if mejor is not None:
                usados.add(mejor)
                p = self.alfa * self.previos[mejor][1] + (1 - self.alfa) * p
            suavizadas.append(p)
        self.previos = list(zip(cajas, suavizadas))
        return np.array(suavizadas)


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
def nombre_visible(clase, nombres):
    """Nombre para la pantalla: el de config.yaml o, si no está, 'carlos_parreno' -> 'Carlos Parreno'."""
    return (nombres or {}).get(clase) or clase.replace("_", " ").title()


@lru_cache(maxsize=4)
def fuente_unicode(tam=18):
    """Fuente TrueType del sistema para dibujar tildes y ñ (las de OpenCV solo tienen ASCII)."""
    for ruta in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tam)
    return None


def dibujar_rostro(frame, caja, texto, color):
    """Caja del rostro y etiqueta con fondo de color encima (o debajo si no cabe)."""
    x1, y1, x2, y2 = caja[:4]
    grosor = max(2, frame.shape[1] // 400)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
    fuente = fuente_unicode(max(16, max(frame.shape[:2]) // 38))   # proporcional a la imagen

    if fuente is None:
        # Sin fuente del sistema: se quitan tildes/ñ para que OpenCV no dibuje "?"
        texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
        (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_texto = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 8
        cv2.rectangle(frame, (x1, y_texto - th - 6), (x1 + tw + 8, y_texto + base - 2), color, -1)
        cv2.putText(frame, texto, (x1 + 4, y_texto - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return

    # Con fuente TrueType: se dibuja solo la etiqueta con PIL y se pega sobre el cuadro (rápido)
    izq, arr, der, aba = fuente.getbbox(texto)
    ancho, alto = der - izq + 10, aba - arr + 8
    etiqueta = Image.new("RGB", (ancho, alto), color[::-1])            # BGR -> RGB
    ImageDraw.Draw(etiqueta).text((5 - izq, 4 - arr), texto, font=fuente, fill=(255, 255, 255))
    y0 = y1 - alto - 2 if y1 - alto - 2 >= 0 else y2 + 2
    alto_f, ancho_f = frame.shape[:2]
    x0 = max(0, min(x1, ancho_f - ancho))
    if 0 <= y0 and y0 + alto <= alto_f and ancho <= ancho_f:
        frame[y0:y0 + alto, x0:x0 + ancho] = np.asarray(etiqueta)[:, :, ::-1]


# ----------------------------------------------------------------------------
# Entradas: cámara, imagen y video
# ----------------------------------------------------------------------------
def abrir_camara(indice, ancho=640, alto=480):
    # En Windows, DirectShow abre la cámara mucho más rápido que el backend por defecto
    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(indice)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    return cap


def leer_imagen(ruta):
    """cv2.imread falla con rutas que tienen tildes o ñ en Windows; así funciona siempre."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# Procesador: detección + reconocimiento + dibujo de un fotograma
# ----------------------------------------------------------------------------
class Procesador:
    def __init__(self, cfg, ruta_modelo=None, umbral=None):
        self.cfg = cfg
        self.nombres = cfg.get("nombres") or {}
        ruta_modelo = ruta_absoluta(ruta_modelo or cfg["modelo"])
        if not Path(ruta_modelo).exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta_modelo}.\n"
                "Descárgalo de la carpeta de Drive del proyecto y colócalo ahí (ver README).")
        self.ruta_modelo = Path(ruta_modelo)
        umbral = umbral if umbral is not None else cfg.get("umbral")
        self.reconocedor = Reconocedor(ruta_modelo, umbral=umbral, hilos_cpu=cfg.get("hilos_cpu"))

        # El recorte debe ser el mismo con el que se entrenó: manda el que trae el modelo
        self.margen = self.reconocedor.margen
        self.tam = cfg["recorte"]["tam"]
        det = cfg["detector"]
        self.detector = DetectorRostros(det["backend"], ruta_absoluta(det["modelo_yunet"]),
                                        det["confianza"], det["tam_min"])
        self.suavizador = Suavizador(cfg.get("suavizado", 0.6))
        self.colores = {c: PALETA[i % len(PALETA)] for i, c in enumerate(self.reconocedor.clases)}

    # --- ajustes en caliente desde la interfaz ---
    def set_confianza_detector(self, valor):
        self.detector.confianza = valor
        if self.detector.backend == "yunet":
            self.detector.modelo.setScoreThreshold(valor)

    @property
    def clases(self):
        return self.reconocedor.clases

    def etiqueta(self, clase):
        return clase if clase == DESCONOCIDO else nombre_visible(clase, self.nombres)

    def procesar(self, frame, suavizar=True, dibujar=True):
        """
        Procesa un fotograma BGR. Devuelve (frame_dibujado, resultados, tiempos):
          resultados: lista de dicts {nombre, etiqueta, confianza, caja}
          tiempos: {"deteccion_ms", "reconocimiento_ms"}
        """
        t0 = time.perf_counter()
        cajas = self.detector.detectar(frame)
        t1 = time.perf_counter()
        recortes = [recortar_rostro(frame, c, self.margen, self.tam) for c in cajas]
        probs = self.reconocedor.probabilidades(recortes)
        probs = self.suavizador.aplicar(cajas, probs) if suavizar else probs
        t2 = time.perf_counter()

        salida = frame.copy() if dibujar else frame
        resultados = []
        for caja, p in zip(cajas, probs):
            nombre, conf = self.reconocedor.decidir(p)
            etiqueta = self.etiqueta(nombre)
            color = COLOR_DESCONOCIDO if nombre == DESCONOCIDO else self.colores[nombre]
            if dibujar:
                dibujar_rostro(salida, caja, f"{etiqueta} ({conf:.0%})", color)
            resultados.append({"nombre": nombre, "etiqueta": etiqueta, "confianza": conf, "caja": caja})
        tiempos = {"deteccion_ms": (t1 - t0) * 1000, "reconocimiento_ms": (t2 - t1) * 1000}
        return salida, resultados, tiempos
