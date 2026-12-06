"""
Versión simple de la aplicación: una sola ventana de OpenCV con el video en vivo.
Útil como respaldo o en equipos donde la interfaz (src/app.py) no se pueda abrir.

Uso:
    python -m src.app_simple
    python -m src.app_simple --camara 1 --umbral 0.7
    python -m src.app_simple --video prueba.mp4

Teclas: q / ESC salir · + / - umbral · s guardar captura en capturas/
"""
import argparse
import sys
import time

import cv2
import numpy as np

from src.config import cargar_config, ruta_absoluta
from src.procesador import Procesador, abrir_camara


def dibujar_panel(frame, fps, n_rostros, umbral):
    color_fps = (60, 200, 60) if fps >= 10 else (0, 140, 255)
    cv2.rectangle(frame, (0, 0), (250, 78), (0, 0, 0), -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_fps, 2)
    cv2.putText(frame, f"Rostros: {n_rostros}", (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"Umbral: {umbral:.2f}  (+/-)", (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser(description="Reconocimiento de personas (ventana simple de OpenCV)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--modelo", help="ruta del modelo .pt (sobrescribe config.yaml)")
    ap.add_argument("--umbral", type=float, help="umbral de «Desconocido» (sobrescribe el calibrado)")
    ap.add_argument("--camara", type=int, help="índice de la cámara")
    ap.add_argument("--video", help="usar un archivo de video en lugar de la cámara")
    ap.add_argument("--sin-espejo", action="store_true", help="no voltear la imagen")
    ap.add_argument("--sin-ventana", action="store_true", help="no mostrar ventana (pruebas)")
    ap.add_argument("--max-cuadros", type=int, default=0, help="detener tras N cuadros (pruebas)")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    try:
        proc = Procesador(cfg, args.modelo, args.umbral)
    except FileNotFoundError as e:
        sys.exit(str(e))
    rec = proc.reconocedor
    print(f"Modelo: {rec.arch} | clases: {rec.clases} | umbral: {rec.umbral:.2f} | dispositivo: {rec.dispositivo}")

    cam = cfg["camara"]
    cap = cv2.VideoCapture(args.video) if args.video else abrir_camara(
        args.camara if args.camara is not None else cam["indice"], cam["ancho"], cam["alto"])
    if not cap.isOpened():
        sys.exit("No se pudo abrir la cámara/video. Prueba con otro índice: --camara 1")
    espejo = cam.get("espejo", True) and not args.sin_espejo and not args.video

    fps, t_prev, n, hist = 0.0, time.perf_counter(), 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if espejo:
            frame = cv2.flip(frame, 1)
        salida, resultados, _ = proc.procesar(frame)

        ahora = time.perf_counter()
        inst = 1.0 / max(ahora - t_prev, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        t_prev = ahora
        hist.append(inst)
        dibujar_panel(salida, fps, len(resultados), rec.umbral)

        n += 1
        if args.max_cuadros and n >= args.max_cuadros:
            break
        if args.sin_ventana:
            continue
        cv2.imshow("Reconocimiento de personas - q para salir", salida)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla in (ord("+"), ord("=")):
            rec.umbral = min(0.99, rec.umbral + 0.05)
        if tecla in (ord("-"), ord("_")):
            rec.umbral = max(0.0, rec.umbral - 0.05)
        if tecla == ord("s"):
            carpeta = ruta_absoluta("capturas")
            carpeta.mkdir(exist_ok=True)
            ruta = carpeta / f"captura_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(ruta), salida)
            print(f"Captura guardada: {ruta}")

    cap.release()
    if not args.sin_ventana:
        cv2.destroyAllWindows()
    if hist:
        print(f"Cuadros procesados: {n} | FPS promedio: {np.mean(hist[5:] or hist):.1f}")


if __name__ == "__main__":
    main()
