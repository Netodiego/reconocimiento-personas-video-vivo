"""
Extrae rostros para armar el dataset, usando EL MISMO detector y recorte de la app.

Modos de uso
------------
1) Grabar desde la cámara (una sesión = un video de 30 a 60 s):
       python scripts/capturar_rostros.py --persona darwin --sesion s1_casa_dia

2) Desde un video ya grabado con el celular:
       python scripts/capturar_rostros.py --persona darwin --sesion s2_aula_noche --video videos/darwin_s2.mp4

3) Desde una carpeta de fotos (por ejemplo, el conjunto de personas NO registradas):
       python scripts/capturar_rostros.py --imagenes fotos_desconocidos/ --salida data/desconocidos

Estructura que se genera (formato ImageFolder, con una subcarpeta por sesión):
    data/rostros/<persona>/<sesion>/<persona>_<sesion>_0001.jpg

La subcarpeta de sesión es la que permite dividir entrenamiento/validación/prueba
POR SESIÓN DE GRABACIÓN y no al azar por imagen (ver notebook, sección 1).

Consejos para cada sesión: cambia de lugar, luz, fondo, ropa, accesorios (lentes,
gorra), gira la cabeza despacio a ambos lados, arriba/abajo y cambia de expresión.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))                        # permite importar src/ al ejecutar el script directo

from src.config import cargar_config, ruta_absoluta  # noqa: E402
from src.detector import DetectorRostros, caja_mas_grande, nitidez, recortar_rostro  # noqa: E402

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def guardar(recorte_rgb, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ruta), cv2.cvtColor(recorte_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def desde_video(args, detector, margen, tam):
    """Captura rostros de la cámara o de un archivo de video."""
    carpeta = ruta_absoluta(args.salida) / args.persona / args.sesion
    existentes = len(list(carpeta.glob("*.jpg"))) if carpeta.exists() else 0
    if existentes:
        print(f"La sesión ya tiene {existentes} imágenes; las nuevas se numerarán a continuación.")

    fuente = args.video if args.video else args.camara
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir la fuente de video: {fuente}")

    guardadas, n_cuadro, descartadas = 0, 0, 0
    inicio = time.time()
    print("Capturando... (q para terminar antes)")
    while guardadas < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if args.video is None and args.espejo:
            frame = cv2.flip(frame, 1)
        n_cuadro += 1

        # En vivo se esperan 2 s antes de empezar para que la persona se acomode
        en_espera = args.video is None and time.time() - inicio < 2
        caja = caja_mas_grande(detector.detectar(frame))

        if caja is not None and not en_espera and n_cuadro % args.cada == 0:
            recorte = recortar_rostro(frame, caja, margen, tam)
            if nitidez(recorte) >= args.nitidez_min:          # se descartan cuadros movidos/borrosos
                guardadas += 1
                nombre = f"{args.persona}_{args.sesion}_{existentes + guardadas:04d}.jpg"
                guardar(recorte, carpeta / nombre)
            else:
                descartadas += 1

        if args.mostrar:
            vista = frame.copy()
            if caja is not None:
                cv2.rectangle(vista, caja[:2], caja[2:4], (0, 220, 0), 2)
            texto = "Preparate..." if en_espera else f"Guardadas: {guardadas}/{args.max}"
            cv2.putText(vista, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
            cv2.imshow("Captura de rostros - q para terminar", vista)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    if args.mostrar:
        cv2.destroyAllWindows()
    print(f"Listo: {guardadas} rostros guardados en {carpeta} ({descartadas} descartados por borrosos)")


def desde_imagenes(args, detector, margen, tam):
    """Recorta TODAS las caras de cada foto de una carpeta (útil para el conjunto de no registrados)."""
    entrada, salida = Path(args.imagenes), ruta_absoluta(args.salida)
    archivos = sorted(p for p in entrada.rglob("*") if p.suffix.lower() in EXTENSIONES)
    total = 0
    for ruta in archivos:
        img = cv2.imread(str(ruta))
        if img is None:
            print(f"  No se pudo leer {ruta.name}")
            continue
        # Se conserva la subcarpeta (una por persona) para que el notebook pueda dividir
        # los no registrados por persona: unos calibran el umbral y otros lo evalúan
        subcarpeta = ruta.parent.relative_to(entrada)
        for k, caja in enumerate(detector.detectar(img)):
            guardar(recortar_rostro(img, caja, margen, tam), salida / subcarpeta / f"{ruta.stem}_{k}.jpg")
            total += 1
    print(f"Listo: {total} rostros extraídos de {len(archivos)} imágenes -> {salida}")


def main():
    cfg = cargar_config()
    ap = argparse.ArgumentParser(description="Extracción de rostros para el dataset")
    ap.add_argument("--persona", help="nombre de la persona (será el nombre de la clase)")
    ap.add_argument("--sesion", help="nombre de la sesión, p. ej. s1_casa_dia")
    ap.add_argument("--video", help="archivo de video (si no se da, se usa la cámara)")
    ap.add_argument("--imagenes", help="carpeta de fotos de la que se recortan todas las caras")
    ap.add_argument("--salida", help="carpeta destino (por defecto data/rostros o data/desconocidos)")
    ap.add_argument("--camara", type=int, default=cfg["camara"]["indice"])
    ap.add_argument("--cada", type=int, default=3, help="guardar 1 de cada N cuadros (evita duplicados)")
    ap.add_argument("--max", type=int, default=150, help="máximo de rostros por sesión")
    ap.add_argument("--nitidez-min", type=float, default=20.0,
                    help="descarta recortes borrosos (varianza del Laplaciano; nítido > 40, movido < 10)")
    ap.add_argument("--sin-ventana", dest="mostrar", action="store_false")
    ap.add_argument("--sin-espejo", dest="espejo", action="store_false")
    args = ap.parse_args()
    args.espejo = args.espejo and cfg["camara"].get("espejo", True)

    det_cfg = cfg["detector"]
    detector = DetectorRostros(det_cfg["backend"], ruta_absoluta(det_cfg["modelo_yunet"]),
                               det_cfg["confianza"], det_cfg["tam_min"])
    margen, tam = cfg["recorte"]["margen"], cfg["recorte"]["tam"]

    if args.imagenes:
        args.salida = args.salida or "data/desconocidos"
        desde_imagenes(args, detector, margen, tam)
    else:
        if not (args.persona and args.sesion):
            ap.error("Indica --persona y --sesion (o --imagenes para una carpeta de fotos)")
        args.persona = args.persona.strip().lower().replace(" ", "_")
        args.salida = args.salida or "data/rostros"
        desde_video(args, detector, margen, tam)


if __name__ == "__main__":
    main()
