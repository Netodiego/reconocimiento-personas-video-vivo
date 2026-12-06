"""
Aplicación de reconocimiento de personas con interfaz de escritorio (Tkinter).

Flujo por cada fotograma (las cuatro etapas del sistema):
  1. Captura        -> cámara web, video pregrabado o imagen (OpenCV)
  2. Detección      -> YuNet localiza cada rostro y se recorta (src/detector.py)
  3. Reconocimiento -> el modelo ajustado en el notebook clasifica los recortes (src/reconocedor.py)
  4. Visualización  -> caja, nombre y confianza de cada rostro; FPS y tiempos en la barra de estado

El entrenamiento NO está en la app: se hace y se documenta en notebooks/entrenamiento.ipynb.
La app sí permite capturar fotos de una persona nueva para el dataset (Registrar persona).

Uso:
    python -m src.app
Atajos: Espacio = pausa · Esc = detener
"""
import sys
import threading
import time
import unicodedata
import re
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from src.config import RAIZ, cargar_config, ruta_absoluta
from src.detector import nitidez, recortar_rostro
from src.procesador import Procesador, abrir_camara, leer_imagen
from src.reconocedor import DESCONOCIDO

C = dict(fondo="#1e1f22", panel="#2b2d31", panel2="#232428", borde="#3a3c42", texto="#e6e6e6",
         tenue="#9aa0a6", acento="#3b6fd8", acento2="#5585e8", boton="#383a40", boton2="#45474e",
         peligro="#8b2c2c", peligro2="#a33636", verde="#4ade80", rojo="#f87171", negro="#000000")
FUENTE = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
MONO = "Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono"
RESOLUCIONES = ["640x480", "960x540", "1280x720"]


def slug(texto):
    """'Carlos Parreño' -> 'carlos_parreno' (nombre de carpeta seguro)."""
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def actualizar_config(ruta, cambios):
    """Cambia valores de config.yaml sin perder los comentarios. cambios: {(seccion|None, clave): valor}."""
    lineas = Path(ruta).read_text(encoding="utf-8").splitlines()
    seccion = None
    for i, linea in enumerate(lineas):
        m_sec = re.match(r"^([a-z_]+):\s*(#.*)?$", linea)
        if m_sec:
            seccion = m_sec.group(1)
            continue
        if re.match(r"^[a-z_]+:", linea):
            seccion = None
        m = re.match(r"^(\s*)([a-z_]+):(\s*)([^#\n]*?)(\s*#.*)?$", linea)
        if not m:
            continue
        sangria, clave = m.group(1), m.group(2)
        clave_sec = (seccion if sangria else None, clave)
        if clave_sec in cambios:
            v = cambios[clave_sec]
            v = "true" if v is True else "false" if v is False else "null" if v is None else v
            lineas[i] = f"{sangria}{clave}: {v}{m.group(5) or ''}"
    Path(ruta).write_text("\n".join(lineas) + "\n", encoding="utf-8")


class App:
    def __init__(self, root):
        self.root = root
        self.cfg = cargar_config()
        self.proc = None
        self.hilo = None
        self.detener_evt = threading.Event()
        self.pausado = False
        self.modo = "inactivo"
        self.lock = threading.Lock()
        self.ultimo = None              # (salida_bgr, resultados, tiempos, fps)
        self.version = 0                # aumenta con cada cuadro procesado
        self.version_mostrada = -1
        self.t_tabla = 0.0
        self.foto_tk = None
        self.captura = None             # dict con el estado de "Registrar persona"
        self.fin_fuente = None          # el hilo avisa aquí que terminó (Tkinter solo se toca en el hilo principal)

        self._estilos()
        self._construir()
        self.root.bind("<space>", lambda e: self.pausar() if self.modo in ("camara", "video") else None)
        self.root.bind("<Escape>", lambda e: self.detener())
        self.root.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.cargar_modelo(None)
        self.root.after(30, self._refrescar)

    # ------------------------------------------------------------------ estilos
    def _estilos(self):
        self.root.title("Reconocimiento de Personas — Transfer Learning")
        self.root.configure(bg=C["fondo"])
        self.root.geometry("1320x800")
        self.root.minsize(1100, 680)
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=C["panel"], foreground=C["texto"], fieldbackground=C["panel2"],
                     bordercolor=C["borde"], font=(FUENTE, 10))
        st.configure("TNotebook", background=C["panel"], borderwidth=0)
        st.configure("TNotebook.Tab", background=C["panel2"], foreground=C["tenue"], padding=(14, 6))
        st.map("TNotebook.Tab", background=[("selected", C["panel"])], foreground=[("selected", C["texto"])])
        st.configure("TFrame", background=C["panel"])
        st.configure("Treeview", background=C["panel2"], fieldbackground=C["panel2"], foreground=C["texto"],
                     rowheight=24, borderwidth=0, font=(FUENTE, 10))
        st.configure("Treeview.Heading", background=C["panel"], foreground=C["tenue"], relief="flat")
        st.configure("TProgressbar", troughcolor=C["panel2"], background=C["acento"], thickness=8)
        st.configure("TCombobox", fieldbackground=C["panel2"], background=C["boton"], foreground=C["texto"],
                     arrowcolor=C["texto"])
        st.configure("TSpinbox", fieldbackground=C["panel2"], background=C["boton"], foreground=C["texto"],
                     arrowcolor=C["texto"])
        for w in ("TCombobox", "TSpinbox"):
            st.map(w, fieldbackground=[("readonly", C["panel2"]), ("!disabled", C["panel2"])],
                   foreground=[("readonly", C["texto"]), ("!disabled", C["texto"])],
                   selectbackground=[("readonly", C["panel2"])], selectforeground=[("readonly", C["texto"])])
        self.root.option_add("*TCombobox*Listbox.background", C["panel2"])
        self.root.option_add("*TCombobox*Listbox.foreground", C["texto"])
        st.configure("Horizontal.TScale", background=C["panel"], troughcolor=C["panel2"])
        st.configure("TCheckbutton", background=C["panel"], foreground=C["texto"])

    def _boton(self, padre, texto, comando, tipo="normal"):
        bg, hover = {"normal": (C["boton"], C["boton2"]), "acento": (C["acento"], C["acento2"]),
                     "peligro": (C["peligro"], C["peligro2"])}[tipo]
        b = tk.Button(padre, text=texto, command=comando, bg=bg, fg=C["texto"], activebackground=hover,
                      activeforeground=C["texto"], disabledforeground="#6b6f76", relief="flat", bd=0,
                      font=(FUENTE, 10), cursor="hand2", pady=7, highlightthickness=0)
        b.bind("<Enter>", lambda e: b.configure(bg=hover) if str(b["state"]) == "normal" else None)
        b.bind("<Leave>", lambda e: b.configure(bg=bg))
        return b

    def _titulo(self, padre, texto):
        tk.Label(padre, text=texto, bg=C["panel"], fg=C["tenue"], font=(FUENTE, 9, "bold"),
                 anchor="w").pack(fill="x", pady=(14, 4))

    # --------------------------------------------------------------- interfaz
    def _construir(self):
        izq = tk.Frame(self.root, bg=C["panel"], width=360)
        izq.pack(side="left", fill="y")
        izq.pack_propagate(False)
        tk.Label(izq, text="Reconocimiento Facial", bg=C["panel"], fg=C["texto"],
                 font=(FUENTE, 17, "bold"), anchor="w").pack(fill="x", padx=18, pady=(16, 0))
        self.lbl_sub = tk.Label(izq, text="Sin modelo", bg=C["panel"], fg=C["tenue"], font=(FUENTE, 9), anchor="w")
        self.lbl_sub.pack(fill="x", padx=18, pady=(0, 10))

        self.lbl_estado = tk.Label(izq, bg=C["panel2"], fg=C["tenue"], font=(FUENTE, 9), anchor="w", padx=12,
                                   pady=4, text="Listo")
        self.lbl_estado.pack(side="bottom", fill="x")
        tabs = ttk.Notebook(izq)
        tabs.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        inicio = tk.Frame(tabs, bg=C["panel"], padx=10)
        ajustes = tk.Frame(tabs, bg=C["panel"], padx=10)
        tabs.add(inicio, text="Inicio")
        tabs.add(ajustes, text="Ajustes")
        self._tab_inicio(inicio)
        self._tab_ajustes(ajustes)

        der = tk.Frame(self.root, bg=C["fondo"])
        der.pack(side="left", fill="both", expand=True)
        self.lbl_video = tk.Label(der, bg=C["negro"], fg=C["tenue"], font=(FUENTE, 11),
                                  text="Elige una imagen, un video o la cámara para comenzar")
        self.lbl_video.pack(fill="both", expand=True, padx=10, pady=(10, 0))
        self.lbl_barra = tk.Label(der, bg=C["panel2"], fg=C["texto"], font=(MONO, 10), anchor="w", padx=10,
                                  pady=6, text="FPS: -   caras: -   detección: - ms   reconocimiento: - ms   "
                                               "detector: yunet   modo: inactivo")
        self.lbl_barra.pack(fill="x", padx=10)

        abajo = tk.Frame(der, bg=C["fondo"], height=200)
        abajo.pack(fill="x", padx=10, pady=10)
        abajo.pack_propagate(False)
        self.tabla = ttk.Treeview(abajo, columns=("persona", "confianza"), show="headings", height=7)
        self.tabla.heading("persona", text="Persona")
        self.tabla.heading("confianza", text="Confianza")
        self.tabla.column("persona", width=210, anchor="w")
        self.tabla.column("confianza", width=90, anchor="center")
        self.tabla.tag_configure("ok", foreground=C["verde"])
        self.tabla.tag_configure("desc", foreground=C["rojo"])
        self.tabla.pack(side="left", fill="y")
        self.txt_log = tk.Text(abajo, bg=C["panel2"], fg=C["texto"], font=(MONO, 9), relief="flat", bd=0,
                               padx=10, pady=8, wrap="word", state="disabled")
        self.txt_log.pack(side="left", fill="both", expand=True, padx=(10, 0))


    def _tab_inicio(self, t):
        self._titulo(t, "MODELO")
        self.lbl_modelo = tk.Label(t, bg=C["panel"], fg=C["texto"], font=(FUENTE, 9), justify="left",
                                   anchor="w", wraplength=310, text="-")
        self.lbl_modelo.pack(fill="x")
        self._boton(t, "Cargar otro modelo (.pt)…", self.elegir_modelo).pack(fill="x", pady=(6, 0))
        tk.Label(t, text="El entrenamiento se hace en notebooks/entrenamiento.ipynb (Colab).", bg=C["panel"],
                 fg=C["tenue"], font=(FUENTE, 8), anchor="w", wraplength=310, justify="left").pack(fill="x", pady=(4, 0))

        self._titulo(t, "RECONOCER")
        self.b_imagen = self._boton(t, "Imagen", self.abrir_imagen)
        self.b_imagen.pack(fill="x", pady=2)
        self.b_video = self._boton(t, "Video", self.abrir_video)
        self.b_video.pack(fill="x", pady=2)
        self.b_camara = self._boton(t, "Cámara en vivo", self.iniciar_camara, "acento")
        self.b_camara.pack(fill="x", pady=2)
        fila = tk.Frame(t, bg=C["panel"])
        fila.pack(fill="x", pady=2)
        self.b_pausa = self._boton(fila, "Pausa", self.pausar)
        self.b_pausa.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.b_detener = self._boton(fila, "Detener", self.detener, "peligro")
        self.b_detener.pack(side="left", fill="x", expand=True, padx=(2, 0))
        self.b_guardar = self._boton(t, "Guardar captura", self.guardar_captura)
        self.b_guardar.pack(fill="x", pady=2)

        self._titulo(t, "REGISTRAR PERSONA (WEBCAM)")
        self.var_persona = tk.StringVar()
        self.var_sesion = tk.StringVar(value=f"s{time.strftime('%m%d')}_webcam")
        for etiqueta, var in [("Persona", self.var_persona), ("Sesión", self.var_sesion)]:
            f = tk.Frame(t, bg=C["panel"])
            f.pack(fill="x", pady=2)
            tk.Label(f, text=etiqueta, width=8, anchor="w", bg=C["panel"], fg=C["texto"]).pack(side="left")
            tk.Entry(f, textvariable=var, bg=C["panel2"], fg=C["texto"], insertbackground=C["texto"],
                     relief="flat", highlightthickness=1, highlightbackground=C["borde"],
                     highlightcolor=C["acento"]).pack(side="left", fill="x", expand=True, ipady=4)
        f = tk.Frame(t, bg=C["panel"])
        f.pack(fill="x", pady=2)
        tk.Label(f, text="Fotos", width=8, anchor="w", bg=C["panel"], fg=C["texto"]).pack(side="left")
        self.var_fotos = tk.IntVar(value=100)
        ttk.Spinbox(f, from_=10, to=300, increment=10, textvariable=self.var_fotos, width=6).pack(side="left")
        self.b_capturar = self._boton(f, "Capturar", self.iniciar_registro)
        self.b_capturar.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.barra_captura = ttk.Progressbar(t, mode="determinate")
        self.barra_captura.pack(fill="x", pady=(6, 2))
        tk.Label(t, text="Mueve un poco la cabeza: de frente, a los lados, arriba y abajo, con y sin lentes. "
                         "Las fotos se guardan en data/rostros/<persona>/<sesión>/ para el notebook.",
                 bg=C["panel"], fg=C["tenue"], font=(FUENTE, 8), wraplength=310, justify="left",
                 anchor="w").pack(fill="x")

    def _slider(self, t, texto, desde, hasta, var, al_cambiar, formato="{:.2f}"):
        f = tk.Frame(t, bg=C["panel"])
        f.pack(fill="x", pady=(10, 0))
        tk.Label(f, text=texto, bg=C["panel"], fg=C["texto"], anchor="w").pack(side="left")
        valor = tk.Label(f, text=formato.format(var.get()), bg=C["panel"], fg=C["tenue"])
        valor.pack(side="right")

        def cambio(_=None):
            valor.configure(text=formato.format(var.get()))
            al_cambiar(var.get())
        ttk.Scale(t, from_=desde, to=hasta, variable=var, command=cambio).pack(fill="x")
        return cambio

    def _tab_ajustes(self, t):
        cam = self.cfg["camara"]
        self.var_umbral = tk.DoubleVar(value=0.8)
        self.cambio_umbral = self._slider(t, "Umbral de «Desconocido»", 0.30, 0.99,
                                          self.var_umbral, self._set_umbral)
        self.lbl_umbral_cal = tk.Label(t, text="", bg=C["panel"], fg=C["tenue"], font=(FUENTE, 8), anchor="w",
                                       justify="left")
        self.lbl_umbral_cal.pack(fill="x")
        self.var_suav = tk.DoubleVar(value=float(self.cfg.get("suavizado", 0.6)))
        self._slider(t, "Suavizado entre cuadros", 0.0, 0.9, self.var_suav,
                     lambda v: self.proc and setattr(self.proc.suavizador, "alfa", v))
        self.var_det = tk.DoubleVar(value=float(self.cfg["detector"]["confianza"]))
        self._slider(t, "Confianza mínima del detector", 0.50, 0.95, self.var_det,
                     lambda v: self.proc and self.proc.set_confianza_detector(v))

        def fila(texto, widget_fn):
            f = tk.Frame(t, bg=C["panel"])
            f.pack(fill="x", pady=(10, 0))
            tk.Label(f, text=texto, bg=C["panel"], fg=C["texto"], anchor="w").pack(side="left")
            widget_fn(f).pack(side="right")
        self.var_cam = tk.IntVar(value=int(cam["indice"]))
        fila("Índice de cámara", lambda f: ttk.Spinbox(f, from_=0, to=9, textvariable=self.var_cam, width=5))
        self.var_res = tk.StringVar(value=f"{cam['ancho']}x{cam['alto']}")
        fila("Resolución cámara", lambda f: ttk.Combobox(f, values=RESOLUCIONES, textvariable=self.var_res,
                                                         width=10, state="readonly"))
        self.var_espejo = tk.BooleanVar(value=bool(cam.get("espejo", True)))
        ttk.Checkbutton(t, text="Vista espejo (cámara)", variable=self.var_espejo).pack(anchor="w", pady=(10, 0))
        tk.Label(t, text="El índice, la resolución y el espejo se aplican al volver a abrir la cámara.",
                 bg=C["panel"], fg=C["tenue"], font=(FUENTE, 8), wraplength=310, justify="left",
                 anchor="w").pack(fill="x", pady=(4, 0))
        self._boton(t, "Guardar ajustes en config.yaml", self.guardar_ajustes).pack(fill="x", pady=(14, 0))

    # ------------------------------------------------------------------ modelo
    def elegir_modelo(self):
        ruta = filedialog.askopenfilename(title="Modelo entrenado", initialdir=RAIZ / "models",
                                          filetypes=[("Modelo PyTorch", "*.pt")])
        if ruta:
            self.cargar_modelo(ruta)

    def cargar_modelo(self, ruta):
        self.detener()
        try:
            self.proc = Procesador(self.cfg, ruta)
        except Exception as e:      # modelo ausente o incompatible
            self.proc = None
            self.lbl_sub.configure(text="Sin modelo cargado")
            self.lbl_modelo.configure(text=str(e))
            self.log(f"No se pudo cargar el modelo: {e}")
            self._estado_botones()
            return
        rec = self.proc.reconocedor
        m = rec.metricas
        nombres = [self.proc.etiqueta(c) for c in rec.clases]
        self.lbl_sub.configure(text=f"Modelo: {rec.arch} · {len(rec.clases)} persona(s)")
        texto = f"{rec.arch} · {len(rec.clases)} personas · entrada {rec.img_size}px"
        if "test_acc" in m:
            texto += f"\nExactitud en prueba: {m['test_acc']:.1%}"
        self.lbl_modelo.configure(text=texto)
        self.var_umbral.set(rec.umbral)
        self.cambio_umbral()
        self.lbl_umbral_cal.configure(text=f"Mayor = más estricto · calibrado en el notebook: {rec.umbral_calibrado:.2f}")

        lineas = [f"Modelo cargado: {self.proc.ruta_modelo.name} ({rec.fecha})",
                  f"Arquitectura: {rec.arch} · dispositivo: {rec.dispositivo}",
                  f"Personas registradas ({len(nombres)}): {', '.join(nombres)}",
                  f"Umbral calibrado: {rec.umbral_calibrado:.2f}"]
        if "test_acc" in m:
            lineas.append(f"Exactitud en prueba (conjunto cerrado): {m['test_acc']:.1%}")
        if "frr_test" in m:
            lineas.append(f"Registrados rechazados (FRR): {m['frr_test']:.1%} · "
                          f"desconocidos aceptados (FAR): {m['far_test']:.1%}")
        if "exactitud_conjunto_abierto" in m:
            lineas.append(f"Exactitud con desconocidos (conjunto abierto): {m['exactitud_conjunto_abierto']:.1%}")
        self.log("\n".join(lineas), hora=False, limpiar=True)
        self._estado_botones()

    def _set_umbral(self, v):
        if self.proc:
            self.proc.reconocedor.umbral = float(v)

    # ---------------------------------------------------------------- fuentes
    def iniciar_camara(self):
        if not self.proc:
            return
        self.detener()
        ancho, alto = map(int, self.var_res.get().split("x"))
        indice = int(self.var_cam.get())
        cap = abrir_camara(indice, ancho, alto)
        if not cap.isOpened() or not cap.read()[0]:
            cap.release()
            messagebox.showerror("Cámara", f"No se pudo abrir la cámara {indice}.\n"
                                           "Cierra otras apps que la usen o prueba otro índice en Ajustes.")
            return
        real = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        self.log(f"Cámara {indice} abierta ({real})")
        self._arrancar(cap, "camara", espejo=self.var_espejo.get())

    def abrir_video(self):
        if not self.proc:
            return
        ruta = filedialog.askopenfilename(title="Video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                                                                    ("Todos", "*.*")])
        if not ruta:
            return
        self.detener()
        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            messagebox.showerror("Video", "No se pudo abrir el video.")
            return
        self.log(f"Video: {Path(ruta).name}")
        self._arrancar(cap, "video", espejo=False)

    def abrir_imagen(self):
        if not self.proc:
            return
        ruta = filedialog.askopenfilename(title="Imagen", filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"),
                                                                     ("Todos", "*.*")])
        if not ruta:
            return
        self.detener()
        img = leer_imagen(ruta)
        if img is None:
            messagebox.showerror("Imagen", "No se pudo leer la imagen.")
            return
        self.proc.suavizador.reiniciar()
        salida, res, tiempos = self.proc.procesar(img, suavizar=False)
        self.modo = "imagen"
        with self.lock:
            self.ultimo = (salida, res, tiempos, 0.0)
            self.version += 1
        self.log(f"Imagen: {Path(ruta).name} · {len(res)} rostro(s): "
                 + (", ".join(f"{r['etiqueta']} {r['confianza']:.0%}" for r in res) or "ninguno"))
        self._estado_botones()

    def _arrancar(self, cap, modo, espejo):
        self.detener_evt.clear()
        self.pausado = False
        self.modo = modo
        self.proc.suavizador.reiniciar()
        self.hilo = threading.Thread(target=self._bucle, args=(cap, modo, espejo), daemon=True)
        self.hilo.start()
        self._estado_botones()

    def _bucle(self, cap, modo, espejo):
        """Hilo de trabajo: lee, procesa y deja el último resultado listo para la interfaz."""
        fps, t_prev, fallos, n = 0.0, time.perf_counter(), 0, 0
        espera = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30) if modo == "video" else 0
        while not self.detener_evt.is_set():
            if self.pausado:
                time.sleep(0.03)
                continue
            t_ini = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                fallos += 1
                if modo == "video" or fallos > 30:
                    break
                time.sleep(0.02)
                continue
            fallos, n = 0, n + 1
            if espejo:
                frame = cv2.flip(frame, 1)
            salida, res, tiempos = self.proc.procesar(frame)
            if self.captura and modo == "camara":
                self._guardar_para_dataset(frame, res, n)
            ahora = time.perf_counter()
            inst = 1.0 / max(ahora - t_prev, 1e-6)
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            t_prev = ahora
            with self.lock:
                self.ultimo = (salida, res, tiempos, fps)
                self.version += 1
            if espera:                              # el video se reproduce a su velocidad normal
                time.sleep(max(0.0, espera - (time.perf_counter() - t_ini)))
        cap.release()
        self.fin_fuente = modo

    def _al_terminar(self, modo):
        if self.modo == modo:
            self.modo = "inactivo"
            self.log("Video terminado" if modo == "video" else "Fuente detenida")
            if self.captura:
                self._fin_registro(incompleto=True)
            self._estado_botones()

    def pausar(self):
        if self.modo in ("camara", "video"):
            self.pausado = not self.pausado
            self.b_pausa.configure(text="Continuar" if self.pausado else "Pausa")

    def detener(self):
        if self.hilo and self.hilo.is_alive():
            self.detener_evt.set()
            self.hilo.join(timeout=2)
        self.hilo = None
        if self.modo in ("camara", "video"):
            self.modo = "inactivo"
        self.pausado = False
        if hasattr(self, "b_pausa"):
            self.b_pausa.configure(text="Pausa")
            if self.captura:
                self._fin_registro(incompleto=True)
            self._estado_botones()

    def guardar_captura(self):
        with self.lock:
            ultimo = self.ultimo
        if ultimo is None:
            return
        carpeta = RAIZ / "capturas"
        carpeta.mkdir(exist_ok=True)
        ruta = carpeta / f"captura_{time.strftime('%Y%m%d_%H%M%S')}.png"
        ok, buf = cv2.imencode(".png", ultimo[0])
        if ok:
            buf.tofile(str(ruta))
            self.log(f"Captura guardada: capturas/{ruta.name}")

    # -------------------------------------------------- registrar persona (dataset)
    def iniciar_registro(self):
        persona, sesion = slug(self.var_persona.get()), slug(self.var_sesion.get())
        if not persona or not sesion:
            messagebox.showwarning("Registrar persona", "Escribe el nombre de la persona y de la sesión.")
            return
        if self.modo != "camara":
            self.iniciar_camara()
            if self.modo != "camara":
                return
        carpeta = RAIZ / "data" / "rostros" / persona / sesion
        carpeta.mkdir(parents=True, exist_ok=True)
        previas = len(list(carpeta.glob("*.jpg")))
        total = int(self.var_fotos.get())
        self.captura = {"carpeta": carpeta, "persona": persona, "sesion": sesion, "n": 0, "total": total,
                        "previas": previas}
        self.barra_captura.configure(maximum=total, value=0)
        self.log(f"Registrando a {persona} ({sesion}): {total} fotos -> data/rostros/{persona}/{sesion}/")

    def _guardar_para_dataset(self, frame, resultados, n_cuadro):
        """Guarda 1 de cada 3 cuadros: la cara más grande, recortada igual que en la app y el notebook."""
        c = self.captura
        if not c or c.get("listo") or n_cuadro % 3 or not resultados:
            return
        caja = max((r["caja"] for r in resultados), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        recorte = recortar_rostro(frame, caja, self.proc.margen, self.proc.tam)
        if nitidez(recorte) < 20:                      # cuadro movido: se descarta
            return
        c["n"] += 1
        nombre = f"{c['persona']}_{c['sesion']}_{c['previas'] + c['n']:04d}.jpg"
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(recorte, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            buf.tofile(str(c["carpeta"] / nombre))
        if c["n"] >= c["total"]:
            c["listo"] = True

    def _fin_registro(self, incompleto=False):
        c, self.captura = self.captura, None
        if c:
            self.log(f"Registro {'interrumpido' if incompleto else 'completo'}: {c['n']} fotos de "
                     f"{c['persona']} en data/rostros/{c['persona']}/{c['sesion']}/. "
                     "Súbelas a Drive y vuelve a entrenar en el notebook.")

    # ------------------------------------------------------------------ ajustes
    def guardar_ajustes(self):
        ancho, alto = self.var_res.get().split("x")
        umbral = round(self.var_umbral.get(), 2)
        if self.proc and abs(umbral - self.proc.reconocedor.umbral_calibrado) < 0.005:
            umbral = None                             # igual al calibrado: se deja en null
        actualizar_config(ruta_absoluta("config.yaml"), {
            (None, "umbral"): umbral,
            (None, "suavizado"): round(self.var_suav.get(), 2),
            ("detector", "confianza"): round(self.var_det.get(), 2),
            ("camara", "indice"): int(self.var_cam.get()),
            ("camara", "ancho"): int(ancho), ("camara", "alto"): int(alto),
            ("camara", "espejo"): bool(self.var_espejo.get()),
        })
        self.cfg = cargar_config()
        self.log("Ajustes guardados en config.yaml")

    # ---------------------------------------------------------------- refresco
    def _refrescar(self):
        if self.fin_fuente:
            modo, self.fin_fuente = self.fin_fuente, None
            self._al_terminar(modo)
        if self.captura and self.captura.get("listo"):
            self._fin_registro()
        with self.lock:
            ultimo, version = self.ultimo, self.version
        if ultimo is not None and version != self.version_mostrada:
            self.version_mostrada = version
            salida, res, tiempos, fps = ultimo
            self._mostrar_cuadro(salida)
            fps_txt = f"{fps:5.1f}" if self.modo in ("camara", "video") else "  -  "
            self.lbl_barra.configure(
                text=f"FPS: {fps_txt}   caras: {len(res)}   detección: {tiempos['deteccion_ms']:.1f} ms   "
                     f"reconocimiento: {tiempos['reconocimiento_ms']:.1f} ms   detector: "
                     f"{self.proc.detector.backend if self.proc else '-'}   modo: {self.modo}",
                fg=C["verde"] if fps >= 10 or self.modo == "imagen" else C["texto"])
            if time.perf_counter() - self.t_tabla > 0.25:       # tabla: 4 veces por segundo basta
                self.t_tabla = time.perf_counter()
                self.tabla.delete(*self.tabla.get_children())
                for r in sorted(res, key=lambda r: -r["confianza"]):
                    self.tabla.insert("", "end", values=(r["etiqueta"], f"{r['confianza']:.0%}"),
                                      tags=("desc" if r["nombre"] == DESCONOCIDO else "ok",))
        if self.captura:
            self.barra_captura.configure(value=self.captura["n"])
            self.lbl_estado.configure(text=f"Capturando {self.captura['n']}/{self.captura['total']} fotos…")
        else:
            estado = {"camara": "Cámara en vivo", "video": "Reproduciendo video", "imagen": "Imagen analizada",
                      "inactivo": "Listo"}[self.modo]
            self.lbl_estado.configure(text=estado + (" (en pausa)" if self.pausado else ""))
        self.root.after(15, self._refrescar)

    def _mostrar_cuadro(self, bgr):
        ancho = max(self.lbl_video.winfo_width(), 100)
        alto = max(self.lbl_video.winfo_height(), 100)
        h, w = bgr.shape[:2]
        escala = min(ancho / w, alto / h)
        nuevo = (max(1, int(w * escala)), max(1, int(h * escala)))
        interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(bgr, nuevo, interpolation=interp), cv2.COLOR_BGR2RGB)
        self.foto_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.lbl_video.configure(image=self.foto_tk, text="")

    # ------------------------------------------------------------------- otros
    def _estado_botones(self):
        hay = "normal" if self.proc else "disabled"
        activo = self.modo in ("camara", "video")
        for b in (self.b_imagen, self.b_video, self.b_camara, self.b_capturar):
            b.configure(state=hay)
        self.b_pausa.configure(state="normal" if activo else "disabled")
        self.b_detener.configure(state="normal" if activo else "disabled")
        self.b_guardar.configure(state="normal" if self.ultimo is not None else "disabled")

    def log(self, texto, hora=True, limpiar=False):
        self.txt_log.configure(state="normal")
        if limpiar:
            self.txt_log.delete("1.0", "end")
        prefijo = f"[{time.strftime('%H:%M:%S')}] " if hora else ""
        self.txt_log.insert("end", prefijo + texto + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def cerrar(self):
        self.detener()
        self.root.destroy()


def main():
    if sys.platform.startswith("win"):
        try:                                      # nitidez en pantallas con escala (125 %, 150 %)
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
