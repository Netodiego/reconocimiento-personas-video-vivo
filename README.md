# Reconocimiento de Personas en Video en Vivo con Transfer Learning

Aplicación de escritorio que detecta los rostros que aparecen en la cámara web, en un video o en una imagen, e identifica a qué persona registrada pertenece cada uno, o muestra **«Desconocido»** si no es ninguna. El reconocimiento usa una **CNN preentrenada en ImageNet ajustada con fine-tuning**. La limpieza de los datos y el entrenamiento se hacen y se documentan en un **notebook de Google Colab**.

> Proyecto de la asignatura **Análisis, Procesamiento y Aplicación de IA** · Séptimo A · Sistemas de Información · PUCE Sede Ambato · Docente: Ing. Alex Mora Parra, Mgtr.

**Video demostrativo:** Pendiente de grabación y publicación. Añadir aquí el enlace cuando esté disponible.

---

## Integrantes

- Diego Neto
- Darwin Quinatoa

Las identidades de las personas registradas no se enumeran aquí para proteger su privacidad. El dataset y los pesos entrenados se mantienen fuera de este repositorio público.

---

## Arquitectura del sistema

Cada fotograma pasa por cuatro etapas:

```mermaid
flowchart LR
    A["1. Captura<br/>cámara, video<br/>o imagen (OpenCV)"] --> B["2. Detección<br/>YuNet localiza<br/>y recorta cada rostro"]
    B --> C["3. Reconocimiento<br/>CNN con fine-tuning<br/>+ umbral «Desconocido»"]
    C --> D["4. Visualización<br/>caja, nombre,<br/>confianza y FPS"]
```

| Etapa             | Archivo                           | Detalle                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------- | --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Captura        | `src/app.py`                      | Cámara en vivo (en Windows con DirectShow), video pregrabado o imagen. La lectura y el procesamiento corren en un hilo aparte para que la ventana no se congele.                                                                                                                                                                                                                              |
| 2. Detección      | `src/detector.py`                 | Detector preentrenado **YuNet** (OpenCV DNN, ~230 KB). Recorte **cuadrado** con 25 % de margen, a 256×256. Es **el mismo recorte** que usa el notebook para limpiar los datos y `scripts/capturar_rostros.py`.                                                                                                                                                                                |
| 3. Reconocimiento | `src/reconocedor.py`              | Carga el modelo `.pt` y aplica **el mismo preprocesamiento del entrenamiento**: Resize 256 → CenterCrop 224 → ToTensor → Normalize de ImageNet, con los valores leídos del propio `.pt`. Clasifica **todas las caras del cuadro en un solo lote** (reconocimiento múltiple) y **en cada cuadro** (comprobación constante). Si la confianza es menor al umbral, el resultado es «Desconocido». |
| 4. Visualización  | `src/procesador.py`, `src/app.py` | Caja de color por persona (rojo para «Desconocido»), nombre y confianza. Suavizado temporal de las probabilidades para que el nombre no parpadee. Barra con FPS, número de caras y tiempos de detección y reconocimiento.                                                                                                                                                                     |

### La interfaz

| Zona                                    | Qué tiene                                                                                                                                                   |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Inicio → Modelo**                     | Modelo cargado, exactitud en prueba y botón para cargar otro `.pt`. El entrenamiento no está en la app: se hace en el notebook.                             |
| **Inicio → Reconocer**                  | Imagen, Video, Cámara en vivo, Pausa (Espacio), Detener (Esc) y Guardar captura (en `capturas/`).                                                           |
| **Inicio → Registrar persona (webcam)** | Captura N fotos de una persona nueva, ya recortadas igual que el dataset, en `data/rostros/<persona>/<sesión>/`, listas para subir a Drive y reentrenar.    |
| **Ajustes**                             | Umbral de «Desconocido», suavizado, confianza mínima del detector, índice y resolución de cámara, vista espejo, y botón para guardar todo en `config.yaml`. |
| **Panel inferior**                      | Tabla Persona / Confianza de las caras del cuadro y registro con las métricas del modelo (exactitud, FRR, FAR, umbral).                                     |

---

## Modelo y resultados

| Aspecto | Resultado |
|---|---|
| Modelo | CNN con transfer learning; el notebook compara experimentos y registra la arquitectura seleccionada en el checkpoint. |
| Entrenamiento | Fine-tuning, AdamW, OneCycle, early stopping y pesos por clase. |
| Resultados de evaluación | Pendientes: el notebook incluido no contiene una ejecución ni métricas medidas. Completar después de entrenar con el dataset privado. |
| FPS de la aplicación | Pendientes de medir en el equipo de destino; la latencia de Colab no sustituye esta medición. |

El proceso completo está en [`notebooks/entrenamiento.ipynb`](notebooks/entrenamiento.ipynb): limpieza de datos, preprocesamiento, 5 experimentos A/B, evaluación, umbral, Grad-CAM y exportación. Antes de guardar o publicar el notebook después de ejecutarlo, limpia todas las salidas: pueden contener rostros, etiquetas del dataset o rutas privadas.

---

## Estructura del repositorio

```
reconocimiento-personas/
├── README.md
├── requirements.txt
├── INICIAR_APP.bat             # doble clic para abrir la app en Windows
├── config.yaml                 # modelo, umbral, nombres a mostrar, cámara, detector, recorte
├── .gitignore                  # excluye data/, models/*.pt, capturas y archivos personales
├── notebooks/
│   └── entrenamiento.ipynb     # limpieza de datos + entrenamiento en Google Colab
├── src/
│   ├── app.py                  # interfaz de escritorio (Tkinter): cámara, video, imagen, registro
│   ├── app_simple.py           # versión de una sola ventana de OpenCV (respaldo)
│   ├── procesador.py           # detección + reconocimiento + dibujo de un fotograma
│   ├── detector.py             # detección (YuNet) y recorte de rostros
│   ├── reconocedor.py          # carga del modelo, preprocesamiento y predicción con umbral
│   └── config.py               # lectura de config.yaml
├── scripts/
│   └── capturar_rostros.py     # captura de rostros desde cámara/video/fotos (alternativa a la app)
└── models/
    └── face_detection_yunet_2023mar.onnx   # detector (el modelo entrenado .pt NO va en GitHub)
```

---

## Instalación y ejecución (Windows)

Requiere **Python 3.10 a 3.13** (recomendado 3.12) y una cámara web.

```bat
git clone https://github.com/Netodiego/reconocimiento-personas-video-vivo.git
cd reconocimiento-personas-video-vivo

py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Solicita al equipo o al docente el acceso a la carpeta privada de Google Drive y descarga `modelo_reconocimiento.pt`. Colócalo en `models\modelo_reconocimiento.pt`. El enlace de Drive no se publica aquí para proteger los datos biométricos.

```bat
python -m src.app
```

O simplemente **doble clic en `INICIAR_APP.bat`**: activa el entorno y abre la app (la primera vez también crea el entorno e instala las librerías).

Pulsa **Cámara en vivo**. Si la cámara no es la correcta (por ejemplo, si aparece iVCam o una cámara virtual), cambia el **Índice de cámara** en _Ajustes_ y vuelve a pulsar Cámara en vivo. Con **Guardar ajustes en config.yaml** queda guardado para la próxima vez.

Versión simple (una sola ventana de OpenCV): `python -m src.app_simple --camara 1`

---

## Cómo reproducir el entrenamiento

1. **Datos crudos.** Cada persona sube sus fotos o cuadros de video **sin procesar** a `MyDrive/reconocimiento-personas/data/crudo/<persona>/<sesion>/` (al menos 3 sesiones en lugares, luz y ropa distintos). La data adicional del docente va en `data/crudo/<persona>/`. También pueden capturar con la app (_Registrar persona_) y subir `data/rostros/` tal cual.
2. **Colab.** Abrir `notebooks/entrenamiento.ipynb` con GPU (T4) y ejecutar todo. El notebook:
   - **limpia los datos** y deja el registro en `reportes/limpieza.csv`: orientación EXIF, conversión a RGB de 8 bits, duplicados, imágenes muy pequeñas, detección y recorte del rostro con el mismo detector de la app, y descarte de borrosas;
   - divide por sesión, entrena la línea base y 5 experimentos A/B, evalúa la prueba una sola vez, calibra el umbral, aplica Grad-CAM y exporta `models/modelo_reconocimiento.pt` a Drive.
3. Descargar el `.pt` a `models/` y ejecutar la app.

---

## Limitaciones conocidas

- Reconoce solo a las personas con las que se entrenó; para registrar a alguien nuevo hay que capturar sus fotos y reentrenar en el notebook.
- El rechazo de desconocidos se basa en un umbral sobre la confianza softmax: una persona muy parecida a una registrada podría ser aceptada por error.
- El desempeño baja con contraluz fuerte, rostros lejanos (menos de ~40 px), de perfil extremo o tapados.
- La data adicional del docente (fotos de películas) tiene una calidad y una iluminación distintas a las de una webcam.
- Los FPS dependen de la CPU del equipo y del número de personas en cuadro.

---

## Nota de privacidad

- Los rostros son **datos biométricos**, considerados **datos sensibles** por la **Ley Orgánica de Protección de Datos Personales del Ecuador**.
- Las personas registradas firmaron un **consentimiento informado** para el uso **exclusivamente académico** de sus imágenes, que **se eliminarán al cierre del periodo académico**.
- Las imágenes y el modelo entrenado (`.pt`) **no se publican en este repositorio**: están en una carpeta de Google Drive compartida solo con el docente.
- La data adicional del elenco de _Jurassic Park_ fue proporcionada por el docente para uso académico dentro de la tarea.
- La aplicación **no guarda** imágenes de quien aparece en la cámara, salvo las capturas manuales (_Guardar captura_) y las fotos de _Registrar persona_, que se guardan en carpetas excluidas del repositorio.

---

## Uso de IA

Se utilizó Claude (Anthropic) como apoyo para estructurar el repositorio y redactar parte del código y la documentación. El equipo revisó, ejecutó y adaptó todo el código, capturó el dataset, ejecutó los experimentos e interpretó los resultados (ver la declaración completa en la sección 10 del notebook).

## Créditos

- Detector de rostros **YuNet**: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (licencia MIT).
- Pesos preentrenados de **torchvision** (ImageNet-1K).
- Motor de entrenamiento basado en el notebook de clase «Transfer Learning y CNN para Visión por Computador» y video guía del docente.
