"""Carga de la configuración (config.yaml) compartida por la app y los scripts."""
from pathlib import Path

import yaml

# Raíz del repositorio (carpeta que contiene src/, scripts/, models/ ...)
RAIZ = Path(__file__).resolve().parent.parent


def ruta_absoluta(ruta):
    """Convierte una ruta relativa a la raíz del repo en absoluta."""
    p = Path(ruta)
    return p if p.is_absolute() else RAIZ / p


def cargar_config(ruta="config.yaml"):
    """Lee el archivo YAML y devuelve un diccionario."""
    with open(ruta_absoluta(ruta), encoding="utf-8") as f:
        return yaml.safe_load(f)
