"""Configuración central y reproducible del pipeline (rutas WSL por defecto).

Todas las etapas leen esta configuración y la guardan junto a sus resultados,
de modo que cada figura o métrica pueda rastrearse hasta sus parámetros.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

# Orden de clases idéntico al modelo desplegado (clases.json / metadata FastAPI).
CLASES = ("Pudricion Alta", "Pudricion leve", "Sano")
CLASE_A_INDICE = {c: i for i, c in enumerate(CLASES)}
# Equivalencia con los valores que almacena MariaDB (analisis_imagen.resultado).
CLASE_A_BD = {"Pudricion Alta": "Podrida", "Pudricion leve": "Con deterioro", "Sano": "Sana"}

ARQUITECTURAS = ("MobileNetV2", "EfficientNetB0", "ResNet50")
MODALIDADES = ("visual", "multimodal")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

BASE_TESIS = Path("/mnt/c/Users/ASUS/Desktop/Pamela Tesis")


@dataclasses.dataclass
class Config:
    # ---- Entradas (solo lectura) ----
    dataset_original: Path = BASE_TESIS / "dataset"
    registro_ambiental_xlsx: Path = BASE_TESIS / "registro_dataset_aumentado.xlsx"
    # Exportación opcional de la tabla `mediciones` de MariaDB (CSV con
    # id_medicion,id_sensor,temperatura,humedad,fecha_hora). Se usa si existe.
    mediciones_bd_csv: Path | None = None
    # Anotaciones de control de calidad (racimo/lote/etiqueta revisada). Plantilla
    # generada por la auditoría; se usa solo si una persona competente la completa.
    anotaciones_racimos_csv: Path | None = None

    # ---- Salidas ----
    salida: Path = BASE_TESIS / "experimentos_v3"

    # ---- Auditoría y sincronización ----
    seed: int = 42
    umbral_sesion_s: int = 600          # hueco temporal que separa sesiones de captura
    umbral_escena_diff: float = 0.035   # cambio de escena (racimo reubicado) entre fotos consecutivas
    tolerancia_medicion_s: float = 60.0  # máx. antigüedad aceptada de una lectura ambiental
    tolerancia_reloj_s: float = 2.0      # lectura hasta 2 s posterior se acepta (desfase de reloj)
    rango_temp_dht11: tuple = (0.0, 50.0)   # rango operativo DHT11 (hoja de datos)
    rango_hum_dht11: tuple = (20.0, 90.0)

    # ---- Particiones ----
    # 'por_sesion' es el único modo que estima generalización a nuevas capturas.
    # 'diagnostico_intra_sesion' usa bloques temporales dentro de cada sesión y
    # se etiqueta expresamente como NO generalizable.
    modo_particion: str = "por_sesion"
    n_bloques_por_sesion: int = 10
    margen_bloque_s: int = 300          # fotos descartadas junto a los cortes de bloque
    fraccion_val: float = 0.2
    fraccion_test: float = 0.2
    min_sesiones_por_clase: int = 3

    # ---- Imagen ----
    tam: int = 224
    segmentacion: str = "ninguna"       # 'ninguna' | 'grabcut' (comparar con la misma partición)

    # ---- Entrenamiento ----
    lote: int = 16
    epocas_cabeza: int = 15
    epocas_fina: int = 15
    paciencia: int = 5
    lr_cabeza: float = 1e-3
    lr_fina: float = 1e-5
    weight_decay: float = 1e-4
    l2: float = 1e-4
    dropout: float = 0.35
    label_smoothing: float = 0.05
    fraccion_descongelar: float = 0.20
    dropout_modalidad_ambiental: float = 0.30  # apaga la rama ambiental por muestra
    mixed_precision: bool = True
    semillas: tuple = (42,)

    # ---- Evaluación ----
    bins_ece: int = 15
    bootstrap_iter: int = 1000

    def a_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}

    def guardar(self, ruta: Path) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(self.a_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    # Subcarpetas estándar
    @property
    def dir_auditoria(self) -> Path:
        return self.salida / "01_auditoria"

    @property
    def dir_manifiesto(self) -> Path:
        return self.salida / "02_manifiesto"

    @property
    def dir_particiones(self) -> Path:
        return self.salida / "03_particiones"

    @property
    def dir_cache(self) -> Path:
        return self.salida / "cache_preprocesado"

    @property
    def dir_ejecuciones(self) -> Path:
        return self.salida / "04_ejecuciones"

    @property
    def dir_comparacion(self) -> Path:
        return self.salida / "05_comparacion"
