"""Etapa 3: partición congelada por unidad experimental.

* 'por_sesion': divide por sesión (o por racimo si está anotado). Es el ÚNICO modo
  que estima el desempeño ante capturas nuevas. Se bloquea si la clase está
  confundida con la sesión, porque cualquier métrica resultante mediría la sesión.
* 'diagnostico_intra_sesion': bloques temporales contiguos dentro de cada tramo de
  clase, con margen descartado en los cortes. Sirve para depurar el pipeline y
  comparar variantes entre sí, NO para afirmar generalización.

La partición se guarda con la huella SHA-256 del manifiesto. Si ya existe, se
reutiliza y se verifica; nunca se regenera al cambiar de arquitectura.
"""
from __future__ import annotations

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CLASES, Config


class ErrorConfusionSesion(RuntimeError):
    pass


def _huella(ruta) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _verificar_independencia(df: pd.DataFrame, unidad: str, cfg: Config) -> None:
    tab = pd.crosstab(df[unidad], df.class_label)
    por_clase = tab.gt(0).sum(axis=0)
    problemas = []
    for c in CLASES:
        if por_clase.get(c, 0) < cfg.min_sesiones_por_clase:
            problemas.append(f"'{c}' aparece en {int(por_clase.get(c, 0))} {unidad}(s); "
                             f"se requieren >= {cfg.min_sesiones_por_clase}")
    if unidad == "session_id":
        multiclase = int((tab.gt(0).sum(axis=1) >= 2).sum())
        rachas = df.sort_values("capture_timestamp").class_label
        if int((rachas != rachas.shift()).sum()) <= len(CLASES):
            problemas.append("cada clase ocupa un único intervalo temporal continuo: la etiqueta "
                             "es función de la hora de captura")
        if multiclase < 2:
            problemas.append(f"solo {multiclase} sesión(es) contienen más de una clase")
    if problemas:
        raise ErrorConfusionSesion(
            "No es posible una partición que estime generalización con estos datos:\n  - "
            + "\n  - ".join(problemas)
            + "\nAcciones: (1) adquirir nuevas sesiones con racimos de las tres clases intercalados "
              "(ver PROTOCOLO_ADQUISICION.md); (2) anotar bunch_id en la plantilla de control de calidad; "
              "(3) para depurar el pipeline use --modo diagnostico_intra_sesion (no generalizable).")


def _por_sesion(df: pd.DataFrame, unidad: str, cfg: Config) -> pd.Series:
    from sklearn.model_selection import StratifiedGroupKFold
    n_test = max(2, round(1 / cfg.fraccion_test))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=cfg.seed)
    resto, test = next(sgkf.split(df, df.class_index, df[unidad]))
    split = pd.Series("train", index=df.index)
    split.iloc[test] = "test"
    r = df.iloc[resto]
    n_val = max(2, round((1 - cfg.fraccion_test) / cfg.fraccion_val))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=cfg.seed + 1)
    _, val = next(sgkf2.split(r, r.class_index, r[unidad]))
    split.loc[r.index[val]] = "validation"
    return split


def _intra_sesion(df: pd.DataFrame, cfg: Config) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(cfg.seed)
    split = pd.Series("", index=df.index)
    grupo = pd.Series("", index=df.index)
    nb = cfg.n_bloques_por_sesion
    n_val = max(1, round(nb * cfg.fraccion_val))
    n_test = max(1, round(nb * cfg.fraccion_test))
    df = df.assign(_tramo=df.session_id + "|" + df.class_label)
    for tramo, g in df.sort_values("capture_timestamp").groupby("_tramo"):
        t = (g.capture_timestamp - g.capture_timestamp.min()).dt.total_seconds()
        dur = max(t.max(), 1.0)
        bloque = np.minimum((t / dur * nb).astype(int), nb - 1)
        # Bloques no contiguos al azar para val y test (evita dejar solo el final).
        orden = rng.permutation(nb)
        asign = np.array(["train"] * nb, dtype=object)
        asign[orden[:n_test]] = "test"
        asign[orden[n_test:n_test + n_val]] = "validation"
        s = pd.Series(asign[bloque], index=g.index)
        # Margen: descartar fotos a menos de margen_bloque_s de un corte entre particiones.
        limites = [k * dur / nb for k in range(1, nb) if asign[k - 1] != asign[k]]
        for lim in limites:
            s[(t - lim).abs() < cfg.margen_bloque_s] = "descartada_margen"
        split.loc[g.index] = s
        grupo.loc[g.index] = tramo + "|B" + pd.Series(bloque, index=g.index).astype(str)
    return split, grupo


def crear_particion(cfg: Config) -> pd.DataFrame:
    cfg.dir_particiones.mkdir(parents=True, exist_ok=True)
    ruta_man = cfg.dir_manifiesto / "manifiesto_multimodal.csv"
    huella = _huella(ruta_man)
    nombre = f"{cfg.modo_particion}_seed{cfg.seed}"
    ruta = cfg.dir_particiones / f"particion_{nombre}.csv"
    ruta_meta = ruta.with_suffix(".json")
    if ruta.exists():
        meta = json.loads(ruta_meta.read_text(encoding="utf-8"))
        if meta["sha256_manifiesto"] != huella:
            raise RuntimeError("El manifiesto cambió desde que se congeló esta partición. "
                               "Cree una nueva carpeta de salida en lugar de sobrescribirla.")
        print(f"Partición existente reutilizada (verificada): {ruta}")
        return pd.read_csv(ruta)
    man = pd.read_csv(ruta_man, parse_dates=["capture_timestamp"])
    # Subconjunto común: visual y multimodal se comparan sobre las MISMAS fotos.
    excluidas = man[~man.measurement_valid]
    df = man[man.measurement_valid].copy()
    if cfg.modo_particion == "por_sesion":
        anotado = (df.bunch_id.fillna("") != "").all()
        unidad = "bunch_id" if anotado else "session_id"
        _verificar_independencia(df, unidad, cfg)
        df["split"] = _por_sesion(df, unidad, cfg).values
        df["grupo_evaluacion"] = df[unidad]
        generaliza = True
    elif cfg.modo_particion == "diagnostico_intra_sesion":
        s, g = _intra_sesion(df, cfg)
        df["split"], df["grupo_evaluacion"] = s.values, g.values
        generaliza = False
    else:
        raise ValueError(cfg.modo_particion)
    conteo = pd.crosstab(df.class_label, df.split)
    for parte in ("train", "validation", "test"):
        if parte not in conteo or (conteo[parte].reindex(CLASES).fillna(0) < 5).any():
            raise RuntimeError(f"La partición '{parte}' no tiene al menos 5 fotos de cada clase:\n{conteo}")
    salida = df[["image_id", "class_label", "class_index", "split", "grupo_evaluacion",
                 "session_id", "escena_id", "capture_timestamp"]]
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")
    meta = {
        "modo": cfg.modo_particion, "seed": cfg.seed, "sha256_manifiesto": huella,
        "estima_generalizacion_a_nuevas_capturas": generaliza,
        "advertencia": None if generaliza else (
            "Partición intra-sesión: train, validation y test proceden de las mismas sesiones, "
            "racimos e iluminación. Las métricas NO estiman desempeño ante fotos nuevas."),
        "excluidas_sin_medicion": excluidas.image_id.tolist(),
        "conteos": conteo.to_dict(),
        "grupos_por_particion": df.groupby("split").grupo_evaluacion.nunique().to_dict(),
        "sha256_particion": _huella(ruta),
        "config": cfg.a_dict(),
    }
    ruta_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4))
    conteo.reindex(CLASES).reindex(columns=[c for c in ["train", "validation", "test", "descartada_margen"]
                                           if c in conteo]).plot(kind="bar", ax=ax)
    ax.set_title(f"Distribución por clase y partición ({cfg.modo_particion})")
    ax.set_ylabel("Fotografías originales"); ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(cfg.dir_particiones / f"distribucion_{nombre}.png", dpi=200); plt.close(fig)
    print(conteo.to_string())
    print(json.dumps({k: meta[k] for k in ("modo", "estima_generalizacion_a_nuevas_capturas", "advertencia")},
                     indent=2, ensure_ascii=False))
    return salida


def cargar_particion(cfg: Config) -> tuple[pd.DataFrame, dict]:
    nombre = f"{cfg.modo_particion}_seed{cfg.seed}"
    ruta = cfg.dir_particiones / f"particion_{nombre}.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"Primero ejecute la etapa 'particiones' ({ruta})")
    meta = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))
    if _huella(ruta) != meta["sha256_particion"]:
        raise RuntimeError("El archivo de partición fue modificado tras congelarse.")
    if _huella(cfg.dir_manifiesto / "manifiesto_multimodal.csv") != meta["sha256_manifiesto"]:
        raise RuntimeError("El manifiesto no coincide con la partición congelada.")
    man = pd.read_csv(cfg.dir_manifiesto / "manifiesto_multimodal.csv", parse_dates=["capture_timestamp"])
    p = pd.read_csv(ruta)
    df = man.merge(p[["image_id", "split", "grupo_evaluacion"]], on="image_id", how="inner")
    return df[df.split.isin(["train", "validation", "test"])].reset_index(drop=True), meta
