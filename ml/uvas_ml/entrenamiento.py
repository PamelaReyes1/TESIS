"""Etapa 4: entrenamiento reproducible y reanudable de las 6 configuraciones + línea base ambiental.

Criterio único de checkpoint, parada temprana, selección de fase y de arquitectura:
F1 macro de validación, desempate por menor log loss de validación. Así no hay
contradicción entre "guardar por val_loss" y "seleccionar por F1".
"""
from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import CLASES, Config
from .evaluacion import bootstrap_grupos, curvas_entrenamiento, figuras_evaluacion, metricas
from .modelos import construir_modelo, descongelar_superior, entradas_modelo
from .particiones import cargar_particion
from .preprocesamiento import VERSION_PREPROCESAMIENTO, cargar_arreglos, preparar_cache


# ---------------------------------------------------------------- entorno
def configurar_tensorflow(cfg: Config):
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    politica = "mixed_float16" if (cfg.mixed_precision and gpus) else "float32"
    tf.keras.mixed_precision.set_global_policy(politica)
    return tf, gpus, politica


def info_entorno(tf, gpus, politica) -> dict:
    d = {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": tf.keras.__version__,
         "numpy": np.__version__, "pandas": pd.__version__, "plataforma": platform.platform(),
         "gpus": [str(g) for g in gpus], "politica_precision": politica, "cpu_logicos": os.cpu_count(),
         "version_pipeline": __version__}
    try:
        d["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
            text=True, timeout=8).strip()
    except Exception:
        d["nvidia_smi"] = "no disponible"
    return d


# ---------------------------------------------------------------- datos
class Datos:
    def __init__(self, cfg: Config, limite_por_clase: int | None = None):
        df, self.meta_particion = cargar_particion(cfg)
        if limite_por_clase:
            df = (df.sample(frac=1, random_state=cfg.seed).groupby(["split", "class_label"])
                  .head(limite_por_clase).reset_index(drop=True))
        self.df = df
        preparar_cache(df.image_path.tolist(), cfg.dir_cache, cfg.tam, cfg.segmentacion)
        self.X = cargar_arreglos(df.image_path.tolist(), cfg.dir_cache, cfg.tam, cfg.segmentacion)
        self.E = df[["temperature_c", "humidity_pct"]].to_numpy(np.float32)
        self.y = df.class_index.to_numpy(np.int64)
        self.idx = {s: np.where(df.split.to_numpy() == s)[0] for s in ("train", "validation", "test")}
        tr = self.idx["train"]  # estadística SOLO de fotos originales de train
        self.stats_ambiente = {"media": self.E[tr].mean(0).astype(float).tolist(),
                               "varianza": np.maximum(self.E[tr].var(0), 1e-6).astype(float).tolist()}

    def tf_dataset(self, tf, modelo, parte, lote, seed, barajar=False):
        i = self.idx[parte]
        Y = np.eye(len(CLASES), dtype=np.float32)[self.y[i]]
        ds = tf.data.Dataset.from_tensor_slices((entradas_modelo(modelo, self.X[i], self.E[i]), Y))
        if barajar:
            ds = ds.shuffle(len(i), seed=seed, reshuffle_each_iteration=True)

        def a_float(x, yy):
            return {k: tf.cast(v, tf.float32) for k, v in x.items()}, yy
        return ds.map(a_float, num_parallel_calls=tf.data.AUTOTUNE).batch(lote).prefetch(tf.data.AUTOTUNE)

    def predecir(self, modelo, parte, lote=4, E=None, X=None):
        i = self.idx[parte]
        X = self.X[i] if X is None else X
        E = self.E[i] if E is None else E
        return modelo.predict(entradas_modelo(modelo, X.astype(np.float32), E), batch_size=lote, verbose=0)


# ---------------------------------------------------------------- callback
def _guardar_atomico(modelo, destino: Path):
    tmp = destino.with_name(destino.stem + ".tmp.keras")
    modelo.save(tmp)
    os.replace(tmp, destino)


def _crear_callback(tf, datos: Datos, carpeta: Path, fase: str, cfg: Config, estado: dict):
    from sklearn.metrics import f1_score, log_loss

    class CriterioValidacion(tf.keras.callbacks.Callback):
        """Evalúa F1 macro/log loss en validación, guarda mejor y último, y aplica parada temprana."""

        def __init__(self):
            super().__init__()
            self.mejor = tuple(estado.get("mejor", (-1.0, -1e9)))
            self.sin_mejora = estado.get("sin_mejora", 0)

        def on_epoch_end(self, epoch, logs=None):
            P = datos.predecir(self.model, "validation")
            yv = datos.y[datos.idx["validation"]]
            f1 = f1_score(yv, P.argmax(1), labels=list(range(len(CLASES))), average="macro", zero_division=0)
            ll = log_loss(yv, np.clip(P, 1e-7, 1), labels=list(range(len(CLASES))))
            logs["val_f1_macro"] = f1
            logs["val_log_loss_sklearn"] = ll
            puntaje = (round(float(f1), 6), -float(ll))
            if puntaje > self.mejor:
                self.mejor, self.sin_mejora = puntaje, 0
                _guardar_atomico(self.model, carpeta / f"mejor_{fase}.keras")
            else:
                self.sin_mejora += 1
            _guardar_atomico(self.model, carpeta / f"ultimo_{fase}.keras")
            estado.update({"epoca_completada": epoch + 1, "mejor": list(self.mejor),
                           "sin_mejora": self.sin_mejora})
            (carpeta / f"estado_{fase}.json").write_text(json.dumps(estado, indent=2), encoding="utf-8")
            with open(carpeta / f"historial_{fase}.csv", "a", encoding="utf-8") as fh:
                if epoch == 0 or fh.tell() == 0:
                    fh.write("epoca," + ",".join(sorted(logs)) + "\n")
                fh.write(f"{epoch + 1}," + ",".join(str(float(logs[k])) for k in sorted(logs)) + "\n")
            print(f"    [{fase}] época {epoch + 1}: val_f1_macro={f1:.4f} val_log_loss={ll:.4f}")
            if self.sin_mejora >= cfg.paciencia:
                self.model.stop_training = True

    return CriterioValidacion()


def _entrenar_fase(tf, modelo, datos, carpeta, fase, epocas, lr, cfg, seed, class_weight):
    ruta_estado = carpeta / f"estado_{fase}.json"
    estado = json.loads(ruta_estado.read_text()) if ruta_estado.exists() else {}
    if estado.get("completada"):
        print(f"  Fase '{fase}' ya completada: se reutiliza su checkpoint.")
        return
    inicio = int(estado.get("epoca_completada", 0))
    if inicio and (carpeta / f"ultimo_{fase}.keras").exists():
        print(f"  Reanudando fase '{fase}' desde la época {inicio}")
        modelo = tf.keras.models.load_model(carpeta / f"ultimo_{fase}.keras")
    else:
        modelo.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=cfg.weight_decay),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing),
            metrics=["accuracy"])
    cb = [_crear_callback(tf, datos, carpeta, fase, cfg, estado),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=2, min_lr=1e-7),
          tf.keras.callbacks.TerminateOnNaN()]
    detenido = inicio >= epocas or estado.get("sin_mejora", 0) >= cfg.paciencia
    if not detenido:
        modelo.fit(datos.tf_dataset(tf, modelo, "train", cfg.lote, seed, barajar=True),
                   validation_data=datos.tf_dataset(tf, modelo, "validation", cfg.lote, seed),
                   epochs=epocas, initial_epoch=inicio, class_weight=class_weight, callbacks=cb, verbose=2)
    estado = json.loads(ruta_estado.read_text())
    estado["completada"] = True
    ruta_estado.write_text(json.dumps(estado, indent=2), encoding="utf-8")


def _verificar_carga(tf, ruta: Path, datos: Datos, referencia=None):
    m = tf.keras.models.load_model(ruta, compile=False)
    P = datos.predecir(m, "validation")
    if referencia is not None and not np.allclose(P, referencia, atol=1e-3):
        raise RuntimeError(f"El modelo guardado {ruta.name} no reproduce sus predicciones")
    return m, P


def _latencia_ms(modelo, datos, n=30) -> float:
    i = datos.idx["validation"][:1]
    x = entradas_modelo(modelo, datos.X[i].astype(np.float32), datos.E[i])
    for _ in range(5):
        modelo(x, training=False)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); modelo(x, training=False); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def _diagnosticos(tf, modelo, datos, carpeta, modalidad, cfg):
    """Ablaciones (rama ambiental) y sensibilidad a brillo; solo sobre validación."""
    from sklearn.metrics import f1_score
    yv = datos.y[datos.idx["validation"]]
    iv = datos.idx["validation"]
    f1 = lambda P: float(f1_score(yv, P.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0))
    d = {"f1_base": f1(datos.predecir(modelo, "validation"))}
    if modalidad == "multimodal":
        rng = np.random.default_rng(cfg.seed)
        Eperm = datos.E[iv][rng.permutation(len(iv))]
        Emedia = np.tile(np.array(datos.stats_ambiente["media"], np.float32), (len(iv), 1))
        d["f1_ambiente_permutado"] = f1(datos.predecir(modelo, "validation", E=Eperm))
        d["f1_ambiente_media_train"] = f1(datos.predecir(modelo, "validation", E=Emedia))
        # Sensibilidad: barrido de humedad con imagen fija (media de probabilidades).
        barrido = []
        for h in np.linspace(60, 90, 7):
            E = datos.E[iv].copy(); E[:, 1] = h
            P = datos.predecir(modelo, "validation", E=E)
            barrido.append({"humedad_pct": float(h), **{c: float(P[:, k].mean()) for k, c in enumerate(CLASES)}})
        pd.DataFrame(barrido).to_csv(carpeta / "sensibilidad_humedad.csv", index=False, encoding="utf-8-sig")
    brillo = []
    for f in (0.6, 0.8, 1.0, 1.2, 1.4):
        X = np.clip(datos.X[iv].astype(np.float32) * f, 0, 255)
        P = datos.predecir(modelo, "validation", X=X)
        brillo.append({"factor_brillo": f, "f1_macro": f1(P),
                       **{f"frac_pred_{c}": float((P.argmax(1) == k).mean()) for k, c in enumerate(CLASES)}})
    pd.DataFrame(brillo).to_csv(carpeta / "sensibilidad_brillo.csv", index=False, encoding="utf-8-sig")
    d["sensibilidad_brillo"] = brillo
    return d


# ---------------------------------------------------------------- una ejecución
def entrenar_configuracion(cfg: Config, datos: Datos, arquitectura: str, modalidad: str, seed: int,
                           serie: str, evaluar_test=False, epocas=None) -> dict:
    tf, gpus, politica = configurar_tensorflow(cfg)
    import random
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
    carpeta = cfg.dir_ejecuciones / serie / f"{arquitectura}_{modalidad}_s{seed}"
    if (carpeta / "resultado.json").exists():
        print(f"Ya existe {carpeta.name}: se omite (borre la carpeta para repetir).")
        return json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))
    carpeta.mkdir(parents=True, exist_ok=True)
    e1, e2 = epocas or (cfg.epocas_cabeza, cfg.epocas_fina)
    print(f"\n=== {arquitectura} | {modalidad} | semilla {seed} -> {carpeta}")
    t0 = time.monotonic()
    tf.keras.backend.clear_session()
    modelo, nombre_base = construir_modelo(arquitectura, modalidad, cfg, len(CLASES), datos.stats_ambiente)
    from sklearn.utils.class_weight import compute_class_weight
    ytr = datos.y[datos.idx["train"]]
    cw = {int(k): float(v) for k, v in enumerate(compute_class_weight("balanced", classes=np.arange(len(CLASES)), y=ytr))}
    _entrenar_fase(tf, modelo, datos, carpeta, "cabeza", e1, cfg.lr_cabeza, cfg, seed, cw)
    # Fase 2 parte del MEJOR checkpoint de la fase 1 (archivo independiente que no se borra).
    m2 = tf.keras.models.load_model(carpeta / "mejor_cabeza.keras")
    entrenables = descongelar_superior(m2, nombre_base, cfg.fraccion_descongelar)
    _entrenar_fase(tf, m2, datos, carpeta, "fina", e2, cfg.lr_fina, cfg, seed, cw)
    del modelo, m2; gc.collect()
    candidatos = {}
    for fase in ("cabeza", "fina"):
        ruta = carpeta / f"mejor_{fase}.keras"
        if ruta.exists():
            estado = json.loads((carpeta / f"estado_{fase}.json").read_text())
            candidatos[fase] = tuple(estado["mejor"])
    fase_sel = max(candidatos, key=candidatos.get)
    shutil.copy2(carpeta / f"mejor_{fase_sel}.keras", carpeta / "modelo_final.keras")
    modelo, Pv = _verificar_carga(tf, carpeta / "modelo_final.keras", datos)
    del modelo
    tf.keras.backend.clear_session()
    gc.collect()
    modelo, _ = _verificar_carga(tf, carpeta / "modelo_final.keras", datos, referencia=Pv)
    tiempo = time.monotonic() - t0
    yv = datos.y[datos.idx["validation"]]
    gv = datos.df.grupo_evaluacion.to_numpy()[datos.idx["validation"]]
    res = {
        "serie": serie, "arquitectura": arquitectura, "modalidad": modalidad, "semilla": seed,
        "fecha": datetime.now().isoformat(timespec="seconds"), "fase_seleccionada": fase_sel,
        "puntaje_fases": {k: list(v) for k, v in candidatos.items()},
        "estima_generalizacion": datos.meta_particion["estima_generalizacion_a_nuevas_capturas"],
        "particion": {k: datos.meta_particion[k] for k in ("modo", "seed", "sha256_particion", "sha256_manifiesto")},
        "preprocesamiento": VERSION_PREPROCESAMIENTO[cfg.segmentacion], "tam": cfg.tam,
        "stats_ambiente_train": datos.stats_ambiente if modalidad == "multimodal" else None,
        "class_weight": cw, "politica_precision": politica,
        "validacion": metricas(yv, Pv, cfg.bins_ece),
        "validacion_ic95_por_grupo": bootstrap_grupos(yv, Pv, gv, cfg.bootstrap_iter, seed),
        "tiempo_entrenamiento_s": round(tiempo, 1),
        "latencia_ms_por_imagen": _latencia_ms(modelo, datos),
        "tamano_mb": round((carpeta / "modelo_final.keras").stat().st_size / 2 ** 20, 2),
        "parametros_totales": int(modelo.count_params()),
        "parametros_entrenables_fina": int(entrenables),
    }
    pd.DataFrame({"image_id": datos.df.image_id.to_numpy()[datos.idx["validation"]], "y": yv,
                  **{f"p_{c}": Pv[:, k] for k, c in enumerate(CLASES)}}).to_csv(
        carpeta / "predicciones_validacion.csv", index=False, encoding="utf-8-sig")
    hist = []
    for fase in ("cabeza", "fina"):
        h = carpeta / f"historial_{fase}.csv"
        if h.exists():
            hist.append(pd.read_csv(h).assign(fase=fase))
    hist = pd.concat(hist, ignore_index=True)
    hist["epoca_global"] = np.arange(1, len(hist) + 1)
    hist.to_csv(carpeta / "historial_ambas_fases.csv", index=False, encoding="utf-8-sig")
    titulo = f"{arquitectura} ({modalidad}) - validación"
    curvas_entrenamiento(hist, carpeta, titulo)
    figuras_evaluacion(yv, Pv, carpeta / "figuras_validacion", titulo)
    res["diagnosticos_validacion"] = _diagnosticos(tf, modelo, datos, carpeta, modalidad, cfg)
    from .explicabilidad import figura_gradcam
    iv = datos.idx["validation"]
    res["gradcam_validacion"] = figura_gradcam(modelo, datos.X[iv].astype(np.float32), datos.E[iv], yv, Pv,
                                               carpeta / "gradcam_validacion.png", titulo)
    if evaluar_test:
        res["test"] = evaluar_en_test(cfg, datos, modelo, carpeta, titulo.replace("validación", "test"))
    (carpeta / "resultado.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    print(f"  F1 macro validación = {res['validacion']['f1_macro']:.4f} (fase {fase_sel})")
    del modelo; tf.keras.backend.clear_session(); gc.collect()
    return res


def evaluar_en_test(cfg, datos, modelo, carpeta, titulo):
    """Acceso al test registrado. Úsese una sola vez, con el criterio de selección ya fijado."""
    with open(cfg.dir_ejecuciones / "REGISTRO_ACCESOS_TEST.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"fecha": datetime.now().isoformat(), "modelo": str(carpeta)}) + "\n")
    yt = datos.y[datos.idx["test"]]
    Pt = datos.predecir(modelo, "test")
    gt = datos.df.grupo_evaluacion.to_numpy()[datos.idx["test"]]
    figuras_evaluacion(yt, Pt, carpeta / "figuras_test", titulo)
    pd.DataFrame({"image_id": datos.df.image_id.to_numpy()[datos.idx["test"]], "y": yt,
                  **{f"p_{c}": Pt[:, k] for k, c in enumerate(CLASES)}}).to_csv(
        carpeta / "predicciones_test.csv", index=False, encoding="utf-8-sig")
    return {"metricas": metricas(yt, Pt, cfg.bins_ece), "ic95_por_grupo": bootstrap_grupos(yt, Pt, gt, cfg.bootstrap_iter)}


def evaluar_seleccionado_en_test(cfg: Config, permitir_intra_sesion: bool = False) -> dict:
    """Evalúa en test, UNA vez, todas las semillas de la configuración ya seleccionada."""
    sel = json.loads((cfg.dir_comparacion / "seleccion_modelo.json").read_text(encoding="utf-8"))["seleccionado"]
    if not sel["estima_generalizacion"] and not permitir_intra_sesion:
        raise RuntimeError("La selección proviene de una partición intra-sesión; su test no mide generalización.")
    tf, _, _ = configurar_tensorflow(cfg)
    datos = Datos(cfg)
    salida = {}
    base = cfg.dir_ejecuciones / sel["serie"]
    for carpeta in sorted(base.glob(f"{sel['arquitectura']}_{sel['modalidad']}_s*")):
        modelo = tf.keras.models.load_model(carpeta / "modelo_final.keras")
        salida[carpeta.name] = evaluar_en_test(cfg, datos, modelo, carpeta,
                                               f"{sel['arquitectura']} ({sel['modalidad']}) - test")
        del modelo; tf.keras.backend.clear_session(); gc.collect()
    (cfg.dir_comparacion / "resultado_test_seleccionado.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return salida


def linea_base_ambiental(cfg: Config, datos: Datos, serie: str) -> dict:
    """Regresión logística multinomial solo con temperatura y humedad (escalado ajustado en train)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    carpeta = cfg.dir_ejecuciones / serie / "LineaBase_ambiental_logistica"
    carpeta.mkdir(parents=True, exist_ok=True)
    tr, va = datos.idx["train"], datos.idx["validation"]
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(datos.E[tr], datos.y[tr])
    Pv = m.predict_proba(datos.E[va])
    res = {"serie": serie, "arquitectura": "LogisticRegression", "modalidad": "solo_ambiente", "semilla": cfg.seed,
           "estima_generalizacion": datos.meta_particion["estima_generalizacion_a_nuevas_capturas"],
           "validacion": metricas(datos.y[va], Pv, cfg.bins_ece),
           "coeficientes": m[-1].coef_.tolist(), "clases": list(CLASES)}
    figuras_evaluacion(datos.y[va], Pv, carpeta / "figuras_validacion", "Solo temperatura y humedad - validación")
    (carpeta / "resultado.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"  Línea base ambiental: F1 macro validación = {res['validacion']['f1_macro']:.4f}")
    return res


def _serie(cfg: Config) -> str:
    return (f"{datetime.now():%Y%m%d}_{cfg.modo_particion}_{VERSION_PREPROCESAMIENTO[cfg.segmentacion]}"
            f"_{cfg.tam}_v{__version__}")


def ejecutar_matriz(cfg: Config, arquitecturas, modalidades, evaluar_test=False, serie=None):
    tf, gpus, politica = configurar_tensorflow(cfg)
    serie = serie or _serie(cfg)
    (cfg.dir_ejecuciones / serie).mkdir(parents=True, exist_ok=True)
    cfg.guardar(cfg.dir_ejecuciones / serie / "configuracion.json")
    (cfg.dir_ejecuciones / serie / "entorno_hardware.json").write_text(
        json.dumps(info_entorno(tf, gpus, politica), indent=2), encoding="utf-8")
    datos = Datos(cfg)
    if not datos.meta_particion["estima_generalizacion_a_nuevas_capturas"]:
        print("\n" + "!" * 78 + "\nADVERTENCIA: partición intra-sesión. Resultados solo para depuración/"
              "comparación relativa;\nno deben presentarse como desempeño ante capturas nuevas.\n" + "!" * 78)
    linea_base_ambiental(cfg, datos, serie)
    for seed in cfg.semillas:
        for arq in arquitecturas:
            for mod in modalidades:
                entrenar_configuracion(cfg, datos, arq, mod, seed, serie, evaluar_test=evaluar_test)
    from .evaluacion import comparar_ejecuciones
    return comparar_ejecuciones(cfg)


def prueba_de_humo(cfg: Config):
    """Verifica el pipeline completo con pocas fotos y 1+1 épocas por configuración."""
    import dataclasses
    cfg = dataclasses.replace(cfg, salida=cfg.salida, lote=8, bootstrap_iter=50, mixed_precision=cfg.mixed_precision)
    tf, gpus, politica = configurar_tensorflow(cfg)
    print("Entorno:", json.dumps(info_entorno(tf, gpus, politica), indent=2))
    datos = Datos(cfg, limite_por_clase=24)
    serie = "PRUEBA_DE_HUMO_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    linea_base_ambiental(cfg, datos, serie)
    for arq in ("MobileNetV2", "EfficientNetB0", "ResNet50"):
        for mod in ("visual", "multimodal"):
            entrenar_configuracion(cfg, datos, arq, mod, cfg.seed, serie, epocas=(1, 1))
    # Reanudación: una segunda llamada debe detectar el resultado y no reentrenar.
    entrenar_configuracion(cfg, datos, "MobileNetV2", "visual", cfg.seed, serie, epocas=(1, 1))
    print("\nPRUEBA DE HUMO COMPLETADA:", cfg.dir_ejecuciones / serie)
