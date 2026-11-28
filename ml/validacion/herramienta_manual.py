"""Herramienta de prueba manual para Jupyter (código Python puro, sin comandos de shell).

Uso en una celda:
    import sys; sys.path.insert(0, "/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml")
    from validacion.herramienta_manual import Probador
    pr = Probador()                                   # carga ambos modelos UNA vez (lote 1)
    pr.analizar_imagen("/mnt/c/.../foto.jpg")         # T/H desconocidas -> multimodal con escenario HIPOTÉTICO
    pr.analizar_imagen("/mnt/c/.../foto.jpg", temperatura=24.1, humedad=81, medicion_real=True)
    pr.analizar_carpeta("/mnt/c/.../carpeta")
    pr.registrar_etiqueta("<id_prueba>", "Sano", evaluador="QC PIAGPRA")
    pr.historial()

Reglas:
* Nunca inventa T/H: si no se entregan, el multimodal usa la media de entrenamiento y la salida
  queda marcada como «HIPOTÉTICA (imputación experimental)».
* La etiqueta real solo la registra una persona; la predicción nunca se usa como etiqueta.
* La advertencia de confianza usa el umbral provisional derivado de VALIDACIÓN (10_calibracion).
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import comun as C

HIST = C.SALIDA / "13_pruebas_individuales" / "historial_pruebas.csv"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Probador:
    def __init__(self, usar_gpu: bool = True):
        self.tf, _ = C.configurar_tf(cpu=not usar_gpu)
        self.modelos = {k: C.cargar_modelo(k)[0] for k in ("visual", "multimodal")}
        self.sub = {k: self.tf.keras.Model(m.inputs, [m.get_layer("gap_visual").input, m.output])
                    for k, m in self.modelos.items()}
        nl = self.modelos["multimodal"].get_layer("normalizacion_ambiental_train")
        self.media = np.asarray(nl.mean).ravel().astype(np.float32)
        sd = np.sqrt(np.asarray(nl.variance).ravel())
        self.rango_tipico = (self.media - 3 * sd, self.media + 3 * sd)
        cal = C.SALIDA / "10_calibracion" / "calibracion.json"
        self.umbral = ({k: v["umbral_confianza_provisional"] for k, v in C.leer_json(cal)["umbral_provisional"].items()}
                       if cal.exists() else {})

    # ------------------------------------------------------------------
    def _cam(self, clave, x, e, clase):
        tf = self.tf
        d = {"imagen_rgb_0_255": tf.convert_to_tensor(x[None].astype(np.float32))}
        if clave == "multimodal":
            d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(e[None])
        with tf.GradientTape() as t:
            f, p = self.sub[clave](d, training=False)
            s = tf.cast(p, tf.float32)[0, clase]
        g = tf.cast(t.gradient(s, f), tf.float32); f = tf.cast(f, tf.float32)
        cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, (1, 2), keepdims=True) * f, -1)).numpy()[0]
        import cv2
        return cv2.resize(cam / (cam.max() + 1e-9), (224, 224))

    def analizar_imagen(self, ruta, temperatura=None, humedad=None, medicion_real=False,
                        mostrar=True, gradcam=True, nota=""):
        ruta = Path(ruta)
        t0 = time.perf_counter()
        rgb = C.cargar_rgb(ruta); x = C.preprocesar(rgb)
        t_pre = time.perf_counter() - t0
        if temperatura is not None and humedad is not None:
            e = np.array([temperatura, humedad], np.float32)
            origen = "REAL (medición entregada)" if medicion_real else "HIPOTÉTICA (entregada por el usuario)"
        else:
            e = self.media.copy(); origen = "HIPOTÉTICA: imputación experimental = media de entrenamiento"
        fuera = bool(((e < self.rango_tipico[0]) | (e > self.rango_tipico[1])).any())
        res = {}
        for clave, m in self.modelos.items():
            t1 = time.perf_counter()
            p = C.predecir(m, x[None], e[None] if clave == "multimodal" else None, lote=1)[0]
            res[clave] = {"p": p, "ms": 1e3 * (time.perf_counter() - t1)}
        fila = {"id_prueba": uuid.uuid4().hex[:10], "fecha": datetime.now().isoformat(timespec="seconds"),
                "image_path": str(ruta), "sha256": C.sha256(ruta), "temperatura_c": float(e[0]),
                "humedad_pct": float(e[1]), "origen_ambiente": origen,
                "ambiente_fuera_de_rango_entrenamiento": fuera, "preproc_ms": 1e3 * t_pre, "nota": nota,
                "clase_real": None, "evaluador": None, "fecha_etiqueta": None}
        adv = []
        for clave, r in res.items():
            p = r["p"]; c = int(p.argmax())
            fila.update({f"{clave}_clase": C.CLASES[c], f"{clave}_confianza": float(p.max()), f"{clave}_ms": r["ms"],
                         **{f"{clave}_p_{C.ABREV[k]}": float(v) for k, v in zip(C.CLASES, p)}})
            u = self.umbral.get(clave)
            if u is not None and p.max() < u:
                adv.append(f"{C.NOMBRE[clave]}: confianza {p.max():.2f} < umbral provisional {u:.2f} → revisión manual")
        fila["dif_max_prob_modelos"] = float(np.abs(res["visual"]["p"] - res["multimodal"]["p"]).max())
        fila["modelos_coinciden"] = fila["visual_clase"] == fila["multimodal_clase"]
        if fuera:
            adv.append("T/H fuera del rango de entrenamiento (±3 sd): el multimodal no es fiable aquí")
        adv.append("La confianza softmax NO es un porcentaje de superficie podrida ni un riesgo futuro.")
        fila["advertencias"] = " | ".join(adv)
        self._guardar(fila)
        if mostrar:
            self._figura(rgb, x, e, res, origen, fila, gradcam)
        return fila

    def analizar_carpeta(self, carpeta, recursivo=False, **kw):
        carpeta = Path(carpeta)
        it = carpeta.rglob("*") if recursivo else carpeta.iterdir()
        rutas = sorted(p for p in it if p.suffix.lower() in EXT)
        filas = []
        for k, p in enumerate(rutas, 1):
            try:
                filas.append(self.analizar_imagen(p, mostrar=False, **kw))
            except Exception as e:
                filas.append({"image_path": str(p), "error": str(e)[:150]})
            if k % 10 == 0:
                print(f"{k}/{len(rutas)}", flush=True)
        return pd.DataFrame(filas)

    def registrar_etiqueta(self, id_prueba, clase_real, evaluador):
        if clase_real not in C.CLASES:
            raise ValueError(f"Use una de {C.CLASES}")
        h = pd.read_csv(HIST, dtype=str)
        if id_prueba not in set(h.id_prueba):
            raise KeyError(id_prueba)
        h.loc[h.id_prueba == id_prueba, ["clase_real", "evaluador", "fecha_etiqueta"]] = [
            clase_real, evaluador, datetime.now().isoformat(timespec="seconds")]
        h.to_csv(HIST, index=False, encoding="utf-8-sig")

    def historial(self):
        return pd.read_csv(HIST) if HIST.exists() else pd.DataFrame()

    def metricas_etiquetadas(self):
        """Métricas solo con etiquetas registradas por personas (no por el modelo)."""
        from uvas_ml.evaluacion import metricas
        h = self.historial().dropna(subset=["clase_real"])
        out = {}
        for clave in ("visual", "multimodal"):
            y = h.clase_real.map(C.CLASES.index).to_numpy()
            P = h[[f"{clave}_p_{C.ABREV[c]}" for c in C.CLASES]].to_numpy()
            out[clave] = metricas(y, P) if len(h) else None
        return out

    # ------------------------------------------------------------------
    def _guardar(self, fila):
        HIST.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([fila]).to_csv(HIST, mode="a", header=not HIST.exists(), index=False, encoding="utf-8-sig")

    def _figura(self, rgb, x, e, res, origen, fila, gradcam):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 5 if gradcam else 3, figsize=(20 if gradcam else 13, 4.2))
        axs[0].imshow(rgb); axs[0].set_title("Original")
        axs[1].imshow(x); axs[1].set_title("Preprocesada (letterbox 224)")
        w = .38; xs = np.arange(3)
        for j, (clave, r) in enumerate(res.items()):
            axs[2].bar(xs + (j - .5) * w, r["p"], w, label=f"{C.NOMBRE[clave]} ({r['ms']:.0f} ms)", color=C.COLOR_MODELO[clave])
        axs[2].set_xticks(xs); axs[2].set_xticklabels([C.ABREV[c] for c in C.CLASES]); axs[2].set_ylim(0, 1)
        axs[2].legend(fontsize=7); axs[2].set_title(f"T={e[0]:.1f} °C, HR={e[1]:.1f} %\n{origen}", fontsize=8)
        if gradcam:
            for ax, clave in zip(axs[3:], res):
                c = int(res[clave]["p"].argmax())
                cam = self._cam(clave, x, e, c)
                ax.imshow(x); ax.imshow(cam, cmap="jet", alpha=.45)
                ax.set_title(f"Grad-CAM {C.NOMBRE[clave]}\n→ {C.CLASES[c]} ({res[clave]['p'].max():.2f})", fontsize=8)
        for ax in axs[:2].tolist() + (axs[3:].tolist() if gradcam else []):
            ax.axis("off")
        fig.suptitle(f"id_prueba={fila['id_prueba']} | {fila['advertencias']}", fontsize=8)
        plt.show()
